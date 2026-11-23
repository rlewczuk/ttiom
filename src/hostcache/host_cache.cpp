// SPDX-License-Identifier: Apache-2.0

#include "ttiom/hostcache/host_cache.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#ifndef MLOCK_ONFAULT
#define MLOCK_ONFAULT 0x01
#endif

namespace ttiom {

namespace {

using placement::ExpertRef;
using reader::ReadResult;

constexpr std::uint64_t kPage = 4096;

// The element types of the metadata arrays; metadata_bytes counts them.
using Offset = std::uint64_t;     // per expert: the record's offset
using Size = std::uint32_t;       // per expert: the record's bytes
using SlotIndex = std::uint32_t;  // per expert: its global slot; per slot: FIFO links, the pending list
using Heat = float;               // per expert: the heat copy
using ClassIndex = std::uint8_t;  // per expert
using Bits = std::uint8_t;        // per expert (duplicate, tail); per slot (pinned, computed, …)
using StateByte = HostCache::State;
using ExpertIndex = std::uint32_t;  // per slot: layer · experts + expert of its map entry
using TicketT = reader::Ticket;     // per slot
using PrefetchId = std::uint32_t;   // per slot

constexpr std::uint32_t kNone = ~0u;

// Per-slot bits (Step Thread); kNamedSlot is end_waves' scratch, clear outside it.
constexpr Bits kPinned = 1, kComputed = 2, kNeedsRead = 4, kNoRead = 8, kCancelled = 16, kSubmitted = 32,
               kNamedSlot = 64, kFill = 128;  // kFill: a fill load's slot, until its commit
// Per-expert bits besides HostCache::duplicate and tail: check's and end_waves' scratch, clear outside them.
constexpr Bits kExpertFlags = HostCache::duplicate | HostCache::tail;
constexpr Bits kNamed = 8, kTailSet = 16, kTailClear = 32, kEvicted = 64;

// The outcome of a slot's last read (stored before the landed mark).
enum Outcome : std::uint8_t { pending, done, failed, cancelled };

// The fill's claim byte per slot (docs/architecture.md § 10.3 § Fill). The owner bits change once, by a CAS from
// unclaimed; whoever owns them owns the slot's read. Above them: kSub, the fill thread's submit has returned (its
// ticket is written, or kRefused: the Reader refused it); the requests demand and cancel leave while the fill owns
// the read but has not published kSub; kFilled, the load ended done (the fill's populate skips the slot).
using Claim = std::uint8_t;
constexpr Claim kOwner = 3, kOwnFill = 1, kOwnDemand = 2, kOwnCancelled = 3;
constexpr Claim kSub = 4, kRaiseReq = 8, kCancelReq = 16, kFilled = 32, kRefused = 64;

// fill: a read the fill thread submitted; fill_demand: a fill load's read that demand submitted.
enum class Kind : std::uint8_t { demand, load, wave, fill, fill_demand };

bool is_fill(Kind k) { return k == Kind::fill || k == Kind::fill_demand; }

struct Completion {
    SlotIndex slot;
    ExpertIndex expert;
    Kind kind;
    ReadResult result;
    std::string refused{};  // a refused submit: the Reader's reason
};

// What the reads' done callbacks touch: it outlives the HostCache when a wave read completes late.
struct Shared {
    explicit Shared(std::size_t slots) :
        landed(std::make_unique<std::atomic<bool>[]>(slots)),
        outcome(std::make_unique<std::atomic<std::uint8_t>[]>(slots)),
        claim(std::make_unique<std::atomic<Claim>[]>(slots)) {}
    std::unique_ptr<std::atomic<bool>[]> landed;
    std::unique_ptr<std::atomic<std::uint8_t>[]> outcome;
    std::unique_ptr<std::atomic<Claim>[]> claim;
    std::mutex m;
    std::condition_variable cv;
    std::vector<Completion> completions;  // what commit() acts on: loads, failed demand and wave reads
    std::uint32_t in_flight = 0;          // demand, prefetch and fill reads whose done has not run
    // The fill's counters: its loads finished (whoever submitted or settled them), of them done, their bytes; the
    // fill thread's own reads in flight; go (pinned), stop (the destructor), returned (done has returned).
    std::uint32_t fill_finished = 0, fill_done = 0, fill_own = 0;
    std::uint64_t fill_bytes = 0;
    bool fill_go = false, fill_stop = false, fill_returned = false;

    void complete(SlotIndex s, ExpertIndex e, Kind kind, const ReadResult& r) {
        const auto o = r.status == ReadResult::Status::done     ? Outcome::done
                       : r.status == ReadResult::Status::failed ? Outcome::failed
                                                                : Outcome::cancelled;
        outcome[s].store(o, std::memory_order_relaxed);
        if (is_fill(kind) && o == Outcome::done) {
            claim[s].fetch_or(kFilled, std::memory_order_relaxed);  // read by the fill thread after m
        }
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        if (kind == Kind::load || is_fill(kind) || o != Outcome::done) {
            completions.push_back({s, e, kind, r});
        }
        if (is_fill(kind)) {
            ++fill_finished;
            fill_done += o == Outcome::done ? 1 : 0;
            fill_bytes += o == Outcome::done ? r.bytes : 0;
            fill_own -= kind == Kind::fill ? 1 : 0;
        }
        if (kind != Kind::wave) {
            --in_flight;
            cv.notify_all();
        }
    }
    // A fill load whose submit the Reader refused, its read not counted in flight: failed at the next commit.
    void settle_refused(SlotIndex s, ExpertIndex e, Kind kind, std::string why) {
        outcome[s].store(Outcome::failed, std::memory_order_relaxed);
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        completions.push_back({s, e, kind, {0, ReadResult::Status::failed, 0, 0.0, 0.0}, std::move(why)});
        ++fill_finished;
        cv.notify_all();
    }
    // A fill load cancelled before anyone submitted it: settled at once, a cancelled load at the next commit.
    void settle_unsubmitted(SlotIndex s, ExpertIndex e) {
        outcome[s].store(Outcome::cancelled, std::memory_order_relaxed);
        landed[s].store(true, std::memory_order_release);
        const std::lock_guard lock(m);
        completions.push_back({s, e, Kind::load, {0, ReadResult::Status::cancelled, 0, 0.0, 0.0}});
        ++fill_finished;
        cv.notify_all();
    }
};

class ReaderReads final : public HostReads {
public:
    explicit ReaderReads(reader::Reader& r) : r_(r) {}
    reader::Ticket submit(reader::ReadRequest q) override { return r_.submit(std::move(q)); }
    void raise(reader::Ticket t, reader::Priority p) override { r_.raise(t, p); }
    bool cancel(reader::Ticket t) override { return r_.cancel(t); }
    int lanes(reader::Pack p) const override { return r_.lanes(p); }

private:
    reader::Reader& r_;
};

std::uint64_t round_up(std::uint64_t n) { return (n + kPage - 1) / kPage * kPage; }

// Why reader::Reader::submit would refuse the record's read into a slot of slot_bytes (the checks it can make
// without the pack's file size); empty: it would not.
std::string refusal(const FileRange& f, std::uint64_t slot_bytes) {
    if (f.file > static_cast<std::uint32_t>(reader::Pack::host)) {
        return "'s file is not a reader::Pack";
    }
    if (f.offset % kPage != 0) {
        return "'s offset is not a multiple of 4096";
    }
    if (f.size == 0) {
        return " is empty";
    }
    if (round_up(f.size) > slot_bytes) {
        return " is larger than its class's slot";
    }
    return {};
}

std::string memlock_limit() {
    rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return "unknown";
    }
    return rl.rlim_cur == RLIM_INFINITY ? std::string("unlimited") : std::to_string(rl.rlim_cur) + " B";
}

// An intrusive FIFO over the slots' links.
struct Fifo {
    SlotIndex head = kNone, tail = kNone;
};

}  // namespace

struct HostCache::Impl {
    std::unique_ptr<HostReads> owned;  // the Reader adapter
    HostReads* reads = nullptr;
    HostCacheConfig cfg;
    std::uint32_t n_experts = 0;  // layers × experts
    reader::Pack pack{};

    struct Class {
        std::uint64_t slot_bytes;
        std::uint32_t slots, floor;
        SlotIndex first;       // its first global slot
        std::byte* base;       // its first slot's bytes
        SlotIndex never_used;  // slots [never_used, slots) were never mapped, but for [fill_lo, fill_hi)
        Fifo freed, lingering;
        std::uint32_t free = 0, pinned_free = 0;  // slots in state free; of them pinned
        std::uint32_t fill_lo = 0, fill_hi = 0;   // the slots start_fill assigned; never_used jumps over them
        bool never_used_slot(std::uint32_t i) const { return i >= never_used && (i < fill_lo || i >= fill_hi); }
    };
    std::vector<Class> classes;
    std::byte* region = nullptr;
    std::uint64_t region_bytes = 0;

    // Per expert.
    std::vector<Offset> offset;
    std::vector<Size> size;
    std::vector<SlotIndex> slot_of;
    std::vector<Heat> heat;
    std::vector<ClassIndex> cls_of;
    mutable std::vector<Bits> ebits;  // mutable: check's scratch bits

    // Per slot.
    std::vector<StateByte> state;
    std::vector<Bits> sbits;
    std::vector<ExpertIndex> expert_of;
    std::vector<SlotIndex> prev, next;
    std::vector<TicketT> ticket;
    std::vector<PrefetchId> prefetch_id;
    std::vector<SlotIndex> pending;  // loading slots
    Fifo transient_list;
    std::shared_ptr<Shared> shared;

    mutable std::vector<ExpertRef> transients;
    mutable bool transients_dirty = true;
    // The next commit's Results of rejected and refused prefetches, unassigned fill loads and wait_fill's commit.
    std::vector<placement::Result> rejected;

    struct FillLoad {
        SlotIndex slot;
        ExpertIndex expert;
    };
    bool leased = false, fill_started = false;
    std::vector<FillLoad> fill_loads;  // start_fill's, read by the fill thread only after fill_go
    std::thread fill_thread;

    std::uint32_t slots() const { return static_cast<std::uint32_t>(state.size()); }

    // --- addressing -------------------------------------------------------------------------------------------

    ExpertIndex expert_index(int layer, int expert) const {
        if (layer < 0 || layer >= cfg.layers || expert < 0 || expert >= cfg.experts) {
            throw std::invalid_argument(
                "host_cache: layer " + std::to_string(layer) + " expert " + std::to_string(expert) + " out of range");
        }
        return static_cast<ExpertIndex>(layer) * cfg.experts + static_cast<ExpertIndex>(expert);
    }
    ExpertIndex expert_index(const ExpertRef& r) const { return expert_index(r.layer, r.expert); }
    ExpertRef ref(ExpertIndex e) const {
        return {static_cast<std::uint16_t>(e / cfg.experts), static_cast<placement::Expert>(e % cfg.experts)};
    }
    SlotIndex slot_index(const HostSlot& s) const {
        if (s.cls >= classes.size() || s.index >= classes[s.cls].slots) {
            throw std::invalid_argument("host_cache: no such slot");
        }
        return classes[s.cls].first + s.index;
    }
    std::uint8_t class_of_slot(SlotIndex s) const {
        std::uint8_t c = 0;
        while (c + 1u < classes.size() && classes[c + 1].first <= s) {
            ++c;
        }
        return c;
    }
    HostSlot handle(SlotIndex s) const {
        const std::uint8_t c = class_of_slot(s);
        const Class& k = classes[c];
        return {c, s - k.first, k.base + static_cast<std::uint64_t>(s - k.first) * k.slot_bytes};
    }
    std::span<std::byte> dst(SlotIndex s, ExpertIndex e) const {
        return {handle(s).data, static_cast<std::size_t>(round_up(size[e]))};
    }
    FileRange range(ExpertIndex e) const { return {static_cast<std::uint32_t>(pack), offset[e], round_up(size[e])}; }

    // --- lists --------------------------------------------------------------------------------------------------

    void push(Fifo& f, SlotIndex s) {
        prev[s] = f.tail;
        next[s] = kNone;
        (f.tail == kNone ? f.head : next[f.tail]) = s;
        f.tail = s;
    }
    void unlink(Fifo& f, SlotIndex s) {
        (prev[s] == kNone ? f.head : next[prev[s]]) = next[s];
        (next[s] == kNone ? f.tail : prev[next[s]]) = prev[s];
        prev[s] = next[s] = kNone;
    }
    SlotIndex first_unpinned(const Fifo& f) const {
        for (SlotIndex s = f.head; s != kNone; s = next[s]) {
            if ((sbits[s] & kPinned) == 0) {
                return s;
            }
        }
        return kNone;
    }

    // Clears the scratch bits of every expert a Decisions names (check's), whatever way check leaves.
    struct ClearMarks {
        const Impl& m;
        const placement::Decisions& d;
        ~ClearMarks() {
            for (const auto* list : {&d.admit, &d.host_evict, &d.release, &d.tail_set, &d.tail_clear}) {
                for (const ExpertRef& r : *list) {
                    m.ebits[m.expert_index(r)] &= kExpertFlags;
                }
            }
        }
    };

    // --- states -------------------------------------------------------------------------------------------------

    void set_state(SlotIndex s, State to) {
        Class& k = classes[class_of_slot(s)];
        const bool pinned = (sbits[s] & kPinned) != 0;
        if (state[s] == State::free) {
            --k.free;
            k.pinned_free -= pinned ? 1 : 0;
        }
        if (to == State::free) {
            ++k.free;
            k.pinned_free += pinned ? 1 : 0;
        }
        state[s] = to;
        transients_dirty = true;
    }
    void unmap(SlotIndex s) {
        if (expert_of[s] != kNone) {
            slot_of[expert_of[s]] = kNone;
            expert_of[s] = kNone;
        }
    }
    void map(SlotIndex s, ExpertIndex e) {
        expert_of[s] = e;
        slot_of[e] = s;
    }
    bool lingering(SlotIndex s) const { return state[s] == State::free && expert_of[s] != kNone; }
    // A stream slot: transient without a map entry, in no list (every other transient is mapped).
    bool stream(SlotIndex s) const { return state[s] == State::transient && expert_of[s] == kNone; }
    // Takes a free slot out of its list (tier 1 or 2), dropping a lingering map entry.
    void take_free(SlotIndex s) {
        Class& k = classes[class_of_slot(s)];
        if (s - k.first == k.never_used) {
            if (++k.never_used == k.fill_lo) {
                k.never_used = k.fill_hi;
            }
        } else if (lingering(s)) {
            unlink(k.lingering, s);
            unmap(s);
        } else {
            unlink(k.freed, s);
        }
    }
    // Frees a mapped or loading slot without a map entry to the freed FIFO.
    void free_to_freed(SlotIndex s) {
        Class& k = classes[class_of_slot(s)];
        if (state[s] == State::transient) {
            unlink(transient_list, s);
        } else if (lingering(s)) {
            unlink(k.lingering, s);
        }
        unmap(s);
        if (state[s] != State::free) {
            set_state(s, State::free);
        }
        sbits[s] &= kPinned;
        push(k.freed, s);
    }
    // The first slot of the class's reuse order in tiers 1 and 2; kNone: none.
    SlotIndex reuse_free(std::uint8_t c) const {
        const Class& k = classes[c];
        if (k.never_used < k.slots) {
            return k.first + k.never_used;
        }
        if (const SlotIndex s = first_unpinned(k.freed); s != kNone) {
            return s;
        }
        return first_unpinned(k.lingering);
    }
    void begin_read(SlotIndex s) const {
        shared->landed[s].store(false, std::memory_order_relaxed);
        shared->outcome[s].store(Outcome::pending, std::memory_order_relaxed);
    }
    TicketT submit(SlotIndex s, ExpertIndex e, reader::Priority p, reader::ByteClass bc, Kind kind) {
        {
            const std::lock_guard lock(shared->m);
            ++shared->in_flight;
        }
        reader::ReadRequest q{range(e), dst(s, e), p, bc, {}};
        q.done = [sh = shared, s, e, kind](const ReadResult& r) { sh->complete(s, e, kind, r); };
        try {
            const TicketT t = reads->submit(std::move(q));
            sbits[s] |= kSubmitted;
            return t;
        } catch (...) {
            const std::lock_guard lock(shared->m);
            --shared->in_flight;
            throw;
        }
    }

    void refresh_transients() const {
        if (!transients_dirty) {
            return;
        }
        transients.clear();
        for (SlotIndex s = transient_list.head; s != kNone; s = next[s]) {
            transients.push_back(ref(expert_of[s]));
        }
        std::sort(transients.begin(), transients.end(), [this](const ExpertRef& a, const ExpertRef& b) {
            return colder(a, b);
        });
        transients_dirty = false;
    }
    bool colder(const ExpertRef& a, const ExpertRef& b) const {
        const ExpertIndex ea = expert_index(a), eb = expert_index(b);
        return heat[ea] != heat[eb] ? heat[ea] < heat[eb] : ea < eb;
    }

    std::uint32_t pending_slot(std::uint32_t id) const {
        for (SlotIndex s : pending) {
            if (prefetch_id[s] == id) {
                return s;
            }
        }
        return kNone;
    }

    void warn(ExpertIndex e, const std::string& cause) const {
        if (cfg.warn) {
            const ExpertRef r = ref(e);
            cfg.warn(
                "host_load_failed",
                "layer " + std::to_string(r.layer) + " expert " + std::to_string(r.expert) + ": " + cause);
        }
    }
    void warn(ExpertIndex e, Outcome o) const { warn(e, o == Outcome::failed ? "failed" : "cancelled"); }

    // Cancels a fill load: claimed cancelled and settled if no one owns its read yet, or its read cancelled if the
    // fill thread owns it; a demand-owned read is the caller's to cancel.
    void cancel_fill_claim(SlotIndex s) {
        Claim c = 0;
        if (shared->claim[s].compare_exchange_strong(c, kOwnCancelled, std::memory_order_acq_rel)) {
            shared->settle_unsubmitted(s, expert_of[s]);
        } else if ((c & kOwner) == kOwnFill) {
            request(s, kCancelReq);
        }
    }

    // A demand's raise or a cancel's Reader::cancel of a read the fill thread owns: carried out here if its submit
    // has returned, else by the fill thread right after it; once per request.
    void request(SlotIndex s, Claim req) {
        const Claim prev = shared->claim[s].fetch_or(req, std::memory_order_acq_rel);
        if ((prev & req) != 0 || (prev & kSub) == 0 || (prev & kRefused) != 0) {
            return;
        }
        if (req == kRaiseReq) {
            reads->raise(ticket[s], reader::Priority::demand);
        } else {
            reads->cancel(ticket[s]);
        }
    }
    void demand_fill(SlotIndex s);
    void fill_run(
        const std::vector<FillLoad>& loads,
        int lanes,
        const std::function<void(const HostCacheLoadReport&)>& done,
        std::chrono::steady_clock::time_point t0);
    void populate_unfilled() const;

    SlotIndex take_reusable(std::uint8_t c);
    void init(const placement::HostBudget&, std::span<const FileRange>, HostReads&, const HostCacheConfig&);
    void prefetch(const placement::Prefetch& p);
    void cancel(std::uint32_t id);
};

std::uint64_t HostCache::metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots) {
    const std::uint64_t per_expert =
        sizeof(Offset) + sizeof(Size) + sizeof(SlotIndex) + sizeof(Heat) + sizeof(ClassIndex) + sizeof(Bits);
    const std::uint64_t per_slot = sizeof(StateByte) + sizeof(Bits) + sizeof(std::atomic<bool>) +
                                   sizeof(std::atomic<std::uint8_t>) + sizeof(std::atomic<Claim>) +
                                   sizeof(ExpertIndex) + 2 * sizeof(SlotIndex) + sizeof(TicketT) + sizeof(PrefetchId) +
                                   sizeof(SlotIndex)     // the pending list
                                   + sizeof(ExpertRef);  // transients()
    return per_expert * layers * experts + per_slot * slots;
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    reader::Reader& r,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->owned = std::make_unique<ReaderReads>(r);
    impl_->init(budget, records, *impl_->owned, cfg);
}

HostCache::HostCache(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    HostReads& reads,
    const HostCacheConfig& cfg) :
    impl_(std::make_unique<Impl>()) {
    impl_->init(budget, records, reads, cfg);
}

void HostCache::Impl::init(
    const placement::HostBudget& budget,
    std::span<const FileRange> records,
    HostReads& host_reads,
    const HostCacheConfig& config) {
    Impl& m = *this;
    m.reads = &host_reads;
    m.cfg = config;
    const HostCacheConfig& cfg = m.cfg;
    m.n_experts = std::uint32_t{cfg.layers} * cfg.experts;
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: " + what); };
    if (budget.classes.empty()) {
        bad("no size classes");
    }
    if (records.size() != m.n_experts || budget.record_class.size() != m.n_experts) {
        bad("records and record_class need layers × experts = " + std::to_string(m.n_experts) + " entries");
    }
    std::uint32_t total = 0;
    for (std::size_t c = 0; c < budget.classes.size(); ++c) {
        const placement::HostClass& h = budget.classes[c];
        if (h.slot_bytes == 0 || h.slot_bytes % kPage != 0) {
            bad("class " + std::to_string(c) + "'s slot_bytes is not a positive multiple of 4096");
        }
        if (c > 0 && h.slot_bytes <= budget.classes[c - 1].slot_bytes) {
            bad("classes are not in ascending slot_bytes");
        }
        if (h.reserve_floor > h.slots) {
            bad("class " + std::to_string(c) + "'s reserve_floor exceeds its slots");
        }
        m.classes.push_back({h.slot_bytes, h.slots, h.reserve_floor, total, nullptr, 0, {}, {}, h.slots, 0});
        m.region_bytes += h.slot_bytes * h.slots;
        total += h.slots;
    }
    for (std::uint32_t e = 0; e < m.n_experts; ++e) {
        const FileRange& f = records[e];
        const std::uint8_t c = budget.record_class[e];
        if (c >= m.classes.size()) {
            bad("record " + std::to_string(e) + "'s class is out of range");
        }
        if (const std::string why = refusal(f, m.classes[c].slot_bytes); !why.empty()) {
            bad("record " + std::to_string(e) + why);
        }
        if (f.file != records[0].file) {
            bad("records of more than one file");
        }
    }
    m.pack = static_cast<reader::Pack>(records.empty() ? 0 : records[0].file);
    m.offset.resize(m.n_experts);
    m.size.resize(m.n_experts);
    for (std::uint32_t e = 0; e < m.n_experts; ++e) {
        m.offset[e] = records[e].offset;
        m.size[e] = static_cast<Size>(records[e].size);
    }
    m.slot_of.assign(m.n_experts, kNone);
    m.heat.assign(m.n_experts, 0.0f);
    m.cls_of.assign(budget.record_class.begin(), budget.record_class.end());
    m.ebits.assign(m.n_experts, 0);
    m.state.assign(total, State::free);
    m.sbits.assign(total, 0);
    m.expert_of.assign(total, kNone);
    m.prev.assign(total, kNone);
    m.next.assign(total, kNone);
    m.ticket.assign(total, 0);
    m.prefetch_id.assign(total, 0);
    m.pending.reserve(total);
    m.shared = std::make_shared<Shared>(total);

    if (m.region_bytes > 0) {
        auto fail = [&m](const char* call) {
            const int err = errno;
            throw std::runtime_error(
                std::string("host_cache: ") + call + " of the " + std::to_string(m.region_bytes) +
                " B region failed (RLIMIT_MEMLOCK soft limit " + memlock_limit() + "): " + std::strerror(err));
        };
        void* p = mmap(nullptr, m.region_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            fail("mmap");
        }
        m.region = static_cast<std::byte*>(p);
        try {
            if (cfg.lock && mlock2(m.region, m.region_bytes, MLOCK_ONFAULT) != 0) {
                fail("mlock2");
            }
            std::uint64_t at = 0;
            for (Impl::Class& k : m.classes) {
                k.base = m.region + at;
                const std::uint64_t reserve = k.slot_bytes * k.floor;
                if (reserve > 0 && madvise(k.base, reserve, MADV_POPULATE_WRITE) != 0) {
                    fail("madvise(MADV_POPULATE_WRITE)");
                }
                at += k.slot_bytes * k.slots;
            }
        } catch (...) {
            munmap(m.region, m.region_bytes);
            throw;
        }
    }
}

HostCache::~HostCache() {
    if (!impl_) {
        return;
    }
    Impl& m = *impl_;
    if (m.fill_thread.joinable()) {
        {
            const std::lock_guard lock(m.shared->m);
            m.shared->fill_stop = true;
            m.shared->cv.notify_all();
        }
        // Every fill load not yet read: claimed cancelled, or its read cancelled (a demand-submitted one below).
        for (SlotIndex s = 0; s < m.slots(); ++s) {
            if ((m.sbits[s] & kFill) == 0 || m.shared->outcome[s].load(std::memory_order_relaxed) != Outcome::pending) {
                continue;
            }
            m.cancel_fill_claim(s);
        }
        m.fill_thread.join();  // it waits for its own reads and runs done if it has not run
    }
    for (SlotIndex s = 0; s < m.slots(); ++s) {
        if ((m.sbits[s] & kSubmitted) != 0 &&
            m.shared->outcome[s].load(std::memory_order_relaxed) == Outcome::pending) {
            m.reads->cancel(m.ticket[s]);
        }
    }
    {
        std::unique_lock lock(m.shared->m);
        m.shared->cv.wait(lock, [&m] { return m.shared->in_flight == 0; });
    }
    if (m.region != nullptr) {
        munmap(m.region, m.region_bytes);
    }
}

std::optional<HostSlot> HostCache::find(int layer, int expert) const {
    const SlotIndex s = impl_->slot_of[impl_->expert_index(layer, expert)];
    if (s == kNone) {
        return std::nullopt;
    }
    return impl_->handle(s);
}

HostCache::State HostCache::state(const HostSlot& slot) const { return impl_->state[impl_->slot_index(slot)]; }

std::uint8_t HostCache::flags(const HostSlot& slot) const {
    const Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    std::uint8_t f = (m.sbits[s] & kPinned) != 0 ? Flag::pinned : 0;
    if (m.expert_of[s] != kNone) {
        f |= m.ebits[m.expert_of[s]] & kExpertFlags;
    }
    return f;
}

bool HostCache::failed(const HostSlot& slot) const {
    const std::uint8_t o = impl_->shared->outcome[impl_->slot_index(slot)].load(std::memory_order_acquire);
    return o == Outcome::failed || o == Outcome::cancelled;
}

const std::atomic<bool>& HostCache::landed(const HostSlot& slot) const {
    return impl_->shared->landed[impl_->slot_index(slot)];
}

void HostCache::touch(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (!m.lingering(s)) {
        throw std::logic_error("host_cache: touch of a slot that is not a lingering transient");
    }
    m.unlink(m.classes[slot.cls].lingering, s);
    m.set_state(s, State::transient);
    m.sbits[s] &= kPinned;
    m.push(m.transient_list, s);
}

// The first slot of class c's reuse order (tiers 1–3), taken out of its list and unmapped, in state transient;
// kNone: none left. The sorted transients stay valid: a tier-3 slot's expert leaves them.
SlotIndex HostCache::Impl::take_reusable(std::uint8_t c) {
    leased = true;
    SlotIndex s = reuse_free(c);
    if (s != kNone) {
        take_free(s);
        set_state(s, State::transient);
        return s;
    }
    refresh_transients();
    const auto it = std::find_if(transients.begin(), transients.end(), [this, c](const ExpertRef& r) {
        const SlotIndex t = slot_of[expert_index(r)];
        return class_of_slot(t) == c && (sbits[t] & (kComputed | kPinned)) == kComputed;
    });
    if (it == transients.end()) {
        return kNone;
    }
    s = slot_of[expert_index(*it)];
    transients.erase(it);
    unlink(transient_list, s);
    unmap(s);
    return s;
}

std::optional<HostSlot> HostCache::lease(int layer, int expert) {
    Impl& m = *impl_;
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.slot_of[e] != kNone) {
        throw std::logic_error("host_cache: lease of an expert that has a slot");
    }
    const SlotIndex s = m.take_reusable(m.cls_of[e]);
    if (s == kNone) {
        return std::nullopt;
    }
    m.map(s, e);
    if (!m.transients_dirty) {  // tier 3: the sorted list stays valid with the leased expert in it
        const ExpertRef r = m.ref(e);
        m.transients.insert(
            std::upper_bound(
                m.transients.begin(),
                m.transients.end(),
                r,
                [&m](const ExpertRef& a, const ExpertRef& b) { return m.colder(a, b); }),
            r);
    }
    m.sbits[s] = (m.sbits[s] & kPinned) | kNeedsRead;
    m.begin_read(s);
    m.push(m.transient_list, s);
    return m.handle(s);
}

std::optional<HostSlot> HostCache::stream_slot(std::uint8_t cls) {
    Impl& m = *impl_;
    if (cls >= m.classes.size()) {
        throw std::invalid_argument("host_cache: stream_slot of no class");
    }
    const SlotIndex s = m.take_reusable(cls);
    if (s == kNone) {
        return std::nullopt;
    }
    m.sbits[s] &= kPinned;
    m.begin_read(s);
    return m.handle(s);
}

void HostCache::stream_head(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (m.state[s] != State::transient || m.expert_of[s] == kNone ||
        (m.sbits[s] & (kPinned | kComputed | kNeedsRead | kSubmitted)) != 0) {
        throw std::logic_error("host_cache: stream_head of a slot that is not a touched, unpinned transient");
    }
    m.unlink(m.transient_list, s);
    m.unmap(s);
    m.transients_dirty = true;
}

void HostCache::end_stream(std::span<const HostSlot> slots) {
    Impl& m = *impl_;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (!m.stream(m.slot_index(slots[i]))) {
            throw std::logic_error("host_cache: end_stream of a slot that is not a stream slot");
        }
        if (std::find(slots.begin(), slots.begin() + static_cast<std::ptrdiff_t>(i), slots[i]) !=
            slots.begin() + static_cast<std::ptrdiff_t>(i)) {
            throw std::logic_error("host_cache: end_stream names a slot twice");
        }
    }
    for (const HostSlot& h : slots) {
        const SlotIndex s = m.slot_index(h);
        m.set_state(s, State::free);
        m.sbits[s] &= kPinned;
        m.push(m.classes[h.cls].freed, s);
    }
}

void HostCache::demand(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if (m.state[s] == State::transient && (m.sbits[s] & kNeedsRead) != 0) {
        m.ticket[s] = m.submit(s, m.expert_of[s], reader::Priority::demand, reader::ByteClass::demand, Kind::demand);
        m.sbits[s] &= static_cast<Bits>(~kNeedsRead);
    } else if (m.state[s] == State::loading && m.expert_of[s] != kNone) {
        if ((m.sbits[s] & kFill) != 0) {
            m.demand_fill(s);
        } else if ((m.sbits[s] & kSubmitted) != 0) {
            m.reads->raise(m.ticket[s], reader::Priority::demand);
        }
    } else {
        throw std::logic_error("host_cache: demand of a slot that is neither leased nor loading");
    }
}

reader::ReadRequest HostCache::wave_read(const HostSlot& slot, int layer, int expert) const {
    const Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    const ExpertIndex e = m.expert_index(layer, expert);
    if (m.cls_of[e] != slot.cls) {
        throw std::invalid_argument("host_cache: wave_read of an expert of another class than the slot's");
    }
    m.begin_read(s);
    reader::ReadRequest q{m.range(e), m.dst(s, e), reader::Priority::demand, reader::ByteClass::demand, {}};
    q.done = [sh = m.shared, s, e](const ReadResult& r) { sh->complete(s, e, Kind::wave, r); };
    return q;
}

void HostCache::end_waves(std::span<const std::pair<HostSlot, ExpertRef>> last) {
    Impl& m = *impl_;
    // Validated in full before any remap; the scratch marks are cleared whatever way this leaves.
    struct Clear {
        Impl& m;
        std::span<const std::pair<HostSlot, ExpertRef>> last;
        std::size_t slots = 0, experts = 0;  // how many pairs' slots and experts are marked
        ~Clear() {
            for (std::size_t i = 0; i < slots; ++i) {
                m.sbits[m.slot_index(last[i].first)] &= static_cast<Bits>(~kNamedSlot);
            }
            for (std::size_t i = 0; i < experts; ++i) {
                m.ebits[m.expert_index(last[i].second)] &= kExpertFlags;
            }
        }
    } clear{m, last};
    for (const auto& [slot, r] : last) {
        const SlotIndex s = m.slot_index(slot);
        const ExpertIndex e = m.expert_index(r);
        if (m.cls_of[e] != slot.cls) {
            throw std::invalid_argument("host_cache: end_waves maps an expert of another class than the slot's");
        }
        if (m.state[s] != State::transient) {
            throw std::logic_error("host_cache: end_waves of a slot that is not transient");
        }
        if ((m.sbits[s] & kNamedSlot) != 0) {
            throw std::logic_error("host_cache: end_waves names a slot twice");
        }
        m.sbits[s] |= kNamedSlot;
        ++clear.slots;
    }
    for (const auto& [slot, r] : last) {
        const ExpertIndex e = m.expert_index(r);
        const SlotIndex t = m.slot_of[e];
        if (t != kNone && t != m.slot_index(slot) && (m.sbits[t] & kNamedSlot) == 0) {
            throw std::logic_error("host_cache: end_waves maps an expert that has another slot");
        }
        if ((m.ebits[e] & kNamed) != 0) {
            throw std::logic_error("host_cache: end_waves names an expert twice");
        }
        m.ebits[e] |= kNamed;
        ++clear.experts;
    }
    for (const auto& [slot, r] : last) {
        m.unmap(m.slot_index(slot));
    }
    for (const auto& [slot, r] : last) {
        m.map(m.slot_index(slot), m.expert_index(r));
    }
    for (SlotIndex s = m.transient_list.head; s != kNone; s = m.next[s]) {
        m.sbits[s] |= kComputed;
    }
    m.transients_dirty = true;
}

HostCache::Digest HostCache::resident_digest() const {
    const Impl& m = *impl_;
    Digest d{.count = 0, .hash = 1469598103934665603ULL};  // FNV-1a over 64-bit words
    for (SlotIndex s = 0; s < m.slots(); ++s) {
        if (m.state[s] != State::resident) {
            continue;
        }
        ++d.count;
        const HostSlot h = m.handle(s);
        for (const std::uint64_t w : {std::uint64_t{m.expert_of[s]}, std::uint64_t{h.cls}, std::uint64_t{h.index}}) {
            d.hash = (d.hash ^ w) * 1099511628211ULL;
        }
    }
    return d;
}

void HostCache::set_hot(int layer, int expert, bool hot) {
    Impl& m = *impl_;
    Bits& b = m.ebits[m.expert_index(layer, expert)];
    b = static_cast<Bits>(hot ? (b | Flag::duplicate) : (b & ~Flag::duplicate));
}

void HostCache::set_heat(std::span<const float> heat) {
    Impl& m = *impl_;
    if (heat.empty()) {
        return;
    }
    if (heat.size() != m.n_experts) {
        throw std::invalid_argument("host_cache: set_heat needs layers × experts entries");
    }
    std::copy(heat.begin(), heat.end(), m.heat.begin());
    m.transients_dirty = true;
}

void HostCache::pin(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if ((m.sbits[s] & kPinned) != 0) {
        throw std::logic_error("host_cache: pin of a pinned slot");
    }
    if (m.classes[slot.cls].never_used_slot(slot.index)) {
        throw std::logic_error("host_cache: pin of a never-used slot");  // it holds no bytes; tier 1 skips none
    }
    m.sbits[s] |= kPinned;
    if (m.state[s] == State::free) {
        ++m.classes[slot.cls].pinned_free;
    }
}

void HostCache::unpin(const HostSlot& slot) {
    Impl& m = *impl_;
    const SlotIndex s = m.slot_index(slot);
    if ((m.sbits[s] & kPinned) == 0) {
        throw std::logic_error("host_cache: unpin of a slot that is not pinned");
    }
    m.sbits[s] &= static_cast<Bits>(~kPinned);
    if (m.state[s] == State::free) {
        --m.classes[slot.cls].pinned_free;
    }
}

std::span<const ExpertRef> HostCache::transients() const {
    impl_->refresh_transients();
    return impl_->transients;
}

void HostCache::check(const placement::Decisions& d) const {
    const Impl& m = *impl_;
    auto bad = [](const std::string& what) { throw std::invalid_argument("host_cache: Decisions: " + what); };
    auto name = [](const ExpertRef& r) {
        return "layer " + std::to_string(r.layer) + " expert " + std::to_string(r.expert);
    };
    auto state_of = [&m](ExpertIndex e) -> std::optional<State> {
        const SlotIndex s = m.slot_of[e];
        if (s == kNone || m.lingering(s)) {
            return std::nullopt;
        }
        return m.state[s];
    };
    for (const auto* list : {&d.admit, &d.host_evict, &d.release, &d.tail_set, &d.tail_clear}) {
        for (const ExpertRef& r : *list) {
            m.expert_index(r);
        }
    }
    for (const placement::Prefetch& p : d.prefetch) {
        m.expert_index(p.layer, p.expert);
    }
    // Per-expert scratch bits instead of sets: check runs at every tick (no allocation on the per-token path).
    const Impl::ClearMarks clear_marks{m, d};
    Bits* const b = m.ebits.data();
    // admit and release name each transient exactly once.
    for (const auto* list : {&d.admit, &d.release}) {
        for (const ExpertRef& r : *list) {
            const ExpertIndex e = m.expert_index(r);
            if (state_of(e) != State::transient) {
                bad("admit or release of " + name(r) + ", which is not transient");
            }
            if ((b[e] & kNamed) != 0) {
                bad(name(r) + " is named twice in admit and release");
            }
            b[e] |= kNamed;
        }
    }
    for (SlotIndex s = m.transient_list.head; s != kNone; s = m.next[s]) {
        if ((b[m.expert_of[s]] & kNamed) == 0) {
            bad("the transient " + name(m.ref(m.expert_of[s])) + " is neither admitted nor released");
        }
    }
    // tail_set and tail_clear are disjoint; the tail set after them.
    for (const ExpertRef& r : d.tail_set) {
        b[m.expert_index(r)] |= kTailSet;
    }
    for (const ExpertRef& r : d.tail_clear) {
        const ExpertIndex e = m.expert_index(r);
        if ((b[e] & kTailSet) != 0) {
            bad(name(r) + " is in both tail_set and tail_clear");
        }
        b[e] |= kTailClear;
    }
    for (const ExpertRef& r : d.host_evict) {
        const ExpertIndex e = m.expert_index(r);
        const std::optional<State> st = state_of(e);
        if (st == State::loading) {
            bad("host_evict of the loading " + name(r));
        }
        if (st != State::resident || (b[e] & kEvicted) != 0) {
            bad("host_evict of " + name(r) + ", which is not resident");
        }
        b[e] |= kEvicted;
        const bool tail = (b[e] & kTailSet) != 0 || ((b[e] & Flag::tail) != 0 && (b[e] & kTailClear) == 0);
        if (tail) {
            bad("host_evict of the tail duplicate " + name(r));
        }
    }
    // A few Prefetches a tick: pairwise is cheaper than a set.
    for (std::size_t i = 0; i < d.prefetch.size(); ++i) {
        const std::uint32_t id = d.prefetch[i].id;
        for (std::size_t j = 0; j < i; ++j) {
            if (d.prefetch[j].id == id) {
                bad("Prefetch id " + std::to_string(id) + " repeats");
            }
        }
        if (m.pending_slot(id) != kNone) {
            bad("Prefetch id " + std::to_string(id) + " is a pending load's");
        }
    }
}

void HostCache::apply(const placement::Decisions& d) {
    check(d);
    Impl& m = *impl_;
    for (const ExpertRef& r : d.tail_set) {
        m.ebits[m.expert_index(r)] |= Flag::tail;
    }
    for (const ExpertRef& r : d.tail_clear) {
        m.ebits[m.expert_index(r)] &= static_cast<Bits>(~Flag::tail);
    }
    for (const ExpertRef& r : d.admit) {
        const SlotIndex s = m.slot_of[m.expert_index(r)];
        m.unlink(m.transient_list, s);
        m.set_state(s, State::resident);
    }
    for (const ExpertRef& r : d.host_evict) {
        m.free_to_freed(m.slot_of[m.expert_index(r)]);
    }
    for (const ExpertRef& r : d.release) {
        const SlotIndex s = m.slot_of[m.expert_index(r)];
        if ((m.sbits[s] & kNeedsRead) != 0 && !m.shared->landed[s].load(std::memory_order_acquire)) {
            m.free_to_freed(s);  // leased, neither demanded nor read by a wave: no bytes to linger with
            continue;
        }
        m.unlink(m.transient_list, s);
        m.set_state(s, State::free);
        m.push(m.classes[m.class_of_slot(s)].lingering, s);
    }
    for (const placement::Prefetch& p : d.prefetch) {
        m.prefetch(p);
    }
    for (std::uint32_t id : d.cancel) {
        m.cancel(id);
    }
    m.transients_dirty = true;
}

void HostCache::Impl::prefetch(const placement::Prefetch& p) {
    const ExpertIndex e = expert_index(p.layer, p.expert);
    const std::uint8_t c = cls_of[e];
    const Class& k = classes[c];
    auto reject = [&] { rejected.push_back({p.id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f}); };
    SlotIndex s = slot_of[e];
    const std::uint32_t free_unpinned = k.free - k.pinned_free;
    if (s != kNone) {
        const std::uint8_t o = shared->outcome[s].load(std::memory_order_relaxed);
        const bool takes_free = (sbits[s] & kPinned) == 0;
        if (!lingering(s) || o != Outcome::done || (takes_free && free_unpinned < k.floor + 1)) {
            reject();
            return;
        }
        // A lingering expert takes its own slot back: no read, its bytes and mark as they are.
        unlink(classes[c].lingering, s);
        set_state(s, State::loading);
        sbits[s] = (sbits[s] & kPinned) | kNoRead;
        prefetch_id[s] = p.id;
        pending.push_back(s);
        return;
    }
    if (free_unpinned >= k.floor + 1) {
        s = reuse_free(c);
    }
    if (free_unpinned < k.floor + 1 || s == kNone) {
        reject();
        return;
    }
    take_free(s);
    map(s, e);
    set_state(s, State::loading);
    sbits[s] &= kPinned;
    prefetch_id[s] = p.id;
    begin_read(s);
    pending.push_back(s);
    try {
        ticket[s] = submit(s, e, reader::Priority::prefetch, reader::ByteClass::prefetch, Kind::load);
    } catch (const std::exception& x) {
        // The Reader refused the read (e.g. a range past the pack's end): the load fails now, apply goes on.
        pending.pop_back();
        free_to_freed(s);
        rejected.push_back({p.id, placement::Result::Status::failed, 0, 0.0f, 0.0f, 0.0f});
        warn(e, std::string("failed (") + x.what() + ")");
    }
}

void HostCache::Impl::cancel(std::uint32_t id) {
    const SlotIndex s = pending_slot(id);
    if (s == kNone || (sbits[s] & kCancelled) != 0) {
        return;  // not ours: a Promotion id
    }
    if ((sbits[s] & kFill) != 0) {
        cancel_fill_claim(s);  // demand-owned: kSubmitted, below
    }
    if ((sbits[s] & kSubmitted) != 0) {
        reads->cancel(ticket[s]);
    }
    unmap(s);
    sbits[s] |= kCancelled;
}

std::vector<placement::Result> HostCache::commit() {
    Impl& m = *impl_;
    std::vector<Completion> list;
    {
        const std::lock_guard lock(m.shared->m);
        list.swap(m.shared->completions);
    }
    std::vector<placement::Result> out;
    auto finish = [&m, &out](SlotIndex s, Outcome o, const ReadResult* r, const std::string& refused) {
        const bool was_cancelled = (m.sbits[s] & kCancelled) != 0;
        const auto status = was_cancelled          ? placement::Result::Status::cancelled
                            : o == Outcome::done   ? placement::Result::Status::done
                            : o == Outcome::failed ? placement::Result::Status::failed
                                                   : placement::Result::Status::cancelled;
        out.push_back(
            {m.prefetch_id[s],
             status,
             r != nullptr ? r->bytes : 0,
             r != nullptr ? static_cast<float>(r->queue_ms) : 0.0f,
             r != nullptr ? static_cast<float>(r->read_ms) : 0.0f,
             0.0f});
        m.pending.erase(std::find(m.pending.begin(), m.pending.end(), s));
        if (status == placement::Result::Status::done) {
            m.set_state(s, State::resident);
            m.sbits[s] &= kPinned;
            return;
        }
        if (!was_cancelled) {
            if (refused.empty()) {
                m.warn(m.expert_of[s], o);
            } else {
                m.warn(m.expert_of[s], "failed (" + refused + ")");
            }
        }
        m.free_to_freed(s);
    };
    std::vector<Completion> deferred;
    for (const Completion& c : list) {
        const Outcome o = c.result.status == ReadResult::Status::done     ? Outcome::done
                          : c.result.status == ReadResult::Status::failed ? Outcome::failed
                                                                          : Outcome::cancelled;
        // A fill read can complete before its submit returns: the slot is freed or reused only once the fill
        // thread has written its ticket (kSub), so that write never races the Step Thread.
        if (c.kind == Kind::fill && (m.shared->claim[c.slot].load(std::memory_order_acquire) & kSub) == 0) {
            deferred.push_back(c);
            continue;
        }
        if (c.kind == Kind::load || is_fill(c.kind)) {
            finish(c.slot, o, &c.result, c.refused);
            continue;
        }
        m.warn(c.expert, o);
        if (m.expert_of[c.slot] == c.expert && m.state[c.slot] != State::loading) {
            m.free_to_freed(c.slot);
        }
    }
    for (std::size_t i = m.pending.size(); i-- > 0;) {
        const SlotIndex s = m.pending[i];
        if ((m.sbits[s] & kNoRead) != 0) {
            finish(s, Outcome::done, nullptr, {});
        }
    }
    if (!deferred.empty()) {
        const std::lock_guard lock(m.shared->m);
        m.shared->completions.insert(m.shared->completions.begin(), deferred.begin(), deferred.end());
    }
    out.insert(out.end(), m.rejected.begin(), m.rejected.end());
    m.rejected.clear();
    m.transients_dirty = true;
    return out;
}

void HostCache::Impl::demand_fill(SlotIndex s) {
    Claim c = 0;
    if (shared->claim[s].compare_exchange_strong(c, kOwnDemand, std::memory_order_acq_rel)) {
        try {
            ticket[s] = submit(s, expert_of[s], reader::Priority::demand, reader::ByteClass::demand, Kind::fill_demand);
        } catch (const std::exception& x) {
            // Refused: the load fails (a failed Result and host_load_failed at the next commit), as a fill submit.
            shared->settle_refused(s, expert_of[s], Kind::fill_demand, x.what());
        }
    } else if ((c & kOwner) == kOwnFill) {
        request(s, kRaiseReq);
    }  // demand-owned: already submitted at demand priority
}

void HostCache::start_fill(
    std::span<const placement::Prefetch> host_loads, std::function<void(const HostCacheLoadReport&)> done) {
    Impl& m = *impl_;
    if (m.fill_started) {
        throw std::logic_error("host_cache: start_fill called twice");
    }
    if (m.leased) {
        throw std::logic_error("host_cache: start_fill after a lease");
    }
    std::vector<std::uint32_t> ids, pending_ids;
    for (const placement::Prefetch& p : host_loads) {
        m.expert_index(p.layer, p.expert);
        ids.push_back(p.id);
    }
    for (SlotIndex s : m.pending) {
        pending_ids.push_back(m.prefetch_id[s]);
    }
    std::sort(ids.begin(), ids.end());
    std::sort(pending_ids.begin(), pending_ids.end());
    if (const auto it = std::adjacent_find(ids.begin(), ids.end()); it != ids.end()) {
        throw std::invalid_argument("host_cache: start_fill: Prefetch id " + std::to_string(*it) + " repeats");
    }
    for (std::uint32_t id : ids) {
        if (std::binary_search(pending_ids.begin(), pending_ids.end(), id)) {
            throw std::invalid_argument(
                "host_cache: start_fill: Prefetch id " + std::to_string(id) + " is a pending load's");
        }
    }

    // Each class's loads take its never-used slots from max(floor, never_used) up, so the reserve and the slots
    // below it that earlier prefetches left never-used stay first in reuse order. Everything that allocates comes
    // before the thread starts, where a throw changes nothing visible (only capacities grow): from the thread start
    // to fill_go nothing throws, allocates or calls back, so fill_go is always set once the thread runs.
    std::vector<std::uint32_t> next(m.classes.size());
    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        next[c] = std::max(m.classes[c].floor, m.classes[c].never_used);
    }
    m.fill_loads.reserve(host_loads.size());
    m.pending.reserve(m.pending.size() + host_loads.size());
    m.rejected.reserve(m.rejected.size() + host_loads.size());

    // The thread before any state changes, so that if it cannot start nothing is assigned yet; it reads fill_loads
    // only after fill_go.
    const int lanes = std::max(1, m.reads->lanes(m.pack));
    const auto t0 = std::chrono::steady_clock::now();
    m.fill_thread = std::thread([&m, lanes, done = std::move(done), t0] { m.fill_run(m.fill_loads, lanes, done, t0); });
    m.fill_started = true;

    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        m.classes[c].fill_lo = next[c];
    }
    std::vector<Impl::FillLoad>& loads = m.fill_loads;
    for (const placement::Prefetch& p : host_loads) {
        const ExpertIndex e = m.expert_index(p.layer, p.expert);
        const std::uint8_t c = m.cls_of[e];
        Impl::Class& k = m.classes[c];
        if (m.slot_of[e] != kNone || next[c] >= k.slots) {
            m.rejected.push_back({p.id, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f});
            continue;
        }
        const SlotIndex s = k.first + next[c]++;
        m.map(s, e);
        m.set_state(s, State::loading);
        m.sbits[s] = kFill;
        m.prefetch_id[s] = p.id;
        m.begin_read(s);
        m.shared->claim[s].store(0, std::memory_order_relaxed);
        m.pending.push_back(s);
        loads.push_back({s, e});
    }
    for (std::size_t c = 0; c < m.classes.size(); ++c) {
        Impl::Class& k = m.classes[c];
        k.fill_hi = next[c];
        if (k.never_used == k.fill_lo) {
            k.never_used = k.fill_hi;
        }
    }
    m.transients_dirty = true;
    // Pinned before its first submit (it waits for fill_go); only the warning waits until after fill_go.
    bool pin_failed = false;
    if (!m.cfg.fill_cpus.empty()) {
        cpu_set_t set;
        CPU_ZERO(&set);
        bool settable = true;
        for (const int c : m.cfg.fill_cpus) {
            if (c < 0 || c >= CPU_SETSIZE) {
                settable = false;
            } else {
                CPU_SET(c, &set);
            }
        }
        pin_failed = !settable || pthread_setaffinity_np(m.fill_thread.native_handle(), sizeof set, &set) != 0;
    }
    {
        const std::lock_guard lock(m.shared->m);
        m.shared->fill_go = true;
        m.shared->cv.notify_all();
    }
    if (pin_failed && m.cfg.warn) {
        std::string list;
        for (const int c : m.cfg.fill_cpus) {
            list += (list.empty() ? "" : ",") + std::to_string(c);
        }
        m.cfg.warn("fill_cpus_ignored", "fill_cpus " + list + " cannot be set; the fill thread runs unpinned");
    }
}

// The fill thread. It touches the Step Thread's state only through Shared and ticket[s] of the slots it owns, and
// reads the immutable records and class layout.
void HostCache::Impl::fill_run(
    const std::vector<FillLoad>& loads,
    int lanes,
    const std::function<void(const HostCacheLoadReport&)>& done,
    std::chrono::steady_clock::time_point t0) {
    Shared& sh = *shared;
    bool stopped = false;
    {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh] { return sh.fill_go || sh.fill_stop; });
        // Defensive: only the destructor before fill_go gets here, which cannot happen while nothing between
        // start_fill's thread start and fill_go throws. The loop then reads nothing, and done runs.
        stopped = !sh.fill_go;
    }
    for (const FillLoad& l : loads) {
        const SlotIndex s = l.slot;
        {
            // A free lane before the claim: a claimed slot is never left waiting unsubmitted.
            std::unique_lock lock(sh.m);
            sh.cv.wait(lock, [&sh, lanes] { return sh.fill_own < static_cast<std::uint32_t>(lanes) || sh.fill_stop; });
            if (sh.fill_stop) {
                stopped = true;
                break;
            }
        }
        Claim c = 0;
        if (!sh.claim[s].compare_exchange_strong(c, kOwnFill, std::memory_order_acq_rel)) {
            continue;  // demand submitted it, or a cancel settled it
        }
        {
            std::unique_lock lock(sh.m);
            if (sh.fill_stop) {
                lock.unlock();
                sh.settle_unsubmitted(s, l.expert);
                stopped = true;
                break;
            }
            ++sh.in_flight;
            ++sh.fill_own;
        }
        reader::ReadRequest q{
            range(l.expert), dst(s, l.expert), reader::Priority::prefetch, reader::ByteClass::fill, {}};
        q.done = [sh = shared, s, e = l.expert](const ReadResult& r) { sh->complete(s, e, Kind::fill, r); };
        std::optional<std::string> refused;
        TicketT t = 0;
        try {
            t = reads->submit(std::move(q));
        } catch (const std::exception& x) {
            refused = x.what();
        }
        if (refused) {
            // Its requests are dropped; the load fails (a failed Result and host_load_failed at the next commit).
            sh.claim[s].fetch_or(kSub | kRefused, std::memory_order_acq_rel);
            {
                const std::lock_guard lock(sh.m);
                --sh.in_flight;
                --sh.fill_own;
            }
            sh.settle_refused(s, l.expert, Kind::fill, std::move(*refused));
            continue;
        }
        ticket[s] = t;
        const Claim prev = sh.claim[s].fetch_or(kSub, std::memory_order_acq_rel);
        if ((prev & kRaiseReq) != 0) {
            reads->raise(t, reader::Priority::demand);
        }
        if ((prev & kCancelReq) != 0) {
            reads->cancel(t);
        }
    }
    if (!stopped) {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh, &loads] { return sh.fill_finished == loads.size() || sh.fill_stop; });
        stopped = sh.fill_stop;
    }
    if (stopped) {
        std::unique_lock lock(sh.m);
        sh.cv.wait(lock, [&sh] { return sh.fill_own == 0; });
    } else {
        populate_unfilled();
    }
    HostCacheLoadReport report{};
    {
        const std::lock_guard lock(sh.m);
        report.experts = sh.fill_done;
        report.bytes = sh.fill_bytes;
    }
    report.failed = static_cast<std::uint32_t>(loads.size()) - report.experts;
    report.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (done) {
        done(report);
    }
    const std::lock_guard lock(sh.m);
    sh.fill_returned = true;
    sh.cv.notify_all();
}

// Faults in every maximal run of slots no fill load filled: those start_fill assigned nothing and those whose load
// did not end done. A present page stays as it is, so a read into one of them meanwhile is safe; errors are ignored
// (those pages fault in on first use).
void HostCache::Impl::populate_unfilled() const {
    for (const Class& k : classes) {
        std::uint32_t i = 0;
        while (i < k.slots) {
            if ((shared->claim[k.first + i].load(std::memory_order_relaxed) & kFilled) != 0) {
                ++i;
                continue;
            }
            const std::uint32_t from = i;
            while (i < k.slots && (shared->claim[k.first + i].load(std::memory_order_relaxed) & kFilled) == 0) {
                ++i;
            }
            madvise(k.base + from * k.slot_bytes, (i - from) * k.slot_bytes, MADV_POPULATE_WRITE);
        }
    }
}

void HostCache::wait_fill() {
    Impl& m = *impl_;
    if (!m.fill_started) {
        throw std::logic_error("host_cache: wait_fill before start_fill");
    }
    {
        std::unique_lock lock(m.shared->m);
        m.shared->cv.wait(lock, [&m] { return m.shared->fill_returned; });
    }
    const std::vector<placement::Result> results = commit();
    m.rejected.insert(m.rejected.begin(), results.begin(), results.end());
}

}  // namespace ttiom
