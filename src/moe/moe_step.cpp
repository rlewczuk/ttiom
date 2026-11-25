// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/moe_step.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <span>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/embedding.hpp"
#include "moe/adapters.hpp"
#include "moe/host_fill.hpp"
#include "moe/seams.hpp"
#include "moe/skip.hpp"
#include "moe/testing.hpp"
#include "moe/waves.hpp"

namespace ttiom {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kDim = 5120;
constexpr int kMaxPasses = 8;
constexpr int kSessions = 32;  // docs/architecture.md § 8.2: Session indices 0..31
// A wave read the Host Cache or the Reader refused: settled as failed, no byte read.
constexpr reader::ReadResult kRefusedRead{
    .ticket = 0, .status = reader::ReadResult::Status::failed, .bytes = 0, .queue_ms = 0.0, .read_ms = 0.0};

void check_session(int session, const char* where) {
    if (session < 0 || session >= kSessions) {
        throw std::out_of_range(
            std::string("MoeStep::") + where + ": session " + std::to_string(session) + " outside 0.." +
            std::to_string(kSessions - 1));
    }
}

float ms_since(Clock::time_point t0) { return std::chrono::duration<float, std::milli>(Clock::now() - t0).count(); }

placement::Phase phase_of(dense::Mode mode) {
    switch (mode) {
        case dense::Mode::Prefill: return placement::Phase::prefill;
        case dense::Mode::Decode: return placement::Phase::decode;
        case dense::Mode::Score: return placement::Phase::score;
    }
    throw std::invalid_argument("MoeStep: unknown step mode");
}

int largest(const placement::CardPlacement& p) {
    return p.slots.empty() ? 0 : *std::max_element(p.slots.begin(), p.slots.end());
}

}  // namespace

struct MoeStep::Impl {
    std::unique_ptr<moe::Backend> backend;
    std::unique_ptr<placement::Policy> policy;
    placement::UsageProfile& profile;
    placement::TraceRecorder* trace;
    MoeOptions options;
    placement::HostBudget host_budget;
    double heat_scale;

    std::unique_ptr<moe::HotSeam> hot;
    std::unique_ptr<moe::ColdSeam> cold;
    std::unique_ptr<moe::DeviceWork> work;
    std::unique_ptr<moe::CacheSeam> cache;
    std::unique_ptr<moe::ReaderSeam> wave_reader;  // the job's wave reads (WAVES)
    std::unique_ptr<moe::HostSeam> host;
    std::vector<float> heat;  // the Host Cache's heat copy: the waves' reuse order (WAVES)
    placement::CardPlacement placement;
    std::vector<placement::Prefetch> host_loads;  // the Policy's fill, in its rank
    std::atomic<bool> closing{false};             // set first in ~Impl: the fill's done reports nothing after it
    bool any_slots = false;
    int decode_rows = 0, chunk_tokens = 0;
    int sweep_tokens = 0, w_max = 1;  // a Prefill Sweep's most rows and chunks (docs/architecture.md § 10.7)
    placement::TraceDims dims{};      // the backend's, from prepare()

    // Host buffers, sized in prepare(): the layer's MoE input and Cold sum, its split, and MOE's copies of its picks
    // (DENSE's spans are overwritten by the next layer's router before layer L's trace record is written).
    std::vector<float> x, y;
    std::vector<HotPick> hot_picks;
    std::vector<host::ColdPick> cold_picks;
    std::vector<placement::Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;
    std::vector<placement::Tier> tiers;   // per pick: the split's, the true tiers observe and the trace see
    std::vector<std::uint8_t> pick_wait;  // per pick, the skip hook's: 1 if its record is not in RAM yet
    // Per pick, what runs: the split's tier or skipped (the skip rule's, then the test hook's), the weight it is
    // computed at, and the stand-in computed in a skipped pick's place (-1: none) at stand_weight.
    std::vector<placement::Tier> run_tiers;
    std::vector<float> run_weights;
    std::vector<std::int32_t> stand_expert;
    std::vector<float> stand_weight;
    // One row's skip_row scratch: the picks' and alternates' classes, its outputs, and per alternate its slots.
    struct Alternate {
        moe::PickClass cls = moe::PickClass::offline;
        int device_slot = -1;
        HostSlot slot{};
    };
    std::vector<moe::PickClass> row_classes;
    std::vector<Alternate> row_alts;
    std::vector<moe::PickClass> alt_classes;
    std::vector<std::uint8_t> row_skipped;
    std::vector<std::int32_t> row_stand;
    std::vector<float> row_weight;
    // The layer's split, per expert (docs/architecture.md § 10.6 step 5.1), reset through `distinct`.
    struct Split {
        placement::Tier tier = placement::Tier::device;
        bool seen = false;
        bool join = false;     // host and loading: its read is joined
        bool touched = false;  // host and lingering: taken back by touch, a transient of this step
        bool needed = false;   // a pick of it is not skipped
        bool waits = false;    // its picks wait on its slot's mark: offline, joined, or a head re-read (case B)
        int device_slot = -1;
        HostSlot slot{};  // host: its slot; offline: its lease
    };
    std::vector<Split> split;
    std::vector<int> distinct;  // the layer's experts, each once, in pick order
    using Read = moe::SlotExpert;
    std::vector<Read> leased;  // the layer's leases in ascending id: one demand read each, checked after the wait
    std::vector<Read> joined;  // its loading Host experts, each once: the picks joined their reads
    std::vector<std::uint8_t> join_seen;  // per leased, then joined read: its landed mark was seen set (wait_cold)
    // Per class: leases taken in this layer, and whether the class's reserve ran out. The Offline Experts left over
    // (ascending id, all classes) go in waves.
    std::vector<std::uint32_t> class_leases;
    std::vector<std::uint8_t> class_out;
    std::vector<int> rest;
    // The layer's waves (§ 10.6 step 5.3), class by class: the planner's scratch, its plan, the job's reads (the job
    // keeps pointers into them), and per read its slot and result. A result is written on a reader thread before the
    // done sets the slot's mark, and read after the wait.
    std::vector<Read> class_first, holders;
    std::vector<int> class_rest;
    std::vector<Read> early;  // case B's first reads, one per class: read into a head's slot as the job starts
    std::vector<moe::Wave> plan;
    std::vector<host::WaveRead> wave_reads;
    struct WaveSlot {
        HostSlot slot;
        int layer, expert;
        std::optional<reader::ReadResult> result;
        Clock::time_point sent{}, landed{};  // its submit, and its done (before the mark), for the stream's span
    };
    std::vector<WaveSlot> waves;  // the plan's reads by token, then from early_from on the early reads
    std::size_t early_from = 0;
    std::vector<std::pair<HostSlot, placement::ExpertRef>> wave_last;  // each wave slot's last expert, for end_waves
    // A chunk step's stream (docs/architecture.md § 10.7): per class its stream slots, chained into ascending waves
    // over a zero heat, returned by end_stream after the layer's wait. The layer's reads are sent in ascending expert
    // id (the ordered issue): a read made ready is sent by whoever finds it next in order, so nobody waits.
    std::uint64_t stream_offline = 0;    // the layer's streamed Offline Experts' records, in whole 4 KiB pages
    std::vector<HostSlot> stream_slots;  // stream_slot's, and in a class that got none the chain heads' (stream_head)
    std::vector<float> zero_heat;
    std::vector<std::size_t> issue_order;                       // waves indices by ascending expert
    std::vector<std::size_t> issue_pos;                         // by waves index: its place in issue_order
    std::vector<std::optional<reader::ReadRequest>> issue_req;  // by place: a ready read (none: refused)
    std::unique_ptr<std::atomic<bool>[]> issue_ready;           // by place
    std::atomic<std::size_t> issue_next{0};  // the first place not sent; changed only while issuing is held
    std::function<void(const dense::MoeInput&, std::span<placement::Tier>, std::span<const std::uint8_t>)>
        skip_observer;
    struct Applied {  // a Promotion MOE applied, until its Result: the Host Cache's duplicate flags follow it
        std::uint16_t layer;
        placement::Expert expert, replaces;
        bool load = false;                 // an initial load: no PromotionReport
        bool copy = false;                 // uploaded from its Host copy
        std::optional<HostSlot> pinned{};  // that copy's slot, pinned until the Result
    };
    std::map<std::uint32_t, Applied> promotions;
    std::vector<placement::ExpertRef> tick_transients;  // the Host Cache's at the tick: what Tick.transients views

    bool cold_started = false;         // route() (or cold() with overlap off) started the layer's Cold job
    bool streaming = false;            // the layer is a chunk step's: its reads go through the ordered issue
    std::atomic<bool> issuing{false};  // the ordered issue's send flag
    std::map<int, int> cold_rows;      // per shape: its staging may be non-zero only in rows below this
    struct Session {
        std::uint32_t number = 0;  // its request sequence number, the trace's session
        bool reset = true;         // a never-reset Session counts as reset once
        std::uint32_t prompt_rows = 0;
        MoeCounters counters;  // since its last reset
    };
    std::array<Session, kSessions> sessions{};
    // The routed layer's computed waiting Cold picks (Offline or joined) and rows per Session: its stall's shares.
    std::array<std::uint32_t, kSessions> layer_waits{}, layer_rows{};
    std::uint32_t requests = 0;              // the last request number taken
    std::vector<placement::Result> results;  // since the last tick
    MoeCounters counters;

    // The step's rows, resolved in begin() (empty Step fields: Session 0 at start_pos + i in the step's mode).
    std::vector<std::int32_t> row_session;
    std::vector<std::uint32_t> row_number;
    std::vector<std::uint64_t> row_pos;
    std::vector<placement::Phase> row_phase;
    std::size_t step_rows = 0;

    // The LayerStep spans route() writes: the working arrays above, or in a Prefill Sweep the layer's slice of the
    // deferred store.
    std::span<placement::Expert> l_experts;
    std::span<float> l_weights;
    std::span<std::uint8_t> l_on_device;
    std::span<placement::Tier> l_tiers;
    // A Prefill Sweep (docs/architecture.md § 10.7, decision 24): per layer and sweep row its picks' LayerStep spans,
    // replayed at end() chunk by chunk as W chunk steps' records (allocated only when W_max > 1).
    struct Deferred {
        std::vector<placement::Expert> experts;
        std::vector<float> weights;
        std::vector<std::uint8_t> on_device;
        std::vector<placement::Tier> tiers;
    } deferred;
    std::vector<std::int32_t> sweep_picks;  // the sweep layer's union of the chunks' picks and weights, by Step row
    std::vector<float> sweep_weights;
    struct Sweep {
        int chunks = 0;                    // W of the call; 0 before its first sweep route
        int layer = -1;                    // the layer being routed
        int next = 0;                      // its next chunk to route
        bool geometry = false;             // first_row and rows hold the first layer's chunks
        std::vector<int> first_row, rows;  // per chunk
        int cold_layer = -1;               // the layer whose cold() ran: y holds its Cold sum
        bool cold_any = false;             // that layer had a Cold job
        std::vector<std::uint8_t> routed;  // per layer: its records wait for end()
    } sw;
    std::optional<dense::MoeInput> union_in;  // the sweep layer's union input: all its rows, from row 0

    // The step in progress.
    std::optional<placement::LayerStep> pending;  // the layer whose layer_ms runs; its record is written when it ends
    Clock::time_point layer_start;
    std::vector<placement::LayerTiming> timings;  // per layer
    std::vector<placement::LayerTiming> last;

    Impl(
        std::unique_ptr<moe::Backend> b,
        std::unique_ptr<placement::Policy> p,
        placement::UsageProfile& prof,
        placement::TraceRecorder* t,
        MoeOptions o,
        const placement::HostBudget& hb,
        double hs) :
        backend(std::move(b)),
        policy(std::move(p)),
        profile(prof),
        trace(t),
        options(std::move(o)),
        host_budget(hb),
        heat_scale(hs) {}
    ~Impl() {
        closing.store(true);
        if (cold) {
            cold->wait();  // before x and y go, and before the Host Cache's slots the job reads
        }
        cache.reset();  // CACHE's thread may still read a pinned Host copy (§ 5.3 decision 15)
        host.reset();   // cancels the fill and waits for its done, which `closing` drops
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    bool fixed() const { return options.reproducible || options.forced.has_value(); }
    perf::Breakdown* bd() const { return options.breakdown; }
    int shape_rows(int rows) const { return rows <= decode_rows ? decode_rows : chunk_tokens; }

    moe::CacheSeam& the_cache() const {
        if (!cache) {
            throw std::logic_error("MoeStep: called before prepare()");
        }
        return *cache;
    }

    void prepare(int decode_rows_, int chunk_tokens_, int sweep_tokens_) {
        if (cache) {
            throw std::logic_error("MoeStep: prepare() called twice");
        }
        if (sweep_tokens_ < chunk_tokens_ || sweep_tokens_ % chunk_tokens_ != 0) {
            throw std::invalid_argument(
                "MoeStep: sweep_tokens " + std::to_string(sweep_tokens_) + " is not a multiple of chunk_tokens " +
                std::to_string(chunk_tokens_));
        }
        decode_rows = decode_rows_;
        chunk_tokens = chunk_tokens_;
        sweep_tokens = sweep_tokens_;
        w_max = sweep_tokens / chunk_tokens;
        dims = backend->dims();
        timings.assign(dims.layers, placement::LayerTiming{});
        hot = backend->make_hot(chunk_tokens);
        cold = backend->make_cold(sweep_tokens);
        // Before the budget: the extra Hot sums come out of the free DRAM it measures (§ 4.4).
        work = backend->make_device_work(decode_rows, chunk_tokens, w_max);
        const placement::CardBudget budgets = backend->budgets();
        placement = options.forced ? check_forced(*options.forced, budgets) : settle(budgets);
        any_slots = largest(placement) > 0;
        hot->allocate_scan(placement.slots, w_max);
        const auto c = static_cast<std::size_t>(chunk_tokens);
        const auto n = static_cast<std::size_t>(sweep_tokens);
        x.resize(n * kDim);
        y.resize(n * kDim);
        hot_picks.reserve(n * dims.picks);
        cold_picks.reserve(n * dims.picks);
        experts.resize(c * dims.picks);
        weights.resize(c * dims.picks);
        on_device.resize(c * dims.picks);
        tiers.resize(c * dims.picks);
        if (w_max > 1) {  // a sweep's LayerStep spans, per layer, replayed at end (§ 10.8: 1,920 B a row)
            const std::size_t all = std::size_t{dims.layers} * n * dims.picks;
            deferred.experts.resize(all);
            deferred.weights.resize(all);
            deferred.on_device.resize(all);
            deferred.tiers.resize(all);
            sweep_picks.resize(n * dims.picks);
            sweep_weights.resize(n * dims.picks);
        }
        pick_wait.resize(n * dims.picks);
        run_tiers.resize(n * dims.picks);
        run_weights.resize(n * dims.picks);
        stand_expert.resize(n * dims.picks);
        stand_weight.resize(n * dims.picks);
        row_session.resize(n);
        row_number.resize(n);
        row_pos.resize(n);
        row_phase.resize(n);
        cache = backend->make_cache(placement);
        for (const placement::Promotion& p : placement.loads) {
            promotions[p.id] = {.layer = p.layer, .expert = p.expert, .replaces = p.replaces, .load = true};
        }
        prepare_host();
    }

    // docs/architecture.md § 10.3, Fill: the region, the heat copy, then the Policy's fill (a forced placement's:
    // the profile rank over every expert) in bands read in file order, all before ready.
    void prepare_host() {
        if (options.stream_slots < 2) {
            throw std::invalid_argument(
                "MoeStep: stream_slots " + std::to_string(options.stream_slots) + " is below 2");
        }
        for (std::size_t c = 0; c < host_budget.classes.size(); ++c) {
            if (host_budget.classes[c].slots < static_cast<std::uint32_t>(options.stream_slots)) {
                throw std::runtime_error(
                    "prefill.stream_slots " + std::to_string(options.stream_slots) + ": Host Cache class " +
                    std::to_string(c) + " has " + std::to_string(host_budget.classes[c].slots) + " slots");
            }
        }
        wave_reader = backend->make_reader();
        host = backend->make_host(host_budget);
        heat = placement::profile_heat(profile, heat_scale);
        host->set_heat(heat);
        if (options.forced) {
            host_loads = placement::host_loads(host_budget, heat, {}, dims.experts);
        }
        std::vector<placement::Prefetch> fill;
        if (options.host_fill && !host_loads.empty()) {
            const std::size_t records = std::size_t{dims.layers} * dims.experts;
            std::vector<std::uint64_t> offsets(records);
            for (std::size_t i = 0; i < records; ++i) {
                offsets[i] = host->offset(static_cast<int>(i / dims.experts), static_cast<int>(i % dims.experts));
            }
            fill = moe::fill_order(host_loads, offsets, dims.experts);
        }
        host->start_fill(fill, [this](const HostCacheLoadReport& r) {
            if (!closing.load() && options.host_cache_loaded) {
                options.host_cache_loaded(r);
            }
        });
        split.assign(dims.experts, Split{});
        distinct.reserve(dims.experts);
        leased.reserve(dims.experts);
        joined.reserve(dims.experts);
        join_seen.reserve(dims.experts);
        rest.reserve(dims.experts);
        class_first.reserve(dims.experts);
        holders.reserve(dims.experts);
        class_rest.reserve(dims.experts);
        plan.reserve(dims.experts);
        wave_reads.reserve(dims.experts);
        early.reserve(dims.experts);
        waves.reserve(dims.experts);
        wave_last.reserve(dims.experts);
        class_leases.assign(std::max<std::size_t>(1, host_budget.classes.size()), 0);
        class_out.assign(class_leases.size(), 0);
        stream_slots.reserve(class_leases.size() * static_cast<std::size_t>(options.stream_slots));
        zero_heat.assign(dims.experts, 0.0f);
        issue_order.reserve(dims.experts);
        issue_pos.reserve(dims.experts);
        issue_req.resize(dims.experts);
        issue_ready = std::make_unique<std::atomic<bool>[]>(dims.experts);
    }

    // The scan outputs and the W_max − 1 extra prefill table sets of a largest layer of `slots` (§ 4.3 item 4, § 4.4).
    std::uint64_t scan_outputs(int slots) const {
        return hot->scan_bytes(slots) + (static_cast<std::uint64_t>(w_max - 1) * hot->table_bytes(slots));
    }

    // initial() until the largest layer's slot count no longer grows, each pass on the original budget minus the
    // scan outputs of the previous pass's largest layer (docs/architecture.md § 4.3, sizing the scan outputs). The
    // last pass fits since its scan outputs are no larger than those subtracted.
    placement::CardPlacement settle(const placement::CardBudget& card) {
        placement::Budgets budgets{
            .layers = dims.layers,
            .experts = dims.experts,
            .picks = dims.picks,
            .cards = {card},
            .host = host_budget,
            .drives = backend->drives()};
        placement::Placement p = policy->initial(budgets, profile);
        for (int pass = 2; pass <= kMaxPasses; ++pass) {
            const std::uint64_t scan = scan_outputs(largest(p.cards.at(0)));
            budgets.cards[0].cache_bytes = scan >= card.cache_bytes ? 0 : card.cache_bytes - scan;
            placement::Placement next = policy->initial(budgets, profile);
            const bool settled = largest(next.cards.at(0)) <= largest(p.cards.at(0));
            p = std::move(next);
            if (settled) {
                host_loads = std::move(p.host_loads);
                return std::move(p.cards[0]);
            }
        }
        throw std::runtime_error(
            "MoeStep: the largest layer's slot count kept growing for " + std::to_string(kMaxPasses) + " passes");
    }

    placement::CardPlacement check_forced(
        const placement::CardPlacement& forced, const placement::CardBudget& budgets) const {
        if (forced.slots.size() != dims.layers || budgets.slot_bytes.size() != dims.layers) {
            throw std::invalid_argument(
                "MoeStep: the forced placement has " + std::to_string(forced.slots.size()) + " layers, not " +
                std::to_string(dims.layers));
        }
        std::uint64_t sum = scan_outputs(largest(forced));
        for (std::size_t l = 0; l < forced.slots.size(); ++l) {
            sum += std::uint64_t{forced.slots[l]} * budgets.slot_bytes[l];
            if (sum > budgets.cache_bytes) {
                throw std::invalid_argument(
                    "MoeStep: the forced placement exceeds the cache budget of " + std::to_string(budgets.cache_bytes) +
                    " B at layer " + std::to_string(l));
            }
        }
        return forced;
    }

    bool sweeping() const { return sw.chunks > 1; }

    // Ends the pending layer's layer_ms and writes its trace record; a sweep's records wait for end().
    void close_layer() {
        if (!pending) {
            return;
        }
        placement::LayerTiming& t = timings[pending->layer];
        t.layer_ms = ms_since(layer_start);
        if (trace != nullptr && !sweeping()) {
            trace->step(*pending, t);
        }
        pending.reset();
    }

    // The LayerStep of rows first .. first + rows at `layer`, over the bound spans (bind_layer): a chunk step's record
    // and a sweep's replayed ones alike, so their contents stay equal (decision 24). The per-row spans only when the
    // rows are not one request's consecutive positions in one phase.
    placement::LayerStep layer_step(int layer, std::size_t first, std::size_t rows, const dense::Step& step) const {
        const auto k = static_cast<std::size_t>(dims.picks);
        const std::size_t at = first * k;
        const std::size_t n = rows * k;
        placement::LayerStep s{
            .session = rows > 0 ? row_number[first] : 0,
            .phase = rows > 0 ? row_phase[first] : phase_of(step.mode),
            .pos = rows > 0 ? row_pos[first] : static_cast<std::uint64_t>(step.start_pos),
            .tokens = static_cast<std::uint32_t>(rows),
            .layer = static_cast<std::uint16_t>(layer),
            .experts = std::span<const placement::Expert>(l_experts).subspan(at, n),
            .weights = std::span<const float>(l_weights).subspan(at, n),
            .on_device = std::span<const std::uint8_t>(l_on_device).subspan(at, n),
            .tiers = std::span<const placement::Tier>(l_tiers).subspan(at, n)};
        bool uniform = true;
        for (std::size_t i = first + 1; i < first + rows && uniform; ++i) {
            uniform = row_number[i] == row_number[first] && row_phase[i] == row_phase[first] &&
                      row_pos[i] == row_pos[first] + (i - first);
        }
        if (!uniform) {
            s.sessions = std::span<const std::uint32_t>(row_number).subspan(first, rows);
            s.positions = std::span<const std::uint64_t>(row_pos).subspan(first, rows);
            s.phases = std::span<const placement::Phase>(row_phase).subspan(first, rows);
        }
        return s;
    }

    // The LayerStep spans of the next route body: the working arrays, or the sweep layer's slice of the store.
    void bind_layer(int layer, bool sweep) {
        if (!sweep) {
            l_experts = experts;
            l_weights = weights;
            l_on_device = on_device;
            l_tiers = tiers;
            return;
        }
        const std::size_t n = static_cast<std::size_t>(sweep_tokens) * dims.picks;
        const std::size_t at = static_cast<std::size_t>(layer) * n;
        l_experts = std::span(deferred.experts).subspan(at, n);
        l_weights = std::span(deferred.weights).subspan(at, n);
        l_on_device = std::span(deferred.on_device).subspan(at, n);
        l_tiers = std::span(deferred.tiers).subspan(at, n);
    }

    void reset_session(int s) {
        Session& x = sessions[static_cast<std::size_t>(s)];
        x.reset = true;
        x.prompt_rows = 0;
        x.counters = {};
    }

    // Checks the Step's per-row fields, then resolves its rows, applies the implicit resets (a Session whose first
    // row is at position 0, docs/architecture.md § 8.2.2) and gives each reset Session the next request number, in
    // row order.
    void resolve_rows(const dense::Step& s) {
        const std::size_t rows = s.tokens.size();
        const bool per_row = !s.sessions.empty() || !s.positions.empty() || !s.modes.empty();
        if (per_row && (s.sessions.size() != rows || s.positions.size() != rows || s.modes.size() != rows)) {
            throw std::invalid_argument(
                "MoeStep::begin: a step of " + std::to_string(rows) +
                " rows needs as many sessions, positions and modes, or none");
        }
        if (per_row) {
            for (const std::int32_t x : s.sessions) {
                check_session(x, "begin");
            }
        }
        if (rows > row_session.size()) {  // more rows than prepare()'s chunk: not on LayerStack's path
            row_session.resize(rows);
            row_number.resize(rows);
            row_pos.resize(rows);
            row_phase.resize(rows);
        }
        step_rows = rows;
        for (std::size_t i = 0; i < rows; ++i) {
            row_session[i] = per_row ? s.sessions[i] : 0;
            row_pos[i] =
                static_cast<std::uint64_t>(per_row ? s.positions[i] : s.start_pos + static_cast<std::int64_t>(i));
            row_phase[i] = phase_of(per_row ? s.modes[i] : s.mode);
        }
        std::uint32_t seen = 0;  // bit s: Session s had a row before this one
        for (std::size_t i = 0; i < rows; ++i) {
            const auto bit = std::uint32_t{1} << row_session[i];
            if ((seen & bit) == 0) {
                seen |= bit;
                if (row_pos[i] == 0) {
                    reset_session(row_session[i]);
                }
                Session& x = sessions[static_cast<std::size_t>(row_session[i])];
                if (x.reset) {
                    x.reset = false;
                    x.number = ++requests;
                }
            }
            row_number[i] = sessions[static_cast<std::size_t>(row_session[i])].number;
        }
    }

    void begin(const dense::Step& s) {
        moe::CacheSeam& c = the_cache();
        resolve_rows(s);
        cold->wait();  // a job left running by a throw between route() and cold()
        cold_started = false;
        {
            const perf::Scope gate(bd(), perf::Part::promotion);
            c.pause_writes();
            std::vector<placement::Result> r = c.commit();
            results.insert(results.end(), r.begin(), r.end());
            unpin_copies(r);
            const std::vector<placement::Result> h = host->commit();
            if (options.host_residents) {
                options.host_residents(host->resident_digest());
            }
            follow_duplicates(r);
            results.insert(results.end(), h.begin(), h.end());  // both caches' Results reach the next tick
        }
        pending.reset();
        std::fill(timings.begin(), timings.end(), placement::LayerTiming{});
        sw = Sweep{};
        sw.routed.assign(dims.layers, 0);
        union_in.reset();
    }

    // A Result ends its copy's upload: the slot is unpinned before the Host Cache's commit (§ 10.2, Tick order).
    void unpin_copies(std::span<const placement::Result> done) {
        for (const placement::Result& r : done) {
            const auto it = promotions.find(r.id);
            if (it == promotions.end()) {
                continue;
            }
            if (std::optional<HostSlot>& pinned = it->second.pinned; pinned) {
                const HostSlot slot = *pinned;
                pinned.reset();
                host->unpin(slot);
            }
        }
    }

    // The Host Cache's duplicate flag (docs/architecture.md § 10.3, Flags) follows the Expert Cache: a done
    // Promotion sets it on its expert and clears it on the one it replaced. Then the reports, after every set_hot.
    void follow_duplicates(std::span<const placement::Result> done) {
        struct Ended {
            placement::Result::Status status;
            Applied a;
        };
        std::vector<std::pair<std::uint32_t, Ended>> ended;
        for (const placement::Result& r : done) {
            const auto it = promotions.find(r.id);
            if (it == promotions.end()) {
                continue;
            }
            const Applied a = it->second;
            promotions.erase(it);
            if (!a.load && options.promotion_result) {
                ended.push_back({r.id, {r.status, a}});
            }
            if (r.status != placement::Result::Status::done) {
                continue;
            }
            host->set_hot(a.layer, a.expert, true);
            if (a.replaces >= 0) {
                host->set_hot(a.layer, a.replaces, false);
            }
        }
        for (const auto& [id, e] : ended) {
            const std::optional<HostSlot> slot = host->find(e.a.layer, e.a.expert);
            options.promotion_result(PromotionReport{
                .id = id,
                .layer = e.a.layer,
                .expert = e.a.expert,
                .copy = e.a.copy,
                .from_host = e.a.copy,
                .status = e.status,
                .duplicate = slot && (host->flags(*slot) & HostCache::duplicate) != 0});
        }
    }

    // § 5.3 decision 15: a promoted expert whose Host slot holds its landed bytes (resident, transient or lingering,
    // read without failure, not already pinned) is uploaded from that slot, pinned until the Promotion's Result.
    std::vector<std::pair<std::uint32_t, HostSlot>> pin_copies(
        const placement::Decisions& d, std::vector<cache::HostCopy>& copies) {
        std::vector<std::pair<std::uint32_t, HostSlot>> pins;
        if (!host_budget.copies_feed_promotions) {
            return pins;
        }
        try {
            for (const placement::Promotion& p : d.promote) {
                const std::optional<HostSlot> h = host->find(p.layer, p.expert);
                if (!h || host->state(*h) == HostCache::State::loading ||
                    !host->landed(*h).load(std::memory_order_acquire) || host->failed(*h) ||
                    (host->flags(*h) & HostCache::pinned) != 0) {
                    continue;
                }
                host->pin(*h);
                pins.emplace_back(p.id, *h);
                copies.push_back(
                    {p.id,
                     std::span<const std::byte>(h->data, static_cast<std::size_t>(host->size(p.layer, p.expert)))});
            }
        } catch (...) {
            unpin_all(pins);
            throw;
        }
        return pins;
    }

    void unpin_all(std::span<const std::pair<std::uint32_t, HostSlot>> pins) {
        for (const auto& [id, slot] : pins) {
            host->unpin(slot);
        }
    }

    std::string named(int layer, int expert) const {
        return "MoeStep: layer " + std::to_string(layer) + " expert " + std::to_string(expert);
    }

    // Step 5.1: each distinct expert's tier; a lingering slot is taken back at once.
    void split_layer(const dense::MoeInput& in, std::size_t n) {
        const moe::CacheSeam& c = the_cache();
        for (const int e : distinct) {
            split[static_cast<std::size_t>(e)] = Split{};
        }
        distinct.clear();
        for (std::size_t i = 0; i < n; ++i) {
            const int e = in.picks[i];
            Split& x = split.at(static_cast<std::size_t>(e));
            if (!x.seen) {
                x.seen = true;
                distinct.push_back(e);
                x.device_slot = c.slot(in.layer, e);
                if (x.device_slot >= 0) {
                    x.tier = placement::Tier::device;
                } else if (const std::optional<HostSlot> h = host->find(in.layer, e)) {
                    x.tier = placement::Tier::host;
                    x.slot = *h;
                    const HostCache::State st = host->state(*h);
                    x.join = st == HostCache::State::loading;
                    if (st == HostCache::State::free) {
                        host->touch(*h);  // lingering: a transient of this step again (decision 7)
                        x.touched = true;
                    }
                } else {
                    x.tier = placement::Tier::offline;
                }
            }
            x.waits = x.tier == placement::Tier::offline || x.join;
            l_tiers[i] = x.tier;
            pick_wait[i] = x.waits ? 1 : 0;
        }
    }

    // Step 5.2: the opt-in skip rule over the decode and score rows (OFFLINE-SKIP), then the test's observer, which
    // may set more picks to skipped. Only run_tiers, run_weights and the stand-ins change.
    void skip_hook(const dense::MoeInput& in, std::size_t n) {
        std::copy_n(l_tiers.begin(), n, run_tiers.begin());
        std::copy_n(in.weights.begin(), n, run_weights.begin());
        std::fill_n(stand_expert.begin(), n, -1);
        if (options.skip.candidates != SkipCandidates::off) {
            skip_layer(in);
        }
        if (skip_observer) {
            skip_observer(in, std::span(run_tiers).first(n), std::span<const std::uint8_t>(pick_wait).first(n));
        }
    }

    moe::PickClass class_of(const Split& x) const {
        if (x.tier == placement::Tier::device) {
            return moe::PickClass::hot;
        }
        return x.tier == placement::Tier::host && !x.join ? moe::PickClass::resident : moe::PickClass::offline;
    }

    // An alternate's tier without side effects: one of this layer's picks by its split; else a device slot, or a
    // Host slot in state resident (a lingering slot would need a touch, a loading one is a join: decision 4).
    Alternate alternate_of(int layer, int e) const {
        const Split& x = split.at(static_cast<std::size_t>(e));
        if (x.seen) {
            return {.cls = class_of(x), .device_slot = x.device_slot, .slot = x.slot};
        }
        if (const int d = the_cache().slot(layer, e); d >= 0) {
            return {.cls = moe::PickClass::hot, .device_slot = d};
        }
        if (const std::optional<HostSlot> h = host->find(layer, e);
            h && host->state(*h) == HostCache::State::resident) {
            return {.cls = moe::PickClass::resident, .slot = *h};
        }
        return {};
    }

    void skip_layer(const dense::MoeInput& in) {
        const auto k = static_cast<std::size_t>(in.k);
        const moe::SkipRule rule = moe::rule_of(options.skip, in.layer);
        const std::size_t m = in.rows > 0 ? in.alternates.size() / static_cast<std::size_t>(in.rows) : 0;
        row_classes.resize(k);
        row_skipped.resize(k);
        row_stand.resize(k);
        row_weight.resize(k);
        for (int r = 0; r < in.rows; ++r) {
            if (row_phase[static_cast<std::size_t>(r)] == placement::Phase::prefill) {
                continue;
            }
            const std::size_t at = static_cast<std::size_t>(r) * k;
            for (std::size_t j = 0; j < k; ++j) {
                row_classes[j] = class_of(split[static_cast<std::size_t>(in.picks[at + j])]);
            }
            row_alts.clear();
            alt_classes.clear();
            if (rule.substitute && m > 0 && std::any_of(row_classes.begin(), row_classes.end(), [&](moe::PickClass c) {
                    return c == moe::PickClass::offline ||
                           (c == moe::PickClass::resident && rule.candidates == SkipCandidates::cold);
                })) {
                for (std::size_t a = 0; a < m; ++a) {
                    row_alts.push_back(alternate_of(in.layer, in.alternates[(static_cast<std::size_t>(r) * m) + a]));
                    alt_classes.push_back(row_alts.back().cls);
                }
            }
            const std::span<const float> alt_w = alt_classes.empty()
                                                     ? std::span<const float>{}
                                                     : in.alternate_weights.subspan(static_cast<std::size_t>(r) * m, m);
            if (moe::skip_row(
                    rule,
                    in.weights.subspan(at, k),
                    row_classes,
                    alt_w,
                    alt_classes,
                    {.skipped = row_skipped, .stand_in = row_stand, .weight = row_weight}) == 0) {
                continue;
            }
            for (std::size_t j = 0; j < k; ++j) {
                run_weights[at + j] = row_weight[j];
                if (row_skipped[j] == 0) {
                    continue;
                }
                run_tiers[at + j] = placement::Tier::skipped;
                if (row_stand[j] < 0) {
                    continue;
                }
                const auto a = static_cast<std::size_t>(row_stand[j]);
                const std::int32_t e = in.alternates[(static_cast<std::size_t>(r) * m) + a];
                stand_expert[at + j] = e;
                stand_weight[at + j] = row_weight[j];
                Split& x = split[static_cast<std::size_t>(e)];
                if (!x.seen) {
                    x = Split{};
                    x.seen = true;
                    x.tier = row_alts[a].cls == moe::PickClass::hot ? placement::Tier::device : placement::Tier::host;
                    x.device_slot = row_alts[a].device_slot;
                    x.slot = row_alts[a].slot;
                    distinct.push_back(e);
                }
                x.needed = true;
            }
        }
    }

    // Steps 5.3-5.4: leases per class in ascending id, their demand reads, then the joins. A chunk step leases
    // nothing: every Offline Expert goes to the stream (§ 10.7), planned with the waves.
    void lease_and_read(int layer, bool chunk) {
        leased.clear();
        joined.clear();
        rest.clear();
        streaming = chunk;
        stream_offline = 0;
        std::fill(class_leases.begin(), class_leases.end(), 0);
        std::fill(class_out.begin(), class_out.end(), 0);
        std::sort(distinct.begin(), distinct.end());
        std::uint64_t demand_offline = 0;
        for (const int e : distinct) {
            Split& x = split[static_cast<std::size_t>(e)];
            if (!x.needed || x.tier != placement::Tier::offline) {
                continue;
            }
            if (!chunk && bd() != nullptr) {
                demand_offline += (host->size(layer, e) + 4095) / 4096 * 4096;  // its read: whole pages
            }
            const std::size_t record = (static_cast<std::size_t>(layer) * dims.experts) + e;
            const std::size_t c = host_budget.record_class.empty() ? 0 : host_budget.record_class.at(record);
            if (chunk || class_out.at(c) != 0) {
                class_out.at(c) = 1;
                stream_offline += chunk ? (host->size(layer, e) + 4095) / 4096 * 4096 : 0;  // its read: whole pages
                rest.push_back(e);
                continue;
            }
            const std::optional<HostSlot> s = host->lease(layer, e);
            if (!s) {
                if (class_leases[c] == 0 && !has_head(c)) {
                    throw std::logic_error(named(layer, e) + ": no reserve slot in its class to lease");
                }
                class_out[c] = 1;
                rest.push_back(e);
                continue;
            }
            x.slot = *s;
            ++class_leases[c];
            leased.push_back({.slot = *s, .expert = e});
        }
        perf::count_demand_offline(bd(), demand_offline);
        plan_layer_waves(layer);
        for (const Read& r : leased) {
            host->demand(r.slot);
        }
        for (const int e : distinct) {
            const Split& x = split[static_cast<std::size_t>(e)];
            if (x.needed && x.join) {
                host->demand(x.slot);
                joined.push_back({.slot = x.slot, .expert = e});
            }
        }
    }

    // A chain head of a class that leased nothing (LINGERING-HITS-RESERVE): this layer's touched host pick of the
    // class, needed, not pinned (§ 10.3 decision 15: a pin keeps the bytes for an upload).
    bool is_head(const Split& x, std::size_t c) const {
        return x.touched && x.needed && x.slot.cls == c && (host->flags(x.slot) & HostCache::pinned) == 0;
    }
    bool has_head(std::size_t c) const {
        return std::any_of(
            distinct.begin(), distinct.end(), [&](int e) { return is_head(split[static_cast<std::size_t>(e)], c); });
    }

    // The chain heads of class c, which leased nothing, for its Offline Experts class_rest (ascending, not empty).
    // A: the heads below class_rest's first, each with its own expert as the first wave. B (none below): the
    // lowest-id head h takes class_rest's first e0 at once (an early read) and h follows in the chain, re-read.
    // A chunk step whose class got no stream slot takes at most stream_slots heads (A's lowest), and each becomes a
    // stream slot (stream_head): its lingering hit leaves the map, and end_stream frees it after the layer's wait,
    // so no streamed expert keeps a map entry and no other lingering slot changes (§ 10.7).
    void head_chains(std::size_t c) {
        const int e0 = class_rest.front();
        const std::size_t most =
            streaming ? std::min(class_rest.size(), static_cast<std::size_t>(options.stream_slots)) : dims.experts;
        int h = -1;
        for (const int e : distinct) {  // ascending since lease_and_read
            const Split& x = split[static_cast<std::size_t>(e)];
            if (!is_head(x, c)) {
                continue;
            }
            h = h < 0 ? e : h;
            if (e < e0 && class_first.size() < most) {
                class_first.push_back({.slot = x.slot, .expert = e});
            }
        }
        if (streaming) {
            const auto to_stream = [this](const HostSlot& s) {
                host->stream_head(s);
                stream_slots.push_back(s);
            };
            if (class_first.empty()) {
                to_stream(split[static_cast<std::size_t>(h)].slot);
            }
            for (const Read& r : class_first) {
                to_stream(r.slot);
            }
        }
        if (!class_first.empty()) {
            return;
        }
        Split& hx = split[static_cast<std::size_t>(h)];
        hx.waits = true;
        split[static_cast<std::size_t>(e0)].slot = hx.slot;
        early.push_back({.slot = hx.slot, .expert = e0});
        class_first.push_back({.slot = hx.slot, .expert = e0});
        class_rest.erase(class_rest.begin());
        class_rest.insert(std::lower_bound(class_rest.begin(), class_rest.end(), h), h);
    }

    // Step 5.3's later waves, per class, over the leased slots, or over the heads of a class that leased nothing:
    // each later expert's picks read its chain's slot.
    void plan_layer_waves(int layer) {
        plan.clear();
        wave_reads.clear();
        waves.clear();
        wave_last.clear();
        early.clear();
        early_from = 0;
        stream_slots.clear();
        issue_order.clear();
        if (rest.empty()) {
            return;
        }
        const std::span<const float> layer_heat =
            std::span<const float>(heat).subspan(static_cast<std::size_t>(layer) * dims.experts, dims.experts);
        for (std::size_t c = 0; c < class_out.size(); ++c) {
            if (class_out[c] == 0) {
                continue;
            }
            class_first.clear();
            class_rest.clear();
            for (const Read& r : leased) {
                if (r.slot.cls == c) {
                    class_first.push_back(r);
                }
            }
            for (const int e : rest) {
                const std::size_t record = (static_cast<std::size_t>(layer) * dims.experts) + e;
                if ((host_budget.record_class.empty() ? 0 : host_budget.record_class[record]) == c) {
                    class_rest.push_back(e);
                }
            }
            if (streaming) {
                take_stream(c);
            }
            if (class_first.empty()) {
                if (streaming && !has_head(c)) {
                    throw std::logic_error(
                        named(layer, class_rest.front()) + ": no reserve slot in its class to stream into");
                }
                head_chains(c);
            }
            moe::plan_waves(
                class_first,
                class_rest,
                streaming ? std::span<const float>(zero_heat).first(dims.experts) : layer_heat,
                holders,
                plan);
        }
        for (const moe::Wave& w : plan) {
            split[static_cast<std::size_t>(w.expert)].slot = w.slot;
            // The atomic is the Host Cache's; the job clears it before the submit (host_form.hpp).
            auto* mark = const_cast<std::atomic<bool>*>(&host->landed(w.slot));
            wave_reads.push_back(
                {.after = w.after,
                 .expert = w.expert,
                 .mark = mark,
                 .token = static_cast<std::uint64_t>(waves.size())});
            waves.push_back({.slot = w.slot, .layer = layer, .expert = w.expert, .result = std::nullopt});
            const placement::ExpertRef last{
                .layer = static_cast<std::uint16_t>(layer), .expert = static_cast<placement::Expert>(w.expert)};
            if (std::find(stream_slots.begin(), stream_slots.end(), w.slot) != stream_slots.end()) {
                continue;  // no map entry: end_stream frees it
            }
            const auto it =
                std::find_if(wave_last.begin(), wave_last.end(), [&w](const auto& p) { return p.first == w.slot; });
            if (it == wave_last.end()) {
                wave_last.emplace_back(w.slot, last);
            } else {
                it->second = last;
            }
        }
        early_from = waves.size();
        for (const Read& r : early) {
            waves.push_back({.slot = r.slot, .layer = layer, .expert = r.expert, .result = std::nullopt});
        }
        if (streaming) {
            issue_order.resize(waves.size());
            issue_pos.resize(waves.size());
            for (std::size_t i = 0; i < waves.size(); ++i) {
                issue_order[i] = i;
            }
            std::sort(issue_order.begin(), issue_order.end(), [this](std::size_t a, std::size_t b) {
                return waves[a].expert < waves[b].expert;
            });
            for (std::size_t k = 0; k < issue_order.size(); ++k) {
                issue_pos[issue_order[k]] = k;
                issue_ready[k].store(false, std::memory_order_relaxed);
                issue_req[k].reset();
            }
            issue_next.store(0, std::memory_order_relaxed);
        }
    }

    // A chunk step's stream slots of class c for its Offline Experts class_rest (ascending): up to stream_slots of
    // them, each the first wave of its chain, read as the job starts (§ 10.7).
    void take_stream(std::size_t c) {
        const std::size_t want = std::min(class_rest.size(), static_cast<std::size_t>(options.stream_slots));
        std::size_t k = 0;
        for (; k < want; ++k) {
            const std::optional<HostSlot> s = host->stream_slot(static_cast<std::uint8_t>(c));
            if (!s) {
                break;
            }
            const int e = class_rest[k];
            split[static_cast<std::size_t>(e)].slot = *s;
            class_first.push_back({.slot = *s, .expert = e});
            early.push_back({.slot = *s, .expert = e});
            stream_slots.push_back(*s);
        }
        class_rest.erase(class_rest.begin(), class_rest.begin() + static_cast<std::ptrdiff_t>(k));
    }

    // WaveReads::submit, on a pool worker once the wave's after has done its last down block.
    static void submit_wave(void* ctx, const host::WaveRead& w) {
        static_cast<Impl*>(ctx)->submit_read(static_cast<std::size_t>(w.token), *w.mark);
    }

    // waves[i]'s read: never blocks, never throws. A refused read settles as failed (its mark set), so the job ends
    // and check_reads reports it.
    void submit_read(std::size_t i, std::atomic<bool>& mark) {
        std::optional<reader::ReadRequest> q = take_read(i, mark);
        if (streaming) {
            issue(i, std::move(q));
        } else if (q) {
            send_read(i, std::move(*q));
        }
    }

    // The ordered issue: waves[i]'s read q (none: refused, settled) is ready; then the ready reads are sent in
    // ascending expert id by whoever holds `issuing`. One that finds it held leaves: the holder checks again after
    // it lets go (seq_cst on both sides), so a ready read is never left behind. Never blocks.
    void issue(std::size_t i, std::optional<reader::ReadRequest> q) {
        const std::size_t k = issue_pos[i];
        issue_req[k] = std::move(q);
        issue_ready[k].store(true);
        const std::size_t n = issue_order.size();
        while (!issuing.exchange(true)) {
            std::size_t next = issue_next.load(std::memory_order_relaxed);
            for (; next < n && issue_ready[next].load(std::memory_order_acquire); ++next) {
                if (std::optional<reader::ReadRequest>& r = issue_req[next]) {
                    send_read(issue_order[next], std::move(*r));
                    r.reset();
                }
            }
            issue_next.store(next, std::memory_order_relaxed);
            issuing.store(false);
            if (next >= n || !issue_ready[next].load()) {
                return;
            }
        }
    }

    // waves[i]'s request; wave_read clears the slot's mark. Refused: waves[i] settles as failed, its mark set.
    std::optional<reader::ReadRequest> take_read(std::size_t i, std::atomic<bool>& mark) {
        WaveSlot& v = waves[i];
        try {
            return host->wave_read(v.slot, v.layer, v.expert);
        } catch (...) {
            v.result = kRefusedRead;
            mark.store(true, std::memory_order_release);
            return std::nullopt;
        }
    }

    // Submits take_read's request q of waves[i]; a refused submit settles it as failed through q's done.
    void send_read(std::size_t i, reader::ReadRequest q) {
        WaveSlot& v = waves[i];
        const std::function<void(const reader::ReadResult&)> done = std::move(q.done);
        try {
            q.done = [&v, done](const reader::ReadResult& r) {
                v.result = r;
                v.landed = Clock::now();
                done(r);
            };
            v.sent = Clock::now();
            wave_reader->submit(std::move(q));
        } catch (...) {
            v.result = kRefusedRead;
            done(kRefusedRead);
        }
    }

    // Cold first (docs/architecture.md § 3.2): with overlap on, the Cold job starts here, before the L2 write and
    // B_L's enqueue, with the write gate still closed; cold() opens the gate, waits for it and closes the gate.
    void route(const dense::MoeInput& in) {
        // The buffers are sized from Backend::dims(); DENSE's k and layer come from the Device Pack.
        if (in.k != dims.picks || in.layer < 0 || in.layer >= dims.layers) {
            throw std::invalid_argument(
                "MoeStep::route: k " + std::to_string(in.k) + " at layer " + std::to_string(in.layer) +
                ", the backend's dims are " + std::to_string(dims.picks) + " picks and " + std::to_string(dims.layers) +
                " layers");
        }
        const perf::Scope routing(bd(), perf::Part::routing);
        if (in.chunks > 1) {
            route_chunk(in);
            return;
        }
        close_layer();
        layer_start = Clock::now();
        bind_layer(in.layer, false);
        route_body(in, false);
    }

    // A Prefill Sweep's route(c) (§ 10.7): chunk c's picks and x into the union; at the last chunk the route body
    // over the union of the n rows, then each chunk's L2 tables into its own set. A progress mark after each.
    void route_chunk(const dense::MoeInput& in) {
        check_chunk(in);
        if (in.chunk == 0) {
            close_layer();
            layer_start = Clock::now();
        }
        const auto k = static_cast<std::size_t>(in.k);
        const auto at = static_cast<std::ptrdiff_t>(static_cast<std::size_t>(in.first_row) * k);
        const std::size_t n = static_cast<std::size_t>(in.rows) * k;
        std::copy_n(in.picks.begin(), n, sweep_picks.begin() + at);
        std::copy_n(in.weights.begin(), n, sweep_weights.begin() + at);
        // The next readback overwrites x_host: rows with a pick off the device go into the job's input now. The
        // device slots are fixed for the call (only begin commits).
        const moe::CacheSeam& c = the_cache();
        const auto picks = in.picks.first(n);
        if (std::any_of(picks.begin(), picks.end(), [&](std::int32_t e) { return c.slot(in.layer, e) < 0; })) {
            convert_x(in);
        }
        ++sw.next;
        if (in.chunk == in.chunks - 1) {
            const int rows = in.first_row + in.rows;
            const std::size_t all = static_cast<std::size_t>(rows) * k;
            union_in.emplace(dense::MoeInput{
                .step = in.step,
                .layer = in.layer,
                .rows = rows,
                .k = in.k,
                .picks = std::span<const std::int32_t>(sweep_picks).first(all),
                .weights = std::span<const float>(sweep_weights).first(all),
                .x_host = {},
                .chunk = in.chunk,
                .chunks = in.chunks,
                .first_row = 0});
            bind_layer(in.layer, true);
            route_body(*union_in, true);
            sw.routed[static_cast<std::size_t>(in.layer)] = 1;
            sw.geometry = true;
        }
        if (options.step_progress) {
            options.step_progress();  // the readback proved the device ran A(L, c) (§ 10.7 Liveness)
        }
    }

    // A sweep's chunks come in order, with contiguous rows, the same W and, at every layer, the first layer's rows.
    void check_chunk(const dense::MoeInput& in) {
        const auto where = [&] {
            return "MoeStep: sweep chunk " + std::to_string(in.chunk) + " of " + std::to_string(in.chunks) +
                   " at layer " + std::to_string(in.layer);
        };
        if (in.chunks > w_max || in.chunk < 0 || in.chunk >= in.chunks || in.first_row < 0 || in.rows < 0 ||
            in.first_row + in.rows > sweep_tokens || in.rows > chunk_tokens) {
            throw std::invalid_argument(
                where() + ": rows " + std::to_string(in.first_row) + " + " + std::to_string(in.rows) +
                " over sweep_tokens " + std::to_string(sweep_tokens) + " in chunks of " + std::to_string(chunk_tokens));
        }
        if (in.chunk == 0) {
            if (sw.layer >= 0 && sw.cold_layer != sw.layer) {
                throw std::logic_error(where() + ": layer " + std::to_string(sw.layer) + " has had no cold()");
            }
            if (sw.chunks == 0) {
                sw.chunks = in.chunks;
                sw.first_row.assign(static_cast<std::size_t>(in.chunks), 0);
                sw.rows.assign(static_cast<std::size_t>(in.chunks), 0);
            }
            sw.layer = in.layer;
            sw.next = 0;
        }
        const auto c = static_cast<std::size_t>(in.chunk);
        if (in.chunks != sw.chunks || in.layer != sw.layer || in.chunk != sw.next ||
            in.first_row != (c == 0 ? 0 : sw.first_row[c - 1] + sw.rows[c - 1]) ||
            (sw.geometry && in.rows != sw.rows[c]) || static_cast<std::size_t>(in.first_row + in.rows) > step_rows) {
            throw std::logic_error(where() + ": out of order, or not the sweep's rows");
        }
        sw.first_row[c] = in.first_row;
        sw.rows[c] = in.rows;
    }

    // The route body over `in` (a step's input, or a sweep layer's union input): the split, the skip rule, the leases
    // or the stream, the Hot and Cold picks, the counters, the LayerStep, the Cold job's start and the L2 tables.
    void route_body(const dense::MoeInput& in, bool sweep) {
        const std::size_t n = static_cast<std::size_t>(in.rows) * in.k;
        hot_picks.clear();
        cold_picks.clear();
        if (static_cast<std::size_t>(in.rows) > step_rows) {
            throw std::invalid_argument(
                "MoeStep::route: " + std::to_string(in.rows) + " rows in a step of " + std::to_string(step_rows));
        }
        split_layer(in, n);
        skip_hook(in, n);
        const std::span<const placement::Tier> t = std::span(run_tiers).first(n);
        for (std::size_t i = 0; i < n; ++i) {
            Split& x = split[static_cast<std::size_t>(in.picks[i])];
            if (t[i] == placement::Tier::skipped) {
                continue;
            }
            if (t[i] != x.tier) {
                throw std::logic_error(
                    named(in.layer, in.picks[i]) + ": the skip hook changed a tier to another than skipped");
            }
            x.needed = true;
        }
        lease_and_read(in.layer, sweep || in.rows > decode_rows);
        MoeCounters layer_n;
        // A computed pick (a router pick that is not skipped, or a stand-in) into the Hot table or the Cold job.
        const auto add = [&](int r, std::int32_t e, float w) {
            const Split& x = split[static_cast<std::size_t>(e)];
            if (x.tier == placement::Tier::device) {
                hot_picks.push_back(
                    {.row = r,
                     .expert = static_cast<std::int16_t>(e),
                     .slot = static_cast<std::int16_t>(x.device_slot),
                     .weight = w});
                return;
            }
            host::ColdPick p{.row = r, .expert = e, .weight = w, .group = row_session[r], .record = x.slot.data};
            if (x.waits) {
                p.landed = &host->landed(x.slot);
            }
            cold_picks.push_back(p);
        };
        layer_waits.fill(0);
        layer_rows.fill(0);
        for (int r = 0; r < in.rows; ++r) {
            const auto session = static_cast<std::size_t>(row_session[r]);
            MoeCounters& mine = sessions[session].counters;
            MoeCounters row_n{.routed_picks = static_cast<std::uint64_t>(in.k)};
            ++layer_rows[session];
            for (int j = 0; j < in.k; ++j) {
                const std::size_t i = (static_cast<std::size_t>(r) * in.k) + j;
                const std::int32_t e = in.picks[i];
                l_experts[i] = static_cast<placement::Expert>(e);
                l_weights[i] = in.weights[i];
                l_on_device[i] = l_tiers[i] == placement::Tier::device ? 1 : 0;
                switch (t[i]) {
                    case placement::Tier::device: ++row_n.hot_picks; break;
                    case placement::Tier::host: ++row_n.host_picks; break;
                    case placement::Tier::offline: ++row_n.offline_picks; break;
                    case placement::Tier::skipped: ++row_n.skipped_picks; break;
                }
                if (t[i] != placement::Tier::skipped) {
                    add(r, e, run_weights[i]);
                    layer_waits[session] += pick_wait[i];
                } else if (stand_expert[i] >= 0) {
                    add(r, stand_expert[i], stand_weight[i]);
                    ++row_n.substituted_picks;
                }
            }
            add_counters(mine, row_n);
            add_counters(layer_n, row_n);
        }
        add_counters(counters, layer_n);
        perf::mark(bd(), in.layer, perf::Event::split);
        pending = layer_step(in.layer, 0, static_cast<std::size_t>(in.rows), in.step);
        if (options.overlap) {
            start_cold(in, !sweep);
        }
        try {
            if (placement.slots[in.layer] > 0) {
                const perf::Scope write(bd(), perf::Part::sync);
                perf::count_writes(
                    bd(),
                    perf::Write::l2,
                    sweep ? write_sets(in.layer) : hot->write_picks(in.layer, shape_rows(in.rows), hot_picks, 0));
            }
        } catch (...) {
            cold->wait();  // the job reads x and writes y: never left running past an exception
            throw;
        }
        perf::mark(bd(), in.layer, perf::Event::l2_written);
    }

    // The sweep layer's Hot picks, in row order, chunk by chunk into chunk c's table set at the chunk shape, with
    // chunk-relative rows: every set is written before the layer's first segment B (§ 4.4).
    int write_sets(int layer) {
        int writes = 0;
        std::size_t at = 0;
        for (std::size_t c = 0; c < sw.first_row.size(); ++c) {
            const std::size_t from = at;
            const int end = sw.first_row[c] + sw.rows[c];
            for (; at < hot_picks.size() && hot_picks[at].row < end; ++at) {
                hot_picks[at].row -= sw.first_row[c];
            }
            writes += hot->write_picks(
                layer, chunk_tokens, std::span<const HotPick>(hot_picks).subspan(from, at - from), static_cast<int>(c));
        }
        return writes;
    }

    static void add_counters(MoeCounters& to, const MoeCounters& n) {
        to.routed_picks += n.routed_picks;
        to.hot_picks += n.hot_picks;
        to.host_picks += n.host_picks;
        to.offline_picks += n.offline_picks;
        to.skipped_picks += n.skipped_picks;
        to.substituted_picks += n.substituted_picks;
        to.stall_ms += n.stall_ms;
    }

    // A layer's stall into counters() and, by layer_waits (by layer_rows without any), each Session's.
    void count_stall(double ms) {
        perf::count_stall(bd(), ms);
        counters.stall_ms += ms;
        std::uint64_t waits = 0, rows = 0;
        for (std::size_t s = 0; s < layer_waits.size(); ++s) {
            waits += layer_waits[s];
            rows += layer_rows[s];
        }
        const auto& by = waits > 0 ? layer_waits : layer_rows;
        const std::uint64_t n = waits > 0 ? waits : rows;
        for (std::size_t s = 0; s < layer_waits.size() && n > 0; ++s) {
            sessions[s].counters.stall_ms += ms * static_cast<double>(by[s]) / static_cast<double>(n);
        }
    }

    // in's rows of x_host to fp32, into the job's input from row in.first_row.
    void convert_x(const dense::MoeInput& in) {
        const std::size_t valid = static_cast<std::size_t>(in.rows) * kDim;
        const std::span<const bfloat16> xh = in.x_host();
        float* to = x.data() + (static_cast<std::size_t>(in.first_row) * kDim);
        for (std::size_t i = 0; i < valid; ++i) {
            to[i] = static_cast<float>(xh[i]);
        }
    }

    // The Cold job's start over in.rows rows, if the layer has Cold picks; `convert`: x from in.x_host first (a
    // sweep's union input has none: route converted each chunk's).
    void start_cold(const dense::MoeInput& in, bool convert) {
        cold_started = !cold_picks.empty();
        if (!cold_started) {
            return;
        }
        const perf::Scope cold_scope(bd(), perf::Part::cold);
        const std::size_t valid = static_cast<std::size_t>(in.rows) * kDim;
        if (convert) {
            convert_x(in);
        }
        perf::mark(bd(), in.layer, perf::Event::pool_start);
        // Case B's early reads: wave_read clears the slot's mark before the job can see it (their picks wait on it).
        // They are submitted only once the job has started, so a start that throws leaves none in flight into the
        // slot or into waves: their marks are set again, the slots' bytes untouched.
        // A chunk step's first stream reads are such early reads too, all sent through the ordered issue.
        std::vector<std::pair<std::size_t, std::optional<reader::ReadRequest>>> taken;
        taken.reserve(waves.size() - early_from);
        const auto mark_of = [this](std::size_t i) -> std::atomic<bool>& {
            return const_cast<std::atomic<bool>&>(host->landed(waves[i].slot));
        };
        for (std::size_t i = early_from; i < waves.size(); ++i) {
            taken.emplace_back(i, take_read(i, mark_of(i)));
        }
        const int spin = in.step.mode == dense::Mode::Prefill ? -1 : options.decode_spin_us;
        try {
            cold->start(
                in.layer,
                std::span<const float>(x).first(valid),
                in.rows,
                cold_picks,
                std::span(y).first(valid),
                spin,
                wave_reads.empty()
                    ? host::WaveReads{}
                    : host::WaveReads{
                          .reads = wave_reads, .submit = &submit_wave, .ctx = this, .downs_first = streaming});
        } catch (...) {
            for (const auto& e : taken) {
                mark_of(e.first).store(true, std::memory_order_release);
            }
            throw;
        }
        for (auto& e : taken) {
            if (streaming) {
                issue(e.first, std::move(e.second));
            } else if (e.second) {
                send_read(e.first, std::move(*e.second));
            }
        }
    }

    void hot_phase(const dense::MoeDeviceInput& in) {
        const int R = static_cast<int>(in.x_fp8.logical_shape()[-2]);
        if (placement.slots[in.layer] > 0) {
            if (R > decode_rows && (!pending || pending->layer != in.layer)) {
                // Open's warm-up (docs/architecture.md § 6.3) runs the chunk shape with no route: one pick of weight
                // 0 runs the prefill ops once, before the captures, and adds exactly 0. The next route rewrites it.
                const HotPick none{.row = 0, .expert = 0, .slot = 0, .weight = 0.0f};
                hot->write_picks(in.layer, R, std::span(&none, 1), in.chunk);
            }
            hot->enqueue(in.layer, the_cache().slots(in.layer), in.x_fp8, work->hot_sum(R, in.chunk), in.chunk);
        } else if (any_slots) {
            // The Hot sum is shared by all layers: it still holds an earlier layer's sum.
            work->zero_hot(R, in.chunk);
        }
    }

    void cold_phase(const dense::MoeInput& in) {
        const bool sweep = in.chunks > 1;
        if (sweep && (!sweeping() || sw.layer != in.layer || sw.next != sw.chunks)) {
            throw std::logic_error(
                "MoeStep: cold() of sweep layer " + std::to_string(in.layer) + " before its chunks' route()");
        }
        if (!pending || pending->layer != in.layer) {
            throw std::logic_error("MoeStep: cold() without route() of layer " + std::to_string(in.layer));
        }
        const placement::LayerStep& step = *pending;
        moe::CacheSeam& c = the_cache();
        placement::LayerTiming& t = timings[in.layer];
        const int R = shape_rows(in.rows);
        if (!options.overlap) {
            {
                const perf::Scope wait(bd(), perf::Part::device_b);
                const auto t0 = Clock::now();
                work->wait_device();
                t.device_ms = ms_since(t0);
            }
            if (sweep) {
                start_cold(*union_in, false);
            } else {
                start_cold(in, true);
            }
        }
        // A sweep's observe and Usage Profile count wait for end(), chunk by chunk (decision 24).
        if (cold_started) {
            {
                const perf::Scope gate(bd(), perf::Part::promotion);
                c.resume_writes();
            }
            try {
                if (!sweep) {
                    observe(step);
                }
            } catch (...) {
                cold->wait();  // no device call while the gate is open: close it before the error goes up
                c.pause_writes();
                throw;
            }
            const perf::Scope cold_scope(bd(), perf::Part::cold);
            perf::mark(bd(), in.layer, perf::Event::wait_entered);
            const Clock::time_point entered = bd() != nullptr ? bd()->now() : Clock::time_point{};
            const host::JobTimes job = wait_cold(in.step.mode);
            if (bd() != nullptr) {
                // The wait past the job's resident work: the arrivals' stall (§ Counters).
                const Clock::time_point returned = bd()->now();
                const double stall =
                    std::chrono::duration<double, std::milli>(returned - std::max(entered, job.resident_done)).count();
                count_stall(std::max(0.0, stall));
            }
            perf::mark(bd(), in.layer, perf::Event::wait_returned);
            perf::mark(bd(), in.layer, perf::Event::pool_first_task, job.first_task);
            perf::mark(bd(), in.layer, perf::Event::pool_done, job.done);
            t.cpu_ms = std::chrono::duration<float, std::milli>(job.done - job.start).count();
            {
                const perf::Scope gate(bd(), perf::Part::promotion);
                c.pause_writes();
            }
            end_stream();  // first: a failed read below throws, and the stream slots hold no map entry to keep
            check_reads(in.layer);
            if (streaming) {
                count_stream(job);
            }
        } else if (!sweep) {
            observe(step);
        }
        host->end_waves(wave_last);  // after every layer's wait: the step's transients become computed (§ 10.3)
        wave_last.clear();
        end_stream();
        if (sweep) {
            // No L3 write: cold_sum writes each chunk's rows of y before that chunk's segment A of the next layer.
            sw.cold_layer = in.layer;
            sw.cold_any = cold_started;
            cold_started = false;
            if (options.step_progress) {
                options.step_progress();
            }
            return;
        }
        write_cold_rows(R, in.rows, 0, cold_started);
        cold_started = false;
        perf::mark(bd(), in.layer, perf::Event::l3_written);
        // The step watchdog's layer mark (STEP-WATCHDOG-GROWN-CHUNK): an all-resident 8,192-row chunk has no reads
        // to mark and lasts minutes. route()'s readback proved the device ran this layer, so a hung device stops
        // the marks.
        if (in.rows > decode_rows && options.step_progress) {
            options.step_progress();
        }
    }

    // The Cold sum's rows y[first .. first + rows) into staging rows 0 .. rows of shape R; `any`: the layer had a Cold
    // job (else y is not written: zeros). The staging's rows from `dirty` on are 0. A layer without Cold picks only
    // zeroes what is not 0 yet: zeros after zeros write nothing.
    void write_cold_rows(int R, int rows, int first, bool any) {
        int& dirty = cold_rows[R];
        const perf::Scope write(bd(), perf::Part::sync);
        std::vector<dense::E0Region> regions;
        if (any) {
            regions = dense::e0_regions(dirty, rows);
            dirty = rows;
        } else if (dirty > 0) {
            regions.push_back({.first_row = 0, .rows = dirty, .zero = true});
            dirty = 0;
        }
        perf::count_writes(bd(), perf::Write::l3, regions.size());
        for (const dense::E0Region& region : regions) {
            const std::span<const float> src = region.zero
                                                   ? std::span<const float>{}
                                                   : std::span<const float>(y).subspan(
                                                         static_cast<std::size_t>(first + region.first_row) * kDim,
                                                         static_cast<std::size_t>(region.rows) * kDim);
            work->write_cold(R, region.first_row, region.rows, src);
        }
    }

    // A sweep's cold_sum(c): chunk c's valid rows of the layer's Cold sum into the one L3 staging at R (§ 10.7).
    // Refused once chunk c of the next layer was routed: that layer's job may be writing y.
    void cold_sum(const dense::MoeInput& in) {
        if (!sweeping() || in.layer != sw.cold_layer || in.chunks != sw.chunks || in.chunk < 0 ||
            in.chunk >= sw.chunks) {
            throw std::logic_error(
                "MoeStep: cold_sum() of layer " + std::to_string(in.layer) + " chunk " + std::to_string(in.chunk) +
                " before that layer's cold()");
        }
        if (sw.layer != sw.cold_layer && !(sw.layer == sw.cold_layer + 1 && in.chunk >= sw.next)) {
            throw std::logic_error(
                "MoeStep: cold_sum() of layer " + std::to_string(in.layer) + " chunk " + std::to_string(in.chunk) +
                " after the next layer's route() of that chunk");
        }
        const auto c = static_cast<std::size_t>(in.chunk);
        if (in.first_row != sw.first_row[c] || in.rows != sw.rows[c]) {
            throw std::logic_error("MoeStep: cold_sum() of chunk " + std::to_string(in.chunk) + ": not its rows");
        }
        write_cold_rows(chunk_tokens, in.rows, in.first_row, sw.cold_any);
        if (in.chunk == sw.chunks - 1) {
            perf::mark(bd(), in.layer, perf::Event::l3_written);
        }
    }

    // The Cold job's wait. With leased or joined reads and a step_progress callback, it first polls their slots'
    // landed marks until each was seen set, calling step_progress whenever more have landed, so the step watchdog
    // times only the wait without a landing (STEP-WATCHDOG-FILL-JOINS; MXFP4-KERNEL: a 2,048-row MXFP4 chunk is
    // minutes of demand reads). The job cannot end before they land: their picks wait on the marks, which every
    // completion sets, failed or not. A mark seen set counts even if it is cleared later (a wave reuses the slot); one
    // missed that way is seen once the slot's last read lands. The waves after the leases' reads are the tail that
    // cold->wait() times. The scans are ~20 µs apart in a decode step, whose job ends one expert's FFN after its last
    // landing, and ~1 ms apart in a chunk or score step, whose wait can be minutes.
    host::JobTimes wait_cold(dense::Mode mode) {
        // A 32-row step's early reads (case B) are wave tail as its other waves are; a chunk step's are its first
        // stream reads.
        const std::size_t n = leased.size() + joined.size() + (streaming ? early.size() : 0);
        if (n > 0 && options.step_progress) {
            const auto slot = [this](std::size_t i) -> const HostSlot& {
                if (i < leased.size()) {
                    return leased[i].slot;
                }
                i -= leased.size();
                return i < joined.size() ? joined[i].slot : early[i - joined.size()].slot;
            };
            join_seen.assign(n, 0);
            std::size_t seen = 0;
            while (true) {
                std::size_t now = seen;
                for (std::size_t i = 0; i < n; ++i) {
                    if (join_seen[i] == 0 && host->landed(slot(i)).load(std::memory_order_acquire)) {
                        join_seen[i] = 1;
                        ++now;
                    }
                }
                if (now > seen) {
                    seen = now;
                    options.step_progress();
                }
                if (seen == n) {
                    break;
                }
                // The Step Thread spins here as the pool's wait does.
                const Clock::time_point until =
                    Clock::now() +
                    (mode == dense::Mode::Decode ? std::chrono::microseconds(20) : std::chrono::microseconds(1000));
                while (Clock::now() < until) {
                    for (int k = 0; k < 64; ++k) {
                        __builtin_ia32_pause();
                    }
                }
            }
        }
        return cold->wait();
    }

    // A failed demand, wave or joined read: its slot holds no record, so the layer's Cold sum is never written
    // (HOST-CUTOVER Plan decision 3). The leased and wave reads' results also go to the demand counts. A leased read
    // is judged by its own result: failed() is its slot's last read, which a later wave's may be.
    [[noreturn]] void demand_failed(int layer, int expert, const std::optional<reader::ReadResult>& got) {
        cold_started = false;
        const bool cancelled = got && got->status == reader::ReadResult::Status::cancelled;
        throw std::runtime_error(
            named(layer, expert) + ": its demand read failed (" + (cancelled ? "cancelled" : "failed") + ")");
    }
    void check_reads(int layer) {
        for (const Read& r : leased) {
            const std::optional<reader::ReadResult> got = host->demand_result(r.slot);
            if (got ? got->status != reader::ReadResult::Status::done : host->failed(r.slot)) {
                demand_failed(layer, r.expert, got);
            }
            if (got) {
                perf::count_demand_read(bd(), got->bytes, got->queue_ms, got->read_ms, got->during_upload);
            }
        }
        for (const WaveSlot& w : waves) {
            if (!w.result || w.result->status != reader::ReadResult::Status::done) {
                demand_failed(layer, w.expert, w.result);
            }
            perf::count_demand_read(
                bd(), w.result->bytes, w.result->queue_ms, w.result->read_ms, w.result->during_upload);
        }
        for (const Read& j : joined) {
            if (host->failed(j.slot)) {
                cold_started = false;
                throw std::runtime_error(named(layer, j.expert) + ": its Host Cache read failed");
            }
        }
    }

    // The layer's stream slots back to free, unmapped: the chunk displaces nothing (§ 10.7).
    void end_stream() {
        if (!stream_slots.empty()) {
            host->end_stream(stream_slots);
            stream_slots.clear();
        }
    }

    // A chunk-step layer's stream counts (§ Counters): its reads are the layer's waves, all of them stream reads.
    void count_stream(const host::JobTimes& job) const {
        perf::Breakdown::StreamLayer n{
            .reads = waves.size(),
            .offline_bytes = stream_offline,
            .joins = joined.size(),
            .stall_ms = std::chrono::duration<double, std::milli>(job.starved).count()};
        if (!waves.empty()) {
            Clock::time_point first = waves.front().sent, last = waves.front().landed;
            for (const WaveSlot& w : waves) {
                n.bytes += w.result ? w.result->bytes : 0;
                first = std::min(first, w.sent);
                last = std::max(last, w.landed);
            }
            n.span_ms = std::chrono::duration<double, std::milli>(last - first).count();
        }
        perf::count_stream(bd(), n);
    }

    // The Policy's observe and the Usage Profile's count of the pending layer: host-only, so they run while the
    // write gate is open.
    void observe(const placement::LayerStep& step) {
        const perf::Scope routing(bd(), perf::Part::routing);
        if (!options.forced) {
            policy->observe(step);
        }
        profile.count(step);
    }

    // Where the Policy does not decide (a forced placement, a step that does not tick: chunk steps never admit), the
    // step's transients are released, so no later lease sees them. Checked before the Expert Cache applies anything
    // (§ 10.2, Tick order), applied after it.
    void release(placement::Decisions& d) {
        const std::span<const placement::ExpertRef> t = host->transients();
        d.release.assign(t.begin(), t.end());
        host->check(d);
    }

    // § 10.2, Tick order: Policy::tick, HostCache::check, the pins, ExpertCache::apply, the duplicate flags,
    // HostCache::apply (its prefetches and cancels to the reader), then the heat copy for the waves.
    void tick(placement::Phase phase, std::uint32_t tokens, std::uint32_t session) {
        const std::span<const placement::ExpertRef> now = host->transients();
        tick_transients.assign(now.begin(), now.end());
        const placement::Tick t{
            .phase = phase,
            .tokens = tokens,
            .results = results,
            .hints = {},
            .transients = tick_transients,
            .io = backend->io()};
        const perf::Scope routing(bd(), perf::Part::routing);
        placement::Decisions d;
        if (options.forced) {
            release(d);
        } else {
            d = policy->tick(t);
            host->check(d);
        }
        {
            const perf::Scope apply(bd(), perf::Part::promotion);
            if (!options.forced) {
                std::vector<cache::HostCopy> copies;
                const auto pins = pin_copies(d, copies);
                try {
                    the_cache().apply(d, copies);
                } catch (...) {
                    unpin_all(pins);  // apply changed nothing: no Result will come
                    throw;
                }
                for (const placement::Promotion& p : d.promote) {
                    Applied& a = promotions[p.id] = {.layer = p.layer, .expert = p.expert, .replaces = p.replaces};
                    for (const auto& [id, slot] : pins) {
                        if (id == p.id) {
                            a.pinned = slot;
                            a.copy = true;
                        }
                    }
                }
                for (const placement::Eviction& e : d.evict) {
                    host->set_hot(e.layer, e.expert, false);
                }
            }
            host->apply(d);
        }
        if (!options.forced) {
            publish_heat();
        }
        if (trace != nullptr) {
            trace->tick(t, d, session);
        }
        results.clear();
    }

    // The Host Cache's and the waves' copy of the Policy's heat (§ 10.2 decision 3); none: the copy stays.
    void publish_heat() {
        const std::span<const float> h = policy->heat();
        if (h.empty()) {
            return;
        }
        if (h.size() != heat.size()) {
            throw std::logic_error(
                "MoeStep: the Policy's heat has " + std::to_string(h.size()) + " values, not " +
                std::to_string(heat.size()));
        }
        std::copy(h.begin(), h.end(), heat.begin());
        host->set_heat(heat);
    }

    // docs/architecture.md § 8.2.6: prompt rows wait for their Session's end_prompt(); a step with decode or score
    // rows ticks once over them, as decode if any is a decode row, for the first of them's request.
    void end(const dense::Step& s) {
        close_layer();
        last.assign(timings.begin(), timings.end());
        if (sweeping()) {
            replay(s);
        }
        std::uint32_t ticked = 0, first = 0;
        bool decode = false;
        for (std::size_t i = 0; i < step_rows; ++i) {
            if (row_phase[i] == placement::Phase::prefill) {
                ++sessions[static_cast<std::size_t>(row_session[i])].prompt_rows;
            } else {
                first = ticked == 0 ? row_number[i] : first;
                ++ticked;
                decode = decode || row_phase[i] == placement::Phase::decode;
            }
        }
        if (ticked > 0) {
            tick(decode ? placement::Phase::decode : placement::Phase::score, ticked, first);
        } else {
            // A step that does not tick (a chunk, or prompt rows only) releases its transients all the same.
            const perf::Scope routing(bd(), perf::Part::routing);
            placement::Decisions d;
            release(d);
            const perf::Scope apply(bd(), perf::Part::promotion);
            host->apply(d);
        }
        const perf::Scope gate(bd(), perf::Part::promotion);
        the_cache().resume_writes();
    }

    // A sweep's records as W chunk steps' (§ 10.7, decision 24): chunk by chunk, each over its layers, observe and the
    // Usage Profile's count, then the trace's step record; the layer times on the last chunk's record, 0 elsewhere.
    void replay(const dense::Step& step) {
        for (std::size_t c = 0; c < sw.first_row.size(); ++c) {
            const auto first = static_cast<std::size_t>(sw.first_row[c]);
            const auto rows = static_cast<std::size_t>(sw.rows[c]);
            if (rows == 0) {
                continue;
            }
            for (int layer = 0; layer < dims.layers; ++layer) {
                if (sw.routed[static_cast<std::size_t>(layer)] == 0) {
                    continue;
                }
                bind_layer(layer, true);
                const placement::LayerStep s = layer_step(layer, first, rows, step);
                observe(s);
                if (trace != nullptr) {
                    const bool last_chunk = c + 1 == sw.first_row.size();
                    trace->step(s, last_chunk ? timings[layer] : placement::LayerTiming{});
                }
            }
        }
    }

    void end_prompt(int s) {
        check_session(s, "end_prompt");
        Session& x = sessions[static_cast<std::size_t>(s)];
        tick(placement::Phase::prefill, x.prompt_rows, x.number);
        x.prompt_rows = 0;
    }

    void load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done) {
        moe::CacheSeam& c = the_cache();
        c.start_initial_load(std::move(done));
        if (wait || fixed()) {
            c.wait_initial_load();
        }
        if (fixed()) {
            // Reproducible Mode: both caches' initial contents are in before the first step (the fill's Results come
            // with the first begin's commit), then the Expert Cache freezes; static decides nothing but releases.
            host->wait_fill();
            c.freeze();
        }
    }
};

MoeStep::MoeStep(
    const ModelDir& model_dir,
    const host::HostForm& form,
    host::ThreadPool& pool,
    const placement::Config& config,
    placement::UsageProfile& profile,
    placement::TraceRecorder* trace,
    const ExpertCacheConfig& cache_config,
    reader::Reader& reader,
    const placement::HostBudget& host_budget,
    const HostCacheConfig& host_config,
    MoeOptions options) :
    impl_(std::make_unique<Impl>(
        moe::make_backend(model_dir, form, pool, cache_config, reader, host_config),
        moe::make_policy(config, options),
        profile,
        trace,
        std::move(options),
        host_budget,
        config.strata.heat_scale)) {}

MoeStep::MoeStep(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

MoeStep::~MoeStep() = default;

void MoeStep::prepare(const dense::Context& ctx) {
    impl_->backend->bind(ctx.device);
    impl_->prepare(ctx.decode_rows, ctx.chunk_tokens, ctx.sweep_tokens);
}

void MoeStep::begin(const dense::Step& step) { impl_->begin(step); }
void MoeStep::route(const dense::MoeInput& in) { impl_->route(in); }
void MoeStep::hot(const dense::MoeDeviceInput& in) { impl_->hot_phase(in); }
void MoeStep::cold(const dense::MoeInput& in) { impl_->cold_phase(in); }
void MoeStep::cold_sum(const dense::MoeInput& in) { impl_->cold_sum(in); }

void MoeStep::combine(const dense::MoeDeviceInput& in, ttnn::Tensor& out) {
    impl_->work->combine(static_cast<int>(in.x_fp8.logical_shape()[-2]), in.chunk, out);
}

void MoeStep::end(const dense::Step& step) { impl_->end(step); }
void MoeStep::end_prompt(int session) { impl_->end_prompt(session); }

void MoeStep::reset(int session) {
    check_session(session, "reset");
    impl_->reset_session(session);
}

void MoeStep::load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done) {
    impl_->load_initial_experts(wait, std::move(done));
}

ExpertCache& MoeStep::cache() {
    ExpertCache* real = impl_->cache ? impl_->cache->real() : nullptr;
    if (real == nullptr) {
        throw std::logic_error("MoeStep: no ExpertCache (before prepare(), or over fakes)");
    }
    return *real;
}

MoeCounters MoeStep::counters() const { return impl_->counters; }

MoeCounters MoeStep::counters(int session) const {
    check_session(session, "counters");
    return impl_->sessions[static_cast<std::size_t>(session)].counters;
}

std::span<const placement::LayerTiming> MoeStep::last_step() const { return impl_->last; }

namespace moe::detail {

std::unique_ptr<MoeStep> Access::make(
    std::unique_ptr<Backend> backend,
    std::unique_ptr<placement::Policy> policy,
    placement::UsageProfile& profile,
    placement::TraceRecorder* trace,
    MoeOptions options,
    const placement::HostBudget& host_budget,
    double heat_scale) {
    return std::unique_ptr<MoeStep>(new MoeStep(std::make_unique<MoeStep::Impl>(
        std::move(backend), std::move(policy), profile, trace, std::move(options), host_budget, heat_scale)));
}

void Access::prepare(MoeStep& step, int decode_rows, int chunk_tokens, int sweep_tokens) {
    step.impl_->prepare(decode_rows, chunk_tokens, sweep_tokens > 0 ? sweep_tokens : chunk_tokens);
}

void Access::set_skip_hook(MoeStep& step, SkipHook hook) { step.impl_->skip_observer = std::move(hook); }

}  // namespace moe::detail

}  // namespace ttiom
