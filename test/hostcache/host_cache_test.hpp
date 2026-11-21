// SPDX-License-Identifier: Apache-2.0

// The Host Cache tests' fixture: a small budget (by default 3 layers × 8 experts, layer L's records in class L of 4,
// 8 and 12 KiB slots) and a fake HostReads that records every call and completes reads by hand, from any thread, or
// from its own threads after seeded random delays.

#pragma once

#include <doctest/doctest.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::test::hostcache {

using placement::ExpertRef;
using reader::ReadRequest;
using reader::ReadResult;
using reader::Ticket;
using State = HostCache::State;

constexpr std::uint16_t kLayers = 3, kExperts = 8;

// The byte a done read writes everywhere into its destination: one per record offset.
inline std::byte pattern(std::uint64_t offset) { return static_cast<std::byte>(offset / 4096 * 7 + 1); }

class FakeReads final : public HostReads {
public:
    struct Submitted {
        Ticket ticket;
        FileRange range;
        std::span<std::byte> dst;
        reader::Priority priority;
        reader::ByteClass cls;
        std::vector<int> cpus;  // the submitting thread's affinity mask
    };

    FakeReads() = default;
    FakeReads(const FakeReads&) = delete;
    FakeReads& operator=(const FakeReads&) = delete;
    ~FakeReads() override { stop_completer(); }

    Ticket submit(ReadRequest q) override {
        std::unique_lock lock(m_);
        if (refuse_ > 0) {
            --refuse_;
            throw std::invalid_argument("reader submit: range past the file end");  // as reader::Reader refuses
        }
        const Ticket t = next_++;
        submitted_.push_back({t, q.range, q.dst, q.priority, q.cls, affinity()});
        const auto due = std::chrono::steady_clock::now() + delay();
        open_.push_back({t, std::move(q.done), due, q.cls == reader::ByteClass::fill});
        if (q.cls == reader::ByteClass::fill) {
            max_fill_open_ = std::max(max_fill_open_, ++fill_open_);
        }
        cv_.notify_all();
        if (held_ != nullptr && q.dst.data() == held_) {
            entered_ = true;
            cv_.notify_all();
            cv_.wait(lock, [this] { return held_ == nullptr; });  // m_ is released while it blocks
        }
        return t;
    }
    void raise(Ticket t, reader::Priority p) override {
        const std::lock_guard lock(m_);
        raised_.emplace_back(t, p);
    }
    bool cancel(Ticket t) override {
        const std::lock_guard lock(m_);
        cancelled_.push_back(t);
        return true;
    }
    int lanes(reader::Pack) const override { return lanes_.load(); }
    void set_lanes(int n) { lanes_ = n; }

    // Runs ticket t's done once; a done read first writes the pattern of its record into dst.
    void complete(
        Ticket t,
        ReadResult::Status status = ReadResult::Status::done,
        std::uint64_t bytes = 0,
        double queue_ms = 0.5,
        double read_ms = 1.5) {
        REQUIRE(try_complete(t, status, bytes, queue_ms, read_ms));
    }
    // complete, false if t is not open (any thread).
    bool try_complete(
        Ticket t,
        ReadResult::Status status = ReadResult::Status::done,
        std::uint64_t bytes = 0,
        double queue_ms = 0.5,
        double read_ms = 1.5) {
        std::function<void(const ReadResult&)> done;
        Submitted s{};
        {
            const std::lock_guard lock(m_);
            auto it = std::find_if(open_.begin(), open_.end(), [t](const Open& o) { return o.ticket == t; });
            if (it == open_.end()) {
                return false;
            }
            done = take(it);
            s = *std::find_if(submitted_.begin(), submitted_.end(), [t](const auto& x) { return x.ticket == t; });
        }
        run(s, done, status, bytes, queue_ms, read_ms);
        return true;
    }
    // The next n submits throw std::invalid_argument and record nothing.
    void refuse(int n = 1) {
        const std::lock_guard lock(m_);
        refuse_ = n;
    }
    // A wave read the job would submit: kept to complete by hand like the others.
    Ticket add(ReadRequest q) { return submit(std::move(q)); }

    // A submit into dst records the read, then blocks until release(); wait_held() returns once one has entered.
    void hold(std::byte* dst) {
        const std::lock_guard lock(m_);
        held_ = dst;
        entered_ = false;
    }
    void wait_held() {
        std::unique_lock lock(m_);
        cv_.wait(lock, [this] { return entered_; });
    }
    void release() {
        const std::lock_guard lock(m_);
        held_ = nullptr;
        cv_.notify_all();
    }
    void wait_submitted(std::size_t n) {
        std::unique_lock lock(m_);
        cv_.wait(lock, [this, n] { return submitted_.size() >= n; });
    }
    std::size_t max_fill_open() const {
        const std::lock_guard lock(m_);
        return max_fill_open_;
    }

    // Two threads complete every open read done once its delay is over: u³ ms, u uniform in [0, 1), seeded.
    void start_completer(std::uint32_t seed) {
        {
            const std::lock_guard lock(m_);
            rng_.seed(seed);
            delays_ = true;
            for (Open& o : open_) {
                o.due = std::chrono::steady_clock::now() + delay();
            }
        }
        stop_ = false;
        for (int i = 0; i < 2; ++i) {
            completers_.emplace_back([this] { complete_due(); });
        }
    }
    void stop_completer() {
        {
            const std::lock_guard lock(m_);
            stop_ = true;
            delays_ = false;
            cv_.notify_all();
        }
        for (std::thread& t : completers_) {
            t.join();
        }
        completers_.clear();
    }

    std::vector<Submitted> submitted() const {
        const std::lock_guard lock(m_);
        return submitted_;
    }
    std::vector<std::pair<Ticket, reader::Priority>> raised() const {
        const std::lock_guard lock(m_);
        return raised_;
    }
    std::vector<Ticket> cancelled() const {
        const std::lock_guard lock(m_);
        return cancelled_;
    }
    Ticket last() const {
        const std::lock_guard lock(m_);
        REQUIRE(!submitted_.empty());
        return submitted_.back().ticket;
    }
    std::size_t open() const {
        const std::lock_guard lock(m_);
        return open_.size();
    }
    // Completes every open read as cancelled, as a Reader's cancel or destructor would.
    void settle() {
        for (;;) {
            Ticket t = 0;
            {
                const std::lock_guard lock(m_);
                if (open_.empty()) {
                    return;
                }
                t = open_.front().ticket;
            }
            try_complete(t, ReadResult::Status::cancelled);
        }
    }

private:
    struct Open {
        Ticket ticket;
        std::function<void(const ReadResult&)> done;
        std::chrono::steady_clock::time_point due;
        bool fill;
    };

    static std::vector<int> affinity() {
        cpu_set_t set;
        CPU_ZERO(&set);
        std::vector<int> cpus;
        if (pthread_getaffinity_np(pthread_self(), sizeof set, &set) == 0) {
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &set)) {
                    cpus.push_back(c);
                }
            }
        }
        return cpus;
    }
    // Under m_.
    std::chrono::steady_clock::duration delay() {
        if (!delays_) {
            return {};
        }
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(u * u * u));
    }
    std::function<void(const ReadResult&)> take(std::vector<Open>::iterator it) {
        std::function<void(const ReadResult&)> done = std::move(it->done);
        fill_open_ -= it->fill ? 1 : 0;
        open_.erase(it);
        return done;
    }
    static void run(
        const Submitted& s,
        const std::function<void(const ReadResult&)>& done,
        ReadResult::Status status,
        std::uint64_t bytes,
        double queue_ms,
        double read_ms) {
        if (status == ReadResult::Status::done) {
            std::fill(s.dst.begin(), s.dst.end(), pattern(s.range.offset));
        }
        done({s.ticket, status, bytes != 0 ? bytes : s.range.size, queue_ms, read_ms});
    }
    void complete_due() {
        std::unique_lock lock(m_);
        while (!stop_) {
            auto it = std::min_element(
                open_.begin(), open_.end(), [](const Open& a, const Open& b) { return a.due < b.due; });
            if (it == open_.end()) {
                cv_.wait(lock);
                continue;
            }
            if (it->due > std::chrono::steady_clock::now()) {
                const auto due = it->due;  // a copy: a submit can reallocate open_ while this waits
                cv_.wait_until(lock, due);
                continue;
            }
            const Ticket t = it->ticket;
            std::function<void(const ReadResult&)> done = take(it);
            const Submitted s =
                *std::find_if(submitted_.begin(), submitted_.end(), [t](const auto& x) { return x.ticket == t; });
            lock.unlock();
            run(s, done, ReadResult::Status::done, 0, 0.5, 1.5);
            lock.lock();
        }
    }

    mutable std::mutex m_;
    std::condition_variable cv_;
    Ticket next_ = 1;
    int refuse_ = 0;
    std::atomic<int> lanes_{1};
    std::byte* held_ = nullptr;
    bool entered_ = false;
    std::size_t fill_open_ = 0, max_fill_open_ = 0;
    std::mt19937 rng_;
    bool delays_ = false, stop_ = false;
    std::vector<std::thread> completers_;
    std::vector<Submitted> submitted_;
    std::vector<Open> open_;
    std::vector<std::pair<Ticket, reader::Priority>> raised_;
    std::vector<Ticket> cancelled_;
};

// Class c: (c + 1) · 4 KiB slots; layer L's records are class min(L, last class), record bytes slot − 96, at
// consecutive 12 KiB.
// The slot of find() or lease() that must be there. clang-tidy does not model REQUIRE: its NOLINT is here, once.
inline HostSlot must(const std::optional<HostSlot>& s) {
    REQUIRE(s);
    return *s;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

inline placement::HostBudget budget(
    std::vector<std::uint32_t> slots,
    std::vector<std::uint32_t> floors,
    std::uint16_t layers = kLayers,
    std::uint16_t experts = kExperts) {
    placement::HostBudget b;
    for (std::size_t c = 0; c < slots.size(); ++c) {
        b.classes.push_back({(c + 1) * 4096, slots[c], floors[c]});
    }
    for (std::uint32_t e = 0; e < std::uint32_t{layers} * experts; ++e) {
        b.record_class.push_back(static_cast<std::uint8_t>(std::min<std::size_t>(e / experts, slots.size() - 1)));
    }
    return b;
}

inline std::vector<FileRange> records(const placement::HostBudget& b) {
    std::vector<FileRange> r;
    r.reserve(b.record_class.size());
    for (std::uint32_t e = 0; e < b.record_class.size(); ++e) {
        r.push_back(
            {static_cast<std::uint32_t>(reader::Pack::host),
             std::uint64_t{e} * 12288,
             b.classes[b.record_class[e]].slot_bytes - 96});
    }
    return r;
}

struct Warning {
    std::string code, message;
};

struct Fixture {
    explicit Fixture(
        std::vector<std::uint32_t> slots = {6, 4, 4},
        std::vector<std::uint32_t> floors = {1, 1, 1},
        bool lock = false,
        std::uint16_t layers = kLayers,
        std::uint16_t experts = kExperts,
        std::vector<int> fill_cpus = {}) :
        b(budget(std::move(slots), std::move(floors), layers, experts)), recs(records(b)) {
        HostCacheConfig cfg;
        cfg.layers = layers;
        cfg.experts = experts;
        cfg.lock = lock;
        cfg.fill_cpus = std::move(fill_cpus);
        cfg.warn = [this](std::string_view code, std::string_view message) {
            warnings.push_back({std::string(code), std::string(message)});
        };
        cache = std::make_unique<HostCache>(b, recs, reads, cfg);
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        // The cache's destructor waits for every done, and a fill can still submit while it runs.
        reads.release();
        std::atomic<bool> gone{false};
        std::thread settler([this, &gone] {
            while (!gone.load()) {
                reads.settle();
                std::this_thread::yield();
            }
        });
        cache.reset();
        gone = true;
        settler.join();
    }
    placement::HostBudget b;
    std::vector<FileRange> recs;
    std::vector<Warning> warnings;
    FakeReads reads;  // outlives the cache
    std::unique_ptr<HostCache> cache;

    HostCache& c() { return *cache; }
    // Leases and lands (layer, expert) as a demand read; returns its slot.
    HostSlot leased(int layer, int expert) {
        const HostSlot s = must(cache->lease(layer, expert));
        cache->demand(s);
        reads.complete(reads.last());
        return s;
    }
};

inline ExpertRef ref(int layer, int expert) {
    return {static_cast<std::uint16_t>(layer), static_cast<placement::Expert>(expert)};
}

// Every find, state, flags and transients() of the cache, to compare before and after a refused call.
struct Snapshot {
    std::vector<std::optional<std::pair<std::uint8_t, std::uint32_t>>> found;
    std::vector<State> states;
    std::vector<std::uint8_t> flags;
    std::vector<ExpertRef> transients;
    bool operator==(const Snapshot&) const = default;
};

inline Snapshot snapshot(Fixture& f) {
    Snapshot s;
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const auto h = f.c().find(l, e);
            s.found.push_back(h ? std::optional(std::pair(h->cls, h->index)) : std::nullopt);
        }
    }
    for (std::size_t c = 0; c < f.b.classes.size(); ++c) {
        for (std::uint32_t i = 0; i < f.b.classes[c].slots; ++i) {
            const HostSlot h{static_cast<std::uint8_t>(c), i, nullptr};
            s.states.push_back(f.c().state(h));
            s.flags.push_back(f.c().flags(h));
        }
    }
    const auto t = f.c().transients();
    s.transients.assign(t.begin(), t.end());
    return s;
}

}  // namespace ttiom::test::hostcache
