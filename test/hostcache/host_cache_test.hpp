// SPDX-License-Identifier: Apache-2.0

// The Host Cache tests' fixture: a small budget (3 layers × 8 experts, layer L's records in class L of 4, 8 and
// 12 KiB slots) and a fake HostReads that records every call and completes reads by hand, from any thread.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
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
    };

    Ticket submit(ReadRequest q) override {
        const std::lock_guard lock(m_);
        if (refuse_ > 0) {
            --refuse_;
            throw std::invalid_argument("reader submit: range past the file end");  // as reader::Reader refuses
        }
        const Ticket t = next_++;
        submitted_.push_back({t, q.range, q.dst, q.priority, q.cls});
        done_.emplace_back(t, std::move(q.done));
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
    int lanes(reader::Pack) const override { return 1; }

    // Runs ticket t's done once; a done read first writes the pattern of its record into dst.
    void complete(
        Ticket t,
        ReadResult::Status status = ReadResult::Status::done,
        std::uint64_t bytes = 0,
        double queue_ms = 0.5,
        double read_ms = 1.5) {
        std::function<void(const ReadResult&)> done;
        Submitted s{};
        {
            const std::lock_guard lock(m_);
            auto it = std::find_if(done_.begin(), done_.end(), [t](const auto& d) { return d.first == t; });
            REQUIRE(it != done_.end());
            done = std::move(it->second);
            done_.erase(it);
            s = *std::find_if(submitted_.begin(), submitted_.end(), [t](const auto& x) { return x.ticket == t; });
        }
        if (status == ReadResult::Status::done) {
            std::fill(s.dst.begin(), s.dst.end(), pattern(s.range.offset));
        }
        done({t, status, bytes != 0 ? bytes : s.range.size, queue_ms, read_ms});
    }
    // The next n submits throw std::invalid_argument and record nothing.
    void refuse(int n = 1) {
        const std::lock_guard lock(m_);
        refuse_ = n;
    }
    // A wave read the job would submit: kept to complete by hand like the others.
    Ticket add(ReadRequest q) { return submit(std::move(q)); }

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
        return done_.size();
    }
    // Completes every open read as cancelled, as a Reader's cancel or destructor would.
    void settle() {
        for (;;) {
            Ticket t = 0;
            {
                const std::lock_guard lock(m_);
                if (done_.empty()) {
                    return;
                }
                t = done_.front().first;
            }
            complete(t, ReadResult::Status::cancelled);
        }
    }

private:
    mutable std::mutex m_;
    Ticket next_ = 1;
    int refuse_ = 0;
    std::vector<Submitted> submitted_;
    std::vector<std::pair<Ticket, std::function<void(const ReadResult&)>>> done_;
    std::vector<std::pair<Ticket, reader::Priority>> raised_;
    std::vector<Ticket> cancelled_;
};

// Class c: (c + 1) · 4 KiB slots; layer L's records are class L, record bytes slot − 96, at consecutive 12 KiB.
inline placement::HostBudget budget(std::vector<std::uint32_t> slots, std::vector<std::uint32_t> floors) {
    placement::HostBudget b;
    for (std::size_t c = 0; c < slots.size(); ++c) {
        b.classes.push_back({(c + 1) * 4096, slots[c], floors[c]});
    }
    for (std::uint32_t e = 0; e < kLayers * kExperts; ++e) {
        b.record_class.push_back(static_cast<std::uint8_t>(std::min<std::size_t>(e / kExperts, slots.size() - 1)));
    }
    return b;
}

inline std::vector<FileRange> records(const placement::HostBudget& b) {
    std::vector<FileRange> r;
    for (std::uint32_t e = 0; e < kLayers * kExperts; ++e) {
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
        bool lock = false) :
        b(budget(std::move(slots), std::move(floors))), recs(records(b)) {
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.lock = lock;
        cfg.warn = [this](std::string_view code, std::string_view message) {
            warnings.push_back({std::string(code), std::string(message)});
        };
        cache = std::make_unique<HostCache>(b, recs, reads, cfg);
    }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;
    ~Fixture() {
        reads.settle();  // the cache's destructor waits for every done
        cache.reset();
    }
    placement::HostBudget b;
    std::vector<FileRange> recs;
    std::vector<Warning> warnings;
    FakeReads reads;  // outlives the cache
    std::unique_ptr<HostCache> cache;

    HostCache& c() { return *cache; }
    // Leases and lands (layer, expert) as a demand read; returns its slot.
    HostSlot leased(int layer, int expert) {
        auto s = cache->lease(layer, expert);
        REQUIRE(s);
        cache->demand(*s);
        reads.complete(reads.last());
        return *s;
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
