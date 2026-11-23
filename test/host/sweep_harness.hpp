// SPDX-License-Identifier: Apache-2.0

#pragma once

// The hostform and mxfp4 suites' Offline Experts: Host Cache slots, arrivals and the fake Reader behind WaveReads,
// over any form's records.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "record_fixture.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"

namespace ttiom::test::host {

// The records of one layer: expert e's record and their size.
struct RecordSource {
    std::size_t bytes = 0;
    std::function<const std::byte*(int expert)> record;
};

// Host Cache slots of the Offline Experts: one 4 KiB-aligned buffer per expert, poisoned with 0xFF (NaN scales) until
// its record is copied in, and their landed marks.
class Slots {
public:
    Slots(RecordSource source, int n) :
        source_(std::move(source)), marks_(std::make_unique<std::atomic<bool>[]>(static_cast<std::size_t>(n))) {
        for (int e = 0; e < n; ++e) {
            slot_.push_back(std::make_unique<AlignedBytes>(source_.bytes));
            marks_[static_cast<std::size_t>(e)].store(false);
        }
    }
    std::byte* slot(int s) { return slot_[static_cast<std::size_t>(s)]->data(); }
    std::atomic<bool>& mark(int s) { return marks_[static_cast<std::size_t>(s)]; }
    void poison(int s) {
        std::memset(slot(s), 0xFF, source_.bytes);
        mark(s).store(false);
    }
    // The expert's record into slot s, then its mark (release).
    void land(int s, int expert) {
        std::memcpy(slot(s), source_.record(expert), source_.bytes);
        mark(s).store(true, std::memory_order_release);
    }

private:
    RecordSource source_;
    std::vector<std::unique_ptr<AlignedBytes>> slot_;
    std::unique_ptr<std::atomic<bool>[]> marks_;
};

// The picks of the experts in offline read from their own slot (slot e for expert e, poisoned) with its mark; the
// rest resident.
inline std::vector<ttiom::host::ColdPick> split_picks(
    const std::vector<ttiom::host::ColdPick>& resident, Slots& slots, const std::vector<int>& offline) {
    auto picks = resident;
    for (const int e : offline) {
        slots.poison(e);
    }
    for (auto& p : picks) {
        if (std::find(offline.begin(), offline.end(), p.expert) != offline.end()) {
            p.record = slots.slot(p.expert);
            p.landed = &slots.mark(p.expert);
        }
    }
    return picks;
}

// A thread that, once go is set, lands the experts of order into their slots, 0-200 µs apart.
inline std::thread arrive(Slots& slots, std::vector<int> order, std::uint64_t seed, const std::atomic<bool>& go) {
    return std::thread([&slots, order = std::move(order), seed, &go] {
        Rng rng(seed);
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (const int e : order) {
            std::this_thread::sleep_for(std::chrono::microseconds(rng.below(201)));
            slots.land(e, e);
        }
    });
}

// The fake Reader behind WaveReads::submit: it records *mark at each call, hands the read to its thread through a
// fixed array (no allocation, never blocks), and the thread lands read.expert into slot read.token.
class FakeReader {
public:
    static constexpr int kMax = 8;
    explicit FakeReader(Slots& slots) : slots_(slots), thread_([this] { serve(); }) {}
    ~FakeReader() {
        stop_.store(true);
        thread_.join();
    }
    FakeReader(const FakeReader&) = delete;
    FakeReader& operator=(const FakeReader&) = delete;

    ttiom::host::WaveReads hook(std::span<const ttiom::host::WaveRead> reads) {
        return {reads, &FakeReader::submit, this};
    }
    int calls() const { return n_.load(); }
    bool mark_at_call(int i) const { return mark_at_call_[static_cast<std::size_t>(i)]; }
    std::chrono::steady_clock::time_point at_call(int i) const { return at_call_[static_cast<std::size_t>(i)]; }
    void reset() {
        for (int i = 0; i < n_.load(); ++i) {
            queue_[static_cast<std::size_t>(i)].store(nullptr);
        }
        served_.store(0);
        n_.store(0);
    }

private:
    static void submit(void* ctx, const ttiom::host::WaveRead& read) {
        auto& r = *static_cast<FakeReader*>(ctx);
        const int i = r.n_.fetch_add(1);
        if (i < kMax) {
            r.mark_at_call_[static_cast<std::size_t>(i)] = read.mark->load();
            r.at_call_[static_cast<std::size_t>(i)] = std::chrono::steady_clock::now();
            r.queue_[static_cast<std::size_t>(i)].store(&read, std::memory_order_release);
        }
    }
    void serve() {
        while (!stop_.load()) {
            const int i = served_.load();
            const ttiom::host::WaveRead* read =
                i < kMax ? queue_[static_cast<std::size_t>(i)].load(std::memory_order_acquire) : nullptr;
            if (read == nullptr) {
                std::this_thread::yield();
                continue;
            }
            served_.store(i + 1);
            slots_.land(static_cast<int>(read->token), read->expert);
        }
    }

    Slots& slots_;
    std::array<std::atomic<const ttiom::host::WaveRead*>, kMax> queue_{};
    std::array<bool, kMax> mark_at_call_{};
    std::array<std::chrono::steady_clock::time_point, kMax> at_call_{};
    std::atomic<int> n_{0};
    std::atomic<int> served_{0};  // reset only while no job runs
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace ttiom::test::host
