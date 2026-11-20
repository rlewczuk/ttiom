// SPDX-License-Identifier: Apache-2.0

#pragma once

// The ordered sweep (docs/architecture.md § 10.5, decision 12), form-independent: one pool job of a prologue phase and
// pool.size() claim loops over the form's units, gate + up per (active expert, unit) and down per (active expert,
// block). Gate + up of an active expert a waits for its landed mark (and, for a wave's expert, the wave's submit);
// down (a, c) for gate + up of a and down (a − 1, c). So every block adds the experts in ascending id, whatever the
// arrival order. A worker claims only claimable units and spins (pause) when none is, so nothing waits behind a
// missing record but the units that need it.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace ttiom::host::detail {

// 64-byte aligned, zeroed scratch, from aligned operator new (so allocation counters see it).
class Scratch {
public:
    Scratch() = default;
    explicit Scratch(std::size_t bytes);
    Scratch(Scratch&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Scratch& operator=(Scratch&& o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch();

    template <class T>
    T* as() const {
        return static_cast<T*>(p_);
    }

private:
    void* p_ = nullptr;
};

// The form's units. Each function must not throw; a and the units of one expert are claimed once each.
struct SweepUnits {
    int gate_up_units = 0;                  // per active expert
    int down_blocks = 0;                    // per active expert: the output blocks
    ThreadPool::TaskFn prologue = nullptr;  // (ctx, task, worker): before any unit
    void (*gate_up)(void* ctx, int a, int unit, int worker) = nullptr;
    void (*down)(void* ctx, int a, int block, int worker) = nullptr;  // a == 0: the block's first, it zeroes y first
    void* ctx = nullptr;
};

// One wave read, by active index: after_a < expert_a.
struct SweepWave {
    int after_a;
    int expert_a;
    const WaveRead* read;
};

struct SweepJob {
    std::size_t prologue_tasks = 0;
    int n_active = 0;
    std::span<const std::atomic<bool>* const> landed;  // n_active entries; null: resident
    std::span<const SweepWave> waves;                  // validated by the caller: each after_a and expert_a once
    WaveReads hook;                                    // submit and ctx
    int spin_us = -1;
};

// A job's picks, validated and counting-sorted by (expert, row) into slots, with each expert's record and landed, the
// active experts (those with picks, ascending) and the wave reads by active index. Form-independent; allocates all of
// its arrays in the constructor, nothing after. Refusals are std::invalid_argument("<who>: ...").
class PickTable {
public:
    PickTable(std::string who, int max_rows, int max_picks, int max_experts);

    // Validates layer (of n_layers), n_rows, x and y (n_rows × hidden values) and the picks, then sorts them. Returns
    // the number of picks.
    int prepare(
        int layer,
        int n_layers,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int hidden);
    // Checks waves against the prepared picks and fills waves() by active index. Returns their number.
    int prepare_waves(const WaveReads& waves);

    [[noreturn]] void invalid(const std::string& what) const;

    int max_rows() const { return max_rows_; }
    int max_picks() const { return max_picks_; }
    int max_experts() const { return max_experts_; }
    std::size_t bytes() const { return bytes_; }  // of its arrays, as allocated (64-B rounded)
    static std::size_t bytes_for(int max_rows, int max_picks, int max_experts);
    // max(max_rows, 1) × max(expert_used_count, 1); throws std::invalid_argument("<who>: ...") past int.
    static int max_picks_for(const std::string& who, int max_rows, int expert_used_count);

    // The prepared job.
    int n_active() const { return n_active_; }
    const int* exp_start() const { return exp_start_.as<int>(); }  // max_experts + 1: slot ranges per expert
    const int* active() const { return active_.as<int>(); }        // n_active: the experts with picks
    const std::int32_t* slot_row() const { return slot_row_.as<std::int32_t>(); }
    const float* slot_weight() const { return slot_weight_.as<float>(); }
    const std::byte* record(int expert) const { return exp_record_.as<const std::byte*>()[expert]; }
    std::span<const std::atomic<bool>* const> active_landed() const {
        return {active_landed_.as<const std::atomic<bool>*>(), static_cast<std::size_t>(n_active_)};
    }
    std::span<const SweepWave> waves(int n) const { return {waves_.as<SweepWave>(), static_cast<std::size_t>(n)}; }

private:
    std::string who_;
    int max_rows_;
    int max_picks_;
    int max_experts_;
    int n_active_ = 0;
    std::size_t bytes_ = 0;
    Scratch row_start_;      // int, max_rows + 1
    Scratch row_group_;      // int32, max_rows: each row's group, −1 before its first pick
    Scratch by_row_;         // int, max_picks: pick indices sorted by row
    Scratch exp_start_;      // int, max_experts + 1
    Scratch exp_fill_;       // int, max_experts
    Scratch exp_record_;     // const std::byte*, max_experts
    Scratch exp_landed_;     // const std::atomic<bool>*, max_experts
    Scratch exp_active_;     // int, max_experts: the expert's active index, −1 without picks
    Scratch exp_wave_;       // uint8, max_experts: prepare_waves' marks
    Scratch active_;         // int, max_experts: experts with picks, ascending
    Scratch active_landed_;  // const std::atomic<bool>*, max_experts
    Scratch waves_;          // SweepWave, max_experts
    Scratch slot_row_;       // int32, max_picks: picks sorted by (expert, row)
    Scratch slot_weight_;    // float, max_picks
};

class Sweep {
public:
    // max_active: the most active experts a job has. Allocates all of its state here.
    Sweep(ThreadPool& pool, const SweepUnits& units, int max_active);
    ~Sweep();  // waits for a job in flight
    Sweep(const Sweep&) = delete;
    Sweep& operator=(const Sweep&) = delete;

    // n_active ≥ 1. Allocates nothing.
    void start(const SweepJob& job);
    // Returns the job's times (resident_done = done without marks); at once with no job in flight.
    JobTimes wait();
    bool in_flight() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom::host::detail
