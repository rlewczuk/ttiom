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

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace ttiom::host::detail {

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
