// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "ttiom/host/thread_pool.hpp"

namespace ttiom {
class IstaGguf;
}

namespace ttiom::host {

struct ColdPick {
    std::int32_t row;        // row of x
    std::int32_t expert;     // 0..383
    float weight;            // the gate weight as the router outputs it (normalized, × 1.5)
    std::int32_t group = 0;  // the row's session: compared for equality only; ≥ 0
};

namespace detail {
struct ExpertSource;  // src/host/expert_weights.hpp, for tests
}

// The Cold Expert FFN on the CPU, from the Host Variants: for each pick, model.py's
// Expert.forward with Q8_K activations (ggml's IQ kernels), summed per row in
// ascending expert ID. Results are identical bit for bit at any pool size. Every row takes
// the vec_dots (no expert reaches kernels.hpp's tiled_min_rows), so a row's y is the same
// bits whatever the other rows and their groups (Sessions); the constructor refuses a
// max_rows that would reach the threshold.
class ColdExpertFfn {
public:
    // max_rows: the most rows one run() takes; at most max_rows × expert_used_count
    // picks. Scratch is allocated here, never in run(). Throws std::runtime_error if
    // the CPU lacks a required instruction set (AVX2, FMA, F16C, AVX-512
    // F/BW/DQ/VL/VNNI), and std::invalid_argument for weights that are not mapped
    // (MapMode::none), of another type or shape, a missing deepseek41.swiglu_clamp_exp,
    // max_rows < 1, max_rows ≥ the tiled threshold (kernels.hpp tiled_min_rows), or
    // max_rows × expert_used_count over INT_MAX.
    ColdExpertFfn(const IstaGguf& weights, ThreadPool& pool, int max_rows);
    ColdExpertFfn(const detail::ExpertSource& source, ThreadPool& pool, int max_rows);
    ~ColdExpertFfn();  // waits for a run in flight
    ColdExpertFfn(const ColdExpertFfn&) = delete;
    ColdExpertFfn& operator=(const ColdExpertFfn&) = delete;

    // x: n_rows × 5120 fp32, row-major: the layer's MoE input.
    // picks: this layer's Cold Experts, in any order; each (row, expert) pair at most once, and
    // every pick of a row in the same group.
    // y: n_rows × 5120 fp32, overwritten; rows without picks are 0.
    // Throws std::invalid_argument, before writing y, on a layer out of range,
    // n_rows outside [0, max_rows], too many picks, a row or expert out of range, a
    // duplicate (row, expert) pair, a negative group, a row with picks of two groups, or
    // x or y shorter than n_rows × 5120. Allocates nothing.
    void run(int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks, std::span<float> y);
    // run() in two halves, as one pool job: start validates and sorts the picks on the caller (throwing as run()
    // does, before y is written) and returns; wait returns once y is complete (at once without a run of this FFN in
    // flight). x, picks and y must stay valid and untouched until wait returns. start while a run is in flight
    // throws std::logic_error; a start without picks writes y's zeros itself. The bits equal run()'s.
    // spin_us: ThreadPool::start's.
    void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us = -1);
    JobTimes wait();
    // The last run's start call, its first task and its last task's end (all equal without picks).
    JobTimes last_run() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::host
