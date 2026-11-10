// SPDX-License-Identifier: Apache-2.0

// DENSE's MoE hook (002-ENGINE/MOE): the Hot/Cold split of each layer's picks, the Hot Experts on the device, the
// Cold Experts on the CPU, their combine, and the Expert Cache's allocation, commits and swap ticks
// (docs/architecture.md §§ 1.5, 2, 3.4, 3.6, 4.3).

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom {

namespace moe::detail {
struct Access;  // src/moe/testing.hpp
}

struct MoeOptions {
    bool reproducible = false;                   // StaticPolicy, a blocking initial load, then freeze()
    bool overlap = true;                         // false: cold waits for the device first and measures device_ms
    int decode_spin_us = 10'000;                 // host.decode_spin_us: the pool's spin after decode/score jobs
    std::optional<placement::Placement> forced;  // instead of Policy::initial(); runs as Reproducible Mode
    perf::Breakdown* breakdown = nullptr;        // the host phases time and count into it; outlives the step
};

struct MoeCounters {  // since construction; ENGINE takes deltas
    std::uint64_t routed_picks = 0, hot_picks = 0;
};

// All members on the Step Thread.
class MoeStep final : public dense::MoeHook {
public:
    // All references outlive it. The ModelDir is opened with mapped Host Variants.
    MoeStep(
        const ModelDir&,
        host::ThreadPool&,
        const placement::Config&,
        placement::UsageProfile&,
        placement::TraceRecorder*,
        const ExpertCacheConfig&,
        MoeOptions);
    ~MoeStep() override;
    MoeStep(const MoeStep&) = delete;
    MoeStep& operator=(const MoeStep&) = delete;

    void prepare(const dense::Context&) override;
    void begin(const dense::Step&) override;
    void route(const dense::MoeInput&) override;
    void hot(const dense::MoeDeviceInput&) override;
    void cold(const dense::MoeInput&) override;
    void combine(const dense::MoeDeviceInput&, ttnn::Tensor& out) override;
    void end(const dense::Step&) override;
    void end_prompt();  // after a prompt's last prefill chunk: the swap tick of the prompt
    void load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done = {});
    ExpertCache& cache();  // after prepare(); std::logic_error before, and on the fakes
    MoeCounters counters() const;
    std::span<const placement::LayerTiming> last_step() const;  // 40 entries, of the last step that reached end()

private:
    struct Impl;
    explicit MoeStep(std::unique_ptr<Impl>);
    friend struct moe::detail::Access;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom
