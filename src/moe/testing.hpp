// SPDX-License-Identifier: Apache-2.0

// MoeStep over the seams of src/moe/seams.hpp, for its host tests (test/moe).

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>

#include "moe/seams.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/moe/moe_step.hpp"

namespace ttiom::moe {

// The public constructor's Policy: StaticPolicy(config.strata) with reproducible or forced, else
// placement::make_policy(config).
std::unique_ptr<placement::Policy> make_policy(const placement::Config&, const MoeOptions&);

namespace detail {
struct Access {
    static std::unique_ptr<MoeStep> make(
        std::unique_ptr<Backend>,
        std::unique_ptr<placement::Policy>,
        placement::UsageProfile&,
        placement::TraceRecorder*,
        MoeOptions,
        const placement::HostBudget&,
        double heat_scale);
    static void prepare(MoeStep&, int decode_rows, int chunk_tokens, int sweep_tokens = 0);  // 0: chunk_tokens
    // A test's observer, called inside route's skip hook (after the split, before any lease or read) with the layer's
    // input, its picks' tiers (it may set a pick to skipped) and per pick 1 where the record is not in RAM yet.
    using SkipHook =
        std::function<void(const dense::MoeInput&, std::span<placement::Tier>, std::span<const std::uint8_t>)>;
    static void set_skip_hook(MoeStep&, SkipHook);
};
}  // namespace detail

namespace testing {
// A MoeStep over a Backend and Policy of the test's; the Host Cache's heat at StrataConfig's default scale.
inline std::unique_ptr<MoeStep> make(
    std::unique_ptr<Backend> backend,
    std::unique_ptr<placement::Policy> policy,
    placement::UsageProfile& profile,
    placement::TraceRecorder* trace,
    MoeOptions options,
    const placement::HostBudget& host_budget = {}) {
    return detail::Access::make(
        std::move(backend),
        std::move(policy),
        profile,
        trace,
        std::move(options),
        host_budget,
        placement::StrataConfig{}.heat_scale);
}
// prepare() without a dense::Context: the same steps, with no device bound into the Backend. sweep_tokens 0:
// chunk_tokens (no Prefill Sweeps).
inline void prepare(MoeStep& step, int decode_rows, int chunk_tokens, int sweep_tokens = 0) {
    detail::Access::prepare(step, decode_rows, chunk_tokens, sweep_tokens);
}
}  // namespace testing

}  // namespace ttiom::moe
