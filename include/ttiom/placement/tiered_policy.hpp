// SPDX-License-Identifier: Apache-2.0

// TieredPolicy (005-SSD-STREAMING/POLICY-TIERED): StrataPolicy's Hot tier, plus Host admission and eviction by the
// same heat, a reserve per class and, while the Host classes cannot hold every expert, the swap gates G1-G3 with
// tail duplicates. Its rules: docs/architecture.md § 10.2, tiered.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::placement {

namespace detail {
class HotTier;  // src/placement/hot_tier.hpp
}

class TieredPolicy final : public Policy {
public:
    explicit TieredPolicy(const StrataConfig& strata = {}, const TieredConfig& tiered = {});
    ~TieredPolicy() override;
    std::string_view name() const override { return "tiered"; }
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    Decisions tick(const Tick&) override;
    std::span<const float> heat() const override;  // the Hot tier's, as StrataPolicy's

    // Whether the gates (G1-G3, tails, credit) are on: the Host classes cannot hold every record. Fixed at initial().
    bool gates() const { return gates_; }

private:
    struct Impl;
    StrataConfig strata_;
    TieredConfig config_;
    std::unique_ptr<detail::HotTier> tier_;
    std::unique_ptr<Impl> m_;
    bool started_ = false;
    bool gates_ = false;
};

}  // namespace ttiom::placement
