// SPDX-License-Identifier: Apache-2.0

// StrataPolicy, the copy of Strata's DeepSeek-V4.1 Expert Cache policy, and
// StaticPolicy, its initial placement without swaps (002-ENGINE/POLICY/spec.md); both
// fill the Host Cache in profile rank and release every transient at each tick
// (005-SSD-STREAMING/POLICY-IFACE).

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

class StrataPolicy final : public Policy {
public:
    explicit StrataPolicy(const StrataConfig& config = {});
    ~StrataPolicy() override;
    std::string_view name() const override { return "strata"; }
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    Decisions tick(const Tick&) override;

    // The float32 heat per (layer, expert), layer-major; empty before initial().
    std::span<const float> heat() const override;

private:
    std::unique_ptr<detail::HotTier> tier_;
    bool started_ = false;
    std::vector<std::uint8_t> host_outstanding_;  // by id - kFirstPrefetchId: 1 while the fill load has no Result
};

// Reproducible Mode and PLACEMENT's baseline, all three tiers frozen: every slot filled by
// profile counts, no spare, no Promotions; the Host Cache filled with the rank of the experts
// that are not Hot. Its tick() checks the Results of the loads and releases every transient.
class StaticPolicy final : public Policy {
public:
    explicit StaticPolicy(const StrataConfig& config = {});
    std::string_view name() const override { return "static"; }
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    Decisions tick(const Tick&) override;
    std::span<const float> heat() const override { return heat_; }  // the scaled profile

private:
    StrataConfig config_;
    bool started_ = false;
    std::uint16_t layers_ = 0, experts_ = 0, picks_ = 0;  // the budgets'
    std::vector<float> heat_;
    std::vector<std::uint8_t> outstanding_;       // by id - 1: 1 while the load has no Result
    std::vector<std::uint8_t> host_outstanding_;  // by id - kFirstPrefetchId: 1 while the fill load has none
};

}  // namespace ttiom::placement
