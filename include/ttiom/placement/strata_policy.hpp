// SPDX-License-Identifier: Apache-2.0

// StrataPolicy, the copy of Strata's DeepSeek-V4.1 Expert Cache policy, and
// StaticPolicy, its initial placement without swaps (002-ENGINE/POLICY/spec.md).

#pragma once

#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::placement {

class StrataPolicy final : public Policy {
public:
    explicit StrataPolicy(const StrataConfig& config = {});
    std::string_view name() const override { return "strata"; }
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    Decisions tick(const Tick&) override;

    // The float32 heat per (layer, expert), layer-major; empty before initial().
    std::span<const float> heat() const { return heat_; }

private:
    struct Pending {
        std::uint16_t layer;
        Expert expert;
        Expert replaces;
        bool load;  // an initial load, not a swap
    };
    void apply(const Result&);
    void observe_rows(std::uint16_t layer, Phase, std::span<const Expert>, std::span<const std::uint8_t> on_device);

    StrataConfig config_;
    bool started_ = false;
    std::vector<float> heat_;        // layer-major
    std::vector<std::uint8_t> hot_;  // layer-major: 1 = Hot Expert (its Promotion's Result was done)
    std::vector<std::uint8_t> spare_;
    std::vector<std::uint16_t> empty_;             // slots left empty by failed loads, per layer
    std::vector<std::uint16_t> loads_left_;        // initial loads without a Result, per layer
    std::vector<std::uint8_t> pending_;            // one swap in flight, per layer
    std::vector<std::vector<Expert>> candidates_;  // per layer, this tick's CPU picks in order
    std::unordered_map<std::uint32_t, Pending> promotions_;
    std::uint32_t inflight_ = 0;
    std::uint64_t counter_ = 0;  // tokens since the last decay
    std::uint32_t next_id_ = 1;
};

// Reproducible Mode and PLACEMENT's baseline: every slot filled by profile counts,
// no spare, no Promotions. Its tick() only checks the Results of the loads.
class StaticPolicy final : public Policy {
public:
    explicit StaticPolicy(const StrataConfig& config = {});
    std::string_view name() const override { return "static"; }
    Placement initial(const Budgets&, const UsageProfile&) override;
    void observe(const LayerStep&) override;
    Decisions tick(const Tick&) override;

private:
    StrataConfig config_;
    bool started_ = false;
    std::vector<std::uint8_t> outstanding_;  // by id - 1: 1 while the load has no Result
};

}  // namespace ttiom::placement
