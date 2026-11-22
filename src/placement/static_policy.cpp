// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>
#include <string>

#include "initial_placement.hpp"
#include "ttiom/placement/strata_policy.hpp"

namespace ttiom::placement {

StaticPolicy::StaticPolicy(const StrataConfig& config) : config_(config) {}

Placement StaticPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    detail::InitialPlacement p = detail::place(budgets, profile, config_.heat_scale, false);
    layers_ = budgets.layers;
    experts_ = budgets.experts;
    picks_ = budgets.picks;
    heat_ = std::move(p.heat);
    // The Host Cache holds the rank over the experts that are not Hot (all three tiers stay frozen).
    std::vector<std::uint8_t> hot(heat_.size(), 0);
    for (const Promotion& load : p.placement.loads) {
        hot[std::size_t{load.layer} * experts_ + static_cast<std::size_t>(load.expert)] = 1;
    }
    Placement out{.cards = {std::move(p.placement)}, .host_loads = host_loads(budgets.host, heat_, hot, experts_)};
    outstanding_.assign(out.cards[0].loads.size(), 1);
    host_outstanding_.assign(out.host_loads.size(), 1);
    started_ = true;
    return out;
}

void StaticPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: observe() before initial()");
    }
    detail::check_step("StaticPolicy", step, layers_, experts_, picks_);
}

Decisions StaticPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        const bool host = r.id >= kFirstPrefetchId;
        std::vector<std::uint8_t>& open = host ? host_outstanding_ : outstanding_;
        const std::uint64_t i = host ? r.id - kFirstPrefetchId : std::uint64_t{r.id} - 1;
        if (r.id == 0 || i >= open.size() || open[i] == 0) {
            throw std::logic_error("StaticPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        open[i] = 0;
    }
    Decisions out;
    out.release.assign(tick.transients.begin(), tick.transients.end());
    return out;
}

}  // namespace ttiom::placement
