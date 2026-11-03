// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>
#include <string>

#include "initial_placement.hpp"
#include "ttiom/placement/strata_policy.hpp"

namespace ttiom::placement {

StaticPolicy::StaticPolicy(const StrataConfig& config) : config_(config) {}

Placement StaticPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    detail::InitialPlacement p = detail::place(budgets, profile, config_.heat_scale, false);
    outstanding_.assign(p.placement.loads.size(), 1);
    started_ = true;
    return std::move(p.placement);
}

void StaticPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: observe() before initial()");
    }
    if (step.layer >= kLayers) {
        throw std::invalid_argument("StaticPolicy: layer " + std::to_string(step.layer) + " out of range");
    }
}

Decisions StaticPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StaticPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        if (r.id == 0 || r.id > outstanding_.size() || outstanding_[r.id - 1] == 0) {
            throw std::logic_error("StaticPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        outstanding_[r.id - 1] = 0;
    }
    return {};
}

}  // namespace ttiom::placement
