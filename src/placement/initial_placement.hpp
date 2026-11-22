// SPDX-License-Identifier: Apache-2.0

// Strata's initial placement, shared by StrataPolicy and StaticPolicy.

#pragma once

#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::placement::detail {

struct InitialPlacement {
    CardPlacement placement;  // ids from 1, in load order
    std::vector<float> heat;  // the profile scaled to heat_scale per layer, layer-major
};

// Throws std::invalid_argument when the budgets have other than one card, or their dimensions (layers, experts,
// per-layer slot bytes) differ from the profile's.
InitialPlacement place(const Budgets&, const UsageProfile&, double heat_scale, bool keep_spare);

// Throws std::invalid_argument naming `who` unless the step's layer, experts and pick count fit the budgets.
void check_step(const char* who, const LayerStep&, std::uint16_t layers, std::uint16_t experts, std::uint16_t picks);

}  // namespace ttiom::placement::detail
