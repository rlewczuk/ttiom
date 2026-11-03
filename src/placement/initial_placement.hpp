// SPDX-License-Identifier: Apache-2.0

// Strata's initial placement, shared by StrataPolicy and StaticPolicy.

#pragma once

#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::placement::detail {

struct InitialPlacement {
    Placement placement;      // ids from 1, in load order
    std::vector<float> heat;  // the profile scaled to heat_scale per layer, layer-major
};

// Throws std::invalid_argument when the budgets' layer count differs from the profile's.
InitialPlacement place(const Budgets&, const UsageProfile&, double heat_scale, bool keep_spare);

}  // namespace ttiom::placement::detail
