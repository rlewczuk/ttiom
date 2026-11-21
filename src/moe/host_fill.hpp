// SPDX-License-Identifier: Apache-2.0

// The Host Cache's default fill order until POLICY-IFACE gives Placement.host_loads (docs/architecture.md § 10.3,
// Fill). Pure.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::moe {

inline constexpr std::size_t kFillBand = 256;

// Per class, the first slots − reserve_floor (layer, expert) of rank (host_rank's indices layer · kExperts + expert)
// of that class, merged in rank order, cut into bands of kFillBand, each band sorted by offset (the record's
// HostForm::locate offset; ties keep rank order); Prefetch ids 1 … n in that order. std::invalid_argument when rank,
// offsets and budget.record_class differ in length, or a record's class or a rank index is out of range.
std::vector<placement::Prefetch> default_fill(
    const placement::HostBudget& budget, std::span<const std::uint32_t> rank, std::span<const std::uint64_t> offsets);

}  // namespace ttiom::moe
