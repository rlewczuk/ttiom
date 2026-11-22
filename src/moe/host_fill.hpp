// SPDX-License-Identifier: Apache-2.0

// The Host Cache fill's read order (docs/architecture.md § 10.3, Fill): the Policy's host_loads, in its rank, read in
// file order inside each band of the rank. Pure.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::moe {

inline constexpr std::size_t kFillBand = 256;

// host_loads cut into bands of kFillBand, each band sorted by offset (per (layer, expert), layer-major: the record's
// HostForm::locate offset; ties keep the loads' order); each load keeps its id. std::invalid_argument when a load's
// (layer, expert) is past offsets (experts per layer: `experts`).
std::vector<placement::Prefetch> fill_order(
    std::span<const placement::Prefetch> host_loads, std::span<const std::uint64_t> offsets, std::uint16_t experts);

}  // namespace ttiom::moe
