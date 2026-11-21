// SPDX-License-Identifier: Apache-2.0

#include "moe/host_fill.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ttiom::moe {

std::vector<placement::Prefetch> default_fill(
    const placement::HostBudget& budget, std::span<const std::uint32_t> rank, std::span<const std::uint64_t> offsets) {
    const std::size_t records = budget.record_class.size();
    if (rank.size() != records || offsets.size() != records) {
        throw std::invalid_argument(
            "default_fill: " + std::to_string(rank.size()) + " ranked and " + std::to_string(offsets.size()) +
            " offsets for " + std::to_string(records) + " records");
    }
    std::vector<std::uint32_t> left(budget.classes.size());
    for (std::size_t c = 0; c < left.size(); ++c) {
        const placement::HostClass& k = budget.classes[c];
        left[c] = k.slots > k.reserve_floor ? k.slots - k.reserve_floor : 0;
    }
    std::vector<std::uint32_t> picked;
    for (const std::uint32_t i : rank) {
        if (i >= records) {
            throw std::invalid_argument("default_fill: rank index " + std::to_string(i) + " out of range");
        }
        const std::uint8_t c = budget.record_class[i];
        if (c >= left.size()) {
            throw std::invalid_argument(
                "default_fill: record " + std::to_string(i) + " of class " + std::to_string(c) + " out of range");
        }
        if (left[c] > 0) {
            --left[c];
            picked.push_back(i);
        }
    }
    for (std::size_t at = 0; at < picked.size(); at += kFillBand) {
        const auto first = picked.begin() + static_cast<std::ptrdiff_t>(at);
        const auto last = picked.begin() + static_cast<std::ptrdiff_t>(std::min(at + kFillBand, picked.size()));
        std::stable_sort(first, last, [&](std::uint32_t a, std::uint32_t b) { return offsets[a] < offsets[b]; });
    }
    std::vector<placement::Prefetch> fill;
    fill.reserve(picked.size());
    for (const std::uint32_t i : picked) {
        fill.push_back(
            {.id = static_cast<std::uint32_t>(fill.size() + 1),
             .layer = static_cast<std::uint16_t>(i / placement::kExperts),
             .expert = static_cast<placement::Expert>(i % placement::kExperts)});
    }
    return fill;
}

}  // namespace ttiom::moe
