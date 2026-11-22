// SPDX-License-Identifier: Apache-2.0
//
// The Host Cache's class capacities (docs/architecture.md § 10.2, decision 2), the rank they use, and the fill the
// policies give in that rank.

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::placement {

// The operation order of detail::place's heat (strata_policy.cpp): a double sum in expert order, one scale, a cast.
std::vector<float> profile_heat(const UsageProfile& profile, double heat_scale) {
    const std::size_t layers = profile.layers();
    const std::size_t n_exp = profile.experts();
    std::vector<float> heat(layers * n_exp);
    for (std::size_t l = 0; l < layers; ++l) {
        const std::span<const std::uint64_t> counts = profile.counts(static_cast<std::uint16_t>(l));
        double sum = 0;
        for (const std::uint64_t c : counts) {
            sum += static_cast<double>(c);
        }
        const double scale = sum > 0 ? heat_scale / sum : 0.0;
        for (std::size_t e = 0; e < n_exp; ++e) {
            heat[l * n_exp + e] = static_cast<float>(static_cast<double>(counts[e]) * scale);
        }
    }
    return heat;
}

std::vector<std::uint32_t> host_rank(std::span<const float> heat) {
    std::vector<std::uint32_t> rank(heat.size());
    std::iota(rank.begin(), rank.end(), 0U);
    std::stable_sort(rank.begin(), rank.end(), [&](std::uint32_t a, std::uint32_t b) { return heat[a] > heat[b]; });
    return rank;
}

std::vector<Prefetch> host_loads(
    const HostBudget& budget,
    std::span<const float> heat,
    std::span<const std::uint8_t> skip,
    std::uint16_t experts,
    std::uint32_t first_id) {
    std::vector<Prefetch> out;
    if (budget.classes.empty()) {
        return out;
    }
    const std::size_t records = budget.record_class.size();
    if (heat.size() != records || (!skip.empty() && skip.size() != records) || experts == 0) {
        throw std::invalid_argument(
            "host_loads: " + std::to_string(heat.size()) + " heat values and " + std::to_string(skip.size()) +
            " skip marks for " + std::to_string(records) + " records of " + std::to_string(experts) + " experts");
    }
    std::vector<std::uint32_t> left(budget.classes.size());
    for (std::size_t c = 0; c < left.size(); ++c) {
        const HostClass& k = budget.classes[c];
        left[c] = k.slots > k.reserve_floor ? k.slots - k.reserve_floor : 0;
    }
    for (const std::uint32_t i : host_rank(heat)) {
        const std::uint8_t c = budget.record_class[i];
        if (c >= left.size()) {
            throw std::invalid_argument(
                "host_loads: record " + std::to_string(i) + " of class " + std::to_string(c) + " out of range");
        }
        if ((!skip.empty() && skip[i] != 0) || left[c] == 0) {
            continue;
        }
        --left[c];
        out.push_back(
            {.id = first_id + static_cast<std::uint32_t>(out.size()),
             .layer = static_cast<std::uint16_t>(i / experts),
             .expert = static_cast<Expert>(i % experts)});
    }
    return out;
}

HostBudget host_classes(
    std::uint64_t host_bytes,
    std::span<const std::uint64_t> slot_bytes,
    std::uint32_t reserve_floor,
    const UsageProfile& profile) {
    const std::size_t records = std::size_t{profile.layers()} * profile.experts();
    if (slot_bytes.size() != records) {
        throw std::invalid_argument(
            "host_classes: " + std::to_string(slot_bytes.size()) + " slot sizes, the profile has " +
            std::to_string(records) + " experts");
    }
    std::vector<std::uint64_t> sizes;
    for (const std::uint64_t b : slot_bytes) {
        if (b == 0 || b % 4096 != 0) {
            throw std::invalid_argument(
                "host_classes: a slot of " + std::to_string(b) + " B, not a positive multiple of 4096");
        }
        sizes.push_back(b);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    if (sizes.size() > 256) {
        throw std::invalid_argument("host_classes: " + std::to_string(sizes.size()) + " slot sizes, at most 256");
    }
    std::uint64_t floors = 0;
    for (const std::uint64_t b : sizes) {
        floors += std::uint64_t{reserve_floor} * b;
    }
    if (host_bytes < floors) {
        throw std::invalid_argument(
            "host_classes: " + std::to_string(host_bytes) + " B, below the reserve floors' " + std::to_string(floors) +
            " B");
    }

    HostBudget out;
    out.bytes = host_bytes;
    for (const std::uint64_t b : sizes) {
        out.classes.push_back({.slot_bytes = b, .slots = reserve_floor, .reserve_floor = reserve_floor});
    }
    out.record_class.resize(records);
    for (std::size_t i = 0; i < records; ++i) {
        out.record_class[i] =
            static_cast<std::uint8_t>(std::lower_bound(sizes.begin(), sizes.end(), slot_bytes[i]) - sizes.begin());
    }
    // The longest prefix of the rank that fits: the first record that does not fit ends it.
    const std::uint64_t budget = host_bytes - floors;
    std::uint64_t used = 0;
    for (const std::uint32_t i : host_rank(profile_heat(profile))) {
        if (slot_bytes[i] > budget - used) {
            break;
        }
        used += slot_bytes[i];
        ++out.classes[out.record_class[i]].slots;
    }
    return out;
}

}  // namespace ttiom::placement
