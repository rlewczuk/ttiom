// SPDX-License-Identifier: Apache-2.0

#include "moe/host_fill.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ttiom::moe {

std::vector<placement::Prefetch> fill_order(
    std::span<const placement::Prefetch> host_loads, std::span<const std::uint64_t> offsets, std::uint16_t experts) {
    const auto record = [&](const placement::Prefetch& p) {
        const std::size_t i = (std::size_t{p.layer} * experts) + static_cast<std::size_t>(p.expert);
        if (p.expert < 0 || p.expert >= experts || i >= offsets.size()) {
            throw std::invalid_argument(
                "fill_order: layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) +
                " out of range");
        }
        return i;
    };
    for (const placement::Prefetch& p : host_loads) {
        (void)record(p);
    }
    std::vector<placement::Prefetch> fill(host_loads.begin(), host_loads.end());
    for (std::size_t at = 0; at < fill.size(); at += kFillBand) {
        const auto first = fill.begin() + static_cast<std::ptrdiff_t>(at);
        const auto last = fill.begin() + static_cast<std::ptrdiff_t>(std::min(at + kFillBand, fill.size()));
        std::stable_sort(first, last, [&](const placement::Prefetch& a, const placement::Prefetch& b) {
            return offsets[record(a)] < offsets[record(b)];
        });
    }
    return fill;
}

}  // namespace ttiom::moe
