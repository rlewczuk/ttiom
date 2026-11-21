// SPDX-License-Identifier: Apache-2.0

#include "moe/waves.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace ttiom::moe {

void plan_waves(
    std::span<const SlotExpert> first,
    std::span<const int> rest,
    std::span<const float> heat,
    std::vector<SlotExpert>& holders,
    std::vector<Wave>& out) {
    if (rest.empty()) {
        return;
    }
    if (first.empty()) {
        throw std::invalid_argument("plan_waves: later waves without a leased slot");
    }
    holders.assign(first.begin(), first.end());
    const auto colder = [heat](const SlotExpert& a, const SlotExpert& b) {
        const float ha = heat[static_cast<std::size_t>(a.expert)], hb = heat[static_cast<std::size_t>(b.expert)];
        return ha != hb ? ha < hb : a.expert < b.expert;
    };
    for (std::size_t at = 0; at < rest.size(); at += holders.size()) {
        std::sort(holders.begin(), holders.end(), colder);
        const std::size_t n = std::min(holders.size(), rest.size() - at);
        for (std::size_t j = 0; j < n; ++j) {
            SlotExpert& h = holders[j];
            out.push_back({.slot = h.slot, .after = h.expert, .expert = rest[at + j]});
            h.expert = rest[at + j];
        }
    }
}

}  // namespace ttiom::moe
