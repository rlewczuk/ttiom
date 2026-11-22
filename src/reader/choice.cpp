// SPDX-License-Identifier: Apache-2.0

#include "reader/choice.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ttiom::reader::detail {

double expected_s(const Candidate& c, Priority p, std::uint64_t bytes, double fallback_bps) {
    std::uint64_t ahead = bytes;
    for (std::size_t q = 0; q <= static_cast<std::size_t>(p); ++q) {
        ahead += c.queued[q];
    }
    return static_cast<double>(ahead) / (c.rate_bps > 0 ? c.rate_bps : fallback_bps);
}

int choose(std::span<const Candidate> cs, bool round_robin, Priority p, std::uint64_t bytes, std::uint64_t& rr) {
    const bool any_free = std::any_of(cs.begin(), cs.end(), [](const Candidate& c) { return c.holds && !c.avoid; });
    std::vector<int> left;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        if (cs[i].holds && (!any_free || !cs[i].avoid)) {
            left.push_back(static_cast<int>(i));
        }
    }
    if (left.empty()) {
        return -1;
    }
    if (round_robin) {
        return left[rr++ % left.size()];
    }
    double sum = 0;
    int rated = 0;
    for (const Candidate& c : cs) {
        if (c.rate_bps > 0) {
            sum += c.rate_bps;
            ++rated;
        }
    }
    const double fallback = rated > 0 ? sum / rated : 1.0;
    int best = left[0];
    double best_s = expected_s(cs[static_cast<std::size_t>(best)], p, bytes, fallback);
    for (std::size_t k = 1; k < left.size(); ++k) {
        const double s = expected_s(cs[static_cast<std::size_t>(left[k])], p, bytes, fallback);
        if (s < best_s) {
            best = left[k];
            best_s = s;
        }
    }
    return best;
}

}  // namespace ttiom::reader::detail
