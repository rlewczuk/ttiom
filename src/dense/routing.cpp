// SPDX-License-Identifier: Apache-2.0

#include "dense/routing.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::dense {

void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams& params,
    std::span<std::int32_t> picks,
    std::span<float> weights) {
    const std::size_t n = bias.size();
    const auto k = static_cast<std::size_t>(params.k);
    if (rows < 1 || staging.size() % static_cast<std::size_t>(rows) != 0) {
        throw std::invalid_argument(
            "route_rows: " + std::to_string(staging.size()) + " staging values for " + std::to_string(rows) + " rows");
    }
    const std::size_t width = staging.size() / static_cast<std::size_t>(rows);
    const std::size_t out = static_cast<std::size_t>(rows) * k;
    if (params.k < 1 || n < k || width < n || picks.size() != out || weights.size() != out) {
        throw std::invalid_argument(
            "route_rows: width " + std::to_string(width) + ", " + std::to_string(n) + " scores, k " +
            std::to_string(params.k) + ", " + std::to_string(picks.size()) + " picks and " +
            std::to_string(weights.size()) + " weights for " + std::to_string(rows) + " rows");
    }
    std::vector<float> biased(n);
    std::vector<std::int32_t> ids(n);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        const std::span<const float> scores = staging.subspan((r * width) + width - n, n);
        for (std::size_t i = 0; i < n; ++i) {
            biased[i] = scores[i] + bias[i];
        }
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(
            ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end(), [&](std::int32_t a, std::int32_t b) {
                const float ba = biased[static_cast<std::size_t>(a)], bb = biased[static_cast<std::size_t>(b)];
                return ba > bb || (ba == bb && a < b);
            });
        float sum = 0.0f;
        for (std::size_t j = 0; j < k; ++j) {
            sum += scores[static_cast<std::size_t>(ids[j])];
        }
        for (std::size_t j = 0; j < k; ++j) {
            picks[(r * k) + j] = ids[j];
            weights[(r * k) + j] = scores[static_cast<std::size_t>(ids[j])] / (sum + 1e-20f) * params.route_scale;
        }
    }
}

}  // namespace ttiom::dense
