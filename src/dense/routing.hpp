// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

namespace ttiom::dense {

struct RouterParams {
    int k;
    float route_scale;
};

// The router's host top-k (model.py 819-829, docs/architecture.md § 3.4). staging: rows × width fp32 rows whose
// last bias.size() columns are the scores (width = staging.size() / rows); picks, weights: rows × k. Per row: the k
// ids of the largest score + bias, in descending order, ties to the lower id; the weights are the picks' unbiased
// scores over their fp32 sum in pick order (+ 1e-20f), times route_scale. std::invalid_argument for sizes that do
// not fit.
void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams&,
    std::span<std::int32_t> picks,
    std::span<float> weights);

// The same, and rows × A alternates (A = alternates.size() / rows, k + A ≤ the scores): ranks k+1 … k+A in the
// same order, each weighted as a pick, over the picks' sum (the skip rule's stand-ins, OFFLINE-SKIP). The picks and
// their weights are bitwise those of the overload above. Empty spans: that overload.
void route_rows(
    std::span<const float> staging,
    int rows,
    std::span<const float> bias,
    const RouterParams&,
    std::span<std::int32_t> picks,
    std::span<float> weights,
    std::span<std::int32_t> alternates,
    std::span<float> alternate_weights);

}  // namespace ttiom::dense
