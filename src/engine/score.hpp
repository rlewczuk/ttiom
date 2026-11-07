// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <utility>
#include <vector>

// The row math of a score request (002-ENGINE/ENGINE/SCORE spec § Running): the log-softmax of one row of logits in
// double over the full vocabulary, natural log.
namespace ttiom::engine::detail {

inline constexpr std::size_t score_top = 64;

struct ScoreRow {
    double logp, logp_argmax, logp_eos;
    std::int32_t argmax;
    std::vector<std::pair<std::int32_t, double>> top;  // min(64, vocab) [id, logp], logit descending, ties lower id
};

ScoreRow score_row(std::span<const float> logits, std::int32_t target, std::int32_t eos);

// The `score` event of position `pos`; values go into the JSON as the row's doubles.
nlohmann::json score_event(const std::string& id, std::int64_t pos, std::int32_t target, const ScoreRow&);

}  // namespace ttiom::engine::detail
