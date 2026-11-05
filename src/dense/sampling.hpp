// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include "ttiom/dense/layer_stack.hpp"

// Host sampling (HEAD spec § Sampling; DENSE spec § Sampling): ttnn::sampling takes top_k <= 32 and bf16 values only,
// so every non-greedy draw happens here, in double over the full vocabulary, repeatable from (seed, position).
namespace ttiom::dense {

// splitmix64(seed ^ splitmix64(position)), splitmix64(x) the first output of the standard generator seeded with x.
std::uint64_t sample_key(std::uint64_t seed, std::int64_t position);

// std::invalid_argument for temperature < 0, top_k < 0 or top_p outside (0, 1] (NaN included).
void check_sampling(const Sampling&);

// One id from `logits`: temperature 0 the argmax; otherwise l = logit / T, the top_k ids by (l desc, id asc), their
// softmax (max subtracted, summed in id order), the shortest (p desc, id asc) prefix reaching top_p, and the first id
// in that order whose cumulative p exceeds u · Σp, u = (splitmix64(sample_key(seed, position)) >> 11) · 2^-53.
// Ties go to the lower id. check_sampling's errors; std::runtime_error for a non-finite logit or no logits.
std::int32_t sample_logits(std::span<const float> logits, const Sampling&, std::int64_t position);

}  // namespace ttiom::dense
