// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

#include "ttiom/perf/breakdown.hpp"

namespace ttiom::dense {

enum class Mode { Decode, Prefill, Score };  // NOLINT(performance-enum-size): the declaration of the Epic's Spec
enum class Logits { None, Last, All };       // NOLINT(performance-enum-size): the declaration of the Epic's Spec

struct Step {
    Mode mode;
    std::span<const int32_t> tokens;  // the step's rows, in position order
    int64_t start_pos;                // 0 starts a sequence, else LayerStack::position()
    Logits logits;                    // what run() reads back; sampling needs none
};

struct Config {
    int64_t context_length = 131072;
    int chunk_tokens = 2048;  // a multiple of 32 of at least 32, and of 256 when over 256 (the indexer's score blocks)
    perf::Breakdown* breakdown = nullptr;  // run(), logits() and sample() time and count into it; outlives the stack
};

}  // namespace ttiom::dense
