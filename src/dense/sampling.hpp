// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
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
// `allowed` (empty: every id) masks the draw: ⌈logits.size() / 64⌉ words, id i allowed iff bit i % 64 of word i / 64
// is set; masked ids count as l = −∞ before temperature, top_k and top_p, bits past the logits are ignored, and the
// draw's u is unchanged, so an all-ones mask gives the unmasked id. std::invalid_argument for another word count or
// no allowed id; the non-finite check covers every logit.
std::int32_t sample_logits(
    std::span<const float> logits, const Sampling&, std::int64_t position, std::span<const std::uint64_t> allowed = {});

// What LayerStack::sample(span) reads back for a list of rows (docs/architecture.md § 3.6): at most one span of ids and
// one span of logits rows, each [min, max] of its entries' rows. Rows are the step's; the head's device row of
// logits_rm is row - device_offset (0 at R = 32; rows - 1 after a chunk, whose head row is device row 0).
struct SampleReads {
    enum class From : std::uint8_t { none, argmax_out, argmax_rows };
    bool rows_argmax = false;  // the eager 32-row argmax into argmax_rows runs first
    From ids_from = From::none;
    int id_first = 0, id_count = 0;
    int logit_first = 0, logit_count = 0;
    int device_offset = 0;

    std::size_t id_bytes() const { return static_cast<std::size_t>(id_count) * sizeof(std::uint32_t); }
    std::size_t logit_bytes(std::size_t vocab) const {
        return static_cast<std::size_t>(logit_count) * vocab * sizeof(float);
    }
};

// For a step of `rows` rows whose head row is h_row (`chunk`: a prefill chunk, more than 32 rows). Unconstrained greedy
// entries all on h_row read argmax_out; any other unconstrained greedy entry runs the rows argmax, and then every
// unconstrained greedy entry reads argmax_rows. Every other entry (drawn, or with a mask) reads its logits row.
// std::invalid_argument, per entry in list order: a row outside [0, rows), a chunk's row other than rows - 1, then
// check_sampling's errors.
SampleReads plan_sample_reads(std::span<const RowSample>, int rows, int h_row, bool chunk);

// out[i] for entries[i]: an unconstrained greedy entry ids[row - id_first], any other sample_logits of logits row
// row - logit_first (logits: rows of `vocab`, vocab = logits.size() / the read count) at its position, with its mask.
// Row after row, in list order.
void sample_rows(
    std::span<const RowSample> entries,
    std::span<const std::uint32_t> ids,
    int id_first,
    std::span<const float> logits,
    int logit_first,
    std::span<std::int32_t> out,
    std::size_t vocab);

}  // namespace ttiom::dense
