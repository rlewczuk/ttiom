// SPDX-License-Identifier: Apache-2.0
//
// REF's comparison rules (python/src/ttiom/ref/golden.py) on host tensors. The
// golden tensor is always the second argument. Every metric is computed in double
// over the entries finite in both tensors; spans of different sizes throw
// std::invalid_argument.

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "host_tensor.hpp"

namespace ttiom::test::dense {

// ||a - golden|| / ||golden||: 0 for two zero tensors, inf when only the golden one is zero.
double rel_l2(std::span<const float> a, std::span<const float> golden);
// max |a - golden|; 0 when no entry is finite in both.
double max_abs(std::span<const float> a, std::span<const float> golden);
// Pearson's r (not in REF); with zero variance, 1 if the tensors are equal, else 0.
double pcc(std::span<const float> a, std::span<const float> golden);
// Whether both have their inf, -inf and NaN entries at the same places with the same values.
bool nonfinite_equal(std::span<const float> a, std::span<const float> golden);

struct Metrics {
    double rel_l2, max_abs, pcc;
    bool nonfinite_equal;
};
Metrics compare(std::span<const float> a, std::span<const float> golden);

// The lowest index among the maxima.
std::int64_t argmax(std::span<const float> row);
// KL(golden || other) per row of `vocab` logits, from a float64 log-softmax.
std::vector<double> kl_full_vocab(
    std::span<const float> golden_logits, std::span<const float> logits, std::int64_t vocab);
// The fraction of rows whose argmax agrees.
double top1_agreement(std::span<const float> golden_logits, std::span<const float> logits, std::int64_t vocab);

// The tie tolerance of index picks judged on scores other than the forced golden ones (REF's TIE_TOL).
inline constexpr double kTieTol = 1e-2;

// Summed as REF's report `sets`: row counts, and gap = the largest relative gap of an untied row.
struct SetStats {
    std::int64_t rows = 0, unequal = 0, untied = 0;
    double gap = 0;
};

// Per row: the sets differ; the difference is not explained by ties; the largest
// |score - k-th score| of a differing id relative to the row's largest finite |score|.
struct SetRows {
    std::vector<bool> unequal, untied;
    std::vector<double> gap;
    SetStats stats() const;
};

// Rows of ids (< 0 dropped) compared as sets modulo ties of other_scores [R, N]
// (REF's _ties and _set_rows). An id >= N throws.
SetRows compare_topk_sets(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol = 0);
// !compare_topk_sets(...).untied
std::vector<bool> topk_sets_equal_modulo_ties(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol = 0);

// attn.topk split in two: [R, 128] window positions and [R, Kc] compressed rows; -1 pads.
struct AttnTopk {
    HostTensor<std::int64_t> window, compressed;
};
// The window sets must be equal; the compressed ones are sets modulo ties of index_scores.
SetRows compare_attn_topk(
    const AttnTopk& golden, const AttnTopk& other, const HostTensor<float>& index_scores, double tol);
// indexer.candidates masks [R, Ctot] as sets of blocks of `block`, ranked by the block maxima of
// index_scores with the block of the row's newest compressed position pinned; ties exact.
SetRows compare_candidates(
    const HostTensor<std::int64_t>& golden_mask,
    const HostTensor<std::int64_t>& other_mask,
    const HostTensor<float>& index_scores,
    std::span<const std::int64_t> positions,
    int ratio,
    int block);
// Mean over rows with k = |G| > 0 of (|G ∩ O| + min(tied |G \ O|, tied |O \ G|)) / k.
double topk_shared_fraction(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol);

}  // namespace ttiom::test::dense
