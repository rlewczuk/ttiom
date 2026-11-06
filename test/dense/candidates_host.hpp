// SPDX-License-Identifier: Apache-2.0
//
// The host port of model.py's select_candidate_blocks (584-611) and the masked top-k of a later index source
// (model.py 571-581), one query row at a time: the expected values of INDEXER's synthetic candidate check and of
// dense_indexer_host. Ties go to the lower id (torch's topk leaves their order unspecified).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace ttiom::test::dense::candidates_host {

// The k largest of `scores` that are > -inf, lowest id first among equals; their ids ascending.
inline std::vector<std::int64_t> top_ids(std::span<const float> scores, std::int64_t k) {
    std::vector<std::int64_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    const auto n = std::min<std::int64_t>(k, static_cast<std::int64_t>(ids.size()));
    std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), [&](std::int64_t a, std::int64_t b) {
        const float sa = scores[static_cast<std::size_t>(a)], sb = scores[static_cast<std::size_t>(b)];
        return sa > sb || (sa == sb && a < b);
    });
    ids.resize(static_cast<std::size_t>(n));
    std::erase_if(ids, [&](std::int64_t i) { return scores[static_cast<std::size_t>(i)] == -INFINITY; });
    std::sort(ids.begin(), ids.end());
    return ids;
}

// One row of select_candidate_blocks: `row` the query's scores over every position, unreachable ones -inf;
// compress_len its visible count. The kept blocks, ascending: the top_blocks best block maxima with the newest block
// (compress_len - 1) div block pinned (+inf), -inf blocks dropped.
inline std::vector<std::int64_t> select_blocks(
    std::span<const float> row, std::int64_t compress_len, int top_blocks, int block) {
    const auto width = static_cast<std::int64_t>(row.size());
    const std::int64_t blocks = (width + block - 1) / block;
    std::vector<float> maxima(static_cast<std::size_t>(blocks), -INFINITY);
    for (std::int64_t i = 0; i < width; ++i) {
        float& m = maxima[static_cast<std::size_t>(i / block)];
        m = std::max(m, row[static_cast<std::size_t>(i)]);
    }
    // torch's floor division: compress_len 0 gives -1, no block.
    const std::int64_t last = compress_len > 0 ? (compress_len - 1) / block : -1;
    if (last >= 0 && last < blocks) {
        maxima[static_cast<std::size_t>(last)] = INFINITY;
    }
    return top_ids(maxima, top_blocks);
}

// The scores of a later index source (24, 28, 32, 36) under the candidate mask: -inf outside `blocks`; then its
// top-k ids ascending, -inf dropped.
inline std::vector<std::int64_t> masked_topk(
    std::span<const float> row, std::span<const std::int64_t> blocks, int block, int k) {
    std::vector<float> masked(row.size(), -INFINITY);
    for (const std::int64_t b : blocks) {
        for (std::int64_t i = b * block; i < std::min<std::int64_t>((b + 1) * block, std::ssize(row)); ++i) {
            masked[static_cast<std::size_t>(i)] = row[static_cast<std::size_t>(i)];
        }
    }
    return top_ids(masked, k);
}

}  // namespace ttiom::test::dense::candidates_host
