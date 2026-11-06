// SPDX-License-Identifier: Apache-2.0

// INDEXER on the host: the candidate_pin step table and the host port of select_candidate_blocks and the masked
// top-k (candidates_host.hpp). Expected values are worked out by hand from model.py 584-611 and 571-581.

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "candidates_host.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/step_tables.hpp"
#include "dense_model_config.hpp"

using ttiom::dense::compute_step_tables;
using ttiom::dense::HostStepTables;
using ttiom::dense::kSentinel;
using ttiom::dense::LayerTable;
using ttiom::dense::ModelArgs;
namespace host = ttiom::test::dense::candidates_host;
using Ids = std::vector<std::int64_t>;

namespace {

const LayerTable& table() {
    static const LayerTable t =
        LayerTable::build(ModelArgs::parse(ttiom::test::dense::kModelConfigJson), 131'072, 2'048);
    return t;
}

// The pins of a step: (p div 8) for the valid rows, then sentinels to R.
std::vector<std::uint32_t> pins(std::int64_t start, int rows, int R) {
    std::vector<std::uint32_t> v(static_cast<std::size_t>(R), kSentinel);
    for (int i = 0; i < rows; ++i) {
        v[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>((start + i) / 8);
    }
    return v;
}

}  // namespace

TEST_CASE("candidate_pin is (visible1 - 1) div 8 per row, none for padding") {
    for (const auto& [start, rows, R] :
         {std::tuple{0, 5, 32}, {0, 2'000, 2'048}, {1'999, 32, 32}, {1'999, 1, 32}, {131'040, 32, 32}}) {
        CAPTURE(start);
        CAPTURE(rows);
        const HostStepTables t = compute_step_tables(table(), start, rows, R);
        for (int i = 0; i < rows; ++i) {
            REQUIRE(t.candidate_pin[static_cast<std::size_t>(i)] == (t.visible1[static_cast<std::size_t>(i)] - 1) / 8);
        }
        CHECK(t.candidate_pin == pins(start, rows, R));
    }
    CHECK(compute_step_tables(table(), 131'040, 32, 32).candidate_pin.back() == 16'383);  // position 131,071
    const HostStepTables empty = compute_step_tables(table(), 0, 0, 32);
    CHECK(empty.candidate_pin == std::vector<std::uint32_t>(32, kSentinel));
}

TEST_CASE("select_candidate_blocks' host port on hand-made rows") {
    const float X = -INFINITY;
    SUBCASE("fewer reachable blocks than kept ones: the -inf picks are dropped") {
        // 10 visible of 24: blocks 0 and 1 (the newest, partial) reachable, block 2 all -inf.
        std::vector<float> row(24, X);
        for (int i = 0; i < 10; ++i) {
            row[static_cast<std::size_t>(i)] = static_cast<float>(i);
        }
        CHECK(host::select_blocks(row, 10, 4, 8) == Ids{0, 1});
    }
    SUBCASE("a partial newest block outscored by full ones is pinned") {
        std::vector<float> row(32, X);
        for (int i = 0; i < 24; ++i) {
            const int block = i / 8;
            row[static_cast<std::size_t>(i)] = 5.0f + static_cast<float>(block);  // block maxima 5, 6, 7
        }
        row[24] = row[25] = 0.1f;  // visible 26: block 3 holds positions 24, 25
        CHECK(host::select_blocks(row, 26, 2, 8) == Ids{2, 3});
        CHECK(host::select_blocks(row, 26, 3, 8) == Ids{1, 2, 3});
    }
    SUBCASE("-inf blocks are never kept") {
        std::vector<float> row(32, 1.0f);
        for (int i = 8; i < 16; ++i) {
            row[static_cast<std::size_t>(i)] = X;  // block 1
        }
        row[16] = 2.0f;
        CHECK(host::select_blocks(row, 32, 3, 8) == Ids{0, 2, 3});
        CHECK(host::select_blocks(row, 32, 4, 8) == Ids{0, 2, 3});
    }
    SUBCASE("ties at the k-th block go to the lower block") {
        const std::vector<float> row(32, 4.0f);
        CHECK(host::select_blocks(row, 32, 2, 8) == Ids{0, 3});
        CHECK(host::select_blocks(row, 32, 3, 8) == Ids{0, 1, 3});
    }
    SUBCASE("no visible position keeps no block") {
        const std::vector<float> row(16, X);
        CHECK(host::select_blocks(row, 0, 4, 8).empty());
    }
}

TEST_CASE("masked top-k keeps the best positions inside the kept blocks") {
    std::vector<float> row(24);
    for (int i = 0; i < 24; ++i) {
        row[static_cast<std::size_t>(i)] = static_cast<float>(i);
    }
    CHECK(host::masked_topk(row, Ids{0, 2}, 8, 4) == Ids{20, 21, 22, 23});
    CHECK(host::masked_topk(row, Ids{0}, 8, 4) == Ids{4, 5, 6, 7});
    CHECK(host::masked_topk(row, Ids{1}, 8, 10) == Ids{8, 9, 10, 11, 12, 13, 14, 15});  // fewer than k: no -inf
}
