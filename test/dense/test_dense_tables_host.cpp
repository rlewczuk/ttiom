// SPDX-License-Identifier: Apache-2.0

// TABLES on the host: ModelArgs, the layer table, the step tables and the step checks. Expected values come
// from the config literal, model.py and docs/architecture.md § 3.3; never opens the device.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/kv_io.hpp"
#include "dense/kv_state.hpp"
#include "dense/kv_write.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/ring_copy.hpp"
#include "dense/step_tables.hpp"
#include "dense_model_config.hpp"
#include "selection.hpp"
#include "ttiom/dense/step.hpp"

using ttiom::dense::Candidates;
using ttiom::dense::check_step;
using ttiom::dense::compute_step_tables;
using ttiom::dense::Config;
using ttiom::dense::HostStepTables;
using ttiom::dense::kSentinel;
using ttiom::dense::kv_session_bytes;
using ttiom::dense::KvGroup;
using ttiom::dense::kWindow;
using ttiom::dense::LayerInfo;
using ttiom::dense::LayerTable;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::ModelArgs;
using ttiom::dense::skip_layout;
using ttiom::dense::SkipLayout;
using ttiom::dense::Step;
using ttiom::test::dense::kModelConfigJson;

namespace {

ModelArgs model_args() { return ModelArgs::parse(kModelConfigJson); }

constexpr std::uint32_t X = kSentinel;

// Row i of window_slots.
std::vector<std::uint32_t> window_row(const HostStepTables& t, int i) {
    const auto first = t.window_slots.begin() + static_cast<std::ptrdiff_t>(i) * kWindow;
    return {first, first + kWindow};
}

// first .. last, then sentinels up to 128 entries.
std::vector<std::uint32_t> listed(std::uint32_t first, std::uint32_t last) {
    std::vector<std::uint32_t> v;
    for (std::uint32_t q = first; q <= last; ++q) {
        v.push_back(q);
    }
    v.resize(kWindow, X);
    return v;
}

std::vector<std::uint32_t> padded(std::vector<std::uint32_t> v, int R) {
    v.resize(R, 0);
    return v;
}

std::vector<std::uint32_t> targets(std::vector<std::uint32_t> v, int R) {
    v.resize(R, X);
    return v;
}

}  // namespace

// The reference of the one-Session tables.
namespace {
namespace v1 {

using namespace ttiom::dense;  // NOLINT(google-build-using-namespace): the frozen copy keeps its names

// Frozen: v1's compute_step_tables as of 72a2ca6 (src/dense/step_tables.cpp:37-127), copied verbatim but for its
// name. Never edit it: at one Session the code under test must equal it byte for byte.
HostStepTables v1_step_tables(const LayerTable& table, std::int64_t start_pos, int rows, int R) {
    if (R < 1 || rows < 0 || rows > R) {
        throw std::invalid_argument("step tables: rows must be in [0, R]");
    }
    if (start_pos < 0 || start_pos + rows > table.context_length()) {
        throw std::invalid_argument("step tables: rows past the context length");
    }
    const std::int64_t S = table.ring_slots();
    if (rows + kWindow - 1 > S) {  // the step's writes would overwrite a slot its first row reads
        throw std::invalid_argument(
            "step tables: " + std::to_string(rows) + " rows overrun the ring of " + std::to_string(S) + " slots");
    }
    const auto n = static_cast<std::size_t>(R);
    constexpr int window = kWindow;
    const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };

    HostStepTables t{
        .R = R,
        .rows = rows,
        .start_pos = start_pos,
        .positions = std::vector<std::uint32_t>(n, 0),
        .group_pos2 = std::vector<std::uint32_t>(n, 0),
        .window_slots = std::vector<std::uint32_t>(n * window, kSentinel),
        .visible2 = std::vector<std::uint32_t>(n, 0),
        .visible1 = std::vector<std::uint32_t>(n, 0),
        .valid_len2 = {u32((start_pos + rows) / 2)},
        .valid_len1 = {u32(start_pos + rows)},
        .window_rows = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows1 = std::vector<std::uint32_t>(n, kSentinel),
        .state_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .candidate_pin = std::vector<std::uint32_t>(n, kSentinel),
        .head_row = std::vector<std::uint32_t>(n, kSentinel),
        .index_perm0 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm1 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm2 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .ranges2 = {},
        .ranges1 = {},
        .block_ranges1 = {},
        .partner_rows2 = {},
        .state_src2 = {},
        .kv_start2 = {},
        .kv_start1 = {},
    };
    for (int i = 0; i < R; ++i) {
        std::uint32_t* slots = &t.window_slots[static_cast<std::size_t>(i) * window];
        const std::array<std::uint32_t*, 3> perms{
            &t.index_perm0[static_cast<std::size_t>(i) * kListWidth],
            &t.index_perm1[static_cast<std::size_t>(i) * kListWidth],
            &t.index_perm2[static_cast<std::size_t>(i) * kListWidth]};
        if (i >= rows) {
            slots[0] = 0;  // no row is all sentinel
            for (std::uint32_t* perm : perms) {
                perm[0] = 0;  // sparse_sdpa reads out of range on an all-sentinel row
            }
            continue;
        }
        const std::int64_t p = start_pos + i;
        const bool last = i == rows - 1;
        t.positions[i] = u32(p);
        t.group_pos2[i] = u32(p - p % 2);
        t.visible2[i] = u32((p + 1) / 2);
        t.visible1[i] = u32(p + 1);
        // model.py 410-427: positions max(0, p - window + 1) .. p, ascending.
        const std::int64_t first = std::max<std::int64_t>(0, p - window + 1);
        for (std::int64_t q = first; q <= p; ++q) {
            *slots++ = u32(q % S);
        }
        // The window's valid slots, then the visible compressed rows, compacted ahead of the sentinels.
        const auto w = static_cast<std::uint32_t>(std::min<std::int64_t>(window, p + 1));
        const std::array<std::int64_t, 3> visible{0, p + 1, (p + 1) / 2};  // by ratio
        for (int ratio = 0; ratio < 3; ++ratio) {
            std::uint32_t* perm = perms.at(ratio);
            for (std::uint32_t k = 0; k < w; ++k) {
                *perm++ = k;
            }
            const auto c = static_cast<std::uint32_t>(std::min<std::int64_t>(kCompressedTopk, visible.at(ratio)));
            for (std::uint32_t k = 0; k < c; ++k) {
                *perm++ = kWindow + k;
            }
        }
        t.window_rows[i] = u32(p % S);
        // An even p whose odd partner is in the step leaves the row to it; the step's last row writes a
        // partial row that visible2 hides until the odd row rewrites it.
        if (p % 2 == 1 || last) {
            t.compressed_rows2[i] = u32(p / 2);
        }
        t.compressed_rows1[i] = u32(p);
        t.candidate_pin[i] = u32(p / kCandidateBlock);  // visible1 = p + 1 >= 1
        if (last && p % 2 == 0) {
            t.state_rows2[i] = 0;  // the group continues into the next step (model.py 467-472)
        }
        if (last) {
            t.head_row[i] = 0;
        }
    }
    return t;
}

}  // namespace v1

// v1's tables with one departure: valid lengths at least 1 (topk_large_indices' bound, 1 <= valid_length).
HostStepTables v1_step_tables(const LayerTable& table, std::int64_t start_pos, int rows, int R) {
    HostStepTables t = v1::v1_step_tables(table, start_pos, rows, R);
    t.valid_len2[0] = std::max(t.valid_len2[0], 1U);
    t.valid_len1[0] = std::max(t.valid_len1[0], 1U);
    return t;
}

}  // namespace

TEST_CASE("ModelArgs parses the model config") {
    const ModelArgs args = model_args();
    CHECK(args.vocab_size == 129280);
    CHECK(args.dim == 5120);
    CHECK(args.n_layers == 40);
    CHECK(args.head_dim == 512);
    CHECK(args.index_head_dim == 128);
    CHECK(args.window_size == 128);
    std::vector<int> ratios{0, 0};
    ratios.insert(ratios.end(), 18, 2);
    ratios.insert(ratios.end(), 20, 1);
    CHECK(args.compress_ratios == ratios);
    CHECK(args.kv_source_layers == std::vector<int>{2, 8, 14, 20});
    CHECK(args.index_source_layers == std::vector<int>{2, 8, 14, 20, 24, 28, 32, 36});
    CHECK(args.candidate_source_layer == 20);
    CHECK(args.n_heads == 64);
    CHECK(args.q_lora_rank == 1280);
    CHECK(args.rope_head_dim == 64);
    CHECK(args.norm_eps == 1e-20);
    CHECK(args.o_groups == 8);
    CHECK(args.o_lora_rank == 1024);
    CHECK(args.original_seq_len == 65536);
    CHECK(args.rope_theta == 10000);
    CHECK(args.compress_rope_theta == 160000);
    CHECK(args.rope_factor == 16);
    CHECK(args.beta_fast == 32);
    CHECK(args.beta_slow == 1);
}

TEST_CASE("ModelArgs names a missing key") {
    const auto full = nlohmann::json::parse(kModelConfigJson);
    for (const char* key :
         {"vocab_size",
          "dim",
          "n_layers",
          "head_dim",
          "index_head_dim",
          "window_size",
          "compress_ratios",
          "kv_source_layers",
          "index_source_layers",
          "candidate_source_layer",
          "n_heads",
          "q_lora_rank",
          "rope_head_dim",
          "norm_eps",
          "o_groups",
          "o_lora_rank",
          "original_seq_len",
          "rope_theta",
          "compress_rope_theta",
          "rope_factor",
          "beta_fast",
          "beta_slow"}) {
        CAPTURE(key);
        auto config = full;
        config.erase(key);
        try {
            ModelArgs::parse(config.dump());
            FAIL("no exception");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find(key) != std::string::npos);
        }
    }
}

TEST_CASE("LayerTable at 131,072 positions and chunk 2,048 follows docs/architecture.md § 3.3") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    CHECK(table.ring_slots() == 2'176);

    // Per layer: ratio, KV source, owns_kv, index source, computes_topk, candidates (ARCH § 3.3's table).
    struct Expected {
        int ratio, kv_source;
        bool owns_kv;
        int index_source;
        bool computes_topk;
        Candidates candidates;
    };
    const auto none = Candidates::none;
    const Expected window{0, -1, false, -1, false, none};
    std::vector<Expected> expected{window, window};
    for (int source : {2, 8, 14}) {
        expected.push_back({2, source, true, source, true, none});
        expected.insert(expected.end(), 5, {2, source, false, source, false, none});
    }
    expected.push_back({1, 20, true, 20, true, Candidates::computes});
    expected.insert(expected.end(), 3, {1, 20, false, 20, false, none});
    for (int source : {24, 28, 32, 36}) {
        expected.push_back({1, 20, false, source, true, Candidates::applies});
        expected.insert(expected.end(), 3, {1, 20, false, source, false, none});
    }
    REQUIRE(expected.size() == 40);
    for (int layer = 0; layer < 40; ++layer) {
        CAPTURE(layer);
        const LayerInfo& info = table[layer];
        const Expected& e = expected[layer];
        CHECK(info.compress_ratio == e.ratio);
        CHECK(info.kv_source == e.kv_source);
        CHECK(info.owns_kv == e.owns_kv);
        CHECK(info.index_source == e.index_source);
        CHECK(info.computes_topk == e.computes_topk);
        CHECK(info.candidates == e.candidates);
    }

    // Groups: {0,1}, {2-7}, {8-13}, {14-19}, {20-39}; rings of 2,176 slots, then the compressed rows.
    struct Group {
        int source, ratio, first, last;
        std::int64_t compressed_base, compressed_rows, rows;
    };
    const std::vector<Group> groups{
        {-1, 0, 0, 1, -1, 0, 4'352},
        {2, 2, 2, 7, 13'056, 65'536, 78'592},
        {8, 2, 8, 13, 13'056, 65'536, 78'592},
        {14, 2, 14, 19, 13'056, 65'536, 78'592},
        {20, 1, 20, 39, 43'520, 131'072, 174'592},
    };
    REQUIRE(table.groups().size() == groups.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        CAPTURE(g);
        const KvGroup& got = table.groups()[g];
        const Group& e = groups[g];
        CHECK(got.source == e.source);
        CHECK(got.ratio == e.ratio);
        std::vector<int> layers;
        for (int l = e.first; l <= e.last; ++l) {
            layers.push_back(l);
        }
        CHECK(got.layers == layers);
        CHECK(got.compressed_base == e.compressed_base);
        CHECK(got.compressed_rows == e.compressed_rows);
        CHECK(got.rows == e.rows);
        for (std::size_t j = 0; j < layers.size(); ++j) {
            CAPTURE(j);
            CHECK(table[layers[j]].kv_group == static_cast<int>(g));
            CHECK(table[layers[j]].ring_base == static_cast<std::int64_t>(j) * 2'176);
        }
    }
}

// Session layout (docs/architecture.md § 8.2.2). groups(): [0] {0, 1}, [1] {2..7}, [2] {8..13}, [3] {14..19},
// [4] {20..39}.
TEST_CASE("LayerTable Session layout at one Session is v1's") {
    for (const LayerTable& table :
         {LayerTable::build(model_args(), 131'072, 2'048), LayerTable::build(model_args(), 131'072, 2'048, 1)}) {
        CHECK(table.sessions() == 1);
        CHECK(table.ring_slots() == 2'176);
        CHECK(table.session_ring_slots() == 2'176);
        CHECK(table.session_ring_offset(0) == 0);
        CHECK(table.chunk_ring_offset() == 0);
        REQUIRE(table.groups().size() == 5);
        const std::vector<std::int64_t> stride{0, 65'536, 65'536, 65'536, 131'072};
        const std::vector<std::int64_t> base{-1, 13'056, 13'056, 13'056, 43'520};
        const std::vector<std::int64_t> rows{4'352, 78'592, 78'592, 78'592, 174'592};
        for (std::size_t g = 0; g < 5; ++g) {
            CAPTURE(g);
            const KvGroup& got = table.groups()[g];
            CHECK(got.stride == stride[g]);
            CHECK(got.compressed_rows == stride[g]);
            CHECK(got.compressed_base == base[g]);
            CHECK(got.rows == rows[g]);
        }
        CHECK(table[21].ring_base == 2'176);
        CHECK(table.index_key_rows(20) == 131'072);
        CHECK(table.tile_copy_rows(20) == 131'104);
        CHECK(table.index_key_rows(2) == 65'536);
        CHECK(table.tile_copy_rows(2) == 65'568);
        CHECK(table.state_slots() == 2);
    }
}

TEST_CASE("LayerTable Session layout at 4 Sessions of 4,096 positions") {
    const LayerTable table = LayerTable::build(model_args(), 4'096, 2'048, 4);
    CHECK(table.sessions() == 4);
    REQUIRE(table.groups().size() == 5);
    CHECK(table.groups()[0].rows == 5'632);
    CHECK(table.groups()[0].stride == 0);
    CHECK(table.groups()[0].compressed_base == -1);
    for (std::size_t g = 1; g <= 3; ++g) {
        CAPTURE(g);
        const KvGroup& got = table.groups()[g];
        CHECK(got.compressed_base == 16'896);
        CHECK(got.stride == 2'048);
        CHECK(got.compressed_rows == 8'192);
        CHECK(got.rows == 25'088);
    }
    const KvGroup& g20 = table.groups()[4];
    CHECK(g20.compressed_base == 56'320);
    CHECK(g20.stride == 4'096);
    CHECK(g20.compressed_rows == 16'384);
    CHECK(g20.rows == 72'704);
    CHECK(table[21].ring_base == 2'816);
    CHECK(table.session_ring_offset(3) == 480);
    CHECK(table.chunk_ring_offset() == 640);
    CHECK(table.session_ring_slots() == 160);
    CHECK(table.ring_slots() == 2'176);
    CHECK(table.tile_copy_rows(20) == 16'416);
    CHECK(table.tile_copy_rows(2) == 8'224);
    CHECK(table.state_slots() == 8);
}

TEST_CASE("LayerTable Session layout at 32 Sessions of 65,536 positions holds § 8.2.2's largest tensor") {
    const LayerTable table = LayerTable::build(model_args(), 65'536, 2'048, 32);
    REQUIRE(table.groups().size() == 5);
    CHECK(table.groups()[4].rows == 2'243'072);
    CHECK(table.groups()[1].rows == 1'092'352);
    CHECK(table.tile_copy_rows(20) == 2'097'184);
}

TEST_CASE("LayerTable Session stride rounds up to 64 rows at several Sessions only") {
    const LayerTable two = LayerTable::build(model_args(), 1'000, 2'048, 2);
    CHECK(two.groups()[1].stride == 512);
    CHECK(two.groups()[4].stride == 1'024);
    const LayerTable one = LayerTable::build(model_args(), 1'000, 2'048, 1);
    CHECK(one.groups()[1].stride == 500);
    CHECK(one.groups()[4].stride == 1'000);
}

TEST_CASE("LayerTable Session layout rejects bad Session counts, Session indices and non-sources") {
    CHECK_THROWS_AS(LayerTable::build(model_args(), 4'096, 2'048, 0), std::invalid_argument);
    CHECK_THROWS_AS(LayerTable::build(model_args(), 4'096, 2'048, 33), std::invalid_argument);
    const LayerTable four = LayerTable::build(model_args(), 4'096, 2'048, 4);
    CHECK_THROWS_AS(static_cast<void>(four.session_ring_offset(4)), std::invalid_argument);
    CHECK_THROWS_AS(static_cast<void>(four.session_ring_offset(-1)), std::invalid_argument);
    const LayerTable one = LayerTable::build(model_args(), 4'096, 2'048);
    CHECK_THROWS_AS(static_cast<void>(one.session_ring_offset(1)), std::invalid_argument);
    for (const int layer : {0, 3, 21, 24, -1, 40}) {
        CAPTURE(layer);
        CHECK_THROWS_AS(static_cast<void>(four.index_key_rows(layer)), std::invalid_argument);
        CHECK_THROWS_AS(static_cast<void>(four.tile_copy_rows(layer)), std::invalid_argument);
    }
}

// docs/architecture.md § 8.2.1's per-Session items: rings 40 × R_s × 1,024 B, compressed KV stride_r × 1,024 B,
// index keys stride_r × 256 B, their bfp8_b TILE copy stride_r × 136 B, compressor state 3 × 2 × 4,096 B.
TEST_CASE("kv_session_bytes: one Session's rows × row bytes") {
    // strides 2,048 (ratio 2, three sources) and 4,096 (ratio 1): 10,240 rows
    CHECK(
        kv_session_bytes(LayerTable::build(model_args(), 4'096, 2'048, 4)) ==
        40 * 160 * 1'024 + 10'240 * 1'024 + 10'240 * (256 + 136) + 3 * 2 * 4'096);
    CHECK(kv_session_bytes(LayerTable::build(model_args(), 4'096, 2'048, 4)) == 21'078'016);
    // strides 8,192 and 16,384: 40,960 rows
    CHECK(
        kv_session_bytes(LayerTable::build(model_args(), 16'384, 2'048, 32)) ==
        40 * 160 * 1'024 + 40'960 * 1'024 + 40'960 * (256 + 136) + 3 * 2 * 4'096);
    CHECK(kv_session_bytes(LayerTable::build(model_args(), 16'384, 2'048, 32)) == 64'577'536);
    // one Session: v1's rings of S = 2,176
    CHECK(
        kv_session_bytes(LayerTable::build(model_args(), 4'096, 2'048, 1)) ==
        40 * 2'176 * 1'024 + 10'240 * 1'024 + 10'240 * (256 + 136) + 3 * 2 * 4'096);
    CHECK(kv_session_bytes(LayerTable::build(model_args(), 4'096, 2'048, 1)) == 103'653'376);
}

TEST_CASE("LayerTable ring slots are 128 + max(32, chunk_tokens)") {
    CHECK(LayerTable::build(model_args(), 131'072, 32).ring_slots() == 160);
    CHECK(LayerTable::build(model_args(), 4'096, 16).ring_slots() == 160);
    CHECK(LayerTable::build(model_args(), 4'096, 1'024).ring_slots() == 1'152);
}

TEST_CASE("LayerTable rejects a window other than the window lists' 128 entries") {
    ModelArgs args = model_args();
    args.window_size = 64;
    CHECK_THROWS_AS(LayerTable::build(args, 4'096, 2'048), std::invalid_argument);
}

TEST_CASE("LayerTable rejects a layer without a KV source") {
    ModelArgs args = model_args();
    args.kv_source_layers = {8, 14, 20};  // layers 2-7 compress, but nothing before them owns KV
    CHECK_THROWS_AS(LayerTable::build(args, 4'096, 2'048), std::invalid_argument);
}

TEST_CASE("compute_step_tables: window lists equal get_window_topk_idxs mapped to positions") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);  // S = 2,176

    // start_pos 0 with 300 rows (model.py 419-422): slots are positions below S.
    const HostStepTables prefill = compute_step_tables(table, 0, 300, 2'048);
    CHECK(window_row(prefill, 0) == listed(0, 0));
    CHECK(window_row(prefill, 127) == listed(0, 127));
    CHECK(window_row(prefill, 200) == listed(73, 200));
    // Padding rows list slot 0, then sentinels.
    CHECK(window_row(prefill, 300) == listed(0, 0));
    CHECK(window_row(prefill, 2'047) == listed(0, 0));

    CHECK(window_row(compute_step_tables(table, 5, 1, 32), 0) == listed(0, 5));
    CHECK(window_row(compute_step_tables(table, 200, 1, 32), 0) == listed(73, 200));

    // Across the wrap: positions 2,073 .. 2,200 sit in slots 2,073 .. 2,175, then 0 .. 24.
    std::vector<std::uint32_t> wrapped = listed(2'073, 2'175);
    wrapped.resize(103);
    for (std::uint32_t s = 0; s <= 24; ++s) {
        wrapped.push_back(s);
    }
    CHECK(window_row(compute_step_tables(table, 2'200, 1, 32), 0) == wrapped);
}

TEST_CASE("compute_step_tables: per-row values and targets of short steps") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const int R = 32;

    // Rows at 5, 6, 7: 6 shares its group with 7 in the step, so writes no compressed row.
    const HostStepTables a = compute_step_tables(table, 5, 3, R);
    CHECK(a.R == R);
    CHECK(a.rows == 3);
    CHECK(a.start_pos == 5);
    CHECK(a.positions == padded({5, 6, 7}, R));
    CHECK(a.group_pos2 == padded({4, 6, 6}, R));
    CHECK(a.visible2 == padded({3, 3, 4}, R));
    CHECK(a.visible1 == padded({6, 7, 8}, R));
    CHECK(a.valid_len2 == std::vector<std::uint32_t>{4});
    CHECK(a.valid_len1 == std::vector<std::uint32_t>{8});
    CHECK(a.window_rows == targets({5, 6, 7}, R));
    CHECK(a.compressed_rows2 == targets({2, X, 3}, R));
    CHECK(a.compressed_rows1 == targets({5, 6, 7}, R));
    CHECK(a.state_rows2 == targets({}, R));

    // One row at the even position 10: the partial row 5 and the state slot 0.
    const HostStepTables b = compute_step_tables(table, 10, 1, R);
    CHECK(b.compressed_rows2 == targets({5}, R));
    CHECK(b.state_rows2 == targets({0}, R));
    CHECK(b.valid_len2 == std::vector<std::uint32_t>{5});
    CHECK(b.visible2 == padded({5}, R));

    // Ring slots wrap at S.
    CHECK(compute_step_tables(table, 2'175, 2, R).window_rows == targets({2'175, 0}, R));
}

TEST_CASE("compute_step_tables: zero rows are all padding") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const HostStepTables t = compute_step_tables(table, 0, 0, 32);
    CHECK(t.positions == padded({}, 32));
    CHECK(t.valid_len2 == std::vector<std::uint32_t>{1});  // topk_large_indices' bound: at least 1
    CHECK(t.window_rows == targets({}, 32));
    CHECK(t.state_rows2 == targets({}, 32));
    for (int i = 0; i < 32; ++i) {
        CHECK(window_row(t, i) == listed(0, 0));
    }
}

TEST_CASE("compute_step_tables: head_row is 0 at the step's last row only") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const auto at_last = [](int rows, int R) {
        std::vector<std::uint32_t> v(static_cast<std::size_t>(R), X);
        if (rows > 0) {
            v[static_cast<std::size_t>(rows) - 1] = 0;
        }
        return v;
    };
    for (const auto [rows, R] : {std::pair{0, 2'048}, {1, 2'048}, {150, 2'048}, {2'048, 2'048}, {0, 32}, {32, 32}}) {
        CAPTURE(rows);
        CAPTURE(R);
        CHECK(compute_step_tables(table, 7, rows, R).head_row == at_last(rows, R));
    }
}

TEST_CASE("compute_step_tables: index_perm compacts the window, then the visible compressed rows") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    // The perm row: 0 .. w-1, then 128 .. 128+c-1, then the sentinel column 640 to the end.
    const auto expected = [](std::uint32_t w, std::uint32_t c) {
        std::vector<std::uint32_t> v;
        v.reserve(640);
        for (std::uint32_t k = 0; k < w; ++k) {
            v.push_back(k);
        }
        for (std::uint32_t k = 0; k < c; ++k) {
            v.push_back(128 + k);
        }
        v.resize(640, 640);
        return v;
    };
    const auto row = [](const std::vector<std::uint32_t>& perm, int i) {
        REQUIRE(perm.size() % 640 == 0);
        const auto first = perm.begin() + static_cast<std::ptrdiff_t>(i) * 640;
        return std::vector<std::uint32_t>(first, first + 640);
    };

    // Positions 5 .. 7 of a 32-row step, then padding.
    const HostStepTables a = compute_step_tables(table, 5, 3, 32);
    REQUIRE(a.index_perm0.size() == std::size_t{32} * 640);
    REQUIRE(a.index_perm1.size() == a.index_perm0.size());
    REQUIRE(a.index_perm2.size() == a.index_perm0.size());
    for (int i = 0; i < 3; ++i) {
        CAPTURE(i);
        const auto p = static_cast<std::uint32_t>(5 + i);
        CHECK(row(a.index_perm0, i) == expected(p + 1, 0));
        CHECK(row(a.index_perm1, i) == expected(p + 1, p + 1));
        CHECK(row(a.index_perm2, i) == expected(p + 1, (p + 1) / 2));
    }
    for (int i = 3; i < 32; ++i) {
        CAPTURE(i);
        for (const auto* perm : {&a.index_perm0, &a.index_perm1, &a.index_perm2}) {
            CHECK(row(*perm, i) == expected(1, 0));
        }
    }

    // A full window and more than 512 visible rows: 128 | 512.
    const HostStepTables b = compute_step_tables(table, 2'000, 1, 32);
    CHECK(row(b.index_perm0, 0) == expected(128, 0));
    CHECK(row(b.index_perm1, 0) == expected(128, 512));
    CHECK(row(b.index_perm2, 0) == expected(128, 512));
    const HostStepTables c = compute_step_tables(table, 700, 1, 32);
    CHECK(row(c.index_perm2, 0) == expected(128, 350));
}

TEST_CASE("compute_step_tables rejects rows outside the shape or the context") {
    const LayerTable table = LayerTable::build(model_args(), 4'096, 2'048);
    CHECK_THROWS_AS(compute_step_tables(table, 0, 33, 32), std::invalid_argument);
    CHECK_THROWS_AS(compute_step_tables(table, 0, -1, 32), std::invalid_argument);
    CHECK_THROWS_AS(compute_step_tables(table, 4'090, 7, 32), std::invalid_argument);
    CHECK_NOTHROW(compute_step_tables(table, 4'090, 6, 32));
}

TEST_CASE("compute_step_tables rejects a step that would overwrite a slot its own rows read") {
    // S = 160 at chunk 32: a row at p0 reads p0 - 127, so a step may write at most 160 - 127 = 33 rows.
    const LayerTable table = LayerTable::build(model_args(), 4'096, 32);
    CHECK_NOTHROW(compute_step_tables(table, 300, 33, 2'048));
    CHECK_THROWS_AS(compute_step_tables(table, 300, 34, 2'048), std::invalid_argument);
}

namespace {

// The device's shared attention state as the step tables address it, holding the position that last wrote
// each row (-1: never written). Each step goes through check_step, writes every target, then checks what
// each valid row would read (model.py 410-427, 458-486, 563-568).
class StateModel {
public:
    StateModel(const LayerTable& table, const Config& config) :
        table_(table),
        config_(config),
        ring_(table.ring_slots(), -1),
        compressed2_((config.context_length + 1) / 2, -1),
        compressed1_(config.context_length, -1) {}

    void step(Mode mode, int rows) {
        CAPTURE(position_);
        CAPTURE(rows);
        const std::vector<std::int32_t> tokens(rows, 1);
        const int R = check_step(
            Step{.mode = mode, .tokens = tokens, .start_pos = position_, .logits = Logits::None},
            position_,
            config_,
            129'280);
        const HostStepTables t = compute_step_tables(table_, position_, rows, R);
        REQUIRE(t.R == R);
        REQUIRE(t.rows == rows);

        // The odd first row of a step pools with the even row the step before left in the state.
        if (position_ % 2 == 1) {
            CHECK(state_ == position_ - 1);
        }
        check_targets(t.window_rows, rows, table_.ring_slots());
        check_targets(t.compressed_rows2, rows, compressed2_.size());
        check_targets(t.compressed_rows1, rows, compressed1_.size());
        check_targets(t.state_rows2, rows, 1);
        for (int i = 0; i < rows; ++i) {
            const std::int64_t p = position_ + i;
            write(ring_, t.window_rows[i], p);
            write(compressed2_, t.compressed_rows2[i], p);
            write(compressed1_, t.compressed_rows1[i], p);
            if (t.state_rows2[i] != kSentinel) {
                CHECK(i == rows - 1);
                CHECK(p % 2 == 0);
                state_ = p;
            }
        }

        for (int i = 0; i < rows; ++i) {
            const std::int64_t p = position_ + i;
            CAPTURE(p);
            CHECK(t.positions[i] == p);
            CHECK(t.group_pos2[i] == p - p % 2);
            check_window(t, i, p);
            CHECK(t.visible2[i] == (p + 1) / 2);
            CHECK(t.visible1[i] == p + 1);
            for (std::uint32_t j = 0; j < t.visible2[i]; ++j) {
                if (compressed2_[j] != 2 * j + 1) {
                    FAIL_CHECK("ratio-2 row " << j << " last written by " << compressed2_[j]);
                    break;
                }
            }
            for (std::uint32_t j = 0; j < t.visible1[i]; ++j) {
                if (compressed1_[j] != j) {
                    FAIL_CHECK("ratio-1 row " << j << " last written by " << compressed1_[j]);
                    break;
                }
            }
        }
        for (int i = rows; i < R; ++i) {
            CHECK(t.positions[i] == 0);
            CHECK(t.visible2[i] == 0);
            CHECK(window_row(t, i) == listed(0, 0));
        }
        CHECK(
            t.valid_len2 ==
            std::vector<std::uint32_t>{static_cast<std::uint32_t>(std::max<std::int64_t>((position_ + rows) / 2, 1))});
        CHECK(
            t.valid_len1 ==
            std::vector<std::uint32_t>{static_cast<std::uint32_t>(std::max<std::int64_t>(position_ + rows, 1))});
        position_ += rows;
    }

    std::int64_t position() const { return position_; }
    std::int64_t state() const { return state_; }

private:
    static void write(std::vector<std::int64_t>& rows, std::uint32_t target, std::int64_t p) {
        if (target != kSentinel) {
            rows.at(target) = p;
        }
    }

    // Distinct targets inside the destination; padding rows hold only the sentinel.
    static void check_targets(const std::vector<std::uint32_t>& targets, int rows, std::size_t size) {
        std::set<std::uint32_t> seen;
        for (std::size_t i = 0; i < targets.size(); ++i) {
            if (static_cast<int>(i) >= rows) {
                CHECK(targets[i] == kSentinel);
            } else if (targets[i] != kSentinel) {
                CHECK(targets[i] < size);
                CHECK(seen.insert(targets[i]).second);
            }
        }
    }

    // The listed slots hold exactly max(0, p - 127) .. p, valid entries first.
    void check_window(const HostStepTables& t, int i, std::int64_t p) const {
        const std::vector<std::uint32_t> slots = window_row(t, i);
        std::vector<std::int64_t> held;
        std::size_t n = 0;
        for (; n < slots.size() && slots[n] != kSentinel; ++n) {
            held.push_back(ring_.at(slots[n]));
        }
        for (std::size_t k = n; k < slots.size(); ++k) {
            CHECK(slots[k] == kSentinel);
        }
        std::sort(held.begin(), held.end());
        std::vector<std::int64_t> expected;
        for (std::int64_t q = std::max<std::int64_t>(0, p - 127); q <= p; ++q) {
            expected.push_back(q);
        }
        CHECK(held == expected);
    }

    const LayerTable& table_;
    Config config_;
    std::int64_t position_ = 0;
    std::vector<std::int64_t> ring_, compressed2_, compressed1_;
    std::int64_t state_ = -1;
};

}  // namespace

TEST_CASE("ring model: a step sequence that wraps the ring twice") {
    const Config config{};
    const LayerTable table = LayerTable::build(model_args(), config.context_length, config.chunk_tokens);
    StateModel model(table, config);
    model.step(Mode::Prefill, 2'048);
    model.step(Mode::Prefill, 2'048);
    model.step(Mode::Prefill, 1'000);  // R = 2,048, 1,048 padding rows
    model.step(Mode::Prefill, 20);     // R = 32
    for (int i = 0; i < 40; ++i) {
        model.step(Mode::Decode, 1);
    }
    for (int i = 0; i < 4; ++i) {
        model.step(Mode::Score, 16);
    }
    CHECK(model.position() == 5'220);
    CHECK(model.position() > 2 * table.ring_slots());
}

TEST_CASE("ring model: the compressor state after a prefill (model.py 467-472)") {
    const Config config{};
    const LayerTable table = LayerTable::build(model_args(), config.context_length, config.chunk_tokens);
    for (int rows : {21, 20, 1'001, 1'000}) {
        CAPTURE(rows);
        StateModel model(table, config);
        model.step(Mode::Prefill, rows);
        // Odd length: slot 0 holds the last token; even: untouched.
        CHECK(model.state() == (rows % 2 == 1 ? rows - 1 : -1));
        model.step(Mode::Decode, 1);  // the odd first row pools with it
    }
}

TEST_CASE("check_step returns R and rejects bad steps") {
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048};
    const int vocab = 129'280;
    const auto r_of = [&](Mode mode, int rows, std::int64_t start_pos = 0, Logits logits = Logits::Last) {
        const std::vector<std::int32_t> tokens(rows, 7);
        return check_step(Step{mode, tokens, start_pos, logits}, start_pos, config, vocab);
    };
    CHECK(r_of(Mode::Decode, 1) == 32);
    CHECK(r_of(Mode::Score, 16) == 32);
    CHECK(r_of(Mode::Prefill, 32) == 32);
    CHECK(r_of(Mode::Prefill, 33) == 2'048);
    CHECK(r_of(Mode::Score, 16, 0, Logits::All) == 32);

    CHECK_THROWS_AS(r_of(Mode::Prefill, 0), std::invalid_argument);
    CHECK_THROWS_AS(r_of(Mode::Decode, 2), std::invalid_argument);
    CHECK_THROWS_AS(r_of(Mode::Score, 17), std::invalid_argument);
    CHECK_THROWS_AS(r_of(Mode::Prefill, 2'049), std::invalid_argument);
    for (std::int32_t token : {-1, vocab}) {
        CAPTURE(token);
        const std::vector<std::int32_t> tokens{3, token};
        CHECK_THROWS_AS(
            check_step(Step{Mode::Prefill, tokens, 0, Logits::Last}, 0, config, vocab), std::invalid_argument);
    }
    const std::vector<std::int32_t> one{5};
    CHECK(check_step(Step{Mode::Decode, one, 100, Logits::Last}, 100, config, vocab) == 32);
    CHECK(check_step(Step{Mode::Decode, one, 0, Logits::Last}, 100, config, vocab) == 32);
    CHECK_THROWS_AS(check_step(Step{Mode::Decode, one, 99, Logits::Last}, 100, config, vocab), std::invalid_argument);
    CHECK(check_step(Step{Mode::Decode, one, 4'095, Logits::Last}, 4'095, config, vocab) == 32);
    CHECK_THROWS_AS(
        check_step(Step{Mode::Decode, one, 4'096, Logits::Last}, 4'096, config, vocab), std::invalid_argument);
    CHECK_THROWS_AS(r_of(Mode::Prefill, 2'048, 2'049), std::invalid_argument);
    CHECK_THROWS_AS(r_of(Mode::Prefill, 2'048, 0, Logits::All), std::invalid_argument);
}

TEST_CASE("check_step: full_from is 0 or rows, and rows only on a layer-skip chunk of Prefill rows without logits") {
    const Config on{.context_length = 8'192, .chunk_tokens = 2'048, .layer_skip = true};
    const int vocab = 129'280;
    const std::vector<std::int32_t> chunk(2'048, 7), part(32, 7), tail(40, 7);
    const auto step = [](std::span<const std::int32_t> tokens, std::size_t from, Logits logits = Logits::None) {
        return Step{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = logits, .full_from = from};
    };
    CHECK(check_step(step(chunk, 2'048), 0, on, vocab) == 2'048);
    CHECK(check_step(step(tail, 40), 0, on, vocab) == 2'048);  // a short chunk at the chunk shape
    CHECK(check_step(step(chunk, 0, Logits::Last), 0, on, vocab) == 2'048);
    const auto refused = [&](const Step& s, const Config& c, const std::string& part_of_message) {
        CAPTURE(part_of_message);
        try {
            (void)check_step(s, 0, c, vocab);
            FAIL("accepted");
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.find(part_of_message) != std::string::npos);
        }
    };
    refused(step(chunk, 1'000), on, "full_from");                   // a partial chunk: variant (a) only
    refused(step(chunk, 2'049), on, "full_from");                   // past the rows
    refused(step(chunk, 2'048, Logits::Last), on, "Logits::None");  // the last row has no logits
    refused(step(part, 32), on, "chunk step");                      // the 32-row shape
    refused(step(chunk, 2'048), Config{.context_length = 8'192, .chunk_tokens = 2'048}, "layer_skip");
    const Step decode{
        .mode = Mode::Decode,
        .tokens = std::span(chunk).first(1),
        .start_pos = 0,
        .logits = Logits::None,
        .full_from = 1};
    refused(decode, on, "Prefill");
    // A sweep (rows over chunk_tokens) never skips.
    const std::vector<std::int32_t> swept(4'096, 7);
    refused(
        step(swept, 4'096),
        Config{.context_length = 8'192, .chunk_tokens = 2'048, .sweep_tokens = 4'096, .layer_skip = true},
        "Prefill Sweep");
    // Per-row steps: every row Prefill.
    const std::vector<std::int32_t> sessions(2'048, 0);
    std::vector<std::int64_t> positions(2'048);
    std::iota(positions.begin(), positions.end(), 0);
    std::vector<Mode> modes(2'048, Mode::Prefill);
    const Config rows_on{.context_length = 8'192, .chunk_tokens = 2'048, .sessions = 2, .layer_skip = true};
    const std::array<std::int64_t, 2> at{0, 0};
    Step rows = step(chunk, 2'048);
    rows.sessions = sessions;
    rows.positions = positions;
    rows.modes = modes;
    CHECK(check_step(rows, at, rows_on, vocab) == 2'048);
}

TEST_CASE("check_step rule 4: a prefill Step of one Session has up to sweep_tokens rows, at the chunk shape") {
    const Config config{.context_length = 8'192, .chunk_tokens = 128, .sweep_tokens = 512};
    const int vocab = 129'280;
    const auto r_of = [&](int rows, std::int64_t start_pos = 0) {
        const std::vector<std::int32_t> tokens(rows, 7);
        return check_step(Step{Mode::Prefill, tokens, start_pos, Logits::Last}, start_pos, config, vocab);
    };
    CHECK(r_of(129) == 128);
    CHECK(r_of(429) == 128);
    CHECK(r_of(512, 100) == 128);
    CHECK_THROWS_AS(r_of(513), std::invalid_argument);
    // No sweep: 0 and chunk_tokens both cap at chunk_tokens.
    for (const int sweep : {0, 128}) {
        CAPTURE(sweep);
        const Config chunk{.context_length = 8'192, .chunk_tokens = 128, .sweep_tokens = sweep};
        const std::vector<std::int32_t> tokens(129, 7);
        CHECK_THROWS_AS(
            check_step(Step{Mode::Prefill, tokens, 0, Logits::Last}, 0, chunk, vocab), std::invalid_argument);
    }
    // A score window and a decode row keep their caps.
    const std::vector<std::int32_t> two(2, 7), seventeen(17, 7);
    CHECK_THROWS_AS(check_step(Step{Mode::Decode, two, 0, Logits::Last}, 0, config, vocab), std::invalid_argument);
    CHECK_THROWS_AS(check_step(Step{Mode::Score, seventeen, 0, Logits::Last}, 0, config, vocab), std::invalid_argument);
}

TEST_CASE("sweep_chunks cuts a Step into the chunk steps of R rows") {
    using ttiom::dense::sweep_chunks;
    std::vector<std::int32_t> tokens(3 * 128 + 45);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        tokens[i] = static_cast<std::int32_t>(1'000 + i);
    }
    const Step sweep{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 50, .logits = Logits::Last};
    const auto chunks = sweep_chunks(sweep, 128);
    REQUIRE(chunks.size() == 4);
    for (std::size_t c = 0; c < chunks.size(); ++c) {
        CAPTURE(c);
        const auto& ch = chunks[c];
        const int first = static_cast<int>(c) * 128;
        const int rows = c < 3 ? 128 : 45;
        CHECK(ch.first_row == first);
        CHECK(ch.rows == rows);
        CHECK(ch.step.mode == Mode::Prefill);
        CHECK(ch.step.start_pos == 50 + first);
        CHECK(ch.step.logits == (c == 3 ? Logits::Last : Logits::None));
        REQUIRE(ch.step.tokens.size() == static_cast<std::size_t>(rows));
        CHECK(ch.step.tokens.data() == tokens.data() + first);
        CHECK(ch.step.sessions.empty());
        CHECK(ch.step.positions.empty());
        CHECK(ch.step.modes.empty());
    }
    // A Step of up to R rows is its own one chunk.
    const auto one = sweep_chunks(
        Step{.mode = Mode::Prefill, .tokens = std::span(tokens).first(100), .start_pos = 0, .logits = Logits::None},
        128);
    REQUIRE(one.size() == 1);
    CHECK(one[0].rows == 100);
    CHECK(one[0].step.start_pos == 0);

    // Per-row fields: the chunk's rows of each, its first row's position as start_pos.
    const int n = 300;
    const std::vector<std::int32_t> sessions(n, 2);
    std::vector<std::int64_t> positions(n);
    for (int i = 0; i < n; ++i) {
        positions[static_cast<std::size_t>(i)] = 7 + i;
    }
    const std::vector<Mode> modes(n, Mode::Prefill);
    const Step rows{
        .mode = Mode::Prefill,
        .tokens = std::span(tokens).first(n),
        .start_pos = 7,
        .logits = Logits::None,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    const auto per_row = sweep_chunks(rows, 128);
    REQUIRE(per_row.size() == 3);
    CHECK(per_row[2].rows == 44);
    CHECK(per_row[2].step.start_pos == 7 + 256);
    CHECK(per_row[2].step.logits == Logits::None);
    CHECK(per_row[1].step.positions.data() == positions.data() + 128);
    CHECK(per_row[1].step.sessions.size() == 128);
    CHECK(per_row[1].step.modes.size() == 128);
    CHECK_THROWS_AS(sweep_chunks(rows, 0), std::invalid_argument);
}

namespace {

// A step with per-row fields, built one Session's part at a time; start_pos and mode are row 0's.
struct RowStep {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<Mode> modes;
    std::vector<std::uint8_t> logit_rows;
    Logits logits = Logits::All;

    // `rows` rows of Session s at first, first + 1, ...; marked: logit_rows 1.
    RowStep& add(int s, std::int64_t first, int rows, Mode mode, bool marked = false) {
        for (int i = 0; i < rows; ++i) {
            tokens.push_back(7);
            sessions.push_back(s);
            positions.push_back(first + i);
            modes.push_back(mode);
            logit_rows.push_back(marked ? 1 : 0);
        }
        return *this;
    }
    Step step() const {
        return Step{
            .mode = modes.empty() ? Mode::Decode : modes[0],
            .tokens = tokens,
            .start_pos = positions.empty() ? 0 : positions[0],
            .logits = logits,
            .sessions = sessions,
            .positions = positions,
            .modes = modes,
            .logit_rows = logit_rows};
    }
};

const Config kRowConfig{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 4};
constexpr int kVocab = 129'280;
const std::vector<std::int64_t> kSessionPositions{101, 200, 300, 50};

// Decision 1 of the Issue's plan: a score window (Session 2), a prompt restarting at 0 (Session 3), decode rows
// at an odd and an even position (Sessions 0, 1); 28 rows, the score rows marked.
RowStep mixed_step() {
    RowStep r;
    r.add(2, 300, 16, Mode::Score, true).add(3, 0, 10, Mode::Prefill).add(0, 101, 1, Mode::Decode);
    r.add(1, 200, 1, Mode::Decode);
    return r;
}

int check_rows(const Step& step, const Config& config = kRowConfig) {
    return check_step(step, kSessionPositions, config, kVocab);
}

}  // namespace

TEST_CASE("check_step: valid mixed steps return R") {
    CHECK(check_rows(mixed_step().step()) == 32);

    RowStep chunk;
    chunk.logits = Logits::Last;
    chunk.add(1, 200, 2'048, Mode::Prefill);
    chunk.logit_rows.clear();
    CHECK(check_rows(chunk.step()) == 2'048);
}

TEST_CASE("check_step per-row rules reject each bad step with std::invalid_argument") {
    using doctest::Contains;
    const auto rejects = [](const RowStep& r, const char* what) {
        CAPTURE(what);
        CHECK_THROWS_WITH_AS(check_rows(r.step()), Contains(what), std::invalid_argument);
    };
    const auto rejects_step = [](const Step& s, const char* what) {
        CAPTURE(what);
        CHECK_THROWS_WITH_AS(check_rows(s), Contains(what), std::invalid_argument);
    };
    const RowStep base = mixed_step();
    REQUIRE(check_rows(base.step()) == 32);

    SUBCASE("rule 1: a span of the wrong length") {
        RowStep r = base;
        r.positions.pop_back();
        rejects_step(r.step(), "per-row fields");
        RowStep l = base;
        l.logit_rows.pop_back();
        rejects(l, "logit_rows needs");
    }
    SUBCASE("rule 1: only two of sessions, positions and modes") {
        Step s = base.step();
        s.modes = {};
        rejects_step(s, "per-row fields");
    }
    SUBCASE("rule 1: a logit_rows entry of 2") {
        RowStep r = base;
        r.logit_rows[3] = 2;
        rejects(r, "logit_rows entry 2");
    }
    SUBCASE("rule 2: sessions -1 and 4") {
        for (const int s : {-1, 4}) {
            RowStep r = base;
            r.sessions.back() = s;
            rejects(r, "is outside [0, 4)");
        }
    }
    SUBCASE("rule 3: a Session split by another Session's row") {
        RowStep r;
        r.add(2, 300, 8, Mode::Score, true).add(0, 101, 1, Mode::Decode).add(2, 308, 8, Mode::Score, true);
        rejects(r, "not contiguous");
    }
    SUBCASE("rule 3: a gap in a Session's positions") {
        RowStep r = base;
        for (std::size_t i = 21; i < 26; ++i) {  // Session 3's rows 5..9: positions 6..10
            ++r.positions[i];
        }
        rejects(r, "not consecutive");
    }
    SUBCASE("rule 3: a first row neither at the Session's position nor at 0") {
        RowStep r;
        r.add(2, 301, 16, Mode::Score, true).add(3, 0, 10, Mode::Prefill).add(0, 101, 1, Mode::Decode);
        rejects(r, "neither its position 300 nor 0");
    }
    SUBCASE("rule 4: two modes in one Session") {
        RowStep r = base;
        r.modes[20] = Mode::Score;  // one of Session 3's prompt rows
        rejects(r, "two modes");
    }
    SUBCASE("rule 4: Decode of 2 rows") {
        RowStep r;
        r.add(2, 300, 16, Mode::Score, true).add(0, 101, 2, Mode::Decode);
        rejects(r, "a decode part has 1 row");
    }
    SUBCASE("rule 4: Score of 17") {
        RowStep r;
        r.add(2, 300, 17, Mode::Score, true).add(0, 101, 1, Mode::Decode);
        rejects(r, "at most 16 rows");
    }
    SUBCASE("rule 4: a Prefill of 2,049 rows of one Session") {
        RowStep r;
        r.logits = Logits::Last;
        r.add(0, 0, 2'049, Mode::Prefill);
        r.logit_rows.clear();
        rejects(r, "exceeds 2048");
    }
    SUBCASE("rule 4 or 5: a Prefill of 33 rows next to another Session") {
        RowStep r;
        r.logits = Logits::None;
        r.add(0, 0, 33, Mode::Prefill).add(1, 200, 1, Mode::Decode);
        r.logit_rows.clear();
        CHECK_THROWS_AS(check_rows(r.step()), std::invalid_argument);
    }
    SUBCASE("rule 5: 33 rows of two Sessions (a chunk of two Sessions, § 8.2.7 row 3)") {
        RowStep r;
        r.logits = Logits::None;
        r.add(0, 0, 32, Mode::Prefill).add(1, 200, 1, Mode::Decode);
        r.logit_rows.clear();
        rejects(r, "more than 32 rows need one Session");
    }
    SUBCASE("rule 6: a row at position 4,096") {
        RowStep r;
        r.add(2, 300, 16, Mode::Score, true).add(1, 4'096, 1, Mode::Decode);
        const std::vector<std::int64_t> positions{101, 4'096, 300, 50};
        CHECK_THROWS_WITH_AS(
            check_step(r.step(), positions, kRowConfig, kVocab),
            Contains("past context_length"),
            std::invalid_argument);
        RowStep ok;
        ok.add(2, 300, 16, Mode::Score, true).add(1, 4'095, 1, Mode::Decode);
        const std::vector<std::int64_t> last{101, 4'095, 300, 50};
        CHECK(check_step(ok.step(), last, kRowConfig, kVocab) == 32);
    }
    SUBCASE("rule 7: logit_rows with Logits::Last") {
        RowStep r;
        r.logits = Logits::Last;
        r.add(3, 0, 10, Mode::Prefill);
        rejects(r, "logit_rows need Logits::All");
    }
    SUBCASE("rule 7: Logits::Last with two Sessions") {
        RowStep r = base;
        r.logits = Logits::Last;
        r.logit_rows.clear();
        rejects(r, "Logits::Last needs one Session");
    }
    SUBCASE("rule 7: start_pos or mode other than row 0's") {
        Step s = base.step();
        s.start_pos = 0;
        rejects_step(s, "start_pos 0 is not row 0's position");
        Step m = base.step();
        m.mode = Mode::Prefill;
        rejects_step(m, "mode prefill is not row 0's mode");
    }
}

TEST_CASE("check_step: per-row fields of v1's step at one Session give v1's R") {
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048};
    struct V1 {
        Mode mode;
        int rows;
        std::int64_t start_pos, position;
        Logits logits;
    };
    for (const V1& v : {
             V1{Mode::Decode, 1, 100, 100, Logits::Last},
             V1{Mode::Decode, 1, 0, 100, Logits::Last},
             V1{Mode::Score, 16, 40, 40, Logits::All},
             V1{Mode::Prefill, 32, 0, 0, Logits::Last},
             V1{Mode::Prefill, 33, 0, 0, Logits::Last},
             V1{Mode::Prefill, 2'048, 2'048, 2'048, Logits::None},
         }) {
        CAPTURE(v.rows);
        CAPTURE(v.start_pos);
        RowStep r;
        r.logits = v.logits;
        r.add(0, v.start_pos, v.rows, v.mode);
        r.logit_rows.clear();
        const std::vector<std::int32_t> tokens(static_cast<std::size_t>(v.rows), 7);
        const int empty = check_step(Step{v.mode, tokens, v.start_pos, v.logits}, v.position, config, kVocab);
        const std::vector<std::int64_t> position{v.position};
        CHECK(check_step(r.step(), position, config, kVocab) == empty);
    }
}

TEST_CASE("check_step: a positions span of the wrong size throws") {
    const std::vector<std::int32_t> one{5};
    const Step decode{Mode::Decode, one, 0, Logits::Last};
    const std::vector<std::int64_t> two{0, 0};
    CHECK_THROWS_AS(check_step(decode, two, Config{}, kVocab), std::invalid_argument);
    CHECK_THROWS_AS(check_step(mixed_step().step(), two, kRowConfig, kVocab), std::invalid_argument);
    const std::vector<std::int64_t> four{0, 0, 0, 0};
    CHECK_THROWS_AS(check_step(decode, four, Config{}, kVocab), std::invalid_argument);
    CHECK(check_step(decode, four, kRowConfig, kVocab) == 32);
}

namespace {

// The names of the tables a changed_tables() mask sets.
std::set<std::string> named(std::uint32_t mask) {
    std::set<std::string> names;
    for (std::size_t i = 0; i < ttiom::dense::kStepTables; ++i) {
        if (((mask >> i) & 1U) != 0) {
            names.emplace(ttiom::dense::kStepTableNames.at(i));
        }
    }
    return names;
}

}  // namespace

TEST_CASE("changed_tables: a decode step past position 1,023 changes only the tables that depend on its parity") {
    using ttiom::dense::changed_tables;
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const auto at = [&](std::int64_t p) { return compute_step_tables(table, p, 1, 32); };
    // Every step: p, its window, its ring slot, its compressed ratio-4 row, the counts of p + 1 and the ratio-2
    // state slot (written at an even p only).
    const std::set<std::string> every{
        "positions", "window_slots", "visible1", "valid_len1", "window_rows", "compressed_rows1", "state_rows2"};
    std::set<std::string> odd = every;  // 4,000 → 4,001: (p + 1) div 2 moves
    odd.insert({"visible2", "valid_len2"});
    std::set<std::string> even = every;  // 4,001 → 4,002: p − p mod 2 and p div 2 move
    even.insert({"group_pos2", "compressed_rows2"});
    CHECK(named(changed_tables(at(4'000), at(4'001))) == odd);
    CHECK(named(changed_tables(at(4'001), at(4'002))) == even);
    std::set<std::string> block = even;  // 4,007 → 4,008: a new candidate block of 8
    block.insert("candidate_pin");
    CHECK(named(changed_tables(at(4'007), at(4'008))) == block);
    CHECK(changed_tables(at(4'001), at(4'001)) == 0);
    // Before position 1,023 the index lists still grow.
    CHECK(named(changed_tables(at(600), at(601))).contains("index_perm2"));
    CHECK_FALSE(named(changed_tables(at(1'100), at(1'101))).contains("index_perm2"));
}

TEST_CASE("changed_tables: from the zero-filled allocation, a first step writes every table that is not all zero") {
    using ttiom::dense::changed_tables;
    using ttiom::dense::zero_step_tables;
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const HostStepTables zeros = zero_step_tables(32);
    CHECK(zeros.R == 32);
    CHECK(zeros.positions == std::vector<std::uint32_t>(32, 0));
    CHECK(zeros.index_perm1 == std::vector<std::uint32_t>(std::size_t{32} * 640, 0));
    CHECK(zeros.valid_len1 == std::vector<std::uint32_t>{0});
    CHECK(named(changed_tables(zeros, compute_step_tables(table, 0, 5, 32))).size() == 16);
    // The warm-up's all-padding tables: the counts and positions stay 0, the valid lengths become 1.
    const std::set<std::string> padding = named(changed_tables(zeros, compute_step_tables(table, 0, 0, 32)));
    CHECK(padding.size() == 12);
    for (const char* name : {"positions", "group_pos2", "visible2", "visible1"}) {
        CAPTURE(name);
        CHECK_FALSE(padding.contains(name));
    }
    CHECK(padding.contains("valid_len2"));
    CHECK(padding.contains("valid_len1"));
}

TEST_CASE("changed_tables: a step with fewer rows rewrites the rows that turned into padding") {
    using ttiom::dense::changed_tables;
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const HostStepTables window = compute_step_tables(table, 2'000, 16, 32);  // a score window
    const HostStepTables decode = compute_step_tables(table, 2'016, 1, 32);
    const std::set<std::string> changed = named(changed_tables(window, decode));
    // head_row's 0 moves from row 15 to row 0; candidate_pin's rows 1..15 turn to sentinels.
    for (const char* name : {"head_row", "candidate_pin", "positions", "index_perm0", "index_perm2"}) {
        CAPTURE(name);
        CHECK(changed.contains(name));
    }
}

namespace {

// The 16 v1 tables, R, rows and start_pos of `got` equal the reference's.
void check_v1_tables(const HostStepTables& got, const HostStepTables& ref) {
    CHECK(got.R == ref.R);
    CHECK(got.rows == ref.rows);
    CHECK(got.start_pos == ref.start_pos);
    for (std::size_t i = 0; i < ttiom::dense::kV1StepTables; ++i) {
        CAPTURE(ttiom::dense::kStepTableNames.at(i));
        CHECK(got.*ttiom::dense::kStepTableMembers.at(i) == ref.*ttiom::dense::kStepTableMembers.at(i));
    }
}

// The tables after index_perm2 are empty.
void check_no_rows_tables(const HostStepTables& t) {
    for (std::size_t i = ttiom::dense::kV1StepTables; i < ttiom::dense::kStepTables; ++i) {
        CAPTURE(ttiom::dense::kStepTableNames.at(i));
        CHECK((t.*ttiom::dense::kStepTableMembers.at(i)).empty());
    }
}

Mode mode_of(ttiom::test::dense::Shape shape) {
    using ttiom::test::dense::Shape;
    switch (shape) {
        case Shape::Chunk:
        case Shape::Rows32: return Mode::Prefill;
        case Shape::Score16: return Mode::Score;
        case Shape::Decode: return Mode::Decode;
    }
    return Mode::Prefill;
}

}  // namespace

TEST_CASE("compute_step_tables at one Session equals v1 over dense_fast()") {
    using ttiom::dense::changed_tables;
    using ttiom::dense::step_shape;
    namespace sel = ttiom::test::dense;
    for (const int chunk : {2'048, 512}) {
        CAPTURE(chunk);
        const LayerTable table = LayerTable::build(model_args(), 131'072, chunk);
        std::size_t steps = 0;
        for (const sel::Run& run : sel::dense_fast().runs) {
            for (const sel::Schedule& schedule : run.schedules) {
                HostStepTables last_got, last_explicit, last_ref;
                for (const sel::PlannedStep& planned : schedule.steps(chunk)) {
                    CAPTURE(planned.start);
                    CAPTURE(planned.rows);
                    const int rows = static_cast<int>(planned.rows);
                    const int R = step_shape(rows, chunk);
                    const HostStepTables ref = v1_step_tables(table, planned.start, rows, R);
                    const HostStepTables got = compute_step_tables(table, planned.start, rows, R);
                    RowStep r;
                    r.add(0, planned.start, rows, mode_of(planned.shape));
                    const HostStepTables got_explicit = compute_step_tables(table, r.step(), R);
                    check_v1_tables(got, ref);
                    check_v1_tables(got_explicit, ref);
                    check_no_rows_tables(got);
                    check_no_rows_tables(got_explicit);
                    if (steps > 0 && last_ref.R == R) {
                        CHECK(changed_tables(last_got, got) == changed_tables(last_ref, ref));
                        CHECK(changed_tables(last_explicit, got_explicit) == changed_tables(last_ref, ref));
                    }
                    last_got = got;
                    last_explicit = got_explicit;
                    last_ref = ref;
                    ++steps;
                }
            }
        }
        CHECK(steps > 0);
    }
}

namespace {

// The 4-Session layout of the tests below: C = 4,096, chunk 2,048, so stride_2 = 2,048, stride_1 = 4,096 and
// Session s's ring at s · 160 (docs/architecture.md § 8.2.2).
const Config kFourConfig{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 4};
LayerTable four_sessions() { return LayerTable::build(model_args(), 4'096, 2'048, 4); }

// One Session's part of a step: rows [a, a + n) from position p0.
struct Part {
    int s;
    int a, n;
    std::int64_t p0;
    Mode mode;
};

// Step 1 of acceptance.md: a score window, a prompt restarting at 0, decode rows past 512 visible and at an odd
// position; 28 rows, 4 padding.
const std::vector<Part> kStep1{
    {2, 0, 16, 1'001, Mode::Score},
    {0, 16, 10, 0, Mode::Prefill},
    {3, 26, 1, 4'000, Mode::Decode},
    {1, 27, 1, 1'537, Mode::Decode},
};
const std::vector<std::int64_t> kStep1Positions{500, 1'537, 1'001, 4'000};  // each Session's position before it

// Step 2: the Sessions after step 1 in another order; Session 1's last row even, the others' odd; 23 rows.
const std::vector<Part> kStep2{
    {1, 0, 1, 1'538, Mode::Decode},
    {3, 1, 5, 4'001, Mode::Prefill},
    {0, 6, 16, 10, Mode::Score},
    {2, 22, 1, 1'017, Mode::Decode},
};
const std::vector<std::int64_t> kStep2Positions{10, 1'538, 1'017, 4'001};

RowStep row_step(const std::vector<Part>& parts) {
    RowStep r;
    for (const Part& part : parts) {
        r.add(part.s, part.p0, part.n, part.mode);
    }
    return r;
}

// Row i of a per-row table of R rows.
std::vector<std::uint32_t> row_of(const std::vector<std::uint32_t>& table, int R, int i) {
    const std::size_t width = table.size() / static_cast<std::size_t>(R);
    const auto first = table.begin() + static_cast<std::ptrdiff_t>(i * width);
    return {first, first + static_cast<std::ptrdiff_t>(width)};
}

// v + offset, kSentinel entries kept.
std::vector<std::uint32_t> offset(std::vector<std::uint32_t> v, std::uint32_t by) {
    for (std::uint32_t& e : v) {
        if (e != X) {
            e += by;
        }
    }
    return v;
}

// The per-row v1 tables (all but valid_len2 and valid_len1).
std::vector<std::size_t> per_row_tables() {
    std::vector<std::size_t> v;
    for (std::size_t i = 0; i < ttiom::dense::kV1StepTables; ++i) {
        const std::string_view name = ttiom::dense::kStepTableNames.at(i);
        if (name != "valid_len2" && name != "valid_len1") {
            v.push_back(i);
        }
    }
    return v;
}

// Each Session's rows against v1 on its own (S = 160) with § 8.2.2's offsets as literals; padding rows as v1's.
void check_against_v1(const HostStepTables& got, const std::vector<Part>& parts) {
    using ttiom::dense::kStepTableMembers;
    using ttiom::dense::kStepTableNames;
    const LayerTable alone = LayerTable::build(model_args(), 4'096, 32);
    REQUIRE(alone.ring_slots() == 160);
    int rows = 0;
    for (const Part& part : parts) {
        CAPTURE(part.s);
        const auto s = static_cast<std::uint32_t>(part.s);
        const HostStepTables ref = v1_step_tables(alone, part.p0, part.n, 32);
        for (int k = 0; k < part.n; ++k) {
            CAPTURE(k);
            const int i = part.a + k;
            const auto at = [&](auto member, const HostStepTables& t, int r) { return row_of(t.*member, 32, r); };
            CHECK(
                at(&HostStepTables::window_slots, got, i) ==
                offset(at(&HostStepTables::window_slots, ref, k), s * 160));
            CHECK(
                at(&HostStepTables::window_rows, got, i) == offset(at(&HostStepTables::window_rows, ref, k), s * 160));
            CHECK(
                at(&HostStepTables::compressed_rows2, got, i) ==
                offset(at(&HostStepTables::compressed_rows2, ref, k), s * 2'048));
            CHECK(
                at(&HostStepTables::compressed_rows1, got, i) ==
                offset(at(&HostStepTables::compressed_rows1, ref, k), s * 4'096));
            CHECK(at(&HostStepTables::state_rows2, got, i) == offset(at(&HostStepTables::state_rows2, ref, k), 2 * s));
            CHECK(
                at(&HostStepTables::candidate_pin, got, i) ==
                offset(at(&HostStepTables::candidate_pin, ref, k), s * 512));
            CHECK(at(&HostStepTables::visible2, got, i) == offset(at(&HostStepTables::visible2, ref, k), s * 2'048));
            CHECK(at(&HostStepTables::visible1, got, i) == offset(at(&HostStepTables::visible1, ref, k), s * 4'096));
            for (auto member :
                 {&HostStepTables::positions,
                  &HostStepTables::group_pos2,
                  &HostStepTables::index_perm0,
                  &HostStepTables::index_perm1,
                  &HostStepTables::index_perm2}) {
                CHECK(at(member, got, i) == at(member, ref, k));
            }
        }
        rows += part.n;
    }
    REQUIRE(got.rows == rows);
    const HostStepTables padding = v1_step_tables(alone, 0, 0, 32);
    for (int i = rows; i < 32; ++i) {
        CAPTURE(i);
        for (const std::size_t t : per_row_tables()) {
            CAPTURE(kStepTableNames.at(t));
            CHECK(row_of(got.*kStepTableMembers.at(t), 32, i) == row_of(padding.*kStepTableMembers.at(t), 32, i));
        }
    }
    for (int i = 0; i < 32; ++i) {
        CHECK(got.head_row[static_cast<std::size_t>(i)] == (i == rows - 1 ? 0 : X));
    }
}

}  // namespace

TEST_CASE("compute_step_tables: a chunk at 4 Sessions gets v1's tables for its Session") {
    RowStep r;
    r.logits = Logits::Last;
    r.add(3, 2'048, 2'048, Mode::Prefill);
    r.logit_rows.clear();
    REQUIRE(check_step(r.step(), std::vector<std::int64_t>{0, 0, 0, 2'048}, kFourConfig, kVocab) == 2'048);
    const HostStepTables got = compute_step_tables(four_sessions(), r.step(), 2'048);
    check_v1_tables(got, v1_step_tables(LayerTable::build(model_args(), 4'096, 2'048), 2'048, 2'048, 2'048));
    check_no_rows_tables(got);
}

TEST_CASE("compute_step_tables at 4 Sessions rejects rows past R, a Session past N and positions past C") {
    const LayerTable table = four_sessions();
    const auto rejects = [&](const RowStep& r, int R = 32) {
        CHECK_THROWS_AS(compute_step_tables(table, r.step(), R), std::invalid_argument);
    };
    RowStep rows33;
    rows33.add(0, 0, 33, Mode::Prefill);
    rejects(rows33);
    RowStep session4;
    session4.add(1, 10, 1, Mode::Decode).add(4, 10, 1, Mode::Decode);
    rejects(session4);
    RowStep chunk_session4;
    chunk_session4.add(4, 0, 100, Mode::Prefill);
    rejects(chunk_session4, 2'048);
    RowStep past;
    past.add(2, 4'095, 1, Mode::Decode);
    CHECK_NOTHROW(compute_step_tables(table, past.step(), 32));
    past.positions[0] = 4'096;
    rejects(past);
    past.positions[0] = -1;
    rejects(past);
    RowStep short_span = row_step(kStep1);
    Step step = short_span.step();
    step.sessions = step.sessions.first(10);
    CHECK_THROWS_AS(compute_step_tables(table, step, 32), std::invalid_argument);
    CHECK_THROWS_AS(compute_step_tables(table, 4'095, 2, 32), std::invalid_argument);
}

TEST_CASE("compute_step_tables: several Sessions in one 32-row step against v1 on each Session alone") {
    const LayerTable table = four_sessions();
    for (const auto& [parts, positions] : {std::pair{kStep1, kStep1Positions}, std::pair{kStep2, kStep2Positions}}) {
        const RowStep r = row_step(parts);
        REQUIRE(check_step(r.step(), positions, kFourConfig, kVocab) == 32);
        check_against_v1(compute_step_tables(table, r.step(), 32), parts);
    }
}

TEST_CASE("compute_step_tables: the new tables and valid lengths of several Sessions") {
    const LayerTable table = four_sessions();
    // Per Session: {ranges2}, {ranges1} = {s · 2,048, (P_s + 1) div 2}, {s · 4,096, P_s + 1}.
    struct Expected {
        std::vector<Part> parts;
        std::vector<std::array<std::uint32_t, 4>> ranges;  // per part
        std::uint32_t valid2, valid1;
        std::vector<std::uint32_t> partner, state_src;
    };
    const std::vector<std::uint32_t> partner1 = [] {
        std::vector<std::uint32_t> v(32, X);
        for (std::uint32_t i = 0; i < 15; ++i) {
            v[i] = i + 1;
        }
        for (std::uint32_t i = 16; i < 25; ++i) {
            v[i] = i + 1;
        }
        return v;
    }();
    const std::vector<std::uint32_t> partner2 = [] {
        std::vector<std::uint32_t> v(32, X);
        for (std::uint32_t i = 1; i < 5; ++i) {
            v[i] = i + 1;
        }
        for (std::uint32_t i = 6; i < 21; ++i) {
            v[i] = i + 1;
        }
        return v;
    }();
    for (const Expected& e : {
             // P: Session 2 1,016, Session 0 9, Session 3 4,000, Session 1 1,537.
             Expected{
                 kStep1,
                 {{4'096, 508, 8'192, 1'017}, {0, 5, 0, 10}, {6'144, 2'000, 12'288, 4'001}, {2'048, 769, 4'096, 1'538}},
                 8'144,
                 16'289,
                 partner1,
                 {16, X, 27, X, 0, X, 26, X}},
             // P: Session 1 1,538, Session 3 4,005, Session 0 25, Session 2 1,017.
             Expected{
                 kStep2,
                 {{2'048, 769, 4'096, 1'539},
                  {6'144, 2'003, 12'288, 4'006},
                  {0, 13, 0, 26},
                  {4'096, 509, 8'192, 1'018}},
                 8'147,
                 16'294,
                 partner2,
                 {6, X, 0, X, 22, X, 1, X}},
         }) {
        const HostStepTables t = compute_step_tables(table, row_step(e.parts).step(), 32);
        CHECK(t.valid_len2 == std::vector<std::uint32_t>{e.valid2});
        CHECK(t.valid_len1 == std::vector<std::uint32_t>{e.valid1});
        std::vector<std::uint32_t> ranges2(64, 0), ranges1(64, 0), blocks(64, 0);
        for (std::size_t k = 0; k < e.parts.size(); ++k) {
            const Part& part = e.parts[k];
            for (int i = part.a; i < part.a + part.n; ++i) {
                const auto u = static_cast<std::size_t>(i);
                ranges2[2 * u] = e.ranges[k][0];
                ranges2[2 * u + 1] = e.ranges[k][1];
                ranges1[2 * u] = e.ranges[k][2];
                ranges1[2 * u + 1] = e.ranges[k][3];
                blocks[2 * u] = static_cast<std::uint32_t>(part.s) * 512;  // s · 4,096 / 8
                blocks[2 * u + 1] = 512;
            }
        }
        CHECK(t.ranges2 == ranges2);
        CHECK(t.ranges1 == ranges1);
        CHECK(t.block_ranges1 == blocks);
        CHECK(t.partner_rows2 == e.partner);
        CHECK(t.state_src2 == e.state_src);
        CHECK(t.kv_start2 == std::vector<std::uint32_t>{0});  // both steps have a row of Session 0
        CHECK(t.kv_start1 == std::vector<std::uint32_t>{0});
    }
    // kv_start: the lowest present Session's region start s · stride_r, padding rows ignored.
    for (const auto& [parts, start2, start1] : {
             std::tuple{std::vector<Part>{{3, 0, 1, 4'000, Mode::Decode}}, 6'144U, 12'288U},
             std::tuple{std::vector<Part>{{3, 0, 16, 1'001, Mode::Score}}, 6'144U, 12'288U},
             std::tuple{
                 std::vector<Part>{{3, 0, 1, 4'000, Mode::Decode}, {1, 1, 1, 1'537, Mode::Decode}}, 2'048U, 4'096U},
             std::tuple{
                 std::vector<Part>{{2, 0, 16, 1'001, Mode::Score}, {3, 16, 1, 4'000, Mode::Decode}}, 4'096U, 8'192U},
         }) {
        CAPTURE(parts.front().s);
        CAPTURE(parts.size());
        const HostStepTables t = compute_step_tables(table, row_step(parts).step(), 32);
        CHECK(t.kv_start2 == std::vector<std::uint32_t>{start2});
        CHECK(t.kv_start1 == std::vector<std::uint32_t>{start1});
    }
    // No rows: every range {0, 0}, no targets, valid lengths 1 (capture()'s warm-up tables; topk_large_indices' bound).
    const HostStepTables none = compute_step_tables(table, 0, 0, 32);
    CHECK(none.valid_len2 == std::vector<std::uint32_t>{1});
    CHECK(none.valid_len1 == std::vector<std::uint32_t>{1});
    CHECK(none.ranges2 == std::vector<std::uint32_t>(64, 0));
    CHECK(none.block_ranges1 == std::vector<std::uint32_t>(64, 0));
    CHECK(none.partner_rows2 == std::vector<std::uint32_t>(32, X));
    CHECK(none.state_src2 == std::vector<std::uint32_t>(8, X));
    CHECK(none.kv_start2 == std::vector<std::uint32_t>{0});
    CHECK(none.kv_start1 == std::vector<std::uint32_t>{0});
}

namespace {

// valid_len_r is topk_large_indices' valid_length_tensor over the scores of ratio r's index keys: its host contract
// is 1 <= valid_length <= the row's width, and 0 makes the kernel search the whole row (an assert under the watcher).
void check_topk_bound(const LayerTable& table, const HostStepTables& t) {
    for (const KvGroup& g : table.groups()) {
        if (g.source < 0) {
            continue;
        }
        CAPTURE(g.ratio);
        const std::int64_t keys = table.index_key_rows(g.source);
        const std::vector<std::uint32_t>& valid = g.ratio == 2 ? t.valid_len2 : t.valid_len1;
        REQUIRE(valid.size() == 1);
        CHECK(valid[0] >= 1);
        CHECK(valid[0] <= keys);
    }
}

}  // namespace

TEST_CASE("compute_step_tables: valid lengths within topk_large_indices' bound") {
    const LayerTable one = LayerTable::build(model_args(), 131'072, 2'048);
    const std::int64_t C = one.context_length();
    for (const auto& [start, rows, R] : {
             std::tuple<std::int64_t, int, int>{0, 0, 32},  // capture()'s warm-up tables
             {0, 0, 1},
             {0, 0, 2'048},
             {0, 1, 1},  // a one-row Session's first step: (0 + 1) div 2 = 0 at ratio 2
             {0, 2, 32},
             {1, 1, 1},
             {100, 32, 32},
             {2'048, 2'048, 2'048},
             {C - 1, 1, 1},
             {C - 32, 32, 32},
         }) {
        CAPTURE(start);
        CAPTURE(rows);
        CAPTURE(R);
        check_topk_bound(one, compute_step_tables(one, start, rows, R));
    }
    const LayerTable four = four_sessions();
    check_topk_bound(four, compute_step_tables(four, 0, 0, 32));
    for (const std::vector<Part>& parts : {
             std::vector<Part>{{0, 0, 1, 0, Mode::Decode}},
             std::vector<Part>{{2, 0, 1, 0, Mode::Decode}},
             std::vector<Part>{{0, 0, 1, 4'095, Mode::Decode}, {3, 1, 1, 4'095, Mode::Decode}},
             kStep1,
         }) {
        CAPTURE(parts.size());
        CAPTURE(parts.front().s);
        check_topk_bound(four, compute_step_tables(four, row_step(parts).step(), 32));
    }
}

TEST_CASE("compute_step_tables: a Session's rows have the same tables at any row of a step") {
    using ttiom::dense::kStepTableMembers;
    using ttiom::dense::kStepTableNames;
    const LayerTable table = four_sessions();
    const HostStepTables mixed = compute_step_tables(table, row_step(kStep1).step(), 32);
    for (const Part& part : kStep1) {
        CAPTURE(part.s);
        const HostStepTables alone =
            compute_step_tables(table, row_step({{part.s, 0, part.n, part.p0, part.mode}}).step(), 32);
        const auto a = static_cast<std::uint32_t>(part.a);
        for (int k = 0; k < part.n; ++k) {
            CAPTURE(k);
            const int i = part.a + k;
            for (std::size_t t = 0; t < ttiom::dense::kStepTables; ++t) {
                const std::string_view name = kStepTableNames.at(t);
                if (name == "valid_len2" || name == "valid_len1" || name == "kv_start2" || name == "kv_start1" ||
                    name == "head_row" || name == "partner_rows2" || name == "state_src2") {
                    continue;
                }
                CAPTURE(name);
                CHECK(row_of(mixed.*kStepTableMembers.at(t), 32, i) == row_of(alone.*kStepTableMembers.at(t), 32, k));
            }
            CHECK(row_of(mixed.partner_rows2, 32, i) == offset(row_of(alone.partner_rows2, 32, k), a));
        }
        const auto slot = 2 * static_cast<std::size_t>(part.s);
        CHECK(mixed.state_src2[slot] == alone.state_src2[slot] + a);
    }
}

TEST_CASE("compute_step_tables at 4 Sessions: empty per-row fields are Session 0's") {
    const LayerTable table = four_sessions();
    const std::vector<std::int32_t> tokens(16, 7);
    for (const auto& [mode, rows, start] :
         {std::tuple{Mode::Score, 16, std::int64_t{100}}, std::tuple{Mode::Decode, 1, std::int64_t{4'000}}}) {
        CAPTURE(start);
        const Step empty{mode, std::span(tokens).first(static_cast<std::size_t>(rows)), start, Logits::All};
        RowStep r;
        r.add(0, start, rows, mode);
        const HostStepTables got = compute_step_tables(table, empty, 32);
        const HostStepTables want = compute_step_tables(table, r.step(), 32);
        for (std::size_t t = 0; t < ttiom::dense::kStepTables; ++t) {
            CAPTURE(ttiom::dense::kStepTableNames.at(t));
            CHECK(got.*ttiom::dense::kStepTableMembers.at(t) == want.*ttiom::dense::kStepTableMembers.at(t));
        }
        CHECK(compute_step_tables(table, start, rows, 32).ranges1 == want.ranges1);
        CHECK(got.start_pos == start);
    }
}

TEST_CASE("changed_tables at 4 Sessions: a first step from the allocation writes the new tables") {
    using ttiom::dense::changed_tables;
    using ttiom::dense::zero_step_tables;
    const HostStepTables zeros = zero_step_tables(32, 4);
    CHECK(zeros.ranges2 == std::vector<std::uint32_t>(64, 0));
    CHECK(zeros.ranges1 == std::vector<std::uint32_t>(64, 0));
    CHECK(zeros.block_ranges1 == std::vector<std::uint32_t>(64, 0));
    CHECK(zeros.partner_rows2 == std::vector<std::uint32_t>(32, 0));
    CHECK(zeros.state_src2 == std::vector<std::uint32_t>(8, 0));
    CHECK(zeros.kv_start2 == std::vector<std::uint32_t>{0});
    CHECK(zeros.kv_start1 == std::vector<std::uint32_t>{0});
    check_no_rows_tables(zero_step_tables(32));
    check_no_rows_tables(zero_step_tables(2'048, 4));
    const HostStepTables step = compute_step_tables(four_sessions(), row_step(kStep1).step(), 32);
    const std::set<std::string> written = named(changed_tables(zeros, step));
    for (const char* name : {"ranges2", "ranges1", "block_ranges1", "partner_rows2", "state_src2"}) {
        CAPTURE(name);
        CHECK(written.contains(name));
    }
    CHECK(changed_tables(step, step) == 0);
    CHECK_FALSE(written.contains("kv_start2"));  // kStep1's lowest Session is 0: the allocation's start
    CHECK_FALSE(written.contains("kv_start1"));
    const HostStepTables high =
        compute_step_tables(four_sessions(), row_step({{1, 0, 1, 1'537, Mode::Decode}}).step(), 32);
    const std::set<std::string> raised = named(changed_tables(step, high));
    CHECK(raised.contains("kv_start2"));
    CHECK(raised.contains("kv_start1"));
}

TEST_CASE("restarted_sessions: each Session whose first row is at position 0; v1's start_pos 0") {
    using ttiom::dense::restarted_sessions;
    RowStep r;
    r.add(2, 5, 3, Mode::Prefill).add(1, 0, 4, Mode::Prefill).add(3, 9, 1, Mode::Decode).add(0, 0, 1, Mode::Decode);
    CHECK(restarted_sessions(r.step()) == std::vector<int>{1, 0});
    RowStep later;
    later.add(1, 1, 2, Mode::Prefill);  // position 0 only past its first row: no restart
    CHECK(restarted_sessions(later.step()).empty());
    const std::vector<std::int32_t> tokens(3, 7);
    CHECK(restarted_sessions(Step{Mode::Prefill, tokens, 0, Logits::Last}) == std::vector<int>{0});
    CHECK(restarted_sessions(Step{Mode::Prefill, tokens, 12, Logits::Last}).empty());
}

TEST_CASE("advance_positions: each Session's last row + 1, the others unchanged; v1's start_pos + rows") {
    using ttiom::dense::advance_positions;
    RowStep r;
    r.add(2, 5, 3, Mode::Prefill).add(1, 0, 4, Mode::Prefill).add(2, 8, 1, Mode::Decode);
    std::vector<std::int64_t> positions{11, 0, 5, 40};
    advance_positions(r.step(), positions);
    CHECK(positions == std::vector<std::int64_t>{11, 4, 9, 40});
    const std::vector<std::int32_t> tokens(3, 7);
    std::vector<std::int64_t> one{12};
    advance_positions(Step{Mode::Prefill, tokens, 12, Logits::Last}, one);
    CHECK(one == std::vector<std::int64_t>{15});
}

namespace {

constexpr std::uint32_t kSkip = 0xFFFF'FFFF;  // ops::skip_row

// § 8.2.1's tables, entry by entry: the one position q < end with q mod m = slot, if it is at or after lo.
std::uint32_t ring_entry(std::int64_t slot, std::int64_t m, std::int64_t lo, std::int64_t end, std::int64_t to) {
    if (end <= 0) {
        return kSkip;
    }
    const std::int64_t q = end - 1 - ((end - 1 - slot) % m + m) % m;
    return q >= lo && q >= 0 ? static_cast<std::uint32_t>(q % to) : kSkip;
}

// The non-skip entries, and whether they are distinct.
std::pair<std::size_t, bool> targets_of(const std::vector<std::uint32_t>& v) {
    std::set<std::uint32_t> seen;
    std::size_t n = 0;
    for (const std::uint32_t e : v) {
        if (e != kSkip) {
            ++n;
            seen.insert(e);
        }
    }
    return {n, seen.size() == n};
}

}  // namespace

TEST_CASE("Ring copy tables follow docs/architecture.md § 8.2.1's formulas") {
    using ttiom::dense::ring_copy_tables;
    const std::vector<std::pair<std::int64_t, std::int64_t>> cases{
        {0, 2'048}, {0, 64}, {100, 64}, {127, 33}, {128, 64}, {259, 256}, {5'000, 2'048}};
    for (const int S : {2'176, 384}) {
        for (const auto& [p, rows] : cases) {
            CAPTURE(S);
            CAPTURE(p);
            CAPTURE(rows);
            const auto t = ring_copy_tables(p, rows, S);
            const std::int64_t e = p + rows;
            REQUIRE(t.in160.size() == 160);
            REQUIRE(t.back160.size() == 160);
            REQUIRE(t.out_rows.size() == static_cast<std::size_t>(S));
            for (std::int64_t k = 0; k < 160; ++k) {
                CAPTURE(k);
                CHECK(t.in160[k] == ring_entry(k, 160, p - std::min<std::int64_t>(127, p), p, S));
                CHECK(t.back160[k] == ring_entry(k, 160, e - 128, e, 160));
            }
            for (std::int64_t j = 0; j < S; ++j) {
                CAPTURE(j);
                CHECK(t.out_rows[j] == ring_entry(j, S, e - 128, e, 160));
            }
            const auto [in_n, in_distinct] = targets_of(t.in160);
            const auto [out_n, out_distinct] = targets_of(t.out_rows);
            const auto [back_n, back_distinct] = targets_of(t.back160);
            CHECK(in_n == static_cast<std::size_t>(std::min<std::int64_t>(127, p)));
            CHECK(out_n == static_cast<std::size_t>(std::min<std::int64_t>(128, e)));
            CHECK(back_n == out_n);
            CHECK(in_distinct);
            CHECK(out_distinct);
            CHECK(back_distinct);
        }
    }
    // A Prefill Sweep's rows span several chunks of the chunk ring's R = S − 128 (R = 128 here): in from p, out the
    // last 128 before p + rows, as for one chunk of those rows.
    for (const auto& [p, rows] : std::vector<std::pair<std::int64_t, std::int64_t>>{{50, 429}, {0, 429}, {300, 512}}) {
        CAPTURE(p);
        CAPTURE(rows);
        const auto t = ring_copy_tables(p, rows, 256);
        const std::int64_t e = p + rows;
        for (std::int64_t k = 0; k < 160; ++k) {
            CHECK(t.in160[k] == ring_entry(k, 160, p - std::min<std::int64_t>(127, p), p, 256));
            CHECK(t.back160[k] == ring_entry(k, 160, e - 128, e, 160));
        }
        for (std::int64_t j = 0; j < 256; ++j) {
            CHECK(t.out_rows[j] == ring_entry(j, 256, e - 128, e, 160));
        }
    }
    CHECK_THROWS_AS(ring_copy_tables(-1, 0, 2'176), std::invalid_argument);
    CHECK_THROWS_AS(ring_copy_tables(0, -1, 2'176), std::invalid_argument);
    CHECK_THROWS_AS(ring_copy_tables(0, 0, 159), std::invalid_argument);
}

// Expected values from the layouts of the LayerTable cases above.
TEST_CASE("Chunk scalars: v1's bases without a chunk Session, the Session's offsets with one") {
    using ttiom::dense::compressed_rows_base;
    using ttiom::dense::ring_rows_base;
    using ttiom::dense::session_key_rows;
    using ttiom::dense::state_slot;
    const LayerTable one = LayerTable::build(model_args(), 4'096, 2'048, 1);
    const LayerTable four = LayerTable::build(model_args(), 4'096, 2'048, 4);
    // Layer 1: the window-only group {0, 1}; 3: {2..7} (ratio 2); 21: {20..39} (ratio 1).
    CHECK(ring_rows_base(one, 21, -1) == 2'176);
    CHECK(compressed_rows_base(one, 21, -1) == 43'520);
    CHECK(compressed_rows_base(one, 3, -1) == 13'056);
    CHECK(compressed_rows_base(one, 1, -1) == 4'352);
    CHECK(session_key_rows(one, 20, -1) == 0);
    CHECK(ring_rows_base(four, 21, -1) == 2'816);
    CHECK(compressed_rows_base(four, 21, -1) == 56'320);
    CHECK(compressed_rows_base(four, 3, -1) == 16'896);
    CHECK(compressed_rows_base(four, 1, -1) == 5'632);
    CHECK(session_key_rows(four, 20, -1) == 0);
    CHECK(state_slot(-1) == 0);

    CHECK(ring_rows_base(four, 21, 3) == 2'816 + 640);
    CHECK(ring_rows_base(four, 1, 0) == 2'816 + 640);
    CHECK(compressed_rows_base(four, 21, 3) == 56'320 + (3 * 4'096));
    CHECK(compressed_rows_base(four, 3, 3) == 16'896 + (3 * 2'048));
    CHECK(compressed_rows_base(four, 1, 3) == 5'632);
    CHECK(session_key_rows(four, 20, 3) == 3 * 4'096);
    CHECK(session_key_rows(four, 2, 3) == 3 * 2'048);
    CHECK(state_slot(3) == 6);
}

TEST_CASE("skip_layout: the model's source layer and tail come from its config") {
    // The first ratio-1 layer, and D (W − 1) + 1 over the layers after it (LAYER-SKIP-CHECK findings § 2).
    const ModelArgs args = model_args();
    int first_ratio1 = 0;
    while (args.compress_ratios.at(first_ratio1) != 1) {
        ++first_ratio1;
    }
    const SkipLayout layout = skip_layout(args);
    CHECK(layout.source == first_ratio1);
    CHECK(layout.source == args.candidate_source_layer);
    CHECK(layout.tail == (args.n_layers - 1 - first_ratio1) * (args.window_size - 1) + 1);
    CHECK(layout.tail == 2'414);  // the findings' value for this model
}

TEST_CASE("skip_layout refuses layouts whose later layers own KV or index keys, or read other candidates") {
    const auto refused = [](const ModelArgs& args, const std::string& part) {
        CAPTURE(part);
        try {
            (void)skip_layout(args);
            FAIL("accepted");
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.starts_with("prefill.layer_skip needs "));
            CHECK(what.find(part) != std::string::npos);
        }
    };
    const ModelArgs base = model_args();
    {
        ModelArgs args = base;
        std::ranges::replace(args.compress_ratios, 1, 2);
        refused(args, "no layer with compress ratio 1");
    }
    {
        ModelArgs args = base;
        args.kv_source_layers = {2, 8, 14};
        refused(args, "layer 20");
    }
    {
        ModelArgs args = base;
        args.candidate_source_layer = 24;
        refused(args, "candidate_source_layer 24");
    }
    {
        ModelArgs args = base;
        args.kv_source_layers.push_back(30);
        refused(args, "layer 30");
    }
    {
        ModelArgs args = base;
        args.engram_layer_ids.push_back(25);
        refused(args, "engram layer 25");
    }
    {
        ModelArgs args = base;
        std::fill(args.compress_ratios.begin(), args.compress_ratios.end() - 1, 2);
        args.compress_ratios.back() = 1;
        args.kv_source_layers = {2, args.n_layers - 1};
        args.candidate_source_layer = args.n_layers - 1;
        refused(args, "no layer after it");
    }
}

// KV-IO § Byte layout's arithmetic: kv rows bf16 [512] (1,024 B), index keys bf16 [128] (256 B), one row per `ratio`
// positions; the ring 40 layers × 127 positions × 1,024 B; one fp32 [1024] state slot per ratio-2 source.
TEST_CASE("kv_io sizes follow KV-IO § Byte layout") {
    namespace kv_io = ttiom::dense::kv_io;
    for (const int sessions : {1, 4}) {
        CAPTURE(sessions);
        const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048, sessions);
        const std::vector<kv_io::Source> sources = kv_io::sources(table);
        REQUIRE(sources.size() == 4);
        const std::vector<std::pair<int, int>> want{{2, 2}, {8, 2}, {14, 2}, {20, 1}};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CHECK(sources[i].layer == want[i].first);
            CHECK(sources[i].ratio == want[i].second);
        }
        CHECK(kv_io::rows_bytes(table, 0, 512) == 1'638'400);  // 3 × 256 × 1,280 + 512 × 1,280
        CHECK(kv_io::rows_bytes(table, 512, 1'024) == 1'638'400);
        CHECK(kv_io::rows_bytes(table, 0, 7) == 20'480);  // 3 × 3 × 1,280 + 7 × 1,280
        CHECK(kv_io::ring_bytes(table) == 5'201'920);
        CHECK(kv_io::state_bytes(table) == 12'288);
        CHECK(kv_io::point_bytes(table, 4'096) == 5'201'920);
        CHECK(kv_io::point_bytes(table, 4'095) == 5'214'208);
    }
}
