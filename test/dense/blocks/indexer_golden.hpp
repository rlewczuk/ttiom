// SPDX-License-Identifier: Apache-2.0
//
// INDEXER's golden comparison, shared by dense_blocks' INDEXER: cases (indexer.cpp) and dense_indexer_full
// (indexer_full.cpp), on top of attn_golden.hpp's and compress_golden.hpp's runs and checks: indexer.q by position,
// indexer.k and the index keys by group, indexer.score over the visible columns, the candidate blocks as golden masks,
// the top-512 judged on the device's own scores (docs/REFDATA.md § Top-k choices), and the synthetic candidate check
// against candidates_host.hpp.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <span>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "attn_golden.hpp"
#include "../candidates_host.hpp"
#include "compress_golden.hpp"
#include "block_checks.hpp"
#include "candidates_reference.hpp"
#include "dense/eager_mode.hpp"
#include "dense/stages/attention/candidates.hpp"
#include "ttiom/ops/index_candidates.hpp"
#include "ttnn_compat/indexer_ops.hpp"
#include "drivers.hpp"
#include "fixture.hpp"
#include "dense/step_tables.hpp"

namespace ttiom::test::dense::indexer_golden {

using attn_golden::kSublayerBound;
using attn_golden::LayerRun;
using compress_golden::ratio_of;

inline constexpr double kSharedBound = 0.95;  // topk_shared_fraction where ties of 512 of > 512 decide

// The visible compressed count of position p at the layer.
inline std::int64_t visible(int layer, std::int64_t p) { return (p + 1) / ratio_of(layer); }

// indexer.q at its bound, by phase, from compare_from.
inline void check_q(
    const Golden& g, const std::optional<RefReport>& ref, int layer, const Schedule& schedule, const ProbeMap& got) {
    const std::int64_t end = schedule.segments.back().end;
    for (const auto& [phase, range] : attn_golden::phases(g, schedule.compare_from, end)) {
        attn_golden::check_point(
            g,
            ref,
            layer,
            "indexer.q",
            attn_golden::rows_of(got.at({layer, "indexer.q"}), range.first, range.second),
            range.first,
            phase,
            kSublayerBound);
    }
}

// indexer.k of the completed groups; after the one-chunk prefill the index keys against golden cache.index_k, each
// equal to the device's own indexer.k row of its group (by value: the stored rows can hold +0 where the TILE probe
// reads -0).
inline void check_keys(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const Schedule& schedule,
    const LayerRun::PerSchedule& r) {
    const Probe& k = r.probes.at({layer, "indexer.k"});
    compress_golden::check_groups(g, ref, layer, schedule, k, "indexer.k");
    if (schedule.segments.size() != 1 || schedule.segments.front().shape != Shape::Chunk) {
        return;
    }
    const std::int64_t n = g.n_tokens() / ratio_of(layer);
    const HostTensor<float> golden = g.compressed(layer, "cache.index_k", 0, n);
    REQUIRE(r.index_keys.size() == golden.data.size());
    const Metrics m = compare(r.index_keys, golden.data);
    const std::optional<RefPoint> ref_point =
        ref ? ref->point(std::nullopt, layer, "cache.index_k") : std::optional<RefPoint>{};
    std::clog << report_line(g.set() + " index keys L" + std::to_string(layer), m, ref_point) << "\n";
    CHECK(m.rel_l2 <= kSublayerBound);
    const HostTensor<float> own = compress_golden::device_groups(k, ratio_of(layer), 0, n);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < own.data.size(); ++i) {
        differ += own.data[i] != r.index_keys[i] ? 1 : 0;
    }
    CHECK(differ == 0);
}

// indexer.score (layer 20 only: golden has it nowhere else) from compare_from: rel. L2 over the visible columns, and
// -inf exactly where golden is -inf over the columns both hold.
inline void check_score(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const Schedule& schedule,
    const LayerRun::PerSchedule& r) {
    const HostTensor<float> prefill = to_float(g.prefill(layer), "indexer.score");
    std::vector<float> dev, gold, dev_all, gold_all;
    for (const auto& [p, row] : r.scores) {
        if (p < schedule.compare_from) {
            continue;
        }
        std::vector<float> decode_row;
        std::span<const float> golden;
        if (p < g.n_tokens()) {
            golden = prefill.row(p);
        } else {
            decode_row = to_float(g.decode(static_cast<int>(p - g.n_tokens()), layer), "indexer.score").data;
            golden = decode_row;
        }
        const auto v = static_cast<std::size_t>(visible(layer, p));
        REQUIRE(row.size() >= v);
        REQUIRE(golden.size() >= v);
        dev.insert(dev.end(), row.begin(), row.begin() + static_cast<std::ptrdiff_t>(v));
        gold.insert(gold.end(), golden.begin(), golden.begin() + static_cast<std::ptrdiff_t>(v));
        const std::size_t both = std::min(row.size(), golden.size());
        dev_all.insert(dev_all.end(), row.begin(), row.begin() + static_cast<std::ptrdiff_t>(both));
        gold_all.insert(gold_all.end(), golden.begin(), golden.begin() + static_cast<std::ptrdiff_t>(both));
    }
    REQUIRE(!dev.empty());
    const Metrics m = compare(dev, gold);
    const std::optional<RefPoint> ref_point =
        ref ? ref->point(std::nullopt, layer, "indexer.score") : std::optional<RefPoint>{};
    std::clog << report_line(g.set() + " L" + std::to_string(layer) + " indexer.score (visible)", m, ref_point) << "\n";
    CHECK(m.rel_l2 <= kSublayerBound);
    CHECK(nonfinite_equal(dev_all, gold_all));
}

// The device's scores of the probed rows (positions `positions`), `width` columns: each row's visible part, -inf
// after it.
inline HostTensor<float> device_scores(
    int layer, const LayerRun::PerSchedule& r, const std::vector<std::int64_t>& positions, std::int64_t width) {
    HostTensor<float> out{
        {static_cast<std::int64_t>(positions.size()), width},
        std::vector<float>(positions.size() * static_cast<std::size_t>(width), -INFINITY)};
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::vector<float>& row = r.scores.at(positions[i]);
        const std::int64_t v = std::min(visible(layer, positions[i]), width);
        std::copy_n(row.begin(), v, out.data.begin() + static_cast<std::ptrdiff_t>(i) * width);
    }
    return out;
}

// attn.topk's sets per row on the device's own scores: `shared` false CHECKs that compare_attn_topk finds no unequal
// row (every visible position kept); true that every row's window set equals golden's and topk_shared_fraction of the
// compressed columns >= 95 %, printing the untied rows beside REF's.
// The ids >= 0 of a row, sorted (-1 pads).
inline std::vector<std::int64_t> id_set(std::span<const std::int64_t> ids) {
    std::vector<std::int64_t> out;
    std::copy_if(ids.begin(), ids.end(), std::back_inserter(out), [](std::int64_t id) { return id >= 0; });
    std::sort(out.begin(), out.end());
    return out;
}

inline void check_topk(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const LayerRun::PerSchedule& r,
    int score_layer,
    bool shared) {
    const Probe& topk = r.probes.at({layer, "attn.topk"});
    const std::int64_t rows = topk.indices.rows();
    const AttnTopk golden = g.attn_topk(layer, topk.positions.front(), rows);
    const std::int64_t width = topk.indices.row_size() - kWindow;
    AttnTopk device{{{rows, kWindow}, {}}, {{rows, width}, {}}};
    for (std::int64_t i = 0; i < rows; ++i) {
        const auto row = topk.indices.row(i);
        device.window.data.insert(device.window.data.end(), row.begin(), row.begin() + kWindow);
        device.compressed.data.insert(device.compressed.data.end(), row.begin() + kWindow, row.end());
    }
    std::int64_t n = 1;
    for (const std::int64_t p : topk.positions) {
        n = std::max(n, visible(layer, p));
    }
    const HostTensor<float> scores = device_scores(score_layer, r, topk.positions, n);
    const SetStats stats = compare_attn_topk(golden, device, scores, kTieTol).stats();
    std::clog << g.set() << " L" << layer << " attn.topk: " << stats.unequal << " of " << rows << " sets unequal, "
              << stats.untied << " untied (gap " << stats.gap << ")";
    if (shared) {
        const double fraction = topk_shared_fraction(golden.compressed, device.compressed, scores, kTieTol);
        const std::optional<SetStats> ref_sets = ref ? ref->sets("attn.topk", layer) : std::nullopt;
        std::clog << ", shared " << fraction;
        if (ref_sets) {
            std::clog << " | REF " << ref_sets->untied << " untied of " << ref_sets->rows;
        }
        std::int64_t window_unequal = 0;
        for (std::int64_t i = 0; i < rows; ++i) {
            window_unequal += id_set(golden.window.row(i)) != id_set(device.window.row(i)) ? 1 : 0;
        }
        std::clog << ", " << window_unequal << " window sets unequal\n";
        CHECK(window_unequal == 0);
        CHECK(fraction >= kSharedBound);
        return;
    }
    std::clog << "\n";
    CHECK(stats.unequal == 0);
}

// Layer 20's candidate blocks (device ids, -1 for none) as golden's mask form of the golden row's width, by position
// from compare_from; compare_candidates on the device's own scores finds no unequal row (only printed without `check`:
// STACK's dense_long, where the filter acts).
inline void check_candidates(
    const Golden& g, int layer, const Schedule& schedule, const LayerRun::PerSchedule& r, bool check = true) {
    const Probe& c = r.probes.at({layer, "indexer.candidates"});
    const HostTensor<std::int64_t> prefill = to_index(g.prefill(layer), "indexer.candidates");
    std::int64_t unequal = 0, rows = 0;
    for (std::size_t i = 0; i < c.positions.size(); ++i) {
        const std::int64_t p = c.positions[i];
        if (p < schedule.compare_from) {
            continue;
        }
        HostTensor<std::int64_t> golden{{1, 0}, {}};
        if (p < g.n_tokens()) {
            const auto row = prefill.row(p);
            golden.data.assign(row.begin(), row.end());
        } else {
            golden.data = to_index(g.decode(static_cast<int>(p - g.n_tokens()), layer), "indexer.candidates").data;
        }
        const auto width = static_cast<std::int64_t>(golden.data.size());
        golden.shape = {1, width};
        HostTensor<std::int64_t> device{{1, width}, std::vector<std::int64_t>(static_cast<std::size_t>(width), 0)};
        for (const std::int64_t b : c.indices.row(static_cast<std::int64_t>(i))) {
            if (b < 0) {
                continue;
            }
            for (std::int64_t j = b * kCandidateBlock; j < std::min<std::int64_t>(width, (b + 1) * kCandidateBlock);
                 ++j) {
                device.data[static_cast<std::size_t>(j)] = 1;
            }
        }
        const std::vector<std::int64_t> pos{p};
        const SetRows sets = compare_candidates(
            golden, device, device_scores(layer, r, pos, width), pos, ratio_of(layer), kCandidateBlock);
        unequal += sets.unequal.front() ? 1 : 0;
        ++rows;
    }
    std::clog << g.set() << " L" << layer << " indexer.candidates: " << unequal << " of " << rows << " rows unequal\n";
    if (check) {
        CHECK(unequal == 0);
    }
}

}  // namespace ttiom::test::dense::indexer_golden

namespace ttiom::test::dense::indexer_golden {

// The candidate filter on synthetic scores (spec § Tests), `rows` query rows of 131,072 positions: row r sees
// 20,000 + r of them, with distinct finite bf16 scores (bit patterns 0x2000 + a permutation of 0 .. 20,479) and -inf
// after. The device's candidate blocks (candidate_block_maxima and the top-2,048) equal the host port's as sets, and
// the top-512 under their mask (mask_candidate_blocks) the host's masked top-k; both equal the composite chain's
// (candidates_reference) bitwise, in order.
inline void check_synthetic_candidates(ttnn::MeshDevice& device, std::uint32_t rows) {
    namespace attn = ttiom::dense::attn;
    constexpr std::uint32_t T = 131'072, M = 20'480, kFirst = 20'000;
    REQUIRE(kFirst + rows <= M);
    std::vector<float> host(static_cast<std::size_t>(rows) * T, -INFINITY);
    std::vector<std::uint32_t> pin(rows);
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t v = kFirst + r;
        for (std::uint32_t c = 0; c < v; ++c) {
            const auto bits = static_cast<std::uint16_t>(0x2000 + (((c * 7919ULL) + (r * 101ULL)) % M));
            host[(static_cast<std::size_t>(r) * T) + c] = std::bit_cast<float>(std::uint32_t{bits} << 16);
        }
        pin[r] = (v - 1) / 8;
    }
    const auto spec = [&](std::vector<std::uint32_t> shape, ttnn::DataType dtype, ttnn::Layout layout) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape(shape),
            tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    };
    const std::vector<bfloat16> bf(host.begin(), host.end());  // exact: every value is a bf16
    const ttnn::Tensor scores =
        ttnn::Tensor::from_vector(bf, spec({1, 1, rows, T}, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE), &device);
    const ttnn::Tensor scores_rm = ttnn::Tensor::from_vector(
        bf, spec({1, 1, rows, T}, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &device);
    namespace ref = candidates_reference;
    const ttnn::Tensor pin_table = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>(pin), spec({rows}, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR), &device);
    const ttnn::Tensor valid_len = ttnn::Tensor::from_vector(
        std::vector<std::uint32_t>{kFirst + rows - 1},
        spec({1, 1}, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR),
        &device);
    const ttnn::Tensor blocks = ttnn::experimental::topk_large_indices(
        ttiom::ops::candidate_block_maxima(scores_rm, valid_len, pin_table, 0), attn::kCandidateTopBlocks);
    ttiom::ops::mask_candidate_blocks(scores_rm, valid_len, blocks, 0);
    const std::vector<std::uint32_t> got_blocks = blocks.to_vector<std::uint32_t>();
    const std::vector<std::uint32_t> got_top = attn::top512(scores_rm, valid_len).to_vector<std::uint32_t>();
    {
        const ref::Consts consts = ref::consts(device, rows, T);
        const ttnn::Tensor ref_blocks = ref::candidate_blocks(consts, scores, ref::table_column(pin_table));
        CHECK(got_blocks == ref_blocks.to_vector<std::uint32_t>());
        CHECK(
            got_top ==
            attn::top512(ref::mask_candidates(consts, scores, ref_blocks), valid_len).to_vector<std::uint32_t>());
    }
    const auto ids = [](std::span<const std::uint32_t> row) {
        std::vector<std::int64_t> out;
        for (const std::uint32_t id : row) {
            if (id != ttiom::dense::kSentinel) {
                out.push_back(id);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    };
    std::int64_t blocks_unequal = 0, top_unequal = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::span<const float> row(host.data() + (static_cast<std::size_t>(r) * T), T);
        const std::vector<std::int64_t> want = candidates_host::select_blocks(row, kFirst + r, kCandidateTopBlocks, 8);
        const std::vector<std::int64_t> want_top = candidates_host::masked_topk(row, want, 8, kIndexTopk);
        const std::span<const std::uint32_t> b(got_blocks.data() + (static_cast<std::size_t>(r) * 2048), 2048);
        const std::span<const std::uint32_t> t(got_top.data() + (static_cast<std::size_t>(r) * 512), 512);
        blocks_unequal += ids(b) != want ? 1 : 0;
        top_unequal += ids(t) != want_top ? 1 : 0;
    }
    std::clog << "synthetic candidates, " << rows << " rows: " << blocks_unequal << " block sets and " << top_unequal
              << " top-512 sets unequal\n";
    CHECK(blocks_unequal == 0);
    CHECK(top_unequal == 0);
}

}  // namespace ttiom::test::dense::indexer_golden

namespace ttiom::test::dense::indexer_golden {

// Eager over every real layer (`layers`) with the golden attn.x overridden at each before every step and the MoE hook
// injecting nowhere, so each layer's path is golden-fed while layer 20's keys, TILE copy and candidates reach layer 24
// as the device made them. `steps` from 0, each (mode, rows); the probes at `probes` (attn.topk, indexer.q,
// indexer.score). `open_candidates`: layer 20's candidates overridden by blocks 0 .. 2047, as at open (every block
// below 16,384 positions kept: the run without the candidate mask). Returns the LayerRun::PerSchedule form the checks
// read.
inline LayerRun::PerSchedule chained_run(
    Blocks& b,
    const Golden& g,
    std::span<const int> layers,
    const std::vector<std::pair<ttiom::dense::Mode, int>>& steps,
    const std::vector<ProbeKey>& probes,
    bool open_candidates = false) {
    b.ref_moe.use(g);
    b.ref_engram.use(g);
    b.ref_moe.only_layers(std::set<int>{});  // routed.out stays 0; BlocksCase restores it
    ttiom::dense::EagerMode m;
    for (const ProbeKey& k : probes) {
        m.probe(k.point, k.layer);
    }
    LayerRun::PerSchedule out;
    const Eager eager(b.stack, m);
    std::int64_t p = 0;
    for (const auto& [mode, rows] : steps) {
        for (const int L : layers) {
            m.override("attn.x", L, g.rows(L, "attn.x", p, rows).data);
        }
        if (open_candidates) {
            std::vector<std::int32_t> blocks(static_cast<std::size_t>(rows) * kCandidateTopBlocks);
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                blocks[i] = static_cast<std::int32_t>(i % kCandidateTopBlocks);
            }
            m.override("indexer.candidates", kCandidateSource, std::move(blocks));
        }
        b.stack.run(golden_step(g, mode, p, static_cast<std::size_t>(rows)));
        std::vector<std::int64_t> positions(static_cast<std::size_t>(rows));
        std::iota(positions.begin(), positions.end(), p);
        for (const ProbeKey& k : probes) {
            Probe probe{.positions = positions, .values = {}, .indices = {}};
            if (k.point == "attn.topk") {
                const auto v = m.probed_indices(k.point, k.layer);
                probe.indices = {{rows, static_cast<std::int64_t>(v.size()) / rows}, {v.begin(), v.end()}};
            } else {
                const auto v = m.probed(k.point, k.layer);
                probe.values = {{rows, static_cast<std::int64_t>(v.size()) / rows}, {v.begin(), v.end()}};
            }
            if (k.point == "indexer.score") {
                for (int i = 0; i < rows; ++i) {
                    const auto row = probe.values.row(i);
                    out.scores[p + i].assign(row.begin(), row.end());
                }
                continue;
            }
            appender(out.probes)(k, probe);
        }
        p += rows;
    }
    return out;
}

// The compressed columns (golden form, 128 ..) of attn.topk at `reuser` bitwise those of `source`, every row.
inline void check_reuse(const LayerRun::PerSchedule& r, int source, int reuser) {
    const Probe& a = r.probes.at({source, "attn.topk"});
    const Probe& b = r.probes.at({reuser, "attn.topk"});
    REQUIRE(a.indices.data.size() == b.indices.data.size());
    std::int64_t differ = 0;
    for (std::int64_t i = 0; i < a.indices.rows(); ++i) {
        const auto x = a.indices.row(i), y = b.indices.row(i);
        differ += std::equal(x.begin() + kWindow, x.end(), y.begin() + kWindow) ? 0 : 1;
    }
    std::clog << "attn.topk L" << reuser << " vs L" << source << ": " << differ << " rows' compressed columns differ\n";
    CHECK(differ == 0);
}

}  // namespace ttiom::test::dense::indexer_golden

namespace ttiom::test::dense::indexer_golden {

// A schedule's steps as chained_run's (mode, rows).
inline std::vector<std::pair<ttiom::dense::Mode, int>> chained_steps(const Schedule& s, int chunk_tokens) {
    std::vector<std::pair<ttiom::dense::Mode, int>> out;
    for (const PlannedStep& p : s.steps(chunk_tokens)) {
        const ttiom::dense::Mode mode = p.shape == Shape::Score16  ? ttiom::dense::Mode::Score
                                        : p.shape == Shape::Decode ? ttiom::dense::Mode::Decode
                                                                   : ttiom::dense::Mode::Prefill;
        out.emplace_back(mode, static_cast<int>(p.rows));
    }
    return out;
}

}  // namespace ttiom::test::dense::indexer_golden
