// SPDX-License-Identifier: Apache-2.0

// INDEXER's default cases in dense_blocks (INDEXER spec § Tests): the index keys and q at the ratio-2 source 2 and
// the ratio-1 candidate source 20, the scores, candidate blocks and top-512 on the device's own scores (docs/REFDATA.md
// § Top-k choices), layer 24's path and the reuse of picks chained over the real layers, and the candidate filter on
// synthetic scores beyond what any golden run reaches. Replay, allocation and padding are ATTN's cases, with
// INDEXER's buffers in kAttentionBuffers.

#include <doctest/doctest.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/creation/creation.hpp>

#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "dense/kv_state.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/testing.hpp"
#include "fixture.hpp"
#include "indexer_golden.hpp"

using namespace ttiom::test::dense;

namespace {

// Each KV source's TILE copy (kept current row by row) equals a fresh full tilize of its index keys, value for value.
void check_tile_copies(ttiom::dense::LayerStack& stack) {
    namespace attn = ttiom::dense::attn;
    namespace testing = ttiom::dense::testing;
    ttnn::MeshDevice& device = stack.device();
    const auto& shared = testing::shared(stack);
    const ttnn::Tensor zero =
        attn::filled(device, 32, 128, bfloat16(0.0f), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR);
    int checked = 0;
    for (const auto& [source, keys] : testing::kv_state(stack).index_keys) {
        const auto copy = shared.find("attn.index_k_tile." + std::to_string(source));
        if (copy == shared.end()) {
            continue;
        }
        CAPTURE(source);
        const ttnn::Tensor fresh = ttnn::zeros(
            copy->second.logical_shape(),
            ttnn::DataType::BFLOAT8_B,
            ttnn::Layout::TILE,
            std::ref(device),
            tt::tt_metal::MemoryConfig{});
        attn::tile_index_keys(keys, zero, fresh);
        CHECK(copy->second.to_vector<float>() == fresh.to_vector<float>());
        ++checked;
    }
    CHECK(checked > 0);
}

}  // namespace

TEST_SUITE("indexer") {
    // Reads the layer-2 run ATTN's compressed-layer RoPE case paid for (attn_golden::shared_layer_run).
    TEST_CASE("INDEXER: golden s2 at 2") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        const std::vector<Schedule> schedules = schedules_of(g.set());
        const attn_golden::LayerRun& run = attn_golden::shared_layer_run(*c, g, 2, attn_golden::kLayer2Points);
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            const attn_golden::LayerRun::PerSchedule& r = run.schedules[s];
            indexer_golden::check_q(g, ref, 2, schedules[s], r.probes);
            indexer_golden::check_keys(g, ref, 2, schedules[s], r);
            indexer_golden::check_topk(g, ref, 2, r, 2, false);
        }
    }

    // c1's mixed run compared from 0: the chunk's 1,967 rows are 8 blocks of 256, then both shapes; up to 2,032
    // visible positions, so the top-512 is a real choice (judged modulo ties).
    TEST_CASE("INDEXER: golden c1 at 20") {
        BlocksCase c;
        const Golden& g = c->c1;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        Schedule mixed = schedules_of(g.set()).at(1);
        mixed.compare_from = 0;
        const attn_golden::LayerRun run = attn_golden::layer_run(
            *c,
            g,
            20,
            std::span(&mixed, 1),
            {"indexer.q", "indexer.k", "indexer.score", "indexer.candidates", "attn.topk"});
        const attn_golden::LayerRun::PerSchedule& r = run.schedules.front();
        indexer_golden::check_q(g, ref, 20, mixed, r.probes);
        indexer_golden::check_keys(g, ref, 20, mixed, r);
        indexer_golden::check_score(g, ref, 20, mixed, r);
        indexer_golden::check_candidates(g, 20, mixed, r);
        indexer_golden::check_topk(g, ref, 20, r, 20, true);
    }

    // Layer 24 on the device's own keys, TILE copy and candidates from layer 20 (PerLayer at 24 runs none of them),
    // and the reuse of picks at 3 and 21, over a chunk, a chunk from 41, a Score Window and two decode steps.
    TEST_CASE("INDEXER: layer 24 and reuse, chained") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        using ttiom::dense::Mode;
        std::vector<ProbeKey> probes{{24, "indexer.q"}, {24, "indexer.score"}};
        for (const int L : {2, 3, 20, 21, 24}) {
            probes.push_back({L, "attn.topk"});
        }
        const attn_golden::LayerRun::PerSchedule r = indexer_golden::chained_run(
            *c,
            g,
            c->layers,
            {{Mode::Prefill, 41}, {Mode::Prefill, 20}, {Mode::Score, 16}, {Mode::Decode, 1}, {Mode::Decode, 1}},
            probes);
        const std::int64_t end = r.probes.at({24, "indexer.q"}).positions.back() + 1;
        attn_golden::check_point(
            g,
            ref,
            24,
            "indexer.q",
            attn_golden::rows_of(r.probes.at({24, "indexer.q"}), 0, end),
            0,
            "prefill",
            attn_golden::kSublayerBound);
        indexer_golden::check_topk(g, ref, 24, r, 24, false);
        indexer_golden::check_reuse(r, 2, 3);
        indexer_golden::check_reuse(r, 20, 21);
        check_tile_copies(c->stack);
    }

    // No golden run reaches the filter (it acts beyond 16,384 compressed positions): synthetic scores at R = 32.
    TEST_CASE("INDEXER: candidate filter, synthetic") {
        BlocksCase c;
        indexer_golden::check_synthetic_candidates(c->stack.device(), 32);
    }
}
