// SPDX-License-Identifier: Apache-2.0

// COMPRESS's default cases in dense_blocks (COMPRESS spec § Tests): the compressor at the ratio-2 KV source 2 (with
// its state) and the ratio-1 source 20, a non-source layer reading its group's compressed rows, and groups split by
// step boundaries, against golden s2 (docs/REFDATA.md § Model sets). Replay, allocation and padding are ATTN's
// cases, with COMPRESS's buffers in kAttentionBuffers.

#include <doctest/doctest.h>

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "compress_golden.hpp"
#include "fixture.hpp"

using namespace ttiom::test::dense;

TEST_SUITE("compress") {
    // Reads the layer-2 run ATTN's compressed-layer RoPE case paid for (attn_golden::shared_layer_run).
    TEST_CASE("COMPRESS: golden s2 at 2") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        const std::vector<Schedule> schedules = schedules_of(g.set());
        const attn_golden::LayerRun& run = attn_golden::shared_layer_run(*c, g, 2, attn_golden::kLayer2Points);
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            compress_golden::check_source(g, ref, 2, schedules[s], run.schedules[s], true);
        }
    }

    TEST_CASE("COMPRESS: golden s2 at 20") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        const std::vector<Schedule> schedules = schedules_of(g.set());
        const attn_golden::LayerRun run = attn_golden::layer_run(
            *c, g, 20, schedules, {"attn.latent", "attn.kv", "attn.compress_kv", "attn.topk", "attn.out"});
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            compress_golden::check_source(g, ref, 20, schedules[s], run.schedules[s], true);
        }
    }

    // A non-source layer on its KV Group's rows {2..7}: golden, written by PerLayer before each step. Its index source
    // does not run under PerLayer, so the golden attn.topk is forced.
    TEST_CASE("COMPRESS: golden s2 at 3") {
        BlocksCase c;
        const Golden& g = c->s2;
        attn_golden::golden_case(*c, g, 3, {"attn.kv", "attn.out"}, true, false, true);
    }

    // Layer 2 over kOddRun: each boundary (67, 99, 115) is odd, so a ratio-2 group spans chunk -> Rows32, Rows32 ->
    // Score16 and Score16 -> Decode, and its first row pools with the state the previous step left in slot 0.
    TEST_CASE("COMPRESS: groups across step boundaries") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        const Schedule odd_run{
            {{Shape::Chunk, 0, 67}, {Shape::Rows32, 67, 99}, {Shape::Score16, 99, 115}, {Shape::Decode, 115, 123}}, 0};
        const attn_golden::LayerRun run =
            attn_golden::layer_run(*c, g, 2, std::span(&odd_run, 1), {"attn.latent", "attn.compress_kv", "attn.out"});
        const ProbeMap& got = run.schedules.front().probes;
        compress_golden::check_source(g, ref, 2, odd_run, run.schedules.front(), false);
        attn_golden::check_point(
            g,
            ref,
            2,
            "attn.out",
            attn_golden::rows_of(got.at({2, "attn.out"}), 0, 123),
            0,
            "prefill",
            attn_golden::kSublayerBound);
    }
}
