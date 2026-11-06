// SPDX-License-Identifier: Apache-2.0

// dense_compress_full (long): COMPRESS's breadth on dense-fast's 9 layers. The KV sources 2, 14 and 20 over every
// dense_fast() schedule of s2 and c1, plus the schedules with 32-row prefill steps run as 31-row steps (so step
// boundaries split groups): the compressor's points by group, the compressed rows and the state after the one-chunk
// prefill. Layers 2, 3, 14, 20, 21, 24 and 39: attn.topk, attn.out and the streams after hc_post, unforced on s2 at the
// index sources, with the golden attn.topk forced at 3, 21 and 39 (PerLayer runs no index source for them) and on c1
// (its lists see up to 1,000 compressed positions, of which INDEXER picks 512, ties included). REF's per-layer number
// beside each point.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "compress_golden.hpp"
#include "fixture.hpp"

using namespace ttiom::test::dense;

namespace {

bool is_source(int layer) { return layer == 2 || layer == 14 || layer == 20; }

bool is_index_source(int layer) { return is_source(layer) || layer == 24; }

// `s` with each Rows32 segment split into 31-position Rows32 segments (one 31-row step each); nullopt without one.
std::optional<Schedule> rows31(const Schedule& s) {
    Schedule out{{}, s.compare_from};
    bool split = false;
    for (const Segment& seg : s.segments) {
        if (seg.shape != Shape::Rows32) {
            out.segments.push_back(seg);
            continue;
        }
        split = true;
        for (std::int64_t p = seg.begin; p < seg.end; p += 31) {
            out.segments.push_back({Shape::Rows32, p, std::min(seg.end, p + 31)});
        }
    }
    return split ? std::optional(out) : std::nullopt;
}

void golden_layers(Blocks& b, const Golden& g, bool force) {
    const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
    const std::vector<Schedule> schedules = schedules_of(g.set());
    for (const int layer : {2, 3, 14, 20, 21, 24, 39}) {
        CAPTURE(layer);
        const bool forced = force || !is_index_source(layer);  // PerLayer runs no index source for 3, 21 and 39
        std::vector<std::string> points{"attn.kv", "attn.out"};
        if (!forced) {
            points.emplace_back("attn.topk");
        }
        if (is_source(layer)) {
            points.insert(points.begin(), {"attn.latent", "attn.compress_kv"});
        }
        const attn_golden::LayerRun run = attn_golden::layer_run(b, g, layer, schedules, points, forced);
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            const attn_golden::LayerRun::PerSchedule& r = run.schedules[s];
            if (is_source(layer)) {
                compress_golden::check_source(g, ref, layer, schedules[s], r, false);
            }
            attn_golden::check_schedule(
                g, ref, layer, schedules[s], r.probes, r.ring, r.ring_first, {"attn.kv", "attn.out"}, true, !forced);
        }
    }
    for (const int layer : {2, 14, 20}) {
        for (const Schedule& schedule : schedules) {
            const std::optional<Schedule> variant = rows31(schedule);
            if (!variant) {
                continue;
            }
            CAPTURE(layer);
            const attn_golden::LayerRun run = attn_golden::layer_run(
                b, g, layer, std::span(&*variant, 1), {"attn.latent", "attn.compress_kv"}, force);
            compress_golden::check_source(g, ref, layer, *variant, run.schedules.front(), false);
        }
    }
}

}  // namespace

TEST_CASE("COMPRESS full: golden s2 at layers 2, 3, 14, 20, 21, 24 and 39") {
    BlocksCase c;
    const Timed timed("COMPRESS full s2");
    golden_layers(*c, c->s2, false);
}

TEST_CASE("COMPRESS full: golden c1 at layers 2, 3, 14, 20, 21, 24 and 39, forced attn.topk") {
    BlocksCase c;
    const Timed timed("COMPRESS full c1");
    golden_layers(*c, c->c1, true);
}
