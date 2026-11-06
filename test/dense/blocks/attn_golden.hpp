// SPDX-License-Identifier: Apache-2.0
//
// ATTN's golden comparison, shared by dense_blocks' ATTN: cases (attn.cpp) and dense_attn_full (attn_full.cpp):
// PerLayer at one layer with the golden attn.x, the sublayer points, the streams after hc_post, attn.topk's window
// sets and the ring against the golden set.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/layer_table.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "fixture.hpp"
#include "ref_report.hpp"

namespace ttiom::test::dense::attn_golden {

namespace testing = ttiom::dense::testing;

inline constexpr double kSublayerBound = 5e-2;  // REF's per-layer bound, proposed for the sublayer points
// Measured bounds, 1.25 x the worst rel. L2 over dense_blocks' and dense_attn_full's runs (s2 and c1, layers 0 and 1):
// the FP8 rounding before wo_a and wo_b turns the device-vs-golden gap of attn.o (the golden window KV is FP8-rounded,
// the device's is not; sparse_sdpa's bf16 scores) into whole-ulp flips (.cswd ATTN research/attn-bounds.md).
inline constexpr double kOaBound = 7.6e-2;       // attn.o_a: worst 6.03e-2 (c1 prefill, layer 1)
inline constexpr double kOutBound = 7.0e-2;      // attn.out: worst 5.58e-2 (c1 prefill, layer 1)
inline constexpr double kStreamsBound = 3.6e-2;  // the streams after hc_post: worst 2.85e-2 (s2 decode, layer 0); the
                                                 // Epic's block bound of 1e-2 stays STACK's

inline double point_bound(const std::string& point) {
    return point == "attn.o_a" ? kOaBound : point == "attn.out" ? kOutBound : kSublayerBound;
}

// Positions [first, last) of a probe: its rows, as a HostTensor.
inline HostTensor<float> rows_of(const Probe& p, std::int64_t first, std::int64_t last) {
    const std::int64_t w = p.values.row_size();
    return {{last - first, w}, {p.values.data.begin() + first * w, p.values.data.begin() + last * w}};
}

// The (phase, first, last) ranges of the compared positions from .. end - 1: the prefill's, then the decode steps'.
inline std::vector<std::pair<std::string, std::pair<std::int64_t, std::int64_t>>> phases(
    const Golden& g, std::int64_t from, std::int64_t end) {
    std::vector<std::pair<std::string, std::pair<std::int64_t, std::int64_t>>> out;
    if (from < std::min(end, g.n_tokens())) {
        out.push_back({"prefill", {from, std::min(end, g.n_tokens())}});
    }
    if (end > std::max(from, g.n_tokens())) {
        out.push_back({"decode", {std::max(from, g.n_tokens()), end}});
    }
    return out;
}

inline void check_point(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const std::string& point,
    const HostTensor<float>& device,
    std::int64_t first,
    const std::string& phase,
    double bound) {
    const HostTensor<float> golden = point == "streams" ? g.post_attn_streams(layer, first, device.rows())
                                                        : g.rows(layer, point, first, device.rows());
    REQUIRE(golden.data.size() == device.data.size());
    const Metrics m = compare(device.data, golden.data);
    std::optional<RefPoint> ref_point;
    if (ref && point != "streams") {
        ref_point = phase == "prefill" ? ref->point(std::nullopt, layer, point) : ref->decode_max(layer, point);
    }
    std::clog << report_line(g.set() + " " + phase + " L" + std::to_string(layer) + " " + point, m, ref_point) << "\n";
    CAPTURE(point);
    CAPTURE(phase);
    CHECK(m.nonfinite_equal);
    CHECK(m.rel_l2 <= bound);
}

// The ring after the one-chunk prefill (`ring`: positions [first, n_tokens), read after it): the golden cache.window
// rows by position (slot p mod 128), each bitwise the device's own attn.kv row of that position.
inline void check_ring(
    const Golden& g, int layer, const std::vector<float>& ring, std::int64_t first, const Probe& kv) {
    const std::int64_t n = g.n_tokens();
    REQUIRE(first == std::max<std::int64_t>(0, n - kWindow));
    const HostTensor<float> cache = to_float(g.prefill(layer), "cache.window");  // [128, 512]
    std::vector<float> golden;
    for (std::int64_t p = first; p < n; ++p) {
        const auto row = cache.row(p % kWindow);
        golden.insert(golden.end(), row.begin(), row.end());
    }
    REQUIRE(ring.size() == golden.size());
    const Metrics m = compare(ring, golden);
    std::clog << report_line(g.set() + " ring L" + std::to_string(layer), m, std::nullopt) << "\n";
    CHECK(m.rel_l2 <= kSublayerBound);
    const HostTensor<float> own = rows_of(kv, first, n);
    REQUIRE(own.data.size() == ring.size());
    std::size_t differ = 0;
    for (std::size_t i = 0; i < ring.size(); ++i) {
        differ += ring[i] != own.data[i] ? 1 : 0;
    }
    CHECK(differ == 0);
}

// attn.topk's window and compressed sets equal the golden ones in every row (compare_attn_topk). Unforced lists keep
// every visible compressed position, so there are no ties: the scores are zeros. Window-only layers have no
// compressed entries on either side.
inline void check_topk(const Golden& g, int layer, const Probe& topk) {
    const std::int64_t rows = topk.indices.rows();
    const AttnTopk golden = g.attn_topk(layer, 0, rows);
    const std::int64_t width = topk.indices.row_size() - kWindow;
    AttnTopk device{{{rows, kWindow}, {}}, {{rows, width}, {}}};
    std::int64_t ids = 1;  // past the largest compressed row on either side
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto row = topk.indices.row(r);
        device.window.data.insert(device.window.data.end(), row.begin(), row.begin() + kWindow);
        device.compressed.data.insert(device.compressed.data.end(), row.begin() + kWindow, row.end());
    }
    for (const std::int64_t id : device.compressed.data) {
        ids = std::max(ids, id + 1);
    }
    for (const std::int64_t id : golden.compressed.data) {
        ids = std::max(ids, id + 1);
    }
    const HostTensor<float> scores{{rows, ids}, std::vector<float>(static_cast<std::size_t>(rows * ids), 0.0f)};
    const SetRows sets = compare_attn_topk(golden, device, scores, kTieTol);
    const auto unequal = std::count(sets.unequal.begin(), sets.unequal.end(), true);
    std::clog << g.set() << " L" << layer << " attn.topk: " << unequal << " of " << rows << " sets unequal\n";
    CHECK(unequal == 0);
}

// One schedule's checks on its probes (`got`, positions from 0) and the ring read after it: `points` (with attn.kv,
// and attn.out when `streams`) at their bounds (point_bound) from compare_from, the streams after hc_post when
// `streams`, attn.topk when `topk`, the ring when the schedule is one prefill chunk.
inline void check_schedule(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const Schedule& schedule,
    const ProbeMap& got,
    const std::vector<float>& ring,
    std::int64_t ring_first,
    const std::vector<std::string>& points,
    bool streams,
    bool topk) {
    const std::int64_t end = schedule.segments.back().end;
    for (const auto& [phase, range] : phases(g, schedule.compare_from, end)) {
        for (const std::string& p : points) {
            check_point(
                g,
                ref,
                layer,
                p,
                rows_of(got.at({layer, p}), range.first, range.second),
                range.first,
                phase,
                point_bound(p));
        }
        if (streams) {
            const HostTensor<float> out = rows_of(got.at({layer, "attn.out"}), range.first, range.second);
            const HostTensor<float> post = hc_post(
                out,
                g.rows(layer, "in", range.first, out.rows()),
                g.rows(layer, "attn.mix.post", range.first, out.rows()),
                g.rows(layer, "attn.mix.comb", range.first, out.rows()));
            check_point(g, ref, layer, "streams", post, range.first, phase, kStreamsBound);
        }
    }
    if (topk) {
        check_topk(g, layer, got.at({layer, "attn.topk"}));
    }
    if (schedule.segments.size() == 1 && schedule.segments.front().shape == Shape::Chunk) {
        check_ring(g, layer, ring, ring_first, got.at({layer, "attn.kv"}));
    }
}

// A PerLayer run at `layer` (golden attn.x; the golden attn.topk only when `force_topk`) over `schedules`, the probes
// `keys` at the layer, the ring after each schedule, and at a KV source after the single-Chunk schedule's prefill step
// its compressed rows and index keys [0, n_tokens / ratio) and (ratio 2) compressor state. Those are read in the step's
// ProbeSink call: PerLayer's after-hook then overwrites the source's rows with golden ones.
struct LayerRun {
    struct PerSchedule {
        ProbeMap probes;
        std::vector<float> ring;
        std::int64_t ring_first = 0;
        std::vector<float> compressed, index_keys, state;  // empty unless read
        // indexer.score by position: its step's row, ceil32 of the step's last visible count wide (INDEXER plan.md
        // Decision 7), so not in `probes`.
        std::map<std::int64_t, std::vector<float>> scores;
    };
    std::vector<PerSchedule> schedules;
};

inline LayerRun layer_run(
    Blocks& b,
    const Golden& g,
    int layer,
    std::span<const Schedule> schedules,
    const std::vector<std::string>& points,
    bool force_topk = false) {
    const ttiom::dense::LayerInfo& info = testing::layer_table(b.stack)[layer];
    const bool source = info.owns_kv && info.compress_ratio > 0;
    std::vector<ProbeKey> keys;
    keys.reserve(points.size());
    for (const std::string& p : points) {
        keys.push_back({layer, p});
    }
    LayerRun run;
    for (const Schedule& schedule : schedules) {
        LayerRun::PerSchedule& out = run.schedules.emplace_back();
        const bool one_chunk = schedule.segments.size() == 1 && schedule.segments.front().shape == Shape::Chunk;
        PerLayer driver(b.stack, b.ref_moe, b.ref_engram, g, layer);
        driver.force_topk(force_topk);
        driver.also_override("attn.x");
        const ProbeSink append = appender(out.probes);
        driver.run(schedule, keys, [&](const ProbeKey& k, const Probe& p) {
            if (k.point == "indexer.score") {
                for (std::size_t i = 0; i < p.positions.size(); ++i) {
                    const auto row = p.values.row(static_cast<std::int64_t>(i));
                    out.scores[p.positions[i]].assign(row.begin(), row.end());
                }
                return;
            }
            append(k, p);
            if (source && one_chunk && k.point == points.front() && p.positions.back() == g.n_tokens() - 1) {
                out.compressed = testing::read_state(
                    b.stack, testing::State::compressed, layer, 0, g.n_tokens() / info.compress_ratio);
                out.index_keys = testing::read_state(
                    b.stack, testing::State::index_key, layer, 0, g.n_tokens() / info.compress_ratio);
                if (info.compress_ratio == 2) {
                    out.state = testing::read_state(b.stack, testing::State::compressor, layer, 0, 2);
                }
            }
        });
        const std::int64_t end = b.stack.position();
        out.ring_first = std::max<std::int64_t>(0, end - kWindow);
        out.ring = testing::read_state(b.stack, testing::State::window, layer, out.ring_first, end - out.ring_first);
    }
    return run;
}

// ATTN's own layer_run at `layer` over the set's dense_fast() schedules (attn.topk probed when `topk`; the golden
// attn.topk forced when `force_topk`), then check_schedule per schedule.
inline void golden_case(
    Blocks& b,
    const Golden& g,
    int layer,
    const std::vector<std::string>& points,
    bool streams,
    bool topk,
    bool force_topk = false) {
    const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
    const std::vector<Schedule> schedules = schedules_of(g.set());
    std::vector<std::string> probed = points;
    if (topk) {
        probed.emplace_back("attn.topk");
    }
    const LayerRun run = layer_run(b, g, layer, schedules, probed, force_topk);
    for (std::size_t s = 0; s < schedules.size(); ++s) {
        CAPTURE(s);
        const LayerRun::PerSchedule& r = run.schedules[s];
        check_schedule(g, ref, layer, schedules[s], r.probes, r.ring, r.ring_first, points, streams, topk);
    }
}

// layer_run over the set's dense_fast() schedules, kept for a later call with the same set, layer and points (one
// entry). In dense_blocks: the layer-2 run of ATTN's compressed-layer RoPE case, COMPRESS's and INDEXER's cases at 2.
inline const LayerRun& shared_layer_run(Blocks& b, const Golden& g, int layer, const std::vector<std::string>& points) {
    struct Memo {
        std::string set;
        int layer = -1;
        std::vector<std::string> points;
        LayerRun run;
    };
    static std::optional<Memo> memo;
    if (!memo || memo->set != g.set() || memo->layer != layer || memo->points != points) {
        memo.reset();
        memo = Memo{
            .set = g.set(),
            .layer = layer,
            .points = points,
            .run = layer_run(b, g, layer, schedules_of(g.set()), points)};
    }
    return memo->run;
}

// The probes of the shared layer-2 run: ATTN's compressed-layer RoPE case, COMPRESS's and INDEXER's cases at 2.
inline const std::vector<std::string> kLayer2Points{
    "attn.latent",
    "attn.q",
    "attn.kv",
    "attn.compress_kv",
    "attn.topk",
    "attn.out",
    "indexer.q",
    "indexer.k",
    "indexer.score"};

// The same checks on the golden run every part shares at `layer` (block_checks.hpp's golden_run), whose probes
// include ATTN's.
inline void shared_golden_case(
    Blocks& b, const Golden& g, int layer, const std::vector<std::string>& points, bool streams, bool topk) {
    const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
    const std::vector<Schedule> schedules = schedules_of(g.set());
    const GoldenRun& run = golden_run(b, g, layer, schedules, true);
    REQUIRE(run.schedules.size() == schedules.size());
    for (std::size_t s = 0; s < schedules.size(); ++s) {
        CAPTURE(s);
        const GoldenRun::PerSchedule& r = run.schedules[s];
        check_schedule(g, ref, layer, schedules[s], r.probes, r.ring, r.ring_first, points, streams, topk);
    }
}

}  // namespace ttiom::test::dense::attn_golden
