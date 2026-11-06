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
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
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

// attn.topk's window sets equal the golden ones in every row (compare_attn_topk).
inline void check_topk(const Golden& g, int layer, const Probe& topk) {
    const std::int64_t rows = topk.indices.rows();
    const AttnTopk golden = g.attn_topk(layer, 0, rows);
    AttnTopk device{{{rows, kWindow}, {}}, {{rows, 0}, {}}};
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto row = topk.indices.row(r);
        device.window.data.insert(device.window.data.end(), row.begin(), row.begin() + kWindow);
    }
    const AttnTopk window_only{golden.window, {{rows, 0}, {}}};
    const SetRows sets = compare_attn_topk(window_only, device, HostTensor<float>{{rows, 0}, {}}, kTieTol);
    const auto unequal = std::count(sets.unequal.begin(), sets.unequal.end(), true);
    std::clog << g.set() << " L" << layer << " attn.topk: " << unequal << " of " << rows << " window sets unequal\n";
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

// ATTN's own PerLayer run at `layer` over the set's dense_fast() schedules, attn.x golden, then check_schedule.
inline void golden_case(
    Blocks& b, const Golden& g, int layer, const std::vector<std::string>& points, bool streams, bool topk) {
    const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
    const std::vector<Schedule> schedules = schedules_of(g.set());
    std::vector<ProbeKey> keys;
    for (const std::string& p : points) {
        keys.push_back({layer, p});
    }
    if (topk) {
        keys.push_back({layer, "attn.topk"});
    }
    for (std::size_t s = 0; s < schedules.size(); ++s) {
        CAPTURE(s);
        const Schedule& schedule = schedules[s];
        PerLayer driver(b.stack, b.ref_moe, b.ref_engram, g, layer);
        driver.force_topk(false);
        driver.also_override("attn.x");
        const ProbeMap got = collect(driver, schedule, keys);
        const std::int64_t end = b.stack.position(), first = std::max<std::int64_t>(0, end - kWindow);
        const std::vector<float> ring = testing::read_state(b.stack, testing::State::window, layer, first, end - first);
        check_schedule(g, ref, layer, schedule, got, ring, first, points, streams, topk);
    }
}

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
