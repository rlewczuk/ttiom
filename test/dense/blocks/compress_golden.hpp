// SPDX-License-Identifier: Apache-2.0
//
// COMPRESS's golden comparison, shared by dense_blocks' COMPRESS: cases (compress.cpp) and dense_compress_full
// (compress_full.cpp), on top of attn_golden.hpp's runs and checks: the compressor's points by group, the compressed
// rows and the compressor state after the one-chunk prefill.

#pragma once

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "attn_golden.hpp"

namespace ttiom::test::dense::compress_golden {

using attn_golden::kSublayerBound;
using attn_golden::LayerRun;

inline int ratio_of(int layer) { return kCompressRatio[static_cast<std::size_t>(layer)]; }

// Golden rows of groups [first, first + count) of a C-row point (attn.latent, attn.compress_kv) at a KV source: the
// prefill's rows below n_tokens / ratio, else the decode file at the group's completing position (row 0).
inline HostTensor<float> golden_groups(
    const Golden& g, int layer, const std::string& point, std::int64_t first, std::int64_t count) {
    const int ratio = ratio_of(layer);
    const HostTensor<float> prefill = to_float(g.prefill(layer), point);
    HostTensor<float> out{{count, prefill.row_size()}, {}};
    for (std::int64_t j = first; j < first + count; ++j) {
        if (j < prefill.rows()) {
            const auto row = prefill.row(j);
            out.data.insert(out.data.end(), row.begin(), row.end());
            continue;
        }
        const std::int64_t step = ((j + 1) * ratio) - 1 - g.n_tokens();
        const HostTensor<float> d = to_float(g.decode(static_cast<int>(step), layer), point);
        REQUIRE_MESSAGE(d.rows() == 1, g.set() << " decode " << step << " L" << layer << " " << point);
        out.data.insert(out.data.end(), d.data.begin(), d.data.end());
    }
    return out;
}

// The device's rows of groups [first, first + count): the probe's row at each group's completing position.
inline HostTensor<float> device_groups(const Probe& p, int ratio, std::int64_t first, std::int64_t count) {
    HostTensor<float> out{{count, p.values.row_size()}, {}};
    for (std::int64_t j = first; j < first + count; ++j) {
        const auto row = p.values.row(((j + 1) * ratio) - 1);
        out.data.insert(out.data.end(), row.begin(), row.end());
    }
    return out;
}

// Every row of a probe finite (attn.latent: INDEXER reads the partial groups' rows too).
inline void check_finite(const Probe& p, const std::string& what) {
    std::size_t bad = 0;
    for (const float v : p.values.data) {
        bad += std::isfinite(v) ? 0 : 1;
    }
    CAPTURE(what);
    CHECK(bad == 0);
}

// A C-row point of every group completing in [compare_from, end) against golden, by phase (prefill groups below
// n_tokens / ratio).
inline void check_groups(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const Schedule& schedule,
    const Probe& probe,
    const std::string& point) {
    const int ratio = ratio_of(layer);
    const std::int64_t end = schedule.segments.back().end;
    const std::int64_t first = ((schedule.compare_from + ratio) / ratio) - 1;  // the first completing at >= from
    const std::int64_t split = g.n_tokens() / ratio, last = end / ratio;
    for (const auto& [phase, lo, hi] :
         {std::tuple{"prefill", first, std::min(split, last)}, std::tuple{"decode", std::max(first, split), last}}) {
        if (lo >= hi) {
            continue;
        }
        const Metrics m =
            compare(device_groups(probe, ratio, lo, hi - lo).data, golden_groups(g, layer, point, lo, hi - lo).data);
        std::optional<RefPoint> ref_point;
        if (ref) {
            ref_point = std::string(phase) == "prefill" ? ref->point(std::nullopt, layer, point)
                                                        : ref->decode_max(layer, point);
        }
        std::clog << report_line(g.set() + " " + phase + " L" + std::to_string(layer) + " " + point, m, ref_point)
                  << "\n";
        CAPTURE(point);
        CAPTURE(phase);
        CHECK(m.nonfinite_equal);
        CHECK(m.rel_l2 <= kSublayerBound);
    }
}

// After the one-chunk prefill: the compressed rows against golden cache.compress_kv, each bitwise the device's own
// attn.compress_kv row of its group; at ratio 2 the compressor state bitwise golden cache.kv_state ‖ cache.score_state.
inline void check_prefill_state(const Golden& g, int layer, const LayerRun::PerSchedule& r) {
    const int ratio = ratio_of(layer);
    const std::int64_t n = g.n_tokens() / ratio;
    const HostTensor<float> golden = g.compressed(layer, "cache.compress_kv", 0, n);
    REQUIRE(r.compressed.size() == golden.data.size());
    const Metrics m = compare(r.compressed, golden.data);
    std::clog << report_line(g.set() + " compressed rows L" + std::to_string(layer), m, std::nullopt) << "\n";
    CHECK(m.rel_l2 <= kSublayerBound);
    const HostTensor<float> own = device_groups(r.probes.at({layer, "attn.compress_kv"}), ratio, 0, n);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < own.data.size(); ++i) {
        differ += std::bit_cast<std::uint32_t>(own.data[i]) != std::bit_cast<std::uint32_t>(r.compressed[i]) ? 1 : 0;
    }
    CHECK(differ == 0);
    if (ratio != 2) {
        return;
    }
    const HostTensor<float> kv = to_float(g.prefill(layer), "cache.kv_state");
    const HostTensor<float> score = to_float(g.prefill(layer), "cache.score_state");
    std::vector<float> want;
    for (std::int64_t s = 0; s < kv.rows(); ++s) {
        want.insert(want.end(), kv.row(s).begin(), kv.row(s).end());
        want.insert(want.end(), score.row(s).begin(), score.row(s).end());
    }
    REQUIRE(r.state.size() == want.size());
    std::size_t state_differ = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        state_differ += std::bit_cast<std::uint32_t>(want[i]) != std::bit_cast<std::uint32_t>(r.state[i]) ? 1 : 0;
    }
    std::clog << g.set() << " L" << layer << " compressor state: " << state_differ << " values differ\n";
    CHECK(state_differ == 0);
}

// A KV source's checks on one schedule of a layer_run with attn.latent and attn.compress_kv (and attn.kv, attn.topk,
// attn.out when `out`):
// attn.latent finite and by group, attn.compress_kv by group, the state after the one-chunk prefill; with `out` also
// attn.topk, attn.out and the streams (attn_golden::check_schedule).
inline void check_source(
    const Golden& g,
    const std::optional<RefReport>& ref,
    int layer,
    const Schedule& schedule,
    const LayerRun::PerSchedule& r,
    bool out) {
    const Probe& latent = r.probes.at({layer, "attn.latent"});
    check_finite(latent, "attn.latent");
    check_groups(g, ref, layer, schedule, latent, "attn.latent");
    check_groups(g, ref, layer, schedule, r.probes.at({layer, "attn.compress_kv"}), "attn.compress_kv");
    if (schedule.segments.size() == 1 && schedule.segments.front().shape == Shape::Chunk) {
        check_prefill_state(g, layer, r);
    }
    if (out) {
        attn_golden::check_schedule(
            g, ref, layer, schedule, r.probes, r.ring, r.ring_first, {"attn.kv", "attn.out"}, true, true);
    }
}

}  // namespace ttiom::test::dense::compress_golden
