// SPDX-License-Identifier: Apache-2.0

#include "hc_checks.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/hc.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "metrics.hpp"
#include "ref_hooks.hpp"
#include "ref_report.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;
using ttiom::dense::EagerMode;
using ttiom::dense::Step;

namespace {

constexpr double kMixBound = 1e-3;
constexpr double kStreamBound = 5e-3;
constexpr double kScaleBound = 5e-4;
constexpr double kNormEps = 1e-20;

struct Point {
    const char* name;
    double bound;
};
constexpr std::array<Point, 9> kPoints{{
    {"attn.mix.pre", kMixBound},
    {"attn.mix.post", kMixBound},
    {"attn.mix.comb", kMixBound},
    {"attn.x", kStreamBound},
    {"attn.stream", kStreamBound},
    {"ffn.mix.pre", kStreamBound},
    {"ffn.mix.post", kStreamBound},
    {"ffn.mix.comb", kStreamBound},
    {"ffn.x", kStreamBound},
}};

// The host double reference of attn.x at position p, before its bf16 rounding: attn_norm(hc_pre(in, pre_mix)).
std::vector<double> reference_attn_x(
    std::span<const float> in, std::span<const float> pre_mix, const std::vector<double>& weight) {
    std::vector<double> y(kDim, 0.0);
    for (int s = 0; s < kHc; ++s) {
        for (int c = 0; c < kDim; ++c) {
            y[static_cast<std::size_t>(c)] += static_cast<double>(pre_mix[static_cast<std::size_t>(s)]) *
                                              in[(static_cast<std::size_t>(s) * kDim) + c];
        }
    }
    double ss = 0;
    for (const double v : y) {
        ss += v * v;
    }
    const double r = 1.0 / std::sqrt((ss / kDim) + kNormEps);
    for (int c = 0; c < kDim; ++c) {
        y[static_cast<std::size_t>(c)] *= r * weight[static_cast<std::size_t>(c)];
    }
    return y;
}

}  // namespace

void check_hc_golden(Blocks& b, const Golden& g, int layer, std::span<const Schedule> schedules, bool ref_out) {
    std::int64_t end = 0;
    for (const Schedule& s : schedules) {
        end = std::max(end, s.segments.back().end);
    }
    std::map<std::string, HostTensor<float>> golden;
    for (const Point& p : kPoints) {
        golden[p.name] =
            std::string(p.name) == "attn.stream" ? g.post_attn_streams(layer, 0, end) : g.rows(layer, p.name, 0, end);
    }
    golden["out"] = g.rows(layer, "out", 0, end);
    const bool has_pre_mix = g.holds(layer, "attn.pre_mix", 0, end);
    const HostTensor<float> pre_mix = has_pre_mix ? g.rows(layer, "attn.pre_mix", 0, end) : HostTensor<float>{};
    REQUIRE((has_pre_mix || layer == 0));
    // The streams the block reads: PerLayer's override of golden `in`, or at an Engram layer, where it overrides
    // engram.in, the probed `in` (a probe keeps the value read before its point's override).
    const bool engram = is_engram_layer(layer);
    const HostTensor<float> golden_in = engram ? HostTensor<float>{} : g.rows(layer, "in", 0, end);
    std::vector<double> weight;
    for (const bfloat16 v : testing::weights(b.stack).at(layer, "attn_norm.weight").to_vector<bfloat16>()) {
        weight.push_back(static_cast<float>(v));
    }
    REQUIRE(weight.size() == std::size_t{kDim});
    const std::optional<RefReport> ref = ref_out ? RefReport::open(g.set(), "per-layer") : std::nullopt;

    const GoldenRun& run = golden_run(b, g, layer, schedules);
    for (std::size_t si = 0; si < schedules.size(); ++si) {
        const Schedule& schedule = schedules[si];
        CAPTURE(si);
        const ProbeMap& probes = run.schedules[si].probes;

        for (const auto& [shape, bucket] : shape_buckets(schedule, probes.at({layer, "attn.x"}))) {
            const auto& [positions, idx] = bucket;
            const std::string what =
                g.set() + " L" + std::to_string(layer) + " schedule " + std::to_string(si) + " " + shape_name(shape);
            CAPTURE(what);
            for (const Point& p : kPoints) {
                const Metrics m = compare(
                    probe_rows(probes.at({layer, p.name}), idx).data, at_positions(golden[p.name], positions).data);
                std::clog << report_line(what + " " + p.name, m, std::nullopt) << "\n";
                CHECK_MESSAGE(m.rel_l2 <= p.bound, what, " ", p.name, " rel_l2 ", m.rel_l2);
            }
            const Metrics m =
                compare(probe_rows(probes.at({layer, "out"}), idx).data, at_positions(golden["out"], positions).data);
            std::clog << report_line(
                             what + " out",
                             m,
                             ref && shape == Shape::Chunk ? ref->point(std::nullopt, layer, "out") : std::nullopt)
                      << "\n";
            CHECK_MESSAGE(m.rel_l2 <= kStreamBound, what, " out rel_l2 ", m.rel_l2);

            // The fp32 statistic: attn.x's least-squares scale against the double reference, per row.
            const Probe& x = probes.at({layer, "attn.x"});
            const Probe& in = probes.at({layer, "in"});
            double worst = 0;
            std::int64_t worst_at = -1;
            constexpr std::array<float, kHc> one_hot{1.0f, 0.0f, 0.0f, 0.0f};
            for (std::size_t k = 0; k < idx.size(); ++k) {
                const std::int64_t p = positions[k];
                const auto mix = has_pre_mix ? pre_mix.row(p) : std::span<const float>(one_hot);
                const std::vector<double> want = reference_attn_x(
                    engram ? in.values.row(static_cast<std::int64_t>(idx[k])) : golden_in.row(p), mix, weight);
                const auto got = x.values.row(static_cast<std::int64_t>(idx[k]));
                double dot = 0, norm = 0;
                for (int c = 0; c < kDim; ++c) {
                    dot += got[static_cast<std::size_t>(c)] * want[static_cast<std::size_t>(c)];
                    norm += want[static_cast<std::size_t>(c)] * want[static_cast<std::size_t>(c)];
                }
                const double dev = std::abs((dot / norm) - 1.0);
                if (dev > worst) {
                    worst = dev;
                    worst_at = p;
                }
            }
            std::clog << what << " fp32 statistic: largest |scale - 1| " << worst << " at position " << worst_at
                      << "\n";
            CHECK_MESSAGE(worst <= kScaleBound, what, " statistic scale off by ", worst, " at ", worst_at);
        }
    }
}

void check_hc_lag(Blocks& b, std::span<const int> from) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    const Golden& g = b.s2;
    constexpr std::int64_t rows = 32;
    const Step step{
        .mode = ttiom::dense::Mode::Prefill,
        .tokens = std::span(g.tokens()).first(rows),
        .start_pos = 0,
        .logits = ttiom::dense::Logits::None};
    EagerMode mode;
    mode.probe("attn.x", 0);
    mode.probe("attn.pre_mix", 0);
    for (const int L : from) {
        mode.probe("ffn.mix.pre", L);
        mode.probe("attn.pre_mix", L + 1);
    }
    mode.override("in", 0, g.rows(0, "in", 0, rows).data);
    {
        Eager eager(b.stack, mode);
        b.stack.run(step);
    }
    const auto x = mode.probed("attn.x", 0);
    const Metrics m = compare(x, g.rows(0, "attn.x", 0, rows).data);
    std::clog << report_line("HC lag: L0 attn.x (one-hot)", m, std::nullopt) << "\n";
    CHECK(m.rel_l2 <= kStreamBound);

    const auto one_hot = mode.probed("attn.pre_mix", 0);
    REQUIRE(one_hot.size() == static_cast<std::size_t>(rows) * kHc);
    for (std::int64_t r = 0; r < rows; ++r) {
        CAPTURE(r);
        CHECK(one_hot[(r * kHc) + 0] == 1.0f);
        CHECK(one_hot[(r * kHc) + 1] == 0.0f);
        CHECK(one_hot[(r * kHc) + 2] == 0.0f);
        CHECK(one_hot[(r * kHc) + 3] == 0.0f);
    }
    for (const int L : from) {
        CAPTURE(L);
        const auto made = mode.probed("ffn.mix.pre", L);
        const auto used = mode.probed("attn.pre_mix", L + 1);
        REQUIRE(made.size() == used.size());
        CHECK(std::memcmp(made.data(), used.data(), made.size_bytes()) == 0);
        // Not the one-hot: the lag carries a real mix.
        CHECK(std::any_of(made.begin(), made.end(), [](float v) { return v != 0.0f && v != 1.0f; }));
    }
}

void check_rms_scale(const Golden& g, ttnn::MeshDevice& device, std::uint32_t rows) {
    constexpr std::uint32_t kSourceRows = 32;
    constexpr float kEps = 1e-6f;
    const std::vector<float> source = g.rows(1, "in", 0, kSourceRows).data;
    const std::size_t source_width = source.size() / kSourceRows;
    for (const std::uint32_t width : {20'480U, 5'120U}) {
        CAPTURE(width);
        REQUIRE(width <= source_width);
        std::vector<float> v(std::size_t{rows} * width);
        for (std::size_t r = 0; r < rows; ++r) {
            const float row_scale = 1.0f + (static_cast<float>(r) / 1024.0f);
            for (std::size_t c = 0; c < width; ++c) {
                const float x = source[((r % kSourceRows) * source_width) + c];
                v[(r * width) + c] = (c % 2 == 0 ? x * 1.4142135f : x) * row_scale;
            }
        }
        const ttnn::Tensor x = fp32_tile(std::move(v), rows, width, device);
        const std::vector<float> got = ttiom::dense::hc::rms_scale(x, kEps).to_vector<float>();
        // Today's composite before row_sum.
        const ttnn::Tensor ss = ttnn::sum(ttnn::multiply(x, x), -1, true);
        ttnn::multiply(ss, 1.0f / static_cast<float>(width), std::nullopt, std::nullopt, ss);
        ttnn::add(ss, kEps, std::nullopt, std::nullopt, ss);
        ttnn::rsqrt(ss, false, std::nullopt, ss);
        const std::vector<float> want = ss.to_vector<float>();
        REQUIRE(got.size() == rows);
        REQUIRE(want.size() == rows);
        const double e = rel_l2(got, want);
        std::clog << "HC: rms_scale at R = " << rows << ", W = " << width << " vs ttnn::sum: rel_l2 " << e << "\n";
        CHECK(e <= 2e-7);
    }
}

}  // namespace ttiom::test::dense
