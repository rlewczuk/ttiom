// SPDX-License-Identifier: Apache-2.0

#include "ffn_checks.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <functional>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "metrics.hpp"
#include "ref_report.hpp"
#include "replay_check.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;
using ttiom::dense::EagerMode;
using ttiom::dense::MoeInput;
using ttiom::dense::Step;

namespace {

using Routes = GoldenRun::Routes;

double softplus(double v) { return v > 20.0 ? v : std::log1p(std::exp(v)); }  // torch's, beta 1, threshold 20

// sqrt(softplus(x · gate)) in double for rows [0, x.rows()): x [T, 5120] (golden ffn.x), gate [5120, 384] (kn).
HostTensor<float> reference_scores(const HostTensor<float>& x, const std::vector<float>& gate) {
    const std::int64_t T = x.rows();
    HostTensor<float> out{{T, kExperts}, std::vector<float>(static_cast<std::size_t>(T) * kExperts)};
    std::vector<double> acc(kExperts);
    for (std::int64_t t = 0; t < T; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0);
        const std::span<const float> row = x.row(t);
        for (int k = 0; k < kDim; ++k) {
            const double v = row[static_cast<std::size_t>(k)];
            const float* w = gate.data() + (static_cast<std::size_t>(k) * kExperts);
            for (int n = 0; n < kExperts; ++n) {
                acc[static_cast<std::size_t>(n)] += v * static_cast<double>(w[n]);
            }
        }
        for (int n = 0; n < kExperts; ++n) {
            out.data[(static_cast<std::size_t>(t) * kExperts) + n] =
                static_cast<float>(std::sqrt(softplus(acc[static_cast<std::size_t>(n)])));
        }
    }
    return out;
}

// One padded tensor as a run saw it: its valid rows' bytes, and a hash of all its bytes. With the valid rows equal,
// a different hash means different padding rows.
struct Kept {
    std::vector<std::byte> valid;
    std::size_t all = 0;
};

constexpr std::size_t kTile = 32, kFace = 16;

// The element offset of (r, c), c a multiple of 16, in the pages of a [1,1,R,W] TILE tensor: the tiles row-major, a
// tile 32 × 32 elements in four 16 × 16 faces, row-major in each.
std::size_t tile_offset(std::size_t r, std::size_t c, std::size_t W) {
    const std::size_t tile = ((r / kTile) * (W / kTile)) + (c / kTile);
    const std::size_t face = (((r % kTile) / kFace) * 2) + ((c % kTile) / kFace);
    return (tile * kTile * kTile) + (face * kFace * kFace) + ((r % kFace) * kFace);
}

// Rows [0, rows) of a [1,1,R,W] TILE or ROW_MAJOR tensor, from its raw pages (a host untilize of the whole tensor
// costs ~10x more at R = 2,048).
Kept keep(const ttnn::Tensor& t, int rows) {
    const std::vector<std::byte> raw = raw_bytes(t);
    const std::size_t W = t.logical_shape()[-1];
    const std::size_t es = t.element_size();
    Kept k{
        .valid = {},
        .all = std::hash<std::string_view>{}(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size()))};
    const std::size_t n = static_cast<std::size_t>(rows) * W * es;
    if (t.layout() == ttnn::Layout::ROW_MAJOR) {
        k.valid.assign(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(n));
        return k;
    }
    k.valid.resize(n);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        for (std::size_t c = 0; c < W; c += kFace) {
            std::memcpy(k.valid.data() + (((r * W) + c) * es), raw.data() + (tile_offset(r, c, W) * es), kFace * es);
        }
    }
    return k;
}

// EagerMode that keeps, at each layer of `layers`, staging, x_fp8 and shared_out at the shared.out point (when all
// three hold layer L's values) and ffn_out at the ffn.out point.
class KeepPadded : public EagerMode {
public:
    KeepPadded(ttiom::dense::LayerStack& stack, int R, std::span<const int> layers) :
        stack_(stack), R_(R), layers_(layers.begin(), layers.end()) {}

    void at_point(
        std::string_view name, int layer, ttnn::Tensor& t, int rows, const ttiom::dense::PointMap* map) override {
        if (layers_.contains(layer)) {
            if (name == "shared.out") {
                ttiom::dense::Buffers& b = testing::buffers(stack_, R_);
                kept[{layer, "staging"}] = keep(b.staging, rows);
                kept[{layer, "x_fp8"}] = keep(b.x_fp8, rows);
                kept[{layer, "shared_out"}] = keep(t, rows);
            } else if (name == "ffn.out") {
                kept[{layer, "ffn_out"}] = keep(t, rows);
            }
        }
        EagerMode::at_point(name, layer, t, rows, map);
    }

    std::map<std::pair<int, std::string>, Kept> kept;

private:
    ttiom::dense::LayerStack& stack_;
    int R_;
    std::set<int> layers_;
};

// EagerMode that keeps, at the ffn.out point of each layer of `layers`, moe_out, shared_out and ffn_out: the add's
// inputs and its output, all holding layer L's values there.
class KeepFfnAdd : public EagerMode {
public:
    KeepFfnAdd(ttiom::dense::LayerStack& stack, int R, std::span<const int> layers) :
        stack_(stack), R_(R), layers_(layers.begin(), layers.end()) {}

    void at_point(
        std::string_view name, int layer, ttnn::Tensor& t, int rows, const ttiom::dense::PointMap* map) override {
        if (name == "ffn.out" && layers_.contains(layer)) {
            ttiom::dense::Buffers& b = testing::buffers(stack_, R_);
            kept[{layer, "moe_out"}] = keep(b.moe_out, rows);
            kept[{layer, "shared_out"}] = keep(b.get("shared_out"), rows);
            kept[{layer, "ffn_out"}] = keep(t, rows);
        }
        EagerMode::at_point(name, layer, t, rows, map);
    }

    std::map<std::pair<int, std::string>, Kept> kept;

private:
    ttiom::dense::LayerStack& stack_;
    int R_;
    std::set<int> layers_;
};

// fp32 -> bf16 bits, round to nearest even (no NaN in the inputs).
std::uint16_t bf16_rne(float v) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

// What on_route handed the MoE hook at each layer of `layers`.
struct Handed {
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
    std::vector<std::uint16_t> x;
};

float junk_value(std::size_t r, std::size_t c) {
    return static_cast<float>(static_cast<int>(((r * 37) + c) % 20001) - 10000);
}

// Junk in rows [rows, R) of a [1,1,R,W] fp32 TILE junk tensor: ((r * 37 + c) mod 20001) - 10000, finite and
// |v| <= 1e4; the valid rows 0. Built in page order: tt-metal's host tilize (write_rows) of the whole tensor costs
// ~0.2 s at R = 2,048. At R = 32 the tensor is read back through tt-metal's untilize, which proves the page order.
void write_padding_junk(ttnn::Tensor junk, int rows) {
    const auto R = static_cast<std::size_t>(junk.logical_shape()[-2]);
    const auto W = static_cast<std::size_t>(junk.logical_shape()[-1]);
    std::vector<float> pages(R * W, 0.0f);
    for (auto r = static_cast<std::size_t>(rows); r < R; ++r) {
        for (std::size_t c = 0; c < W; c += kFace) {
            float* face_row = pages.data() + tile_offset(r, c, W);
            for (std::size_t i = 0; i < kFace; ++i) {
                face_row[i] = junk_value(r, c + i);
            }
        }
    }
    auto& queue = junk.device()->mesh_command_queue(0);
    ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(pages.data()), junk);
    tt::tt_metal::distributed::Finish(queue);
    if (R == kTile) {
        std::vector<float> want(R * W, 0.0f);
        for (auto r = static_cast<std::size_t>(rows); r < R; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                want[(r * W) + c] = junk_value(r, c);
            }
        }
        REQUIRE(junk.to_vector<float>() == want);
    }
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

struct Inputs {
    HostTensor<float> x, scores, weights;  // golden ffn.x, the host reference, golden router.weights
    HostTensor<float> shared, ffn_out;     // golden shared.out, ffn.out
    HostTensor<std::int64_t> picks;        // golden router.picks
    std::vector<float> bias;
};

void check_bucket(
    const std::string& what,
    const Inputs& in,
    const Routes& routes,
    const ProbeMap& probes,
    const std::optional<RefReport>& chain,
    int layer,
    std::span<const std::int64_t> positions,
    std::span<const std::size_t> idx) {
    const auto n = static_cast<std::int64_t>(positions.size());

    // Scores against the host double reference.
    const HostTensor<float> scores = probe_rows(probes.at({layer, "router.scores"}), idx);
    const Metrics m = compare(scores.data, at_positions(in.scores, positions).data);
    std::clog << what << " router.scores vs host double: rel_l2 " << m.rel_l2 << " max_abs " << m.max_abs << "\n";
    CHECK_MESSAGE(m.rel_l2 <= 1e-3, what, " router.scores rel_l2 ", m.rel_l2);

    // Picks: sets modulo exact ties of the device's own scores + bias.
    HostTensor<std::int64_t> picks{{n, kPicks}, {}};
    HostTensor<float> biased{{n, kExperts}, {}};
    for (std::int64_t r = 0; r < n; ++r) {
        const auto& got = routes.picks.at(positions[static_cast<std::size_t>(r)]);
        picks.data.insert(picks.data.end(), got.begin(), got.end());
        const auto s = scores.row(r);
        for (int e = 0; e < kExperts; ++e) {
            biased.data.push_back(s[static_cast<std::size_t>(e)] + in.bias[static_cast<std::size_t>(e)]);
        }
    }
    const HostTensor<std::int64_t> golden_picks = at_positions(in.picks, positions);
    const SetRows sets = compare_topk_sets(golden_picks, picks, biased, 0);
    const SetStats stats = sets.stats();
    double worst_gap = 0;
    for (std::int64_t r = 0; r < n; ++r) {
        if (sets.untied[static_cast<std::size_t>(r)]) {
            worst_gap = std::max(worst_gap, sets.gap[static_cast<std::size_t>(r)]);
            std::clog << what << " router.picks untied at position " << positions[static_cast<std::size_t>(r)]
                      << ": gap " << sets.gap[static_cast<std::size_t>(r)] << "\n";
        }
    }
    std::clog << what << " router.picks: " << stats.rows << " rows, " << stats.unequal << " differ, " << stats.untied
              << " untied, largest gap " << worst_gap;
    if (const auto ref = chain ? chain->sets("router.picks", layer) : std::nullopt) {
        std::clog << " | REF chain " << ref->rows << " rows, " << ref->unequal << " differ, " << ref->untied
                  << " untied, gap " << ref->gap;
    }
    std::clog << "\n";
    // At most 1 % of the bucket, never fewer than 2 (planning round 1 Q1): the device's matmul summation flips
    // genuine near-ties (ARCH § 3.9).
    CHECK_MESSAGE(
        stats.untied <= std::max<std::int64_t>(2, stats.rows / 100),
        what,
        " router.picks: ",
        stats.untied,
        " untied rows of ",
        stats.rows);
    CHECK_MESSAGE(worst_gap <= 1e-3, what, " router.picks largest untied gap ", worst_gap);

    // Weights by expert id on the rows whose sets agree.
    std::vector<float> got_w, want_w;
    for (std::int64_t r = 0; r < n; ++r) {
        if (sets.unequal[static_cast<std::size_t>(r)]) {
            continue;
        }
        const std::int64_t p = positions[static_cast<std::size_t>(r)];
        const auto& ids = routes.picks.at(p);
        const auto& w = routes.weights.at(p);
        const auto g_ids = in.picks.row(p);
        const auto g_w = in.weights.row(p);
        for (std::size_t j = 0; j < g_ids.size(); ++j) {
            const auto it = std::find(ids.begin(), ids.end(), static_cast<std::int32_t>(g_ids[j]));
            REQUIRE(it != ids.end());
            got_w.push_back(w[static_cast<std::size_t>(it - ids.begin())]);
            want_w.push_back(g_w[j]);
        }
    }
    const double w_l2 = rel_l2(got_w, want_w);
    std::clog << what << " router.weights (" << got_w.size() / kPicks << " rows): rel_l2 " << w_l2 << "\n";
    CHECK_MESSAGE(w_l2 <= 1e-3, what, " router.weights rel_l2 ", w_l2);

    // x_host is golden ffn.x, bit for bit (bf16 widened to fp32 exactly).
    std::int64_t x_differ = 0;
    for (const std::int64_t p : positions) {
        const auto want = in.x.row(p);
        const auto& got = routes.x.at(p);
        for (int c = 0; c < kDim; ++c) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(want[static_cast<std::size_t>(c)]);
            x_differ += (bits & 0xFFFFU) != 0 || got[static_cast<std::size_t>(c)] != (bits >> 16) ? 1 : 0;
        }
    }
    CHECK_MESSAGE(x_differ == 0, what, " x_host: ", x_differ, " values differ from golden ffn.x");

    // shared.out and ffn.out; REF's `chain` beside the prefill chunk's. shared.out's bound is 2e-2 (planning round 1
    // Q2): the gate/up matmul error flips FP8 codes of h.
    struct Bounded {
        const char* point;
        const HostTensor<float>* golden;
        double bound;
    };
    for (const auto& [point, golden, bound] :
         {Bounded{"shared.out", &in.shared, 2e-2}, Bounded{"ffn.out", &in.ffn_out, 1e-2}}) {
        const Metrics pm =
            compare(probe_rows(probes.at({layer, point}), idx).data, at_positions(*golden, positions).data);
        std::clog << report_line(
                         what + " " + point, pm, chain ? chain->point(std::nullopt, layer, point) : std::nullopt)
                  << "\n";
        CHECK_MESSAGE(pm.rel_l2 <= bound, what, " ", point, " rel_l2 ", pm.rel_l2);
    }
}

}  // namespace

void check_golden(Blocks& b, const Golden& g, int layer, std::span<const Schedule> schedules) {
    std::int64_t end = 0;
    for (const Schedule& s : schedules) {
        end = std::max(end, s.segments.back().end);
    }
    const ttiom::dense::Weights& w = testing::weights(b.stack);
    std::vector<float> gate;
    {
        // Its N is padded to 512 with zero columns at the end (ds): the first 384 of each row.
        const ttnn::Tensor& t = w.at(layer, "ffn.gate.weight");
        const std::size_t padded = t.logical_shape()[-1];
        const auto bf = t.to_vector<bfloat16>();
        REQUIRE(padded >= std::size_t{kExperts});
        REQUIRE(bf.size() == std::size_t{kDim} * padded);
        gate.reserve(std::size_t{kDim} * kExperts);
        for (std::size_t k = 0; k < std::size_t{kDim}; ++k) {
            for (std::size_t e = 0; e < std::size_t{kExperts}; ++e) {
                gate.push_back(static_cast<float>(bf[(k * padded) + e]));
            }
        }
    }
    Inputs in{
        .x = g.rows(layer, "ffn.x", 0, end),
        .scores = {},
        .weights = g.rows(layer, "router.weights", 0, end),
        .shared = g.rows(layer, "shared.out", 0, end),
        .ffn_out = g.rows(layer, "ffn.out", 0, end),
        .picks = g.index_rows(layer, "router.picks", 0, end),
        .bias = w.at(layer, "ffn.gate.bias").to_vector<float>()};
    REQUIRE(in.bias.size() == std::size_t{kExperts});
    in.scores = reference_scores(in.x, gate);

    const std::optional<RefReport> chain = RefReport::open(g.set(), "chain");
    const GoldenRun& run = golden_run(b, g, layer, schedules);
    for (std::size_t si = 0; si < schedules.size(); ++si) {
        const Schedule& schedule = schedules[si];
        CAPTURE(si);
        const ProbeMap& probes = run.schedules[si].probes;
        const GoldenRun::Routes& routes = run.schedules[si].routes;

        // MoeInput::rows: one route per planned step, with its valid rows.
        std::vector<std::pair<std::int64_t, int>> want_steps;
        for (const PlannedStep& s : schedule.steps(b.ref_moe.chunk_tokens())) {
            want_steps.emplace_back(s.start, static_cast<int>(s.rows));
        }
        CHECK(routes.steps == want_steps);

        for (const auto& [shape, bucket] : shape_buckets(schedule, probes.at({layer, "router.scores"}))) {
            const std::string what =
                g.set() + " L" + std::to_string(layer) + " schedule " + std::to_string(si) + " " + shape_name(shape);
            CAPTURE(what);
            check_bucket(
                what,
                in,
                routes,
                probes,
                shape == Shape::Chunk ? chain : std::nullopt,
                layer,
                bucket.positions,
                bucket.idx);
        }
    }
}

void check_shared_plus_routed(Blocks& b, std::span<const Step> steps, std::span<const int> layers) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    for (const Step& step : steps) {
        const int rows = static_cast<int>(step.tokens.size());
        const int R = rows <= 32 ? 32 : b.ref_moe.chunk_tokens();
        CAPTURE(rows);
        KeepFfnAdd mode(b.stack, R, layers);
        {
            Eager eager(b.stack, mode);
            b.stack.run(step);
        }
        for (const int L : layers) {
            CAPTURE(L);
            const std::vector<std::byte>& moe = mode.kept.at({L, "moe_out"}).valid;
            const std::vector<std::byte>& shared = mode.kept.at({L, "shared_out"}).valid;
            const std::vector<std::byte>& out = mode.kept.at({L, "ffn_out"}).valid;
            const std::size_t n = static_cast<std::size_t>(rows) * kDim;
            REQUIRE(moe.size() == n * sizeof(float));
            REQUIRE(shared.size() == n * sizeof(std::uint16_t));
            REQUIRE(out.size() == n * sizeof(std::uint16_t));
            std::int64_t differ = 0, low13 = 0;
            for (std::size_t i = 0; i < n; ++i) {
                std::uint32_t m = 0;
                std::uint16_t s = 0, o = 0;
                std::memcpy(&m, moe.data() + (i * sizeof m), sizeof m);
                std::memcpy(&s, shared.data() + (i * sizeof s), sizeof s);
                std::memcpy(&o, out.data() + (i * sizeof o), sizeof o);
                const float want = std::bit_cast<float>(m) + std::bit_cast<float>(std::uint32_t{s} << 16);
                differ += o != bf16_rne(want) ? 1 : 0;
                low13 += (m & 0x1FFFU) != 0 ? 1 : 0;
            }
            std::clog << "FFN Shared + routed, " << rows << " rows, L" << L << ": " << differ << " of " << n
                      << " values differ from bf16_rne(moe_out + shared_out); " << low13
                      << " moe_out values with nonzero low 13 bits\n";
            CHECK_MESSAGE(differ == 0, differ, " of ", n, " ffn_out values differ");
            CHECK_MESSAGE(low13 > 0, "no moe_out value has nonzero low 13 mantissa bits");
        }
    }
}

std::vector<Step> padding_steps(const Golden& g) {
    const auto at0 = [&g](ttiom::dense::Mode mode, std::size_t rows) {
        return Step{
            .mode = mode,
            .tokens = std::span(g.tokens()).first(rows),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None};
    };
    return {
        at0(ttiom::dense::Mode::Decode, 1), at0(ttiom::dense::Mode::Score, 16), at0(ttiom::dense::Mode::Prefill, 200)};
}

std::vector<int> padding_layers(const Blocks& b) {
    std::vector<int> out;
    std::copy_if(b.layers.begin(), b.layers.end(), std::back_inserter(out), [](int L) { return L >= 1; });
    return out;
}

void check_padding(Blocks& b, std::span<const Step> steps, std::span<const int> layers) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    // Nothing golden is injected: routed keeps what it holds, the same in both runs; invariance needs only that.
    b.ref_moe.only_layers(std::set<int>{});
    const std::set<int> watched(layers.begin(), layers.end());
    for (const Step& step : steps) {
        const int rows = static_cast<int>(step.tokens.size());
        const int R = rows <= 32 ? 32 : b.ref_moe.chunk_tokens();
        CAPTURE(rows);
        const auto run = [&](bool junk) {
            b.moe.clear();
            b.engram.clear();
            if (junk) {
                write_padding_junk(b.moe.junk(R), rows);
                write_padding_junk(b.engram.junk(R), rows);
            }
            std::map<int, Handed> handed;
            b.moe.on_route([&](const MoeInput& in) {
                if (!watched.contains(in.layer)) {
                    return;
                }
                CHECK(in.rows == rows);
                CHECK(in.picks.size() == static_cast<std::size_t>(rows) * kPicks);
                CHECK(in.weights.size() == static_cast<std::size_t>(rows) * kPicks);
                const auto x = in.x_host();
                CHECK(x.size() == static_cast<std::size_t>(rows) * kDim);
                Handed& h = handed[in.layer];
                h.picks.assign(in.picks.begin(), in.picks.end());
                h.weights.assign(in.weights.begin(), in.weights.end());
                h.x.resize(x.size());
                std::memcpy(h.x.data(), x.data(), x.size_bytes());
            });
            KeepPadded mode(b.stack, R, layers);
            {
                Eager eager(b.stack, mode);
                b.stack.run(step);
            }
            b.moe.on_route(nullptr);
            return std::pair{std::move(mode.kept), std::move(handed)};
        };
        const auto [clean_kept, clean_handed] = run(false);
        const auto [junk_kept, junk_handed] = run(true);
        for (const int L : layers) {
            CAPTURE(L);
            for (const char* name : {"staging", "x_fp8", "shared_out", "ffn_out"}) {
                CAPTURE(name);
                const Kept& a = clean_kept.at({L, name});
                const Kept& j = junk_kept.at({L, name});
                CHECK(a.valid == j.valid);
                CHECK(a.all != j.all);  // the junk reached the padding rows
            }
            const Handed& a = clean_handed.at(L);
            const Handed& j = junk_handed.at(L);
            CHECK(a.picks == j.picks);
            CHECK(bitwise_equal(a.weights, j.weights));
            CHECK(a.x == j.x);
        }
    }
    b.moe.clear();
    b.engram.clear();
}

}  // namespace ttiom::test::dense
