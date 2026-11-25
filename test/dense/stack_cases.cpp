// SPDX-License-Identifier: Apache-2.0

#include "stack_cases.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "ref_report.hpp"
#include "replay_check.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/dense/device.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;
using ttiom::dense::EagerMode;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

constexpr double kOutBound = kBlockOutBound;
constexpr double kKlFloor = 0.05;
constexpr double kTop1Ceiling = 0.85;

const char* phase_name(bool decode) { return decode ? "decode" : "prefill"; }

// The rows [i, i + n) of a row-major span of `width` columns.
std::span<const float> rows_of(std::span<const float> v, std::size_t width, std::size_t i, std::size_t n = 1) {
    return v.subspan(i * width, n * width);
}

std::string metrics_line(const Metrics& m) {
    return std::format("rel_l2 {:.3e} max_abs {:.3e} pcc {:.6f}", m.rel_l2, m.max_abs, m.pcc);
}

}  // namespace

std::vector<int> stack_layers() {
    std::vector<int> v(kLayers);
    std::iota(v.begin(), v.end(), 0);
    return v;
}

void configure_stack() { configure_blocks(BlocksConfig{.layers = stack_layers(), .config = ttiom::dense::Config{}}); }

StackCase::StackCase() : log_(AllocationLog::install(device())) {}

WeightBytes weight_bytes(ttiom::dense::LayerStack& stack, const ttiom::DevicePack& pack) {
    const ttiom::dense::Weights& w = testing::weights(stack);
    const std::size_t banks = stack.device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    const auto device_bytes = [&](const ttnn::Tensor& t) { return t.buffer()->aligned_size_per_bank() * banks; };
    WeightBytes out;
    for (const ttiom::PackTensor& t : pack.tensors()) {
        const std::optional<int> layer = ttiom::dense::Weights::uploaded_layer(t.name);
        if (!layer) {
            continue;
        }
        const std::string rest = *layer < 0 ? t.name : t.name.substr(t.name.find('.', 7) + 1);
        const auto get = [&](const std::string& name) {  // the head: ds's chunks
            if (name == "head.weight") {
                std::size_t sum = 0;
                for (const ttnn::Tensor& c : w.top_chunks(name)) {
                    sum += device_bytes(c);
                }
                return sum;
            }
            return device_bytes(*layer < 0 ? w.top(name) : w.at(*layer, name));
        };
        const bool split = t.name.ends_with(".hc_attn_fn") || t.name.ends_with(".hc_ffn_fn");
        // alignment includes ds's padding of N (the router, the head)
        const std::size_t bytes = split ? get(rest + ".hi") + get(rest + ".lo") : get(rest);
        out.pack += t.bytes.size;
        out.alignment += bytes - t.bytes.size;
    }
    return out;
}

std::size_t kv_alignment(ttiom::dense::LayerStack& stack) {
    const ttiom::dense::KvState& kv = testing::buffers(stack, 32).kv;
    const std::size_t banks = stack.device().allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
    std::size_t sum = 0;
    const auto add = [&](const ttnn::Tensor& t) {
        sum += (t.buffer()->aligned_size_per_bank() * banks) - (t.logical_shape().volume() * t.element_size());
    };
    for (const ttnn::Tensor& t : kv.kv_group) {
        add(t);
    }
    for (const auto& [source, t] : kv.index_keys) {
        add(t);
    }
    for (const auto& [source, t] : kv.compressor_state) {
        add(t);
    }
    return sum;
}

void check_open(Blocks& b, double seconds) {
    {
        const ttiom::ModelDir dir = ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_MODEL_DIR"));
        const WeightBytes w = weight_bytes(b.stack, dir.device_pack());
        const std::size_t report = testing::memory_report(b.stack).weights;
        std::clog << std::format(
            "STACK weights: Pack {} B + alignment {} B = {} B; MemoryReport {} B\n",
            w.pack,
            w.alignment,
            w.pack + w.alignment,
            report);
        CHECK(report <= w.pack + w.alignment);
        std::clog << std::format(
            "STACK kv: MemoryReport {} B, KV tensors' DRAM alignment {} B\n",
            testing::memory_report(b.stack).kv,
            kv_alignment(b.stack));
    }
    const ttiom::dense::TraceStats& stats = testing::trace_stats(b.stack);
    std::clog << "STACK open: " << seconds << " s\n";
    stats.print(std::clog);
    const std::size_t region = ttiom::dense::DeviceConfig{}.trace_region_bytes;
    std::clog << std::format(
        "STACK trace: total {} B ({:.1f} MiB), 1.5 x total {:.1f} MiB, region {} B\n",
        stats.total_bytes,
        static_cast<double>(stats.total_bytes) / (1 << 20),
        1.5 * static_cast<double>(stats.total_bytes) / (1 << 20),
        stats.region_bytes);
    CHECK(stats.bytes.size() == 81);
    CHECK(stats.region_bytes == region);
    CHECK(stats.total_bytes <= region);
    const ttiom::dense::Weights& w = testing::weights(b.stack);
    for (int L = 0; L < kLayers; ++L) {
        CAPTURE(L);
        CHECK(w.has_layer(L));
    }
}

void Acc::add(std::span<const float> a, std::span<const float> golden, std::int64_t r) {
    if (a.size() != golden.size()) {
        throw std::invalid_argument(std::format("Acc: {} values against {} golden", a.size(), golden.size()));
    }
    rows += r;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], g = golden[i];
        if (!std::isfinite(x) || !std::isfinite(g)) {
            // TESTKIT's finite_diff rule: equal infinities, or NaN against any NaN.
            const bool equal = a[i] == golden[i] || (std::isnan(a[i]) && std::isnan(golden[i]));
            nonfinite_differ += equal ? 0 : 1;
            continue;
        }
        const double d = x - g;
        d2 += d * d;
        g2 += g * g;
        max_abs = std::max(max_abs, std::abs(d));
        sa += x;
        sg += g;
        saa += x * x;
        sgg += g * g;
        sag += x * g;
        ++n;
    }
}

Metrics Acc::metrics() const {
    Metrics m{};
    m.rel_l2 = g2 == 0 ? (d2 == 0 ? 0.0 : std::numeric_limits<double>::infinity()) : std::sqrt(d2 / g2);
    m.max_abs = max_abs;
    // One-pass PCC (TESTKIT's pcc_of takes two): less precise for large means, and only printed, never bounded.
    const double N = static_cast<double>(n);
    const double va = saa - (sa * sa / N), vg = sgg - (sg * sg / N);
    m.pcc = n == 0 || va <= 0 || vg <= 0 ? (d2 == 0 ? 1.0 : 0.0) : (sag - (sa * sg / N)) / std::sqrt(va * vg);
    m.nonfinite_equal = nonfinite_differ == 0;
    return m;
}

namespace {

// The per-layer sublayer points STACK prints (no bound: the parts bound them), the golden value of each by rows.
constexpr std::array<const char*, 4> kSublayers{"attn.out", "ffn.x", "shared.out", "attn.stream"};

HostTensor<float> golden_rows(const Golden& g, int layer, std::string_view point, std::int64_t first, std::int64_t n) {
    return point == "attn.stream" ? g.post_attn_streams(layer, first, n) : g.rows(layer, point, first, n);
}

struct BucketKey {
    std::size_t schedule;
    Shape shape;
    bool decode;
    auto operator<=>(const BucketKey&) const = default;
};

struct LayerBucket {
    Acc out;
    std::array<Acc, kSublayers.size()> sub;
    std::int64_t pick_rows = 0, picks_equal = 0;
};

}  // namespace

void check_per_layer(
    Blocks& b,
    const Golden& g,
    const std::string& ref_set,
    int layer,
    std::span<const Schedule> schedules,
    const PerLayerOptions& options) {
    const std::optional<RefReport> ref = RefReport::open(ref_set, "per-layer");
    const std::vector<float> bias = testing::weights(b.stack).at(layer, "ffn.gate.bias").to_vector<float>();
    REQUIRE(bias.size() == std::size_t{kExperts});
    std::vector<ProbeKey> keys{{layer, "out"}, {layer, "router.scores"}};
    for (const char* p : kSublayers) {
        keys.push_back({layer, p});
    }
    for (const std::string& p : options.points) {
        keys.push_back({layer, p});
    }
    std::map<BucketKey, LayerBucket> buckets;
    for (std::size_t si = 0; si < schedules.size(); ++si) {
        const Schedule& schedule = schedules[si];
        // The step's host picks at L, from on_route, read in the router.scores probe's sink call.
        std::vector<std::int64_t> picks;
        std::int64_t picks_from = -1;
        b.moe.on_route([&](const ttiom::dense::MoeInput& in) {
            if (in.layer == layer) {
                picks.assign(in.picks.begin(), in.picks.end());
                picks_from = in.step.start_pos;
            }
        });
        PerLayer driver(b.stack, b.ref_moe, b.ref_engram, g, layer);
        driver.force_topk(options.force_topk);
        if (options.before_step) {
            driver.before_step(options.before_step);
        }
        driver.run(schedule, keys, [&](const ProbeKey& k, const Probe& p) {
            // The compared rows of the probe: [i0, n) of its positions (in run order, contiguous).
            std::size_t i0 = 0;
            while (i0 < p.positions.size() && p.positions[i0] < schedule.compare_from) {
                ++i0;
            }
            if (i0 == p.positions.size()) {
                return;
            }
            const std::int64_t first = p.positions[i0];
            const auto n = static_cast<std::int64_t>(p.positions.size() - i0);
            const bool is_out = k.point == "out", is_scores = k.point == "router.scores";
            const auto sub = std::find(kSublayers.begin(), kSublayers.end(), std::string_view(k.point));
            if (!is_out && !is_scores && sub == kSublayers.end()) {
                Probe tail{
                    .positions = {p.positions.begin() + static_cast<std::ptrdiff_t>(i0), p.positions.end()},
                    .values = {},
                    .indices = {}};
                if (!p.values.data.empty()) {
                    tail.values = {
                        {n, p.values.row_size()},
                        {p.values.data.begin() + static_cast<std::ptrdiff_t>(i0 * p.values.row_size()),
                         p.values.data.end()}};
                }
                if (!p.indices.data.empty()) {
                    tail.indices = {
                        {n, p.indices.row_size()},
                        {p.indices.data.begin() + static_cast<std::ptrdiff_t>(i0 * p.indices.row_size()),
                         p.indices.data.end()}};
                }
                options.extra(k, tail);
                return;
            }
            const std::size_t width = static_cast<std::size_t>(p.values.row_size());
            if (is_scores) {
                REQUIRE(picks_from == p.positions.front());
                REQUIRE(picks.size() == p.positions.size() * kPicks);
                const HostTensor<std::int64_t> want = g.index_rows(layer, "router.picks", first, n);
                HostTensor<std::int64_t> got{
                    {n, kPicks}, {picks.begin() + static_cast<std::ptrdiff_t>(i0 * kPicks), picks.end()}};
                HostTensor<float> biased{{n, kExperts}, {}};
                biased.data.reserve(static_cast<std::size_t>(n) * kExperts);
                for (std::int64_t r = 0; r < n; ++r) {
                    const auto s = p.values.row(static_cast<std::int64_t>(i0) + r);
                    for (int e = 0; e < kExperts; ++e) {
                        biased.data.push_back(s[static_cast<std::size_t>(e)] + bias[static_cast<std::size_t>(e)]);
                    }
                }
                const std::vector<bool> equal = topk_sets_equal_modulo_ties(want, got, biased, 0);
                for (std::int64_t r = 0; r < n; ++r) {
                    const std::int64_t pos = first + r;
                    LayerBucket& bk = buckets[{si, schedule.shape_at(pos), pos >= g.n_tokens()}];
                    ++bk.pick_rows;
                    bk.picks_equal += equal[static_cast<std::size_t>(r)] ? 1 : 0;
                }
                return;
            }
            const HostTensor<float> want = golden_rows(g, layer, k.point, first, n);
            REQUIRE(want.row_size() == static_cast<std::int64_t>(width));
            for (std::int64_t r = 0; r < n; ++r) {
                const std::int64_t pos = first + r;
                LayerBucket& bk = buckets[{si, schedule.shape_at(pos), pos >= g.n_tokens()}];
                Acc& acc = is_out ? bk.out : bk.sub[static_cast<std::size_t>(sub - kSublayers.begin())];
                acc.add(rows_of(p.values.data, width, i0 + static_cast<std::size_t>(r)), want.row(r));
            }
        });
        b.moe.on_route(nullptr);
    }
    double worst = 0;
    for (const auto& [key, bk] : buckets) {
        worst = std::max(worst, bk.out.metrics().rel_l2);
        const std::string what = std::format(
            "{} L{} schedule {} {} {}", g.set(), layer, key.schedule, shape_name(key.shape), phase_name(key.decode));
        CAPTURE(what);
        const Metrics m = bk.out.metrics();
        std::optional<RefPoint> ref_out;
        if (ref) {
            ref_out = key.decode ? ref->decode_max(layer, "out") : ref->point(std::nullopt, layer, "out");
        }
        std::clog << report_line(what + std::format(" out ({} rows)", bk.out.rows), m, ref_out) << "\n";
        std::string subs;
        for (std::size_t i = 0; i < kSublayers.size(); ++i) {
            subs += std::format(" {} {:.3e}", kSublayers[i], bk.sub[i].metrics().rel_l2);
        }
        std::clog << what << " rel_l2:" << subs
                  << std::format(
                         ", router.picks equal modulo ties {} of {} ({:.4f})",
                         bk.picks_equal,
                         bk.pick_rows,
                         bk.pick_rows == 0 ? 1.0
                                           : static_cast<double>(bk.picks_equal) / static_cast<double>(bk.pick_rows))
                  << "\n";
        if (options.check_out) {
            CHECK_MESSAGE(m.rel_l2 <= kOutBound, what, " out rel_l2 ", m.rel_l2);
            CHECK(m.nonfinite_equal);
        }
    }
    std::clog << std::format("{} L{} out: worst rel_l2 {:.3e} (bound {:.1e})\n", g.set(), layer, worst, kOutBound);
}

namespace {

struct LogitsAcc {
    double kl = 0;
    std::int64_t rows = 0, agree = 0;
    double mean_kl() const { return rows == 0 ? 0 : kl / static_cast<double>(rows); }
    double top1() const { return rows == 0 ? 1 : static_cast<double>(agree) / static_cast<double>(rows); }
    void add(const LogitsAcc& o) {
        kl += o.kl;
        rows += o.rows;
        agree += o.agree;
    }
};

}  // namespace

void check_forced(
    Blocks& b,
    const Golden& g,
    const std::string& ref_set,
    std::span<const Schedule> schedules,
    std::span<const int> out_layers,
    int step_rows) {
    const std::optional<RefReport> ref = RefReport::open(ref_set, "forced");
    const std::string rows = step_rows > 0 ? std::format(" (steps of up to {} rows)", step_rows) : "";
    std::vector<ProbeKey> keys{{kTop, "final.x"}};
    for (const int L : out_layers) {
        keys.push_back({L, "out"});
    }
    std::array<LogitsAcc, 2> pooled{};  // by phase
    for (std::size_t si = 0; si < schedules.size(); ++si) {
        const Schedule& schedule = schedules[si];
        std::array<LogitsAcc, 2> logits{};
        std::array<Acc, 2> final_x{};
        std::map<std::pair<int, bool>, Acc> out;
        Forced driver(b.stack, b.ref_moe, b.ref_engram, g, step_rows);
        driver.run(
            schedule,
            keys,
            [&](const ProbeKey& k, const Probe& p) {
                // final.x holds the step's rows up to 32, else its last row only (the head's row 0); in a Prefill
                // Sweep layer 39's `out` holds only the last chunk's rows (the others' reach no output, § 3.2).
                const std::size_t width = k.point == "final.x" ? kDim
                                          : k.point == "out"   ? static_cast<std::size_t>(kHc) * kDim
                                                               : static_cast<std::size_t>(p.values.row_size());
                const std::size_t n = p.values.data.size() / width;
                REQUIRE(n <= p.positions.size());
                const std::size_t skip = p.positions.size() - n;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::int64_t pos = p.positions[skip + i];
                    if (pos < schedule.compare_from || !g.holds(k.layer, k.point, pos, 1)) {
                        continue;
                    }
                    const bool decode = pos >= g.n_tokens();
                    Acc& acc = k.point == "final.x" ? final_x[decode ? 1 : 0] : out[{k.layer, decode}];
                    acc.add(rows_of(p.values.data, width, i), g.rows(k.layer, k.point, pos, 1).data);
                }
            },
            [&](std::span<const std::int64_t> positions, std::span<const float> got) {
                for (std::size_t i = 0; i < positions.size(); ++i) {
                    const std::int64_t pos = positions[i];
                    if (pos < schedule.compare_from || !g.holds(kTop, "logits", pos, 1)) {
                        continue;
                    }
                    const HostTensor<float> want = g.rows(kTop, "logits", pos, 1);
                    const auto row = rows_of(got, kVocab, i);
                    LogitsAcc& acc = logits[pos >= g.n_tokens() ? 1 : 0];
                    acc.kl += kl_full_vocab(want.data, row, kVocab).at(0);
                    acc.agree += argmax(want.data) == argmax(row) ? 1 : 0;
                    ++acc.rows;
                }
            });
        for (const bool decode : {false, true}) {
            const std::size_t ph = decode ? 1 : 0;
            if (logits[ph].rows == 0) {
                continue;
            }
            const std::string what = std::format("{} forced{} schedule {} {}", g.set(), rows, si, phase_name(decode));
            std::clog << std::format(
                "{} logits: rows {}, mean KL {:.4e}, top-1 {:.4f}\n",
                what,
                logits[ph].rows,
                logits[ph].mean_kl(),
                logits[ph].top1());
            if (final_x[ph].rows > 0) {
                std::clog << what << " final.x: " << metrics_line(final_x[ph].metrics()) << "\n";
            }
            std::string per_layer;
            for (const auto& [key, acc] : out) {
                if (key.second == decode) {
                    per_layer += std::format(" L{} {:.3e}", key.first, acc.metrics().rel_l2);
                }
            }
            if (!per_layer.empty()) {
                std::clog << what << " out rel_l2:" << per_layer << "\n";
            }
            pooled[ph].add(logits[ph]);
        }
    }
    for (const bool decode : {false, true}) {
        const LogitsAcc& acc = pooled[decode ? 1 : 0];
        if (acc.rows == 0) {
            continue;
        }
        const std::optional<RefLogits> r = ref ? ref->logits(decode) : std::nullopt;
        const double kl_bound = std::max(kKlFloor, 2 * (r ? r->mean_kl : 0.0));
        const double top1_bound = std::min(kTop1Ceiling, 1 - (2 * (1 - (r ? r->top1 : 1.0))));
        const std::string what = std::format("{} forced{} {}", g.set(), rows, phase_name(decode));
        CAPTURE(what);
        std::clog << std::format(
            "{}: rows {}, mean KL {:.4e} (bound {:.4e}), top-1 {:.4f} (bound {:.4f})",
            what,
            acc.rows,
            acc.mean_kl(),
            kl_bound,
            acc.top1(),
            top1_bound);
        if (r) {
            std::clog << std::format(" | REF {} mean KL {:.4e}, top-1 {:.4f}", ref_set, r->mean_kl, r->top1);
        } else {
            std::clog << " | REF —";
        }
        std::clog << "\n";
        CHECK_MESSAGE(acc.mean_kl() <= kl_bound, what, " mean KL ", acc.mean_kl());
        CHECK_MESSAGE(acc.top1() >= top1_bound, what, " top-1 ", acc.top1());
    }
}

std::vector<Step> sequence(std::span<const std::int32_t> tokens, std::int64_t chunk, int prefill, int decode) {
    std::vector<Step> steps;
    std::int64_t at = 0;
    const auto add = [&](Mode mode, std::int64_t rows, Logits logits) {
        if (at + rows > static_cast<std::int64_t>(tokens.size())) {
            throw std::out_of_range(std::format("sequence: positions up to {} of {} tokens", at + rows, tokens.size()));
        }
        steps.push_back(Step{
            .mode = mode,
            .tokens = tokens.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(rows)),
            .start_pos = at,
            .logits = logits});
        at += rows;
    };
    if (chunk > 0) {
        add(Mode::Prefill, chunk, Logits::Last);
    }
    if (prefill > 0) {
        add(Mode::Prefill, prefill, Logits::Last);
    }
    add(Mode::Score, 16, Logits::All);
    for (int i = 0; i < decode; ++i) {
        add(Mode::Decode, 1, Logits::Last);
    }
    return steps;
}

void check_replay_equals_eager(Blocks& b, const Golden& g, std::span<const Step> steps) {
    b.ref_moe.use(g);
    b.ref_engram.use(g);
    expect_replay_equals_eager(b.stack, steps, [&] {
        const std::int32_t id = b.stack.sample({.temperature = 0.0f});
        std::vector<std::byte> greedy(sizeof id);
        std::memcpy(greedy.data(), &id, sizeof id);
        return Snapshot{
            {"greedy", std::move(greedy)}, {"argmax_out", raw_bytes(testing::buffers(b.stack, 32).get("argmax_out"))}};
    });
}

void check_allocation(Blocks& b, const Golden& g, std::span<const Step> steps) {
    b.ref_moe.use(g);
    b.ref_engram.use(g);
    ttnn::MeshDevice& device = b.stack.device();
    const auto run = [&](const Step& step) {
        b.stack.run(step);
        b.stack.logits();
        b.stack.sample({.temperature = 0.0f});
        b.stack.sample({.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1});
    };
    for (const Step& step : steps) {
        run(step);
    }
    for (const Step& step : steps) {
        const bool chunk = step.tokens.size() > 32;
        const std::string name = std::format(
            "{} [{}, {})",
            chunk                       ? "chunk"
            : step.mode == Mode::Score  ? "score window"
            : step.mode == Mode::Decode ? "decode"
                                        : "prefill",
            step.start_pos,
            step.start_pos + static_cast<std::int64_t>(step.tokens.size()));
        CAPTURE(name);
        GraphPeak peak{};
        const auto [before, after] =
            allocation_around(device, [&] { peak = graph_peak(device, [&] { run(step); }); }, name);
        std::clog << "graph peak, " << name << ": " << peak.buffer_allocations << " buffer allocations, dram peak "
                  << peak.dram_peak_bytes << " B, dram allocated " << peak.dram_allocated_bytes << " B, l1 peak "
                  << peak.l1_peak_bytes << " B\n";
        CHECK(after.dram == before.dram);
        CHECK(after.l1 == before.l1);
        if (chunk) {
            CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
        } else {
            CHECK(peak.buffer_allocations == 0);
        }
    }
}

namespace {

// (r * 37 + c) % 2001 - 1000: finite, |v| <= 1e3.
float junk_value(std::size_t r, std::size_t c) { return static_cast<float>(((r * 37 + c) % 2001) - 1000); }

// Rows [valid, R) of the hook's junk := the pattern, rows below 0; written and finished.
void write_junk(ttnn::Tensor& junk, std::size_t valid) {
    const std::size_t R = junk.logical_shape()[-2], W = junk.logical_shape()[-1];
    std::vector<float> host(R * W, 0.0f), keep;
    for (std::size_t r = valid; r < R; ++r) {
        for (std::size_t c = 0; c < W; ++c) {
            host[(r * W) + c] = junk_value(r, c);
        }
    }
    HostRows rows{.tensor = junk};
    write_rows(rows, keep, std::move(host));
    tt::tt_metal::distributed::Finish(junk.device()->mesh_command_queue(0));
}

// Writes bf16 `rows` [first, R) of a ROW_MAJOR bf16 [1,1,R,W] tensor: the pattern, or zeros; finished.
void write_staging(ttnn::Tensor& t, std::size_t first, bool junk) {
    const std::size_t R = t.logical_shape()[-2], W = t.logical_shape()[-1];
    if (first >= R) {
        return;
    }
    std::vector<bfloat16> host((R - first) * W, bfloat16(0.0f));
    if (junk) {
        for (std::size_t r = first; r < R; ++r) {
            for (std::size_t c = 0; c < W; ++c) {
                host[((r - first) * W) + c] = bfloat16(junk_value(r, c));
            }
        }
    }
    auto& queue = t.device()->mesh_command_queue(0);
    ttnn::copy_to_device(
        queue,
        reinterpret_cast<const std::byte*>(host.data()),
        t,
        tt::tt_metal::BufferRegion(first * W * sizeof(bfloat16), host.size() * sizeof(bfloat16)));
    tt::tt_metal::distributed::Finish(queue);
}

// The eager mode of both passes: in the junk pass, the embedding staging's padding rows get the pattern at its point
// (after the step's rows are written, before segment A_0 tilizes it).
class StagingJunk : public EagerMode {
public:
    bool junk = false;
    void at_point(
        std::string_view name, int layer, ttnn::Tensor& t, int rows, const ttiom::dense::PointMap* map) override {
        if (junk && name == "embed") {
            write_staging(t, static_cast<std::size_t>(rows), true);
        }
        EagerMode::at_point(name, layer, t, rows, map);
    }
};

using State = std::vector<std::pair<std::string, std::vector<std::byte>>>;

// Rows [first, first + n) of a ROW_MAJOR [1,1,rows,W] tensor, raw, on CQ0.
std::vector<std::byte> raw_rows(const ttnn::Tensor& t, std::int64_t first, std::int64_t n) {
    const std::size_t row = static_cast<std::size_t>(t.logical_shape()[-1]) * t.element_size();
    n = std::min<std::int64_t>(n, t.logical_shape()[-2] - first);
    std::vector<std::byte> bytes(static_cast<std::size_t>(n) * row);
    ttnn::copy_to_host(
        t.device()->mesh_command_queue(0),
        t,
        bytes.data(),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row, bytes.size()));
    return bytes;
}

// The state a run to `end` can write: each KV Group's rings and its compressed rows [0, ceil(end / ratio)), the
// index keys' rows as many, the whole compressor state; read as slices, not the 131,072-position tensors.
State read_state(ttiom::dense::LayerStack& stack, std::int64_t end) {
    ttiom::dense::KvState& kv = testing::buffers(stack, 32).kv;
    const ttiom::dense::LayerTable& table = testing::layer_table(stack);
    State out;
    for (std::size_t g = 0; g < kv.kv_group.size(); ++g) {
        const ttiom::dense::KvGroup& group = table.groups()[g];
        const std::int64_t rings = static_cast<std::int64_t>(group.layers.size()) * table.ring_slots();
        out.emplace_back("kv_group " + std::to_string(g) + " rings", raw_rows(kv.kv_group[g], 0, rings));
        if (group.ratio > 0) {
            out.emplace_back(
                "kv_group " + std::to_string(g) + " compressed",
                raw_rows(kv.kv_group[g], group.compressed_base, (end + group.ratio - 1) / group.ratio));
        }
    }
    for (const auto& [source, t] : kv.index_keys) {
        const int ratio = table[source].compress_ratio;
        out.emplace_back("index_keys " + std::to_string(source), raw_rows(t, 0, (end + ratio - 1) / ratio));
    }
    for (const auto& [source, t] : kv.compressor_state) {
        out.emplace_back("compressor_state " + std::to_string(source), raw_bytes(t));
    }
    return out;
}

// Zeros every embedding staging row of both shapes, the state open leaves (write_e0 zeroes only rows it wrote).
class ZeroStagingAfter {
public:
    explicit ZeroStagingAfter(Blocks& b) : b_(b) {}
    // Never throws: a failure here, while a REQUIRE unwinds, would terminate and hide the first error.
    ~ZeroStagingAfter() {
        try {
            for (const int R : {32, b_.ref_moe.chunk_tokens()}) {
                write_staging(testing::buffers(b_.stack, R).embed_rows, 0, false);
            }
        } catch (const std::exception& e) {
            std::clog << "ZeroStagingAfter: zeroing the embedding staging failed: " << e.what() << "\n";
        }
    }
    ZeroStagingAfter(const ZeroStagingAfter&) = delete;
    ZeroStagingAfter& operator=(const ZeroStagingAfter&) = delete;

private:
    Blocks& b_;
};

}  // namespace

void check_hooks_and_padding(Blocks& b, const Golden& g, std::span<const Step> steps) {
    b.ref_moe.use(g);
    b.ref_engram.use(g);
    REQUIRE(!steps.empty());
    REQUIRE(steps.front().start_pos == 0);
    const ZeroStagingAfter zero(b);
    struct Pass {
        std::vector<std::vector<float>> logits;
        State state;
    };
    std::array<Pass, 2> passes;
    for (const bool junk : {false, true}) {
        Pass& pass = passes[junk ? 1 : 0];
        StagingJunk mode;
        mode.junk = junk;
        b.stack.reset();
        Eager eager(b.stack, mode);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            const Step& step = steps[i];
            const auto rows = step.tokens.size();
            const int R = rows > 32 ? b.ref_moe.chunk_tokens() : 32;
            if (junk) {
                write_junk(b.moe.junk(R), rows);
                write_junk(b.engram.junk(R), rows);
            }
            b.log.calls.clear();
            b.stack.run(step);
            if (!junk) {
                CAPTURE(i);
                CAPTURE(step.start_pos);
                expect_calls(b.log.calls, expected_calls(step, R, true, true));
            }
            const auto l = b.stack.logits();
            pass.logits.emplace_back(l.begin(), l.end());
        }
        const Step& last = steps.back();
        pass.state = read_state(b.stack, last.start_pos + (last.tokens.size() > 32 ? b.ref_moe.chunk_tokens() : 32));
        b.moe.clear();
        b.engram.clear();
    }
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        const auto& a = passes[0].logits[i];
        const auto& j = passes[1].logits[i];
        REQUIRE(a.size() == j.size());
        CHECK_MESSAGE(std::memcmp(a.data(), j.data(), a.size() * sizeof(float)) == 0, "logits differ with junk");
    }
    REQUIRE(passes[0].state.size() == passes[1].state.size());
    for (std::size_t i = 0; i < passes[0].state.size(); ++i) {
        const auto& [name, a] = passes[0].state[i];
        CAPTURE(name);
        CHECK_MESSAGE(a == passes[1].state[i].second, name, " differs with junk");
    }
    std::clog << "hooks and padding: " << steps.size() << " steps, " << passes[0].state.size()
              << " state tensors compared\n";
}

}  // namespace ttiom::test::dense
