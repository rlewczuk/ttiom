// SPDX-License-Identifier: Apache-2.0

#include "block_checks.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "alloc_check.hpp"
#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "replay_check.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;
using ttiom::dense::EagerMode;
using ttiom::dense::Mode;
using ttiom::dense::Step;

// INDEXER's: the top-512 of the KV Groups 1-4 (sources 2, 8, 14, 20) and layer 20's candidates.
const std::vector<std::string> kAttentionBuffers{
    "attn.x8",
    "attn.qr_fp8",
    "attn.cos",
    "attn.sin",
    "attn.latent",
    "attn.topk512.1",
    "attn.topk512.2",
    "attn.topk512.3",
    "attn.topk512.4",
    "attn.candidates"};

const char* shape_name(Shape s) {
    switch (s) {
        case Shape::Chunk: return "Chunk";
        case Shape::Rows32: return "Rows32";
        case Shape::Score16: return "Score16";
        case Shape::Decode: return "Decode";
    }
    return "?";
}

std::vector<Schedule> schedules_of(const std::string& set) {
    for (const Run& run : dense_fast().runs) {
        if (run.set == set) {
            return run.schedules;
        }
    }
    throw std::invalid_argument("no dense-fast run on " + set);
}

std::map<Shape, Bucket> shape_buckets(const Schedule& schedule, const Probe& probe) {
    std::map<Shape, Bucket> out;
    for (std::size_t i = 0; i < probe.positions.size(); ++i) {
        const std::int64_t p = probe.positions[i];
        if (p < schedule.compare_from) {
            continue;
        }
        Bucket& b = out[schedule.shape_at(p)];
        b.positions.push_back(p);
        b.idx.push_back(i);
    }
    return out;
}

HostTensor<float> probe_rows(const Probe& probe, std::span<const std::size_t> idx) {
    HostTensor<float> out{{static_cast<std::int64_t>(idx.size()), probe.values.row_size()}, {}};
    for (const std::size_t i : idx) {
        const auto r = probe.values.row(static_cast<std::int64_t>(i));
        out.data.insert(out.data.end(), r.begin(), r.end());
    }
    return out;
}

Step golden_step(const Golden& g, Mode mode, std::int64_t start, std::size_t rows) {
    return Step{
        .mode = mode,
        .tokens = std::span(g.tokens()).subspan(static_cast<std::size_t>(start), rows),
        .start_pos = start,
        .logits = ttiom::dense::Logits::None};
}

ttnn::Tensor fp32_tile(std::vector<float> values, std::uint32_t rows, std::uint32_t width, ttnn::MeshDevice& device) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, rows, width}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(values), spec, &device);
}

namespace {

void watch(GoldenRun::Routes& routes, PaddingMoeHook& moe, int layer) {
    moe.on_route([&routes, layer](const ttiom::dense::MoeInput& in) {
        if (in.layer != layer) {
            return;
        }
        routes.steps.emplace_back(in.step.start_pos, in.rows);
        const auto xs = in.x_host();
        REQUIRE(in.picks.size() == static_cast<std::size_t>(in.rows) * in.k);
        REQUIRE(in.weights.size() == in.picks.size());
        REQUIRE(xs.size() == static_cast<std::size_t>(in.rows) * kDim);
        for (int r = 0; r < in.rows; ++r) {
            const std::int64_t p = in.step.start_pos + r;
            const auto at = static_cast<std::ptrdiff_t>(r) * in.k;
            routes.picks[p].assign(in.picks.begin() + at, in.picks.begin() + at + in.k);
            routes.weights[p].assign(in.weights.begin() + at, in.weights.begin() + at + in.k);
            std::vector<std::uint16_t>& row = routes.x[p];
            row.resize(kDim);
            std::memcpy(row.data(), xs.data() + (static_cast<std::size_t>(r) * kDim), kDim * sizeof(std::uint16_t));
        }
    });
}

bool same_schedules(std::span<const Schedule> a, std::span<const Schedule> b) {
    const auto same_segment = [](const Segment& x, const Segment& y) {
        return x.shape == y.shape && x.begin == y.begin && x.end == y.end;
    };
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [&](const Schedule& x, const Schedule& y) {
        return x.compare_from == y.compare_from &&
               std::equal(x.segments.begin(), x.segments.end(), y.segments.begin(), y.segments.end(), same_segment);
    });
}

// HC's probes (hc_checks.cpp's kPoints, out and in) and FFN's (ffn_checks.cpp's), and the points both override; and
// ATTN's (attn.cpp's golden case at 1), with the override of its input.
constexpr std::array<const char*, 14> kGoldenProbes{
    "attn.mix.pre",
    "attn.mix.post",
    "attn.mix.comb",
    "attn.x",
    "attn.stream",
    "ffn.mix.pre",
    "ffn.mix.post",
    "ffn.mix.comb",
    "ffn.x",
    "out",
    "in",
    "router.scores",
    "shared.out",
    "ffn.out"};
constexpr std::array<const char*, 3> kGoldenOverrides{"attn.out", "ffn.x", "ffn.out"};
constexpr std::array<const char*, 7> kAttnGoldenProbes{
    "attn.qr", "attn.q", "attn.kv", "attn.topk", "attn.o", "attn.o_a", "attn.out"};
constexpr const char* kAttnGoldenOverride = "attn.x";

}  // namespace

const GoldenRun& golden_run(Blocks& b, const Golden& g, int layer, std::span<const Schedule> schedules, bool attn) {
    struct Memo {
        std::string set;
        int layer = -1;
        std::vector<Schedule> schedules;
        bool attn = false;
        GoldenRun run;
    };
    static std::vector<Memo> memo;  // most recently used last
    constexpr std::size_t kEntries = 2;
    const auto hit = std::find_if(memo.begin(), memo.end(), [&](const Memo& m) {
        return m.set == g.set() && m.layer == layer && (m.attn || !attn) && same_schedules(m.schedules, schedules);
    });
    if (hit != memo.end()) {
        std::rotate(hit, hit + 1, memo.end());
        return memo.back().run;
    }
    if (memo.size() == kEntries) {
        memo.erase(memo.begin());  // the old run's probes are freed before the new one's are read
    }
    std::vector<ProbeKey> keys;
    keys.reserve(kGoldenProbes.size() + kAttnGoldenProbes.size());
    for (const char* point : kGoldenProbes) {
        keys.push_back({layer, point});
    }
    if (attn) {
        for (const char* point : kAttnGoldenProbes) {
            keys.push_back({layer, point});
        }
    }
    GoldenRun run;
    for (const Schedule& schedule : schedules) {
        GoldenRun::PerSchedule& out = run.schedules.emplace_back();
        watch(out.routes, b.moe, layer);
        PerLayer driver(b.stack, b.ref_moe, b.ref_engram, g, layer);
        for (const char* point : kGoldenOverrides) {
            driver.also_override(point);
        }
        if (attn) {
            driver.also_override(kAttnGoldenOverride);
        }
        out.probes = collect(driver, schedule, keys);
        b.moe.on_route(nullptr);
        const std::int64_t end = b.stack.position();
        out.ring_first = std::max<std::int64_t>(0, end - kWindow);
        out.ring = testing::read_state(b.stack, testing::State::window, layer, out.ring_first, end - out.ring_first);
    }
    memo.push_back(Memo{
        .set = g.set(),
        .layer = layer,
        .schedules = std::vector<Schedule>(schedules.begin(), schedules.end()),
        .attn = attn,
        .run = std::move(run)});
    return memo.back().run;
}

Timed::Timed(const char* what) : what_(what), start_(std::chrono::steady_clock::now()) {}

Timed::~Timed() {
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start_;
    std::clog << what_ << ": " << took.count() << " s\n";
}

namespace {

template <class T>
std::vector<std::byte> bytes_of(const std::vector<T>& v) {
    std::vector<std::byte> out(v.size() * sizeof(T));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

struct ReplayRun {
    std::vector<ReplayMismatch> mismatches;
    ReplayRecord record;
};

ReplayRun replay_run(Blocks& b) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    const Golden& g = b.s2;
    ReplayRun out;
    ReplayRecord& rec = out.record;
    rec.steps = {
        golden_step(g, Mode::Prefill, 0, 20),
        golden_step(g, Mode::Decode, 20, 1),
        golden_step(g, Mode::Decode, 21, 1),
        golden_step(g, Mode::Decode, 22, 1),
        golden_step(g, Mode::Decode, 23, 1),
        golden_step(g, Mode::Score, 24, 16)};
    for (Step& step : rec.steps) {
        step.logits = ttiom::dense::Logits::All;  // HEAD: logits() of every step compared too
    }
    // FFN: the host picks and weights of each real layer's last route; smoke: every route's (layer, rows).
    std::map<int, std::pair<std::vector<std::int32_t>, std::vector<float>>> routes;
    std::vector<std::pair<int, int>> seen;
    b.moe.on_route([&](const ttiom::dense::MoeInput& in) {
        auto& [picks, weights] = routes[in.layer];
        picks.assign(in.picks.begin(), in.picks.end());
        weights.assign(in.weights.begin(), in.weights.end());
        seen.emplace_back(in.layer, in.rows);
    });
    b.log.calls.clear();
    const auto after_step = [&](bool replay, std::size_t) {
        const std::size_t run = replay ? 1 : 0;
        rec.calls[run].push_back(std::exchange(b.log.calls, {}));
        rec.routes[run].push_back(std::exchange(seen, {}));
    };
    EagerMode empty;  // reads and writes nothing: the untraced run takes the eager path (BLOCKS-ENTRY's smoke)
    out.mismatches = replay_mismatches(
        b.stack,
        rec.steps,
        [&] {
            ttiom::dense::Buffers& buffers = testing::buffers(b.stack, 32);
            Snapshot snap;
            for (const char* name :
                 {"attn_mix_pre", "attn_mix_post", "attn_mix_comb", "ffn_mix_post", "ffn_mix_comb", "pre_mix"}) {
                snap.emplace_back(std::string("hc ") + name, raw_bytes(buffers.get(name)));
            }
            snap.emplace_back("ffn shared_out", raw_bytes(buffers.get("shared_out")));
            for (const char* name : {"logits_rm", "head_logits", "argmax_out"}) {
                snap.emplace_back(std::string("head ") + name, raw_bytes(buffers.get(name)));
            }
            for (const std::string& name : kAttentionBuffers) {
                snap.emplace_back("attn " + name, raw_bytes(buffers.get(name)));
            }
            for (const int L : b.layers) {
                const auto& [picks, weights] = routes.at(L);
                snap.emplace_back("ffn picks " + std::to_string(L), bytes_of(picks));
                snap.emplace_back("ffn weights " + std::to_string(L), bytes_of(weights));
            }
            return snap;
        },
        &empty,
        after_step);
    b.moe.on_route(nullptr);
    return out;
}

const ReplayRun& replay_once(Blocks& b) {
    static std::optional<ReplayRun> run;
    if (!run) {
        run = replay_run(b);
    }
    return *run;
}

struct AllocStep {
    const char* name;
    AllocTotals before, after;
    GraphPeak peak;
};

constexpr const char* kChunkStep = "200-row chunk";  // allocates transients within the reserve

std::vector<AllocStep> no_allocation_run(Blocks& b) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    const Golden& g = b.s2;
    std::array<Step, 4> steps{
        golden_step(g, Mode::Decode, 0, 1),
        golden_step(g, Mode::Score, 1, 16),
        golden_step(g, Mode::Prefill, 0, 32),
        golden_step(g, Mode::Prefill, 0, 200)};
    steps[0].logits = ttiom::dense::Logits::Last;
    steps[1].logits = ttiom::dense::Logits::All;
    steps[3].logits = ttiom::dense::Logits::Last;
    const std::array<const char*, 4> names{"decode", "score window", "32-row step, rows argmax", kChunkStep};
    ttnn::MeshDevice& device = b.stack.device();
    // HEAD: each run reads the logits and samples both ways (host buffers only); the 32-row step also samples a
    // 32-entry greedy list, which runs the rows argmax.
    std::vector<ttiom::dense::RowSample> greedy_rows;
    greedy_rows.reserve(32);
    for (int row = 0; row < 32; ++row) {
        greedy_rows.push_back({.row = row, .sampling = {.temperature = 0.0f}, .position = row});
    }
    const auto run = [&](const Step& step) {
        b.stack.run(step);
        b.stack.logits();
        b.stack.sample({.temperature = 0.0f});
        b.stack.sample({.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1});
        if (step.tokens.size() == 32) {
            b.stack.sample(greedy_rows);
        }
    };
    for (const Step& step : steps) {  // warm-up of each kind
        run(step);
    }
    // One measured run per kind: the totals around the graph capture (whose ops run for real).
    std::vector<AllocStep> out;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        GraphPeak peak{};
        const auto [before, after] =
            allocation_around(device, [&] { peak = graph_peak(device, [&] { run(steps[i]); }); }, names[i]);
        AllocStep& s = out.emplace_back(AllocStep{.name = names[i], .before = before, .after = after, .peak = peak});
        std::clog << "graph peak, " << s.name << ": " << s.peak.buffer_allocations << " buffer allocations, dram peak "
                  << s.peak.dram_peak_bytes << " B, dram allocated " << s.peak.dram_allocated_bytes << " B, l1 peak "
                  << s.peak.l1_peak_bytes << " B\n";
    }
    return out;
}

}  // namespace

const ReplayRecord& replay_record(Blocks& b) { return replay_once(b).record; }

void check_replay(Blocks& b, std::string_view part) {
    const std::string own = std::format("extra {} ", part);
    for (const ReplayMismatch& m : replay_once(b).mismatches) {
        if (m.name.starts_with("extra ") && !m.name.starts_with(own)) {
            continue;  // another part's buffer: its own case reports it
        }
        INFO(std::format("step {}, {}", m.step, m.name));
        FAIL_CHECK("replayed differs from eager at " << m.where);
    }
}

void check_no_allocation(Blocks& b) {
    static std::optional<std::vector<AllocStep>> run;
    if (!run) {
        run = no_allocation_run(b);
    }
    for (std::size_t i = 0; i < run->size(); ++i) {
        const AllocStep& s = (*run)[i];
        CAPTURE(s.name);
        CHECK(s.after.dram == s.before.dram);
        CHECK(s.after.l1 == s.before.l1);
        if (std::string_view(s.name) != kChunkStep) {
            CHECK(s.peak.buffer_allocations == 0);
        } else {
            CHECK(s.peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
        }
    }
}

}  // namespace ttiom::test::dense
