// SPDX-License-Identifier: Apache-2.0

#include "block_checks.hpp"

#include <doctest/doctest.h>

#include <array>
#include <cstring>
#include <format>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

#include "alloc_check.hpp"
#include "dense/testing.hpp"
#include "replay_check.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;
using ttiom::dense::Mode;
using ttiom::dense::Step;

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

std::vector<ReplayMismatch> replay_run(Blocks& b) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    const Golden& g = b.s2;
    const std::vector<Step> steps{
        golden_step(g, Mode::Prefill, 0, 20),
        golden_step(g, Mode::Decode, 20, 1),
        golden_step(g, Mode::Decode, 21, 1),
        golden_step(g, Mode::Decode, 22, 1),
        golden_step(g, Mode::Decode, 23, 1),
        golden_step(g, Mode::Score, 24, 16)};
    // FFN: the host picks and weights of each real layer's last route.
    std::map<int, std::pair<std::vector<std::int32_t>, std::vector<float>>> routes;
    b.moe.on_route([&](const ttiom::dense::MoeInput& in) {
        auto& [picks, weights] = routes[in.layer];
        picks.assign(in.picks.begin(), in.picks.end());
        weights.assign(in.weights.begin(), in.weights.end());
    });
    std::vector<ReplayMismatch> out = replay_mismatches(b.stack, steps, [&] {
        ttiom::dense::Buffers& buffers = testing::buffers(b.stack, 32);
        Snapshot snap;
        for (const char* name :
             {"attn_mix_pre", "attn_mix_post", "attn_mix_comb", "ffn_mix_post", "ffn_mix_comb", "pre_mix"}) {
            snap.emplace_back(std::string("hc ") + name, raw_bytes(buffers.get(name)));
        }
        snap.emplace_back("ffn shared_out", raw_bytes(buffers.get("shared_out")));
        for (const int L : b.layers) {
            const auto& [picks, weights] = routes.at(L);
            snap.emplace_back("ffn picks " + std::to_string(L), bytes_of(picks));
            snap.emplace_back("ffn weights " + std::to_string(L), bytes_of(weights));
        }
        return snap;
    });
    b.moe.on_route(nullptr);
    return out;
}

struct AllocStep {
    const char* name;
    AllocTotals before, after;
    GraphPeak peak;
};

std::vector<AllocStep> no_allocation_run(Blocks& b) {
    b.ref_moe.use(b.s2);
    b.ref_engram.use(b.s2);
    const Golden& g = b.s2;
    const std::array<Step, 3> steps{
        golden_step(g, Mode::Decode, 0, 1), golden_step(g, Mode::Score, 1, 16), golden_step(g, Mode::Prefill, 0, 200)};
    const std::array<const char*, 3> names{"decode", "score window", "200-row chunk"};
    ttnn::MeshDevice& device = b.stack.device();
    for (const Step& step : steps) {  // warm-up of each kind
        b.stack.run(step);
    }
    std::vector<AllocStep> out;
    for (std::size_t i = 0; i < steps.size(); ++i) {
        const auto [before, after] = allocation_around(device, [&] { b.stack.run(steps[i]); }, names[i]);
        out.push_back({.name = names[i], .before = before, .after = after, .peak = {}});
    }
    for (std::size_t i = 0; i < steps.size(); ++i) {
        AllocStep& s = out[i];
        s.peak = graph_peak(device, [&] { b.stack.run(steps[i]); });
        std::clog << "graph peak, " << s.name << ": " << s.peak.buffer_allocations << " buffer allocations, dram peak "
                  << s.peak.dram_peak_bytes << " B, dram allocated " << s.peak.dram_allocated_bytes << " B, l1 peak "
                  << s.peak.l1_peak_bytes << " B\n";
    }
    return out;
}

}  // namespace

void check_replay(Blocks& b, std::string_view part) {
    static std::optional<std::vector<ReplayMismatch>> run;
    if (!run) {
        run = replay_run(b);
    }
    const std::string own = std::format("extra {} ", part);
    for (const ReplayMismatch& m : *run) {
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
        if (i < 2) {
            CHECK(s.peak.buffer_allocations == 0);
        } else {
            CHECK(s.peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
        }
    }
}

}  // namespace ttiom::test::dense
