// SPDX-License-Identifier: Apache-2.0

// ATTN's default cases in dense_blocks (ATTN spec § Tests): the attention stage against golden s2 at a window-only
// and a compressed layer, replay = eager, the allocation check and padding invariance. Expected values come from
// the golden set (REF's points, docs/REFDATA.md § Model sets) and the Epic's bounds. The golden case at 1, replay
// and the allocation check read the runs every part shares (block_checks.hpp).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/graph/graph_consts.hpp>
#include <ttnn/graph/graph_processor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "dense/buffers.hpp"
#include "dense/eager_mode.hpp"
#include "dense/kv_state.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "fixture.hpp"
#include "replay_check.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::EagerMode;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

// Steps over s2's tokens from `start`, each (mode, rows), positions consecutive.
std::vector<Step> s2_steps(const Golden& g, std::int64_t start, const std::vector<std::pair<Mode, int>>& kinds) {
    std::vector<Step> steps;
    std::int64_t p = start;
    for (const auto& [mode, rows] : kinds) {
        steps.push_back(Step{
            .mode = mode,
            .tokens = std::span(g.tokens()).subspan(static_cast<std::size_t>(p), static_cast<std::size_t>(rows)),
            .start_pos = p,
            .logits = Logits::None});
        p += rows;
    }
    return steps;
}

// rows × width values, each finite and varying by row and column: ((r · a + c · b) mod m - m / 2) · scale.
std::vector<bfloat16> pattern(std::size_t rows, std::size_t width, int a, int b, int m, float scale) {
    std::vector<bfloat16> v(rows * width);
    const auto half = static_cast<std::int64_t>(m / 2);  // m is odd: the integer half, as documented
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            // Signed: (r · a + c · b) mod m is a std::size_t, and subtracting m / 2 from it would wrap.
            const auto k = static_cast<std::int64_t>(((r * a) + (c * b)) % m);
            v[(r * width) + c] = bfloat16(static_cast<float>(k - half) * scale);
        }
    }
    return v;
}

// At each real layer's attn.x, attn_in := the valid rows' fixed pattern, the padding rows zeros or a junk pattern of
// |v| <= 1e3; then EagerMode's probes as usual. The host tensor is built once per step shape and reused at each layer.
class PaddedInput : public EagerMode {
public:
    explicit PaddedInput(bool junk) : junk_(junk) {}

    void at_point(
        std::string_view name, int layer, ttnn::Tensor& t, int rows, const ttiom::dense::PointMap* map) override {
        if (name == "attn.x") {
            const auto& shape = t.logical_shape();
            const std::size_t R = shape[-2], W = shape[-1];
            auto it = host_.find({R, rows});
            if (it == host_.end()) {
                std::vector<bfloat16> v = junk_ ? pattern(R, W, 37, 1, 2001, 1.0f) : std::vector<bfloat16>(R * W, 0.0f);
                const std::vector<bfloat16> valid = pattern(static_cast<std::size_t>(rows), W, 13, 7, 23, 1.0f / 16);
                std::copy(valid.begin(), valid.end(), v.begin());
                it = host_.emplace(std::pair{R, rows}, ttnn::Tensor::from_vector(std::move(v), t.tensor_spec())).first;
            }
            ttnn::copy_to_device(it->second, t);
            tt::tt_metal::distributed::Finish(t.device()->mesh_command_queue(0));
        }
        EagerMode::at_point(name, layer, t, rows, map);
    }

private:
    bool junk_;
    std::map<std::pair<std::size_t, int>, ttnn::Tensor> host_;  // by (R, rows)
};

ttiom::test::dense::Snapshot kv_snapshot(ttiom::dense::LayerStack& stack) {
    ttiom::test::dense::Snapshot out;
    ttiom::dense::KvState& kv = testing::kv_state(stack);
    for (std::size_t g = 0; g < kv.kv_group.size(); ++g) {
        out.emplace_back("kv_group " + std::to_string(g), raw_bytes(kv.kv_group[g]));
    }
    for (const auto& [source, t] : kv.index_keys) {
        out.emplace_back("index_keys " + std::to_string(source), raw_bytes(t));
    }
    for (const auto& [source, t] : kv.compressor_state) {
        out.emplace_back("compressor_state " + std::to_string(source), raw_bytes(t));
    }
    return out;
}

// The device operations `run` launches (graph function_start names ending in "DeviceOperation"), in order; prints them.
std::vector<std::string> device_ops(ttnn::MeshDevice& device, const std::function<void()>& run) {
    namespace graph = ttnn::graph;
    nlohmann::json trace;
    {
        graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
        run();
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        trace = capture.end_graph_capture();
    }
    std::vector<std::string> ops;
    for (const auto& node : trace) {
        if (node.contains(graph::kNodeType) && node[graph::kNodeType] == graph::kNodeFunctionStart) {
            const std::string name = node[graph::kParams][graph::kName].get<std::string>();
            if (name.ends_with("DeviceOperation")) {
                ops.push_back(name);
            }
        }
    }
    for (const std::string& op : ops) {
        std::clog << "  " << op << "\n";
    }
    return ops;
}

}  // namespace

TEST_SUITE("attn") {
    // Reads golden_run at 1 (block_checks.hpp), with HC's and FFN's probes; it pays for the run, which HC: golden s2
    // at 1 reads too. ~2.2 s quiet (load 7.8-2.6, io full avg60 2.5-4.6), up to 11.2 s in a Quickcheck at load
    // 1.5-49.6 (io full avg60 8.67-3.56); no faster version keeps its coverage: the layer-1 golden run HC's case shares
    // (005-SSD-STREAMING/DEVICE-CASES-OVER-10S-AT-LOAD-50).
    TEST_CASE("ATTN: golden s2 at 1") {
        BlocksCase c;
        attn_golden::shared_golden_case(
            *c, c->s2, 1, {"attn.qr", "attn.q", "attn.kv", "attn.o", "attn.o_a", "attn.out"}, true, true);
    }

    // Pays for the layer-2 run COMPRESS: golden s2 at 2 reads too (attn_golden::shared_layer_run).
    TEST_CASE("ATTN: golden s2 at 2, compressed-layer RoPE") {
        BlocksCase c;
        const Golden& g = c->s2;
        const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
        const std::vector<Schedule> schedules = schedules_of(g.set());
        const attn_golden::LayerRun& run = attn_golden::shared_layer_run(*c, g, 2, attn_golden::kLayer2Points);
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            const attn_golden::LayerRun::PerSchedule& r = run.schedules[s];
            attn_golden::check_schedule(
                g, ref, 2, schedules[s], r.probes, r.ring, r.ring_first, {"attn.q", "attn.kv"}, false, false);
        }
    }

    // Replay and allocation: the runs every part's case of the same name shares (block_checks.hpp), with the
    // kAttentionBuffers in the replay run's extra.
    TEST_CASE("ATTN: replay equals eager") {
        BlocksCase c;
        check_replay(*c, "attn");
    }

    TEST_CASE("ATTN: no allocation") {
        BlocksCase c;
        check_no_allocation(*c);
    }

    TEST_CASE("ATTN: padding") {
        BlocksCase c;
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->ref_moe.only_layers(std::set<int>{});  // routed.out stays 0: the MoE hook injects nowhere
        const std::vector<Step> steps =
            s2_steps(c->s2, 0, {{Mode::Prefill, 41}, {Mode::Prefill, 20}, {Mode::Decode, 1}});
        struct Result {
            std::vector<std::map<std::pair<std::string, int>, std::vector<std::byte>>> points;  // by step
            Snapshot kv;
        };
        const auto run = [&](bool junk) {
            PaddedInput mode(junk);
            for (const int L : c->layers) {
                mode.probe("attn.out", L);
                mode.probe("attn.topk", L);
            }
            Result r;
            c->stack.reset();
            {
                const Eager eager(c->stack, mode);
                for (const Step& step : steps) {
                    c->stack.run(step);
                    auto& got = r.points.emplace_back();
                    for (const int L : c->layers) {
                        const auto out = mode.probed("attn.out", L);
                        const auto topk = mode.probed_indices("attn.topk", L);
                        got[{"attn.out", L}] = std::vector<std::byte>(
                            reinterpret_cast<const std::byte*>(out.data()),
                            reinterpret_cast<const std::byte*>(out.data() + out.size()));
                        got[{"attn.topk", L}] = std::vector<std::byte>(
                            reinterpret_cast<const std::byte*>(topk.data()),
                            reinterpret_cast<const std::byte*>(topk.data() + topk.size()));
                    }
                }
            }
            r.kv = kv_snapshot(c->stack);
            return r;
        };
        const Result zeros = run(false), junk = run(true);
        REQUIRE(zeros.points.size() == steps.size());
        for (std::size_t i = 0; i < steps.size(); ++i) {
            for (const auto& [key, bytes] : zeros.points[i]) {
                CAPTURE(i);
                CAPTURE(key.first);
                CAPTURE(key.second);
                CHECK(bytes == junk.points[i].at(key));
            }
        }
        REQUIRE(zeros.kv.size() == junk.kv.size());
        for (std::size_t j = 0; j < zeros.kv.size(); ++j) {
            CAPTURE(zeros.kv[j].first);
            CHECK(zeros.kv[j].second == junk.kv[j].second);
        }
    }

    // ROPE-SLICE-TRANSIENT: at R = 32 rope_scratch holds no buffer and attn::rope's slice is a transient (ttnn::slice
    // into a preallocated output adds a copy), one program fewer than the scratch path and the same bytes.
    TEST_CASE("ATTN: RoPE at R = 32 is 3 programs, equal to the scratch path") {
        BlocksCase c;
        namespace attn = ttiom::dense::attn;
        ttnn::MeshDevice& device = c->stack.device();
        constexpr std::uint32_t H = 64, R = 32, D = 512;
        std::mt19937 rng(7);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<bfloat16> x(std::size_t{H} * R * D), cos_v(std::size_t{R} * attn::kRopeDim), sin_v(cos_v.size());
        for (bfloat16& v : x) {
            v = bfloat16(normal(rng));
        }
        for (std::size_t i = 0; i < cos_v.size(); i += 2) {  // each pair's value twice, as rope_table
            const float a = 3.0f * normal(rng);
            cos_v[i] = cos_v[i + 1] = bfloat16(std::cos(a));
            sin_v[i] = sin_v[i + 1] = bfloat16(std::sin(a));
        }
        const auto tile = [&](std::vector<bfloat16> v, const ttnn::Shape& shape) {
            return attn::upload(device, std::move(v), shape, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
        };
        const ttnn::Shape table({1, 1, R, attn::kRopeDim});
        const ttnn::Tensor cos_t = tile(cos_v, table), sin_t = tile(sin_v, table);
        const ttnn::Tensor trans = tile(attn::trans_matrix(false), ttnn::Shape({1, 1, 32, 32}));
        const ttnn::Tensor a = tile(x, ttnn::Shape({1, H, R, D})), b = tile(x, ttnn::Shape({1, H, R, D}));
        const attn::RopeScratch with{
            .rot = tile(
                std::vector<bfloat16>(std::size_t{H} * R * attn::kRopeDim, bfloat16(0.0f)),
                ttnn::Shape({1, H, R, attn::kRopeDim}))};
        const attn::RopeScratch without = attn::rope_scratch(device, H, R);
        CHECK_FALSE(without.rot.has_value());
        std::clog << "rope with a scratch:\n";
        const std::vector<std::string> ops_a = device_ops(device, [&] { attn::rope(a, cos_t, sin_t, trans, with); });
        std::clog << "rope at R = 32:\n";
        const std::vector<std::string> ops_b = device_ops(device, [&] { attn::rope(b, cos_t, sin_t, trans, without); });
        CHECK(ops_a.size() == 4);
        CHECK(ops_b.size() == 3);
        CHECK(raw_bytes(b) == raw_bytes(a));
    }
}
