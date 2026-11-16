// SPDX-License-Identifier: Apache-2.0

// dense_stack_full: STACK's breadth (002-ENGINE/DENSE/STACK spec § Full entry) on the fixture's stack opened at all 40
// layers with Config{}: per-layer on s2 and c1 at dense-fast's 9 layers, forced at 40 layers on s2's three schedules,
// c1's replay, allocation, hooks and padding, and the M = 32 weight bandwidth. Expected values as in dense_stack.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>

#include "block_checks.hpp"
#include "dense/dram_sharded.hpp"
#include "dense/stages/compute_config.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "stack_cases.hpp"

using namespace ttiom::test::dense;
namespace testing = ttiom::dense::testing;
using ttiom::dense::Step;

namespace {

[[maybe_unused]] const bool configured = [] {
    configure_stack();
    return true;
}();

const char* dtype_name(ttnn::DataType d) {
    switch (d) {
        case ttnn::DataType::BFLOAT16: return "bf16";
        case ttnn::DataType::BFLOAT8_B: return "bfp8_b";
        case ttnn::DataType::BFLOAT4_B: return "bfp4_b";
        case ttnn::DataType::FLOAT32: return "fp32";
        default: return "other";
    }
}

}  // namespace

TEST_SUITE("stack") {
    TEST_CASE("STACK full: per-layer") {
        StackCase c;
        const Timed t("STACK full: per-layer");
        for (const Golden* g : {&c->s2, &c->c1}) {
            for (const int L : kFullLayers) {
                CAPTURE(g->set());
                CAPTURE(L);
                check_per_layer(*c, *g, g->set(), L, schedules_of(g->set()));
            }
        }
    }

    TEST_CASE("STACK full: forced") {
        StackCase c;
        const Timed t("STACK full: forced");
        check_forced(*c, c->s2, "s2", schedules_of("s2"), stack_layers());
    }

    // Chunk [0,1984), Score Window [1984,2000), 32 Decode steps [2000,2032).
    TEST_CASE("STACK full: c1 replay = eager") {
        StackCase c;
        const Timed t("STACK full: c1 replay = eager");
        check_replay_equals_eager(*c, c->c1, sequence(c->c1.tokens(), 1984, 0, 32));
    }

    // c1's 2,000-row chunk at R = 2,048, a Score Window [2000,2016) and a Decode step at 2016.
    TEST_CASE("STACK full: c1 allocation") {
        StackCase c;
        const Timed t("STACK full: c1 allocation");
        check_allocation(*c, c->c1, sequence(c->c1.tokens(), 2000, 0, 1));
    }

    // c1's 2,000-row chunk (the indexer's top-512 selection active), Prefill [2000,2015), Score Window [2015,2031),
    // Decode at 2031: within c1's 2,032 positions, which the Ref hooks inject from.
    TEST_CASE("STACK full: c1 hooks and padding") {
        StackCase c;
        const Timed t("STACK full: c1 hooks and padding");
        check_hooks_and_padding(*c, c->c1, sequence(c->c1.tokens(), 2000, 15, 1));
    }

    // Last in the file: its allocations come after the captures, so no replay of open's traces follows them (the
    // POST-CAPTURE-ALLOC hazard); the segment medians are taken first, before them.
    TEST_CASE("STACK full: bandwidth") {
        StackCase c;
        const Timed t("STACK full: bandwidth");
        ttnn::MeshDevice& device = c->stack.device();
        auto& queue = device.mesh_command_queue(0);
        namespace trace = ttnn::operations::trace;
        const ttnn::QueueId cq0{0};
        using clock = std::chrono::steady_clock;

        // Segment medians: each of open's 81 captures replayed alone after a Decode step, the best of 5.
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->stack.run(golden_step(c->s2, ttiom::dense::Mode::Decode, 0, 1));
        tt::tt_metal::distributed::Finish(queue);
        const auto& ids = testing::trace_ids(c->stack);
        REQUIRE(ids.size() == std::size_t{ttiom::dense::kSegments});
        std::vector<double> a, bseg;
        double h = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            double best = 1e9;
            for (int k = 0; k < 5; ++k) {
                const auto start = clock::now();
                trace::execute_trace(&device, ids[i], cq0, false);
                tt::tt_metal::distributed::Finish(queue);
                best = std::min(best, std::chrono::duration<double, std::milli>(clock::now() - start).count());
            }
            if (i + 1 == ids.size()) {
                h = best;
            } else {
                (i % 2 == 0 ? a : bseg).push_back(best);  // A_L at 2L, B_L at 2L + 1
            }
        }
        const auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::clog << std::format(
            "bandwidth: segment replay median A_L {:.3f} ms, B_L {:.3f} ms over 40 layers, H {:.3f} ms "
            "(ARCH § 3.8: A 1.0 ms, Shared Expert 0.21 ms, head 3.8 ms)\n",
            median(a),
            median(bseg),
            h);

        // Per weight matmul at R = 32, the stage's call: an eager warm-up, then a temporary trace of 100 calls,
        // timed around its replay, released.
        const ttiom::dense::Weights& w = testing::weights(c->stack);
        const std::size_t banks = device.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const auto lofi = ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::LoFi);
        const auto zeros = [&](const ttnn::Shape& shape, ttnn::DataType dtype) {
            return ttnn::zeros(shape, dtype, ttnn::Layout::TILE, std::ref(device), tt::tt_metal::MemoryConfig{});
        };
        const auto measure =
            [&](const std::string& what, const ttnn::Tensor& weight, const std::function<void()>& call) {
                call();
                tt::tt_metal::distributed::Finish(queue);
                const ttnn::MeshTraceId id = trace::begin_trace_capture(&device, cq0);
                for (int i = 0; i < 100; ++i) {
                    call();
                }
                trace::end_trace_capture(&device, id, cq0);
                trace::execute_trace(&device, id, cq0, false);  // warm
                tt::tt_metal::distributed::Finish(queue);
                const auto start = clock::now();
                trace::execute_trace(&device, id, cq0, false);
                tt::tt_metal::distributed::Finish(queue);
                const double s = std::chrono::duration<double>(clock::now() - start).count() / 100;
                trace::release_trace(&device, id);
                const std::size_t bytes = weight.buffer()->aligned_size_per_bank() * banks;
                std::clog << std::format(
                    "bandwidth: {:<34} {:>8} {:>11} B {:>8.1f} us {:>7.1f} GB/s\n",
                    what,
                    dtype_name(weight.dtype()),
                    bytes,
                    s * 1e6,
                    static_cast<double>(bytes) / s / 1e9);
            };
        const auto linear = [&](const std::string& what,
                                const ttnn::Tensor& weight,
                                const ttnn::ComputeKernelConfig& config,
                                std::optional<ttnn::DataType> out_dtype) {
            const auto& s = weight.logical_shape();
            const ttnn::Tensor x = zeros(ttnn::Shape({1, 1, 32, s[-2]}), ttnn::DataType::BFLOAT16);
            ttnn::Tensor out = zeros(ttnn::Shape({1, 1, 32, s[-1]}), out_dtype.value_or(ttnn::DataType::BFLOAT16));
            measure(what, weight, [&] {
                ttnn::linear(
                    x,
                    weight,
                    std::nullopt,
                    false,
                    false,
                    std::nullopt,
                    out_dtype,
                    std::nullopt,
                    std::nullopt,
                    config,
                    std::nullopt,
                    std::nullopt,
                    out);
            });
        };
        // A weight of ds's table, the stage's ds::Linear (the head: its chunks, x resharded once).
        const auto sharded = [&](const std::string& what,
                                 const char* name,
                                 std::span<const ttnn::Tensor> weights,
                                 tt::tt_metal::MathFidelity fidelity) {
            const ttiom::dense::ds::Linear lin =
                ttiom::dense::ds::Linear::of(device, name, weights.front(), 32, fidelity);
            const auto& s = weights.front().logical_shape();
            const ttnn::Tensor x = zeros(ttnn::Shape({1, 1, 32, s[-2]}), ttnn::DataType::BFLOAT16);
            std::vector<ttnn::Tensor> outs;
            outs.reserve(weights.size());
            for (std::size_t c = 0; c < weights.size(); ++c) {
                outs.push_back(zeros(ttnn::Shape({1, 1, 32, s[-1]}), ttiom::dense::ds::entry(name)->out));
            }
            measure(what, weights.front(), [&] { lin.run(x, weights, outs); });
        };
        const auto has = [&](int L, const char* name) {
            try {
                (void)w.at(L, name);
                return true;
            } catch (const std::out_of_range&) {
                return false;
            }
        };
        for (const int L : {2, 3}) {
            const std::string l = std::format("L{} ", L);
            for (const char* name : {"attn.wq_a.weight", "attn.wq_b.weight", "attn.wkv.weight", "attn.wo_b.weight"}) {
                sharded(l + name, name, std::span(&w.at(L, name), 1), tt::tt_metal::MathFidelity::LoFi);
            }
            {  // grouped wo_a: [1,8,32,4096] x [1,8,4096,1024]
                const ttnn::Tensor& wo_a = w.at(L, "attn.wo_a.weight");
                const auto& s = wo_a.logical_shape();
                const ttnn::Tensor view = ttnn::reshape(wo_a, ttnn::Shape({1, s[0], s[1], s[2]}));
                const ttnn::Tensor x = zeros(ttnn::Shape({1, s[0], 32, s[1]}), ttnn::DataType::BFLOAT16);
                ttnn::Tensor out = zeros(ttnn::Shape({1, s[0], 32, s[2]}), ttnn::DataType::BFLOAT16);
                const ttiom::dense::ds::BatchedLinear lin = ttiom::dense::ds::BatchedLinear::of(
                    device, "attn.wo_a.weight", view, 32, tt::tt_metal::MathFidelity::LoFi);
                measure(l + "attn.wo_a.weight (grouped)", wo_a, [&] { lin.run(x, view, out); });
            }
            if (has(L, "attn.indexer.wq_b.weight")) {
                linear(l + "attn.indexer.wq_b.weight", w.at(L, "attn.indexer.wq_b.weight"), lofi, std::nullopt);
            }
            for (const char* name :
                 {"ffn.gate.weight",
                  "ffn.shared_experts.w1.weight",
                  "ffn.shared_experts.w3.weight",
                  "ffn.shared_experts.w2.weight"}) {
                const auto fidelity = std::string_view(name) == "ffn.gate.weight" ? tt::tt_metal::MathFidelity::HiFi4
                                                                                  : tt::tt_metal::MathFidelity::LoFi;
                sharded(l + name, name, std::span(&w.at(L, name), 1), fidelity);
            }
        }
        sharded("head.weight (chunks)", "head.weight", w.top_chunks("head.weight"), tt::tt_metal::MathFidelity::HiFi4);
    }
}
