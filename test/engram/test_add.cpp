// SPDX-License-Identifier: Apache-2.0

// engram_device (ADD spec § Tests): EngramStage on the one shared stack of fixture.hpp, opened with layers {1, 14}:
// the device add at blocks 1 and 14 against golden s2, the allocation check, replay = eager at R = 32 and the
// padding rows.

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <set>
#include <span>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/graph/graph_consts.hpp>
#include <ttnn/graph/graph_processor.hpp>
#include <ttnn/graph/graph_trace_utils.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "add_checks.hpp"
#include "alloc_check.hpp"
#include "dense/buffers.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "engram/testing.hpp"
#include "fixture.hpp"
#include "replay_check.hpp"
#include "transients.hpp"
#include "ttiom/engram/engram.hpp"

using namespace ttiom::test::engram;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::Schedule;
using ttiom::test::dense::Shape;
namespace dense = ttiom::test::dense;

namespace {

// Decision 3: a Prefill chunk, a 16-row Score Window and Decode steps of s2, compared from 0.
const Schedule kMixed{{{Shape::Chunk, 0, 180}, {Shape::Score16, 180, 196}, {Shape::Decode, 196, 204}}, 0};

std::string step_name(const Step& step) {
    return std::format(
        "{} [{}, {})",
        step.tokens.size() > 32     ? "chunk"
        : step.mode == Mode::Score  ? "score window"
        : step.mode == Mode::Decode ? "decode"
                                    : "prefill",
        step.start_pos,
        step.start_pos + static_cast<std::int64_t>(step.tokens.size()));
}

// Block 1's attention reads the lagged pre-mix that block 0's FFN writes; with block 0 an identity stage here it holds
// whatever the last real block (14) left, so a run would depend on the one before it. Set to the one-hot before
// each run compared bytewise.
void reset_pre_mix(ttiom::dense::LayerStack& stack) {
    ttiom::dense::Buffers& b = ttiom::dense::testing::buffers(stack, 32);
    ttnn::copy(b.get("one_hot_pre_mix"), b.get("pre_mix"));
}

// One stage.add under ttnn::graph capture: its DRAM peak and the device operation that allocates each buffer (the
// graph names device operations, not the ttnn functions calling them).
struct AddAllocations {
    long long dram_peak_bytes = 0;
    std::set<std::string> ops;
};
AddAllocations add_allocations(ttnn::MeshDevice& device, const std::function<void()>& add) {
    namespace graph = ttnn::graph;
    nlohmann::json trace;
    {
        graph::ScopedGraphCapture capture(graph::GraphProcessor::RunMode::NORMAL);
        add();
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        trace = capture.end_graph_capture();
    }
    AddAllocations out{.dram_peak_bytes = graph::extract_dram_usage(trace).peak};
    std::vector<std::string> open;
    for (const auto& node : trace) {
        const std::string type = node.contains(graph::kNodeType) ? node[graph::kNodeType].get<std::string>() : "";
        if (type == graph::kNodeFunctionStart) {
            open.push_back(node[graph::kParams][graph::kName].get<std::string>());
        } else if (type == graph::kNodeFunctionEnd && !open.empty()) {
            open.pop_back();
        } else if (type == graph::kNodeBufferAllocate) {
            out.ops.insert(open.empty() ? "(no op)" : open.front());
        }
    }
    return out;
}

// The Spec's allocation rule (§ Device add) for one eager add at the chunk shape, on the step's staged rows: only
// ops without an output argument allocate (the staging's tilize, the per-stream sums, slices, concat); its peak is
// printed next to the whole step's.
void check_chunk_add(Engram& e, const Step& step, long long step_peak) {
    ttnn::MeshDevice& device = e.stack.device();
    const auto R = static_cast<std::uint32_t>(e.ref_moe.chunk_tokens());
    ttnn::Tensor streams = ttnn::zeros(
        ttnn::Shape({1, 1, R, 4 * 5120}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
    for (const int layer : {1, 14}) {
        CAPTURE(layer);
        e.stage.begin(step);
        e.stage.upload(step, layer);
        const AddAllocations a = add_allocations(device, [&] { e.stage.add(layer, streams); });
        std::string ops;
        for (const std::string& op : a.ops) {
            ops += "\n  " + op;
        }
        std::clog << "ENGRAM chunk add, L" << layer << ": dram peak " << a.dram_peak_bytes << " B (whole step "
                  << step_peak << " B); allocating ops:" << ops << "\n";
        // The ops without an output argument: tilize_with_zero_padding, sum, slice, concat; and the untilize that
        // slice and concat run for a part that is not tile-aligned (q·k's row, the [R, 1] gates).
        const std::set<std::string> allowed{
            "TilizeWithValPaddingDeviceOperation",
            "ReduceDeviceOperation",
            "SliceDeviceOperation",
            "ConcatDeviceOperation",
            "UntilizeWithUnpaddingDeviceOperation"};
        for (const std::string& op : a.ops) {
            CAPTURE(op);
            CHECK(allowed.contains(op));
        }
        CHECK(a.dram_peak_bytes <= step_peak);
    }
}

}  // namespace

TEST_SUITE("engram") {
    TEST_CASE("ENGRAM: open") {
        EngramCase c;
        std::clog << "ENGRAM: open took " << engram_open_seconds() << " s\n";
        const auto& hooks = ttiom::dense::testing::memory_report(c->stack).hooks;
        bool found = false;
        for (const auto& [name, bytes] : hooks) {
            if (name == "engram") {
                found = true;
                std::clog << "ENGRAM: memory report engram " << bytes << " B\n";
                CHECK(bytes > 0);
            }
        }
        CHECK(found);
    }

    TEST_CASE("ENGRAM: device add, layer 1") {
        EngramCase c;
        check_device_add(*c, c->s2, 1, kMixed);
    }

    TEST_CASE("ENGRAM: device add, layer 14") {
        EngramCase c;
        check_device_add(*c, c->s2, 14, kMixed);
    }

    // docs/architecture.md § 4.3, as DENSE's check_allocation: replay on, ttnn::graph capture around a whole step
    // (its Engram add is the replay of A_1 and A_14 in a traced one), after a warm-up run of the same steps.
    TEST_CASE("ENGRAM: allocation") {
        EngramCase c;
        c->ref_moe.use(c->s2);
        c->golden_rows.use(c->s2);
        const Schedule schedule{{{Shape::Chunk, 0, 180}, {Shape::Score16, 180, 196}, {Shape::Decode, 196, 197}}, 0};
        const std::vector<Step> steps = dense::to_steps(c->s2, schedule, c->ref_moe.chunk_tokens());
        ttnn::MeshDevice& device = c->stack.device();
        for (const Step& step : steps) {
            c->stack.run(step);
        }
        for (const Step& step : steps) {
            const std::string name = step_name(step);
            CAPTURE(name);
            dense::GraphPeak peak{};
            const auto [before, after] = dense::allocation_around(
                device, [&] { peak = dense::graph_peak(device, [&] { c->stack.run(step); }); }, name);
            std::clog << "graph peak, " << name << ": " << peak.buffer_allocations << " buffer allocations, dram peak "
                      << peak.dram_peak_bytes << " B, l1 peak " << peak.l1_peak_bytes << " B\n";
            CHECK(after.dram == before.dram);
            CHECK(after.l1 == before.l1);
            if (step.tokens.size() > 32) {
                CHECK(peak.dram_peak_bytes < static_cast<long long>(dense::transient_reserve_bytes));
                check_chunk_add(*c, step, peak.dram_peak_bytes);
            } else {
                CHECK(peak.buffer_allocations == 0);
            }
        }
    }

    TEST_CASE("ENGRAM: replay equals eager") {
        EngramCase c;
        c->ref_moe.use(c->s2);
        c->golden_rows.use(c->s2);
        const Schedule schedule{{{Shape::Rows32, 0, 32}, {Shape::Decode, 32, 35}, {Shape::Score16, 35, 51}}, 0};
        const std::vector<Step> steps = dense::to_steps(c->s2, schedule, c->ref_moe.chunk_tokens());
        reset_pre_mix(c->stack);
        const auto extra = [&] {
            const ttiom::engram::testing::Buffers b = ttiom::engram::testing::buffers(c->stage, 32);
            return dense::Snapshot{{"engram kv", dense::raw_bytes(b.kv)}, {"engram gate", dense::raw_bytes(b.gate)}};
        };
        const std::vector<dense::ReplayMismatch> bad =
            dense::replay_mismatches(c->stack, steps, extra, nullptr, [&](bool replay, std::size_t i) {
                // Only after the eager run's last step (pre_mix is not among the bytes compared), so the replayed run
                // starts where the eager one did and each run's pre_mix reaches its next steps' streams.
                if (!replay && i + 1 == steps.size()) {
                    reset_pre_mix(c->stack);
                }
            });
        for (const dense::ReplayMismatch& m : bad) {
            std::clog << "replay != eager: step " << m.step << " " << m.name << ": " << m.where << "\n";
        }
        CHECK(bad.empty());
        dense::expect_no_buffer_in_transients(
            c->stack.device(), c->allocations, ttiom::dense::testing::trace_ids(c->stack));
    }

    // The stage's hooks on a test-owned [1,1,32,20480] fp32 tensor of nonzero junk: a 30-row step, then a 20-row
    // one; the second add leaves rows 20-31 bit-unchanged, rows 10 of which were valid rows of the first.
    TEST_CASE("ENGRAM: padding rows") {
        EngramCase c;
        c->golden_rows.use(c->s2);
        ttnn::MeshDevice& device = c->stack.device();
        constexpr std::uint32_t R = 32, W = 4 * 5120;
        const auto junk = [&](std::uint32_t seed) {
            std::vector<float> v(static_cast<std::size_t>(R) * W);
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] = static_cast<float>(static_cast<int>((i * 37 + seed) % 2001) - 1000) / 64.0f + 0.25f;
            }
            const tt::tt_metal::TensorSpec spec(
                ttnn::Shape({1, 1, R, W}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            return ttnn::Tensor::from_vector(std::move(v), spec, &device);
        };
        const std::vector<std::int32_t>& tokens = c->s2.tokens();
        for (const int layer : {1, 14}) {
            CAPTURE(layer);
            for (const int rows : {30, 20}) {
                const Step step{
                    .mode = Mode::Prefill,
                    .tokens = std::span(tokens).first(static_cast<std::size_t>(rows)),
                    .start_pos = 0,
                    .logits = ttiom::dense::Logits::None};
                ttnn::Tensor t = junk(static_cast<std::uint32_t>(rows));
                const std::vector<float> before = t.to_vector<float>();
                c->stage.begin(step);
                c->stage.upload(step, layer);
                c->stage.add(layer, t);
                const std::vector<float> after = t.to_vector<float>();
                if (rows != 20) {
                    continue;
                }
                std::size_t changed = 0, padding_changed = 0;
                for (std::size_t i = 0; i < after.size(); ++i) {
                    const bool same = std::bit_cast<std::uint32_t>(after[i]) == std::bit_cast<std::uint32_t>(before[i]);
                    if (i / W < static_cast<std::size_t>(rows)) {
                        changed += same ? 0 : 1;
                    } else {
                        padding_changed += same ? 0 : 1;
                    }
                }
                std::clog << "ENGRAM padding rows, L" << layer << ": " << changed << " valid values changed, "
                          << padding_changed << " padding values changed\n";
                CHECK(padding_changed == 0);
                CHECK(changed > 0);
            }
        }
    }
}
