// SPDX-License-Identifier: Apache-2.0

// engram_device (ADD spec § Tests): EngramStage on the one shared stack of fixture.hpp, opened with layers {1, 14}:
// the device add at blocks 1 and 14 against golden s2, the allocation check, replay = eager at R = 32, the
// padding rows, and (PATH) the read-issue timestamps of a Lookup on the loader's synthetic Engram File.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <filesystem>
#include <iostream>
#include <map>
#include <random>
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
#include "engram/lookup_source.hpp"
#include "engram/testing.hpp"
#include "engram/testing_lookup.hpp"
#include "fixture.hpp"
#include "reads_only_source.hpp"
#include "repeat_source.hpp"
#include "replay_check.hpp"
#include "transients.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/engram_file.hpp"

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

// One stage.add under ttnn::graph capture: its DRAM peak and the device operation that allocates each buffer (the
// graph names device operations, not the ttnn functions calling them).
struct AddAllocations {
    long long dram_peak_bytes = 0;
    std::set<std::string> ops{};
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
// ops without an output argument allocate (the staging's tilize, the blocks' sums and slices); its peak is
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
        // The ops without an output argument: tilize_with_zero_padding, each 32-row block's sum, the transposes
        // around it and its slice of the key norms (streams, key, value and gates are page views, so there is no
        // concat), and at R > 32 ds::Linear's interleaved copy of each wkv chunk (a Copy).
        const std::set<std::string> allowed{
            "TilizeWithValPaddingDeviceOperation",
            "ReduceDeviceOperation",
            "TransposeDeviceOperation",
            "SliceDeviceOperation",
            "CopyDeviceOperation"};
        for (const std::string& op : a.ops) {
            CAPTURE(op);
            CHECK(allowed.contains(op));
        }
        CHECK(a.dram_peak_bytes <= step_peak);
    }
}

}  // namespace

TEST_SUITE("engram") {
    // ~4.0 s quiet (load 7.8-2.6, io full avg60 2.5-4.6), up to 15.7 s in a Quickcheck at load 1.5-49.6 (io full
    // avg60 8.67-3.56); no faster version keeps its coverage: it pays the entry's one shared open (the device, the
    // embedding table, layers {1, 14}) (005-SSD-STREAMING/DEVICE-CASES-OVER-10S-AT-LOAD-50).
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
            return dense::Snapshot{
                {"engram kv", dense::raw_bytes(b.kv.at(0))}, {"engram gate", dense::raw_bytes(b.gate.at(0))}};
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
    // A Prefill Sweep's chunk (docs/architecture.md § 3.2): the Step's rows 20 .. 49 into the staging's rows 0 .. 29,
    // after a whole upload left 60 rows, so rows 30 .. 59 turn into zeros.
    TEST_CASE("ENGRAM: upload of a row range writes those rows") {
        EngramCase c;
        c->golden_rows.use(c->s2);
        const std::vector<std::int32_t>& tokens = c->s2.tokens();
        const Step step{
            .mode = Mode::Prefill,
            .tokens = std::span(tokens).first(60),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None};
        const int R = c->ref_moe.chunk_tokens();
        constexpr std::size_t kRow = 6'144;
        const ttnn::Tensor& staging = ttiom::engram::detail::Access::state(c->stage).shape(R).staging.at(1);
        const auto staged = [&] {
            std::vector<bfloat16> v(60 * kRow);
            ttnn::copy_to_host(
                staging.device()->mesh_command_queue(0),
                staging,
                reinterpret_cast<std::byte*>(v.data()),
                tt::tt_metal::BufferRegion(0, v.size() * sizeof(bfloat16)));
            return v;
        };
        const auto bits = [](std::span<const bfloat16> v) {
            std::vector<std::uint16_t> out(v.size());
            std::memcpy(out.data(), v.data(), v.size_bytes());
            return out;
        };
        c->stage.begin(step);
        const std::span<const bfloat16> source = c->source.wait(1);
        REQUIRE(source.size() == 60 * kRow);
        c->stage.upload(step, 1);
        CHECK(bits(staged()) == bits(source));
        c->stage.upload(step, 1, 20, 30);
        const std::vector<bfloat16> after = staged();
        CHECK(bits(std::span(after).first(30 * kRow)) == bits(source.subspan(20 * kRow, 30 * kRow)));
        CHECK(std::all_of(
            after.begin() + (30 * kRow), after.end(), [](bfloat16 x) { return std::bit_cast<std::uint16_t>(x) == 0; }));
        CHECK_THROWS_AS(c->stage.upload(step, 1, 40, 30), std::invalid_argument);
        c->stage.upload(step, 1);  // the whole Step again: the default state for the next case
    }

    // docs/architecture.md § 8.2.7: a row's add does not depend on its row index. One real row of golden s2 (its
    // engram.in streams and engram.rows) in all 32 rows of a step: every row's streams and gates have row 0's bits.
    // Real rows: crafted data need not show a different fp32 summation tree (BATCH/REPRO-SESSIONS-DIVERGE).
    TEST_CASE("ENGRAM: rows: a row copied into 32 rows gives every row the same bits") {
        EngramCase c;
        RepeatSource repeat;
        c->source.set(repeat);
        ttnn::MeshDevice& device = c->stack.device();
        constexpr std::uint32_t R = 32, W = 4 * 5120;
        const std::vector<std::int32_t>& tokens = c->s2.tokens();
        const Step step{
            .mode = Mode::Prefill,
            .tokens = std::span(tokens).first(R),
            .start_pos = 0,
            .logits = ttiom::dense::Logits::None};
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, R, W}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        constexpr std::int64_t kPositions = 16;
        const std::int64_t n = c->s2.n_tokens();
        for (const int layer : {1, 14}) {
            CAPTURE(layer);
            for (std::int64_t i = 0; i < kPositions; ++i) {
                const std::int64_t p = i * (n - 1) / (kPositions - 1);
                CAPTURE(p);
                const std::vector<float> in = c->s2.rows(layer, "engram.in", p, 1).data;
                REQUIRE(in.size() == W);
                std::vector<float> all;
                for (std::uint32_t r = 0; r < R; ++r) {
                    all.insert(all.end(), in.begin(), in.end());
                }
                const std::vector<float> golden_row = c->s2.rows(layer, "engram.rows", p, 1).data;
                std::vector<bfloat16> row(golden_row.size());
                for (std::size_t k = 0; k < row.size(); ++k) {
                    row[k] = std::bit_cast<bfloat16>(
                        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(golden_row[k]) >> 16));
                }
                repeat.set(layer, std::move(row));
                ttnn::Tensor t = ttnn::Tensor::from_vector(std::move(all), spec, &device);
                c->stage.begin(step);
                c->stage.upload(step, layer);
                c->stage.add(layer, t);
                const std::vector<float> out = t.to_vector<float>();
                const ttiom::engram::testing::Readout gates = ttiom::engram::testing::read(c->stage, R, R);
                std::string differ;
                for (std::uint32_t r = 1; r < R; ++r) {
                    bool same = true;
                    for (std::size_t k = 0; k < W && same; ++k) {
                        same = std::bit_cast<std::uint32_t>(out[(std::size_t{r} * W) + k]) ==
                               std::bit_cast<std::uint32_t>(out[k]);
                    }
                    for (std::size_t j = 0; j < 4 && same; ++j) {
                        same = std::bit_cast<std::uint32_t>(gates.gate[(std::size_t{r} * 4) + j]) ==
                               std::bit_cast<std::uint32_t>(gates.gate[j]);
                    }
                    if (!same) {
                        differ += " " + std::to_string(r);
                    }
                }
                CHECK_MESSAGE(differ.empty(), "rows differing from row 0:", differ);
            }
        }
    }

#ifdef TTIOM_LOADER_FIXTURES
    // PATH spec § Timestamp case: a Decode step after a 16-row Prefill, with a Lookup of the synthetic Engram File
    // (token ids < 300, its vocabulary) doing the reads and ReadsOnlySource handing the device zero rows. Both
    // layers' reads are queued in Engram's begin, which DENSE calls before the MoE hook's begin and so before block 0
    // is enqueued (docs/architecture.md § 1.5).
    TEST_CASE("ENGRAM: reads issued before block 0") {
        const auto file =
            ttiom::EngramFile::open(std::filesystem::path(TTIOM_LOADER_FIXTURES) / "model" / "engram.gguf");
        ttiom::engram::detail::LookupSource lookup(file, ttiom::engram::Config{});
        ReadsOnlySource reads(lookup);
        EngramCase c;  // after the sources: its destructor sets the golden rows back while they are alive
        c->source.set(reads);
        c->ref_moe.use(c->s2);
        std::mt19937 rng(41);
        std::uniform_int_distribution<std::int32_t> id(0, 299);
        std::vector<std::int32_t> tokens(17);
        for (std::int32_t& t : tokens) {
            t = id(rng);
        }
        const auto span = std::span<const std::int32_t>(tokens);
        reset_pre_mix(c->stack);
        c->stack.run(Step{
            .mode = Mode::Prefill, .tokens = span.first(16), .start_pos = 0, .logits = ttiom::dense::Logits::None});
        reset_pre_mix(c->stack);
        const auto t0 = std::chrono::steady_clock::now();
        c->stack.run(Step{
            .mode = Mode::Decode,
            .tokens = span.subspan(16, 1),
            .start_pos = 16,
            .logits = ttiom::dense::Logits::Last});
        const auto t1 = std::chrono::steady_clock::now();
        const std::array<std::chrono::steady_clock::time_point, 2> issued =
            ttiom::engram::testing::issued(lookup.lookup());
        const auto us = [&](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double, std::micro>(t - t0).count();
        };
        std::clog << "ENGRAM reads issued (us after the step's start): layer 1 " << us(issued[0]) << ", layer 14 "
                  << us(issued[1]) << "; MoE begin " << us(c->stamp.last_begin()) << "; step end " << us(t1) << "\n";
        CHECK(c->stamp.last_start() == 16);
        for (const auto& t : issued) {
            CHECK(t0 <= t);
            CHECK(t <= c->stamp.last_begin());
        }
        CHECK(c->stamp.last_begin() <= t1);
        CHECK(reads.waits() == std::map<int, int>{{1, 1}, {14, 1}});
        const ttiom::engram::Timings& plain = c->stage.timings();  // a stage over a plain RowSource: zeros
        CHECK(plain.rows == 0);
        CHECK(plain.hash_ms == 0);
        CHECK(lookup.lookup().timings().rows == std::size_t{48});
    }
#endif
}
