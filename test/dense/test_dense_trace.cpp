// SPDX-License-Identifier: Apache-2.0

// TRACE on the device, with RUNTIME's identity stages and pattern hooks whose device phases do real in-place
// ops, so that a replayed step and an eager one can differ byte for byte: the 81 captures of open, the hook
// calls during open and by step kind, replay = eager, no allocation inside a step, and nothing allocated after a
// capture in its transients (docs/architecture.md § 4.3 item 5). Expected calls come
// from TRACE's Spec (segment contents, docs/architecture.md § 6.1), never from the code under test. The cases
// share one LayerStack (context 1,024, chunk 128, no weights) and run in file order.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/allocation_context.hpp>
#include <tt-metalium/experimental/trace_allocation_tracker.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/reshape_view/reshape.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "dense/eager_mode.hpp"
#include "dense/memory_report.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "device_fixture.hpp"
#include "replay_check.hpp"
#include "test_paths.hpp"
#include "transients.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::ModelDir;
using ttiom::dense::Config;
using ttiom::dense::Context;
using ttiom::dense::EngramHook;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeHook;
using ttiom::dense::MoeInput;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;
using ttiom::test::dense::AllocationLog;
using ttiom::test::dense::AllocationRecord;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::capturing;
using ttiom::test::dense::device;
using ttiom::test::dense::raw_bytes;
using ttiom::test::dense::Snapshot;
namespace testing = ttiom::dense::testing;

namespace {

constexpr int kLayers = 40;
constexpr int kDim = 5120;
constexpr int kVocab = 129'280;
constexpr int kDecodeRows = 32;
constexpr int kChunk = 128;
const std::set<int> kEngramLayers{1, 14};  // the config's engram_layer_ids
const std::set<std::string> kDevicePhases{"moe.combine", "moe.hot", "engram.add"};

// $TTIOM_MODEL_DIR, opened once, or exit 77 (ctest's skip) while it holds no manifest.json.
const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

int shape_of(const Step& step) { return step.tokens.size() <= kDecodeRows ? kDecodeRows : kChunk; }
int rows_of(const ttnn::Tensor& t) { return static_cast<int>(t.logical_shape()[2]); }

struct Call {
    std::string phase;
    int layer, R, step;
    bool capturing;
};

// Both hooks write into one log. `step` counts MoE begin calls since the last clear; open's calls have -1.
struct Log {
    std::vector<Call> calls;
    int step = -1;
    void add(const std::string& phase, int layer, int R, int at_step) {
        calls.push_back({.phase = phase, .layer = layer, .R = R, .step = at_step, .capturing = capturing(device())});
    }
    void add(const std::string& phase, int layer, int R) { add(phase, layer, R, step); }
    void clear() {
        calls.clear();
        step = -1;
    }
};

// The pattern of spec § Test hooks: valid row r at position p = start_pos + r, column c of layer L gets
// ((L·7 + p·3 + c) mod 17) / 16; padding rows 0. Columns repeat with period 17.
std::vector<float> pattern(const Step& step, int layer, int R, int width) {
    std::vector<float> v(static_cast<std::size_t>(R) * width, 0.0f);
    for (std::size_t r = 0; r < step.tokens.size(); ++r) {
        const std::int64_t p = step.start_pos + static_cast<std::int64_t>(r);
        float* row = &v[r * width];
        auto k =
            static_cast<int>(((std::int64_t{layer} * 7) + (p * 3)) % 17);  // (L·7 + p·3 + c) mod 17, counted up with c
        for (int c = 0; c < width; ++c) {
            row[c] = static_cast<float>(k) / 16.0f;
            k = k == 16 ? 0 : k + 1;
        }
    }
    return v;
}

ttnn::Tensor zeros(ttnn::MeshDevice& d, int R, int width, ttnn::DataType dtype) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE,
        std::ref(d),
        tt::tt_metal::MemoryConfig{});
}

// A host write of `values` into `dst` on CQ0, through a host TILE tensor kept in `keep` until the next write
// (spec Decision 9), so padding rows are zero in tile order.
void host_write(ttnn::Tensor& dst, std::optional<ttnn::Tensor>& keep, const std::vector<float>& values) {
    keep = ttnn::Tensor::from_vector(values, dst.tensor_spec());
    ttnn::copy_to_device(*keep, dst);
}

class PatternMoeHook : public MoeHook {
public:
    explicit PatternMoeHook(Log& log) : log_(log) {}

    struct Bufs {
        ttnn::Tensor pattern, acc, hot_acc;  // [1,1,R,5120] fp32, fp32, bf16 TILE
        ttnn::Tensor zero_acc, zero_hot;     // host zeros of acc and hot_acc
        std::optional<ttnn::Tensor> pattern_host;
    };

    void prepare(const Context& ctx) override {
        log_.add("moe.prepare", -1, 0);
        for (int R : {kDecodeRows, ctx.chunk_tokens}) {
            Bufs& b = bufs[R];
            b.pattern = zeros(ctx.device, R, kDim, ttnn::DataType::FLOAT32);
            b.acc = zeros(ctx.device, R, kDim, ttnn::DataType::FLOAT32);
            b.hot_acc = zeros(ctx.device, R, kDim, ttnn::DataType::BFLOAT16);
            b.zero_acc =
                ttnn::Tensor::from_vector(std::vector<float>(static_cast<std::size_t>(R) * kDim), b.acc.tensor_spec());
            b.zero_hot = ttnn::Tensor::from_vector(
                std::vector<float>(static_cast<std::size_t>(R) * kDim), b.hot_acc.tensor_spec());
        }
    }
    void begin(const Step& step) override {
        ++log_.step;
        log_.add("moe.begin", -1, shape_of(step));
        if (step.start_pos == 0) {
            for (auto& [R, b] : bufs) {
                ttnn::copy_to_device(b.zero_acc, b.acc);
                ttnn::copy_to_device(b.zero_hot, b.hot_acc);
            }
        }
    }
    void end(const Step& step) override { log_.add("moe.end", -1, shape_of(step)); }

    void route(const MoeInput& in) override { log_.add("moe.route", in.layer, shape_of(in.step)); }
    void cold(const MoeInput& in) override {
        const int R = shape_of(in.step);
        log_.add("moe.cold", in.layer, R);
        Bufs& b = bufs.at(R);
        host_write(b.pattern, b.pattern_host, pattern(in.step, in.layer, R, kDim));
    }
    void hot(const MoeDeviceInput& in) override {
        log_.add("moe.hot", in.layer, rows_of(in.x_fp8));
        Bufs& b = bufs.at(rows_of(in.x_fp8));
        ttnn::add(b.hot_acc, in.x_fp8, std::nullopt, std::nullopt, b.hot_acc);
    }
    void combine(const MoeDeviceInput& in, ttnn::Tensor& out) override {
        log_.add("moe.combine", in.layer, rows_of(out));
        Bufs& b = bufs.at(rows_of(out));
        ttnn::add(b.acc, b.pattern, std::nullopt, std::nullopt, b.acc);
        ttnn::copy(b.acc, out);
    }

    std::map<int, Bufs> bufs;  // by R

private:
    Log& log_;
};

class PatternEngramHook : public EngramHook {
public:
    explicit PatternEngramHook(Log& log) : log_(log) {}

    void prepare(const Context& ctx) override {
        log_.add("engram.prepare", -1, 0);
        for (int R : {kDecodeRows, ctx.chunk_tokens}) {
            delta[R] = zeros(ctx.device, R, 4 * kDim, ttnn::DataType::FLOAT32);
        }
    }
    // Before MoE begin, so it belongs to the step MoE begin is about to count.
    void begin(const Step& step) override { log_.add("engram.begin", -1, shape_of(step), log_.step + 1); }
    void end(const Step& step) override { log_.add("engram.end", -1, shape_of(step)); }
    void upload(const Step& step, int layer) override {
        const int R = shape_of(step);
        log_.add("engram.upload", layer, R);
        host_write(delta.at(R), delta_host, pattern(step, layer, R, 4 * kDim));
    }
    void add(int layer, ttnn::Tensor& streams) override {
        log_.add("engram.add", layer, rows_of(streams));
        ttnn::add(streams, delta.at(rows_of(streams)), std::nullopt, std::nullopt, streams);
    }

    std::map<int, ttnn::Tensor> delta;  // [1,1,R,4·5120] fp32 TILE, by R

private:
    Log& log_;
    std::optional<ttnn::Tensor> delta_host;
};

// The device phases a segment calls (docs/architecture.md § 6.1): A_L combine of L−1 and Engram add at 1, 14;
// B_L hot; H combine of 39.
std::vector<std::pair<std::string, int>> device_phases(SegmentId id) {
    std::vector<std::pair<std::string, int>> c;
    switch (id.kind) {
        case SegmentId::Kind::A:
            if (id.layer > 0) {
                c.emplace_back("moe.combine", id.layer - 1);
            }
            if (kEngramLayers.contains(id.layer)) {
                c.emplace_back("engram.add", id.layer);
            }
            break;
        case SegmentId::Kind::B: c.emplace_back("moe.hot", id.layer); break;
        case SegmentId::Kind::H: c.emplace_back("moe.combine", kLayers - 1); break;
    }
    return c;
}

std::string describe(const Call& c) {
    return c.phase + " " + std::to_string(c.layer) + " R " + std::to_string(c.R) + (c.capturing ? " capturing" : "");
}

// The shared stack, its hooks and what open logged and printed.
struct Shared {
    Log log;
    PatternMoeHook moe{log};
    PatternEngramHook engram{log};
    std::string open_log;
    std::vector<Call> open_calls;
    std::shared_ptr<AllocationLog> allocations;  // installed before open
    std::unique_ptr<LayerStack> stack;
};

std::unique_ptr<Shared> shared_state;

Shared& shared() {
    if (!shared_state) {
        (void)model_dir();  // opens the Model Directory (or skips) before the device
        auto s = std::make_unique<Shared>();
        s->allocations = AllocationLog::install(device());
        std::ostringstream log;
        std::streambuf* old = std::clog.rdbuf(log.rdbuf());
        try {
            s->stack = testing::open(
                device(),
                model_dir(),
                Config{.context_length = 1'024, .chunk_tokens = kChunk},
                s->moe,
                &s->engram,
                testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false});
        } catch (...) {
            std::clog.rdbuf(old);
            throw;
        }
        std::clog.rdbuf(old);
        s->allocations->mark_open_done();
        s->open_log = log.str();
        std::clog << s->open_log;
        s->open_calls = s->log.calls;
        s->log.clear();
        shared_state = std::move(s);
        before_device_close([] { shared_state.reset(); });  // its traces go before the device
    }
    return *shared_state;
}

std::vector<std::int32_t> tokens(int rows, std::uint32_t seed) {
    std::vector<std::int32_t> t(rows);
    std::uint32_t s = seed;
    for (auto& v : t) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v = static_cast<std::int32_t>(s % kVocab);
    }
    return t;
}

// Steps of a sequence with their tokens kept alive.
struct Sequence {
    std::vector<std::vector<std::int32_t>> tokens;
    std::vector<Step> steps;
    std::int64_t position;

    explicit Sequence(std::int64_t start) : position(start) {}
    void add(Mode mode, int rows, Logits logits) {
        tokens.push_back(::tokens(rows, static_cast<std::uint32_t>(1'000 + steps.size() + position)));
        steps.push_back(Step{.mode = mode, .tokens = {}, .start_pos = position, .logits = logits});
        position += rows;
    }
    std::span<const Step> view() {
        for (std::size_t i = 0; i < steps.size(); ++i) {
            steps[i].tokens = tokens[i];
        }
        return steps;
    }
};

// The accumulators of the 32-row shape, raw.
Snapshot hook_accumulators(Shared& s) {
    const PatternMoeHook::Bufs& b = s.moe.bufs.at(kDecodeRows);
    return {{"moe acc", raw_bytes(b.acc)}, {"moe hot_acc", raw_bytes(b.hot_acc)}};
}

}  // namespace

// ~1.5 s quiet (load 3-19, io full avg60 5.3-6.9), up to 11.4 s in a Quickcheck at load 51-76 (io full avg60 0.00); no
// faster version keeps its coverage: the lazy device open (0.6 s) and the shared open's 81 captures (0.9 s), which the
// case checks and every later case reuses (005-SSD-STREAMING/DEVICE-CASES-OVER-10S-AT-LOAD-76).
TEST_CASE("Capture: open captures 81 segments, each > 0 bytes, within the trace region, and prints one line") {
    Shared& s = shared();
    const ttiom::dense::TraceStats& stats = testing::trace_stats(*s.stack);
    stats.print(std::clog);
    REQUIRE(stats.bytes.size() == 81);
    const auto order = ttiom::dense::segment_order();
    for (std::size_t i = 0; i < order.size(); ++i) {
        CAPTURE(ttiom::dense::name(stats.bytes[i].first));
        CHECK(ttiom::dense::name(stats.bytes[i].first) == ttiom::dense::name(order[i]));
        CHECK(stats.bytes[i].second > 0);
    }
    CHECK(stats.total_bytes == device().get_trace_buffers_size());
    CHECK(stats.region_bytes == ttiom::dense::trace_region_bytes(device()));
    CHECK(stats.total_bytes <= stats.region_bytes);
    const std::string prefix = "dense traces: 81 segments";
    const auto at = s.open_log.find(prefix);
    CHECK(at != std::string::npos);
    CHECK(s.open_log.find(prefix, at + 1) == std::string::npos);
    CHECK(at > s.open_log.find("dense memory: free_dram"));  // after RUNTIME's memory report
}

// Every segment eagerly before the first capture, the chunk shape's first: a program first compiled after a capture
// would be allocated after it, and a bottom-up one would lie in its transients (docs/architecture.md § 4.3 item 5).
TEST_CASE("Hooks during open: every segment's device phases eagerly, then every segment's capturing; no host phase") {
    Shared& s = shared();
    std::vector<std::string> expected{"engram.prepare -1 R 0", "moe.prepare -1 R 0"};
    for (const auto [R, capture] : {std::pair{kChunk, false}, {kDecodeRows, false}, {kDecodeRows, true}}) {
        for (const SegmentId id : ttiom::dense::segment_order()) {
            for (const auto& [phase, layer] : device_phases(id)) {
                expected.push_back(
                    describe({.phase = phase, .layer = layer, .R = R, .step = -1, .capturing = capture}));
            }
        }
    }
    std::vector<std::string> calls;
    calls.reserve(s.open_calls.size());
    for (const Call& c : s.open_calls) {
        calls.push_back(describe(c));
    }
    CHECK(calls == expected);
}

// About 1.05 s (load ≈ 1.7): two runs of 7 steps; 3 Decode steps, since each costs ≈ 0.12 s (an eager 32-row
// step is ≈ 0.1 s of dispatch) and more add no coverage with identity stages (002-ENGINE/DENSE-TRACE-REPLAY-OVER-5S).
TEST_CASE("Replay = eager over prefill, a prefill chunk, decode and a Score Window; hook calls by step kind") {
    Shared& s = shared();
    constexpr int kDecodeSteps = 3;
    Sequence seq(0);
    seq.add(Mode::Prefill, 20, Logits::Last);   // replayed
    seq.add(Mode::Prefill, 100, Logits::Last);  // eager: R = 128
    for (int i = 0; i < kDecodeSteps; ++i) {
        seq.add(Mode::Decode, 1, Logits::Last);
    }
    seq.add(Mode::Score, 16, Logits::All);
    seq.add(Mode::Decode, 1, Logits::Last);
    const auto steps = seq.view();
    REQUIRE(steps.size() == 4 + kDecodeSteps);
    const int n = static_cast<int>(steps.size());

    s.log.clear();
    ttiom::test::dense::expect_replay_equals_eager(*s.stack, steps, [&s] { return hook_accumulators(s); });

    // Steps 0 to n-1 are the eager run, n to 2n-1 the replayed one.
    std::map<int, std::vector<std::string>> device_calls;  // by step
    for (const Call& c : s.log.calls) {
        CAPTURE(describe(c));
        if (!kDevicePhases.contains(c.phase)) {
            CHECK_FALSE(c.capturing);
            continue;
        }
        CHECK_FALSE(c.capturing);
        device_calls[c.step].push_back(describe(c));
    }
    std::vector<std::string> per_step;  // one step's device calls, in call order
    for (const SegmentId id : ttiom::dense::segment_order()) {
        for (const auto& [phase, layer] : device_phases(id)) {
            per_step.push_back(phase + " " + std::to_string(layer) + " R ");
        }
    }
    const auto expected_at = [&](int R) {
        std::vector<std::string> c;
        c.reserve(per_step.size());
        for (const auto& p : per_step) {
            c.push_back(p + std::to_string(R));
        }
        return c;
    };
    for (int i = 0; i < 2 * n; ++i) {
        CAPTURE(i);
        const bool chunk = i % n == 1;
        const bool eager = i < n || chunk;
        CHECK(device_calls[i] == (eager ? expected_at(chunk ? kChunk : kDecodeRows) : std::vector<std::string>{}));
    }
}

TEST_CASE("No allocation inside a Decode step, a Score Window and a 100-row chunk; the graph capture's peak") {
    Shared& s = shared();
    Sequence seq(s.stack->position());
    const auto add = [&] {
        seq.add(Mode::Decode, 1, Logits::Last);
        seq.add(Mode::Score, 16, Logits::All);
        seq.add(Mode::Prefill, 100, Logits::Last);
    };
    add();  // warm-up of each kind
    add();  // expect_no_allocation
    add();  // graph_peak
    const auto steps = seq.view();
    const auto run = [&](std::size_t i) {
        return [&s, &steps, i] {
            s.stack->run(steps[i]);
            if (steps[i].logits != Logits::None) {
                (void)s.stack->logits();
            }
        };
    };
    for (std::size_t i = 0; i < 3; ++i) {
        run(i)();
    }
    for (std::size_t i = 3; i < 6; ++i) {
        CAPTURE(i);
        ttiom::test::dense::expect_no_allocation(device(), run(i));
    }
    const std::array<const char*, 3> names{"decode", "score window", "100-row chunk"};
    for (std::size_t i = 6; i < 9; ++i) {
        CAPTURE(names[i - 6]);
        const auto peak = ttiom::test::dense::graph_peak(device(), run(i));
        std::clog << "graph peak, " << names[i - 6] << ": " << peak.buffer_allocations
                  << " buffer allocations, dram peak " << peak.dram_peak_bytes << " B, dram allocated "
                  << peak.dram_allocated_bytes << " B, l1 peak " << peak.l1_peak_bytes << " B\n";
        if (i < 8) {
            CHECK(peak.buffer_allocations == 0);
        } else {
            CHECK(peak.dram_peak_bytes < static_cast<long long>(ttiom::test::dense::transient_reserve_bytes));
        }
    }
}

// After replay = eager and the no-allocation case: open warmed the chunk shape, and a program first compiled after
// a capture owns only kernel binaries, allocated top-down, clear of the transients.
TEST_CASE("Nothing allocated after a capture lies in its transients") {
    Shared& s = shared();
    ttiom::test::dense::expect_no_buffer_in_transients(device(), *s.allocations, testing::trace_ids(*s.stack));
}

// The tracker (an independent source) counts as unsafe for a trace the buffers allocated after its capture and
// still alive. With every warm-up before the first capture, none of them comes from open.
TEST_CASE("The tracker lists no buffer allocated during open as unsafe for a capture") {
    if (!tt::tt_metal::trace_allocation_tracking_enabled()) {
        MESSAGE("skipped: needs TT_METAL_TRACE_ALLOC_TRACKING=1");
        return;
    }
    Shared& s = shared();
    std::map<std::size_t, bool> after_open;  // by uid
    for (const AllocationRecord& r : s.allocations->records()) {
        after_open[r.uid] = r.after_open;
    }
    const auto& ids = testing::trace_ids(*s.stack);
    const auto order = ttiom::dense::segment_order();
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto unsafe =
            tt::tt_metal::distributed::trace_allocation_tracker::get_unsafe_tracked_ids(&device(), ids[i]);
        if (i == 0) {
            std::clog << "tracker: " << unsafe.size() << " unsafe buffers for A_0\n";
        }
        for (const auto& [uid, context] : unsafe) {
            CAPTURE(ttiom::dense::name(order.at(i)));
            CAPTURE(uid);
            CAPTURE(context);
            const auto it = after_open.find(uid);
            REQUIRE(it != after_open.end());
            CHECK(it->second);
        }
    }
}

// PROBES' EagerMode is the eager mode TRACE's replays() checks: set_eager sets the point sink.
TEST_CASE("A set EagerMode runs a 32-row step eagerly with replay on: its probes and the device phases") {
    Shared& s = shared();
    const auto t = tokens(1, 77);
    ttiom::dense::EagerMode m;
    for (int L : {0, 1}) {
        m.probe("routed.out", L);
    }
    s.log.clear();
    testing::set_eager(*s.stack, &m);
    try {
        s.stack->run(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::Last});
    } catch (...) {
        testing::set_eager(*s.stack, nullptr);
        throw;
    }
    testing::set_eager(*s.stack, nullptr);

    // start_pos 0 zeroes acc, so routed.out of layer L is the sum of layers 0..L's patterns at p = 0.
    for (int L : {0, 1}) {
        CAPTURE(L);
        const auto got = m.probed("routed.out", L);
        REQUIRE(got.size() == std::size_t{kDim});
        std::vector<float> expected(kDim, 0.0f);
        for (int l = 0; l <= L; ++l) {
            const auto v =
                pattern(Step{.mode = Mode::Decode, .tokens = t, .start_pos = 0, .logits = Logits::Last}, l, 1, kDim);
            for (int c = 0; c < kDim; ++c) {
                expected[c] += v[c];
            }
        }
        CHECK(std::vector<float>(got.begin(), got.end()) == expected);
    }
    std::vector<std::string> device_calls;
    for (const Call& c : s.log.calls) {
        CHECK_FALSE(c.capturing);
        if (kDevicePhases.contains(c.phase)) {
            device_calls.push_back(describe(c));
        }
    }
    std::vector<std::string> expected_calls;
    for (const SegmentId id : ttiom::dense::segment_order()) {
        for (const auto& [phase, layer] : device_phases(id)) {
            expected_calls.push_back(phase + " " + std::to_string(layer) + " R " + std::to_string(kDecodeRows));
        }
    }
    CHECK(device_calls == expected_calls);
}

// Last in the file, and nothing replays after it: the reshape's cached program and its mapping tensor stay until
// the device closes, and in 002-ENGINE/DENSE/POST-CAPTURE-ALLOC a replay followed by the same reshape hung the
// device. So the case reads the overlap function's offenders and never CHECKs through
// expect_no_buffer_in_transients.
TEST_CASE("A tiled reshape at a new shape after open lies in a capture's transients") {
    Shared& s = shared();
    std::size_t newest = 0;  // uid
    for (const AllocationRecord& r : s.allocations->records()) {
        newest = std::max(newest, r.uid);
    }
    {
        const ttnn::Tensor x = zeros(device(), kDecodeRows, kDim, ttnn::DataType::FLOAT32);
        const ttnn::Tensor y = ttnn::reshape(x, ttnn::Shape({1, 1, 2 * kDecodeRows, kDim / 2}));
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    }  // x and y freed: what stays is the program's, its page-mapping tensor (bottom-up DRAM)
    const auto& ids = testing::trace_ids(*s.stack);
    const auto order = ttiom::dense::segment_order();
    int found = 0;  // (buffer, capture) pairs
    for (const auto& o : ttiom::test::dense::buffers_in_transients(s.allocations->records())) {
        if (o.buffer.uid <= newest || o.buffer.type != tt::tt_metal::BufferType::DRAM) {
            continue;
        }
        if (++found == 1) {
            const auto at = std::find_if(ids.begin(), ids.end(), [&](const auto& id) { return *id == o.trace; });
            REQUIRE(at != ids.end());
            std::clog << std::format(
                "reshape: uid {} at {:#x}, {} B per bank, lies in the transients of {}\n",
                o.buffer.uid,
                o.buffer.address,
                o.buffer.size_per_bank,
                ttiom::dense::name(order.at(at - ids.begin())));
        }
    }
    std::clog << "reshape: " << found << " (buffer, capture) overlaps\n";
    CHECK(found >= 1);
}
