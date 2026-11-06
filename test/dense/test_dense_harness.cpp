// SPDX-License-Identifier: Apache-2.0

// HARNESS on the device: the golden hooks, the recorders and the per-layer and forced drivers, through a LayerStack
// with RUNTIME's identity stages under PROBES' EagerMode, on the golden sets s2 and c1. With identity stages block
// L's `out` is its `in`, so an override shows bitwise at the next point downstream. Expected values are the golden
// points, the Epic spec's call order and the AC's tensor shapes. Without a Model Directory the binary exits 77 before
// it opens the device.

#include <doctest/doctest.h>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "drivers.hpp"
#include "golden.hpp"
#include "metrics.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"

using namespace ttiom::test::dense;
using ttiom::ModelDir;
using ttiom::dense::Config;
using ttiom::dense::EagerMode;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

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

struct Shared {
    CallLog log;
    RefMoeHook moe;
    RefEngramHook engram;
    RecordingMoeHook rec_moe{log, &moe};
    RecordingEngramHook rec_engram{log, &engram};
    std::unique_ptr<LayerStack> stack;
    std::vector<HookCall> open_calls;
    Golden s2 = Golden::open("s2");
    Golden c1 = Golden::open("c1");
};

std::unique_ptr<Shared> shared_state;

// Context 4,096, chunk 2,048, no weights, identity stages; opened once.
Shared& shared() {
    if (!shared_state) {
        auto s = std::make_unique<Shared>();
        s->stack = testing::open(
            device(),
            model_dir(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048},
            s->rec_moe,
            &s->rec_engram,
            testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false});
        s->open_calls = s->log.calls;
        s->log.calls.clear();
        shared_state = std::move(s);
    }
    return *shared_state;
}

// Checks the Model Directory before the run; frees the shared stack before the device fixture (priority 1) closes
// the device: doctest calls listeners in descending priority.
struct FreeStackAtRunEnd : doctest::IReporter {
    explicit FreeStackAtRunEnd(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override { (void)model_dir(); }  // the exit 77, before any case opens the device
    void test_run_end(const doctest::TestRunStats&) override { shared_state.reset(); }
    void test_case_start(const doctest::TestCaseData&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

DOCTEST_REGISTER_LISTENER("ttiom_free_layer_stack", 2, FreeStackAtRunEnd);

std::span<const std::int32_t> golden_tokens(const Golden& g, std::int64_t first, std::int64_t count) {
    return std::span(g.tokens()).subspan(static_cast<std::size_t>(first), static_cast<std::size_t>(count));
}

}  // namespace

TEST_CASE("open calls each hook's prepare once, the Engram's first") {
    Shared& s = shared();
    std::vector<char> prepares;
    for (const HookCall& c : s.open_calls) {
        if (c.phase == HookPhase::Prepare) {
            prepares.push_back(c.hook);
        }
    }
    CHECK(prepares == std::vector<char>{'E', 'M'});
}

TEST_CASE("Recording: Prefill 100, Prefill 20, Score 16 and Decode 1 on s2 make the Spec's calls") {
    Shared& s = shared();
    s.moe.use(s.s2);
    s.engram.use(s.s2);
    // The case checks calls and shapes, not values: injecting would read ~335 MiB of golden rows, ~6 s on a busy
    // refdata disk (002-ENGINE/DENSE-HARNESS-RECORDING-SLOW-OUTLIER). The recording hook logs before it delegates.
    const InjectOnly no_moe(s.moe, {});
    struct Planned {
        std::int64_t start, rows;
        Mode mode;
        int R;
    };
    const Planned planned[] = {
        {0, 100, Mode::Prefill, 2'048},
        {100, 20, Mode::Prefill, 32},
        {120, 16, Mode::Score, 32},
        {136, 1, Mode::Decode, 32}};
    EagerMode m;
    Eager eager(*s.stack, m);
    for (const Planned& p : planned) {
        CAPTURE(p.start);
        const Step step{
            .mode = p.mode,
            .tokens = golden_tokens(s.s2, p.start, p.rows),
            .start_pos = p.start,
            .logits = Logits::None};
        s.log.calls.clear();
        s.stack->run(step);
        expect_calls(s.log.calls, expected_calls(step, p.R, true, true));

        // The AC's shapes, independently of expected_calls.
        const auto find = [&](HookPhase phase) {
            const auto it = std::find_if(
                s.log.calls.begin(), s.log.calls.end(), [&](const HookCall& c) { return c.phase == phase; });
            REQUIRE(it != s.log.calls.end());
            return *it;
        };
        const auto R = static_cast<std::uint32_t>(p.R);
        const HookCall hot = find(HookPhase::Hot);
        REQUIRE(hot.tensors.size() == 1);
        CHECK(hot.tensors[0].shape == ttnn::Shape({1, 1, R, 5'120}));
        CHECK(hot.tensors[0].dtype == ttnn::DataType::BFLOAT16);
        CHECK(hot.tensors[0].layout == ttnn::Layout::TILE);
        const HookCall combine = find(HookPhase::Combine);
        REQUIRE(combine.tensors.size() == 2);
        CHECK(combine.tensors[1].shape == ttnn::Shape({1, 1, R, 5'120}));
        CHECK(combine.tensors[1].dtype == ttnn::DataType::FLOAT32);
        CHECK(combine.tensors[1].layout == ttnn::Layout::TILE);
        const HookCall add = find(HookPhase::Add);
        REQUIRE(add.tensors.size() == 1);
        CHECK(add.tensors[0].shape == ttnn::Shape({1, 1, R, 20'480}));
        CHECK(add.tensors[0].dtype == ttnn::DataType::FLOAT32);
        CHECK(add.tensors[0].layout == ttnn::Layout::TILE);
        const HookCall route = find(HookPhase::Route);
        CHECK(route.rows == p.rows);
        CHECK(route.k == 6);
        CHECK(route.picks == static_cast<std::size_t>(p.rows) * 6);
        CHECK(route.weights == static_cast<std::size_t>(p.rows) * 6);
        CHECK(route.x_host == static_cast<std::size_t>(p.rows) * 5'120);
    }
    s.log.calls.clear();
}

namespace {

std::uint32_t bf16_bits(float f) {  // round to nearest even, as fp32 bits; no NaN in the data
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
}

// Elements whose bits differ; a size mismatch counts every element.
std::size_t differing(std::span<const float> got, std::span<const float> want) {
    if (got.size() != want.size()) {
        return std::max(got.size(), want.size());
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        n += std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i]) ? 1 : 0;
    }
    return n;
}

std::vector<float> to_bf16(std::span<const float> v) {
    std::vector<float> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](float f) { return std::bit_cast<float>(bf16_bits(f)); });
    return out;
}

std::vector<std::int64_t> iota(std::int64_t first, std::int64_t count) {
    std::vector<std::int64_t> v(static_cast<std::size_t>(count));
    std::iota(v.begin(), v.end(), first);
    return v;
}

// dense_fast()'s s2 schedule whose first segment has `shape`: Chunk [0, 200), Rows32 [0, 196) + Decode [196, 204),
// Score16 [0, 204).
const Schedule& s2_schedule(Shape shape) {
    for (const Run& run : dense_fast().runs) {
        if (run.set == "s2") {
            for (const Schedule& sc : run.schedules) {
                if (sc.segments.front().shape == shape) {
                    return sc;
                }
            }
        }
    }
    throw std::runtime_error("no s2 schedule of that shape");
}

// The short Decode schedules (round 1 Q1 a): a chunk, then 8 or 16 decode steps.
const Schedule kS2Decode{{{Shape::Chunk, 0, 196}, {Shape::Decode, 196, 204}}, 0};
const Schedule kC1Decode{{{Shape::Chunk, 0, 1'992}, {Shape::Decode, 1'992, 2'008}}, 0};

// bf16-exact and no golden row: rows still holding it were not written in this run.
constexpr float kSentinel = -1'024.0f;

testing::State cache_state(const char* point) {
    return std::string_view(point) == "cache.compress_kv" ? testing::State::compressed : testing::State::index_key;
}

// The source's rows [0, rows.size() / width): golden (as bf16) below `golden_rows`, the sentinel from there on.
void check_source_rows(
    const Golden& g, int source, const char* point, std::span<const float> rows, std::int64_t golden_rows) {
    const std::string name(point);
    CAPTURE(name);
    CAPTURE(golden_rows);
    const std::vector<float> want = to_bf16(g.compressed(source, point, 0, golden_rows).data);
    REQUIRE(rows.size() >= want.size());
    CHECK(differing(rows.first(want.size()), want) == 0);
    CHECK(std::all_of(rows.begin() + static_cast<std::ptrdiff_t>(want.size()), rows.end(), [](float v) {
        return std::bit_cast<std::uint32_t>(v) == std::bit_cast<std::uint32_t>(kSentinel);
    }));
}

// PerLayer at `layer` over `schedule`, its probes checked against the golden points (AC 4 and 5). The source's
// rows start as the sentinel, so each run checks its own writes and their timing (spec § Drivers): after each step
// with last position q, L != S holds the groups complete at q; L = S holds nothing until the step that holds
// n_tokens - 1 has run, and the prompt's groups from the next step on.
void check_per_layer(const Golden& g, int layer, const Schedule& schedule, bool also_out = false) {
    Shared& s = shared();
    const int source = layer == 21 ? 20 : layer == 3 ? 2 : 14;  // kKvSources: the latest at or before the layer
    const int ratio = kCompressRatio[static_cast<std::size_t>(source)];
    const std::int64_t end = schedule.segments.back().end;
    const std::int64_t reach = end / ratio;  // the source's rows a run of this schedule can write
    const auto golden_after = [&](std::int64_t first, std::int64_t last) {  // the step's positions
        if (layer != source) {
            return (last + 1) / ratio;
        }
        return first > g.n_tokens() - 1 ? g.n_tokens() / ratio : 0;  // an earlier step held n_tokens - 1
    };
    for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
        const std::int64_t width = g.compressed(source, point, 0, 1).row_size();
        testing::write_state(
            *s.stack,
            cache_state(point),
            source,
            0,
            std::vector<float>(static_cast<std::size_t>(reach * width), kSentinel));
    }
    std::vector<ProbeKey> keys{
        {layer, "in"},
        {layer, "out"},
        {0, "routed.out"},
        {20, "routed.out"},
        {39, "routed.out"},
        {source, "cache.compress_kv"},
        {source, "cache.index_k"}};
    PerLayer driver(*s.stack, s.moe, s.engram, g, layer);
    if (also_out) {
        driver.also_override("out");
        keys.push_back({layer + 1, "in"});
    }
    // collect(driver, ...), with the source's rows checked after each step: the sink gets a step's probes after the
    // step and before the driver's L = S write.
    ProbeMap got;
    std::int64_t steps = 0;
    driver.run(schedule, keys, [&](const ProbeKey& k, const Probe& p) {
        Probe& acc = got[{k.layer, k.point}];
        if (k.point.starts_with("cache.")) {  // one Probe after the last step
            acc = p;
            return;
        }
        acc.positions.insert(acc.positions.end(), p.positions.begin(), p.positions.end());
        if (acc.values.shape.empty()) {
            acc.values.shape = {0, p.values.row_size()};
        }
        acc.values.shape[0] += p.values.rows();
        acc.values.data.insert(acc.values.data.end(), p.values.data.begin(), p.values.data.end());
        if (k.layer == layer && k.point == "in") {  // once per step
            ++steps;
            const std::int64_t first = p.positions.front(), last = p.positions.back();
            CAPTURE(first);
            CAPTURE(last);
            for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
                const std::vector<float> rows = testing::read_state(*s.stack, cache_state(point), source, 0, reach);
                check_source_rows(g, source, point, rows, golden_after(first, last));
            }
        }
    });
    CHECK(steps == static_cast<std::int64_t>(to_steps(g, schedule, s.moe.chunk_tokens()).size()));
    for (const ProbeKey& k : keys) {
        REQUIRE_MESSAGE(got.contains({k.layer, k.point}), k.point, " at ", k.layer);
    }
    const Probe& in = got.at({layer, "in"});
    const Probe& out = got.at({layer, "out"});
    CHECK(in.positions == iota(0, end));
    CHECK(out.positions == iota(0, end));

    if (layer == 14) {  // in = engram.in (golden) + the contribution; out = in through the identity stages
        CHECK(differing(out.values.data, in.values.data) == 0);
        std::vector<float> want = g.rows(layer, "engram.in", 0, end).data;
        const HostTensor<float> c = engram_contribution(g, layer, 0, end);
        REQUIRE(want.size() == c.data.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            want[i] += c.data[i];
        }
        const double rel = rel_l2(in.values.data, want);
        MESSAGE(
            "layer 14 in: rel. L2 ",
            rel,
            " to the host's fp32 sum, identical ",
            1.0 - (static_cast<double>(differing(in.values.data, want)) / static_cast<double>(want.size())));
        CHECK(rel <= 1e-6);
    } else {  // the override of in shows at out
        CHECK(differing(out.values.data, g.rows(layer, "in", 0, end).data) == 0);
    }
    for (int L : {0, 20, 39}) {
        CAPTURE(L);
        const Probe& r = got.at({L, "routed.out"});
        CHECK(r.positions == iota(0, end));
        CHECK(differing(r.values.data, g.routed_out(L, 0, end).data) == 0);
    }
    // The source's rows after the last step: every group complete at the last position, or (its own source) the
    // prompt's groups; the rest still the sentinel.
    const std::int64_t groups = layer == source ? g.n_tokens() / ratio : reach;
    for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
        const Probe& c = got.at({source, point});
        CHECK(c.positions == iota(0, reach));
        check_source_rows(g, source, point, c.values.data, groups);
    }
    if (also_out) {  // out := golden out at L shows at in of L + 1
        CHECK(differing(got.at({layer + 1, "in"}).values.data, g.rows(layer, "out", 0, end).data) == 0);
    }
}

}  // namespace

namespace {

// RefMoeHook::cold for s2's rows [start, start + rows) at `layer`, finished: the write is non-blocking, and the hook
// keeps its source only until the next write.
void cold(Shared& s, int layer, std::int64_t start, int rows) {
    s.moe.use(s.s2);
    const Step step{
        .mode = rows == 1 ? Mode::Decode : Mode::Prefill,
        .tokens = golden_tokens(s.s2, start, rows),
        .start_pos = start,
        .logits = Logits::None};
    s.moe.cold(ttiom::dense::MoeInput{
        .step = step, .layer = layer, .rows = rows, .k = 6, .picks = {}, .weights = {}, .x_host = {}});
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
}

// The hook's `routed` of R rows, whole, through combine.
std::vector<float> routed(Shared& s, std::uint32_t R) {
    ttnn::Tensor out = ttnn::zeros(
        ttnn::Shape({1, 1, R, 5'120}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device()),
        tt::tt_metal::MemoryConfig{});
    s.moe.combine(ttiom::dense::MoeDeviceInput{.layer = 39, .x_fp8 = out}, out);  // x_fp8 unused
    return out.to_vector<float>();
}

}  // namespace

TEST_CASE("RefMoeHook: a shorter write leaves the rows a longer one wrote 0") {
    Shared& s = shared();
    cold(s, 39, 0, 100);  // R = 2,048: tile rows [0, 128)
    cold(s, 39, 100, 40);
    const std::vector<float> got = routed(s, 2'048);
    const std::vector<float> want = s.s2.routed_out(39, 100, 40).data;
    CHECK(differing(std::span(got).first(want.size()), want) == 0);
    CHECK(std::all_of(
        got.begin() + static_cast<std::ptrdiff_t>(want.size()), got.end(), [](float v) { return v == 0.0f; }));
}

TEST_CASE("PerLayer s2 at 14, Chunk") { check_per_layer(shared().s2, 14, s2_schedule(Shape::Chunk)); }
TEST_CASE("PerLayer s2 at 14, Rows32") { check_per_layer(shared().s2, 14, s2_schedule(Shape::Rows32)); }
TEST_CASE("PerLayer s2 at 14, Score16") { check_per_layer(shared().s2, 14, s2_schedule(Shape::Score16)); }
TEST_CASE("PerLayer s2 at 14, Chunk then Decode") { check_per_layer(shared().s2, 14, kS2Decode); }
TEST_CASE("PerLayer s2 at 21, Chunk") { check_per_layer(shared().s2, 21, s2_schedule(Shape::Chunk)); }
TEST_CASE("PerLayer s2 at 21, Rows32, also out") { check_per_layer(shared().s2, 21, s2_schedule(Shape::Rows32), true); }
TEST_CASE("PerLayer s2 at 21, Score16") { check_per_layer(shared().s2, 21, s2_schedule(Shape::Score16)); }
TEST_CASE("PerLayer s2 at 21, Chunk then Decode") { check_per_layer(shared().s2, 21, kS2Decode); }
TEST_CASE("PerLayer c1 at 3, Chunk then Decode") { check_per_layer(shared().c1, 3, kC1Decode); }

TEST_CASE("PerLayer s2 at 13, Rows32, also out: in at 14 is golden out at 13 plus the Engram contribution") {
    // The Engram adds at 14 whichever layer PerLayer runs, so its delta must be this step's at 14, not a stale one.
    Shared& s = shared();
    const Golden& g = s.s2;
    const Schedule& schedule = s2_schedule(Shape::Rows32);
    const std::int64_t end = schedule.segments.back().end;
    PerLayer driver(*s.stack, s.moe, s.engram, g, 13);
    driver.also_override("out");
    const std::vector<ProbeKey> keys{{14, "in"}};
    const ProbeMap got = collect(driver, schedule, keys);
    const Probe& in = got.at({14, "in"});
    CHECK(in.positions == iota(0, end));
    std::vector<float> want = g.rows(13, "out", 0, end).data;
    const HostTensor<float> c = engram_contribution(g, 14, 0, end);
    REQUIRE(want.size() == c.data.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        want[i] += c.data[i];
    }
    CHECK(rel_l2(in.values.data, want) <= 1e-6);
}

TEST_CASE("PerLayer s2 at 21, Chunk then Decode: before_step runs once before each step, after the driver's writes") {
    // STACK's dense_long writes layer 20's golden candidates through it, so it must see each step in order and run
    // after the driver's own state writes (here: source 20's compressed rows, golden up to the step's last group).
    Shared& s = shared();
    const Golden& g = s.s2;
    constexpr int kSource = 20;
    const int ratio = kCompressRatio[static_cast<std::size_t>(kSource)];
    const std::int64_t reach = kS2Decode.segments.back().end / ratio;
    for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
        const std::int64_t width = g.compressed(kSource, point, 0, 1).row_size();
        testing::write_state(
            *s.stack,
            cache_state(point),
            kSource,
            0,
            std::vector<float>(static_cast<std::size_t>(reach * width), kSentinel));
    }
    PerLayer driver(*s.stack, s.moe, s.engram, g, 21);
    std::vector<std::pair<char, std::int64_t>> events;  // ('h', the hook's start_pos) or ('p', the probe's first)
    driver.before_step([&](const Step& step) {
        events.emplace_back('h', step.start_pos);
        const std::int64_t last = step.start_pos + static_cast<std::int64_t>(step.tokens.size()) - 1;
        CAPTURE(last);
        for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
            const std::vector<float> rows = testing::read_state(*s.stack, cache_state(point), kSource, 0, reach);
            check_source_rows(g, kSource, point, rows, (last + 1) / ratio);
        }
    });
    const std::vector<ProbeKey> keys{{21, "in"}};
    driver.run(
        kS2Decode, keys, [&](const ProbeKey&, const Probe& p) { events.emplace_back('p', p.positions.front()); });
    std::vector<std::pair<char, std::int64_t>> want;
    for (const Step& step : to_steps(g, kS2Decode, s.moe.chunk_tokens())) {
        want.emplace_back('h', step.start_pos);
        want.emplace_back('p', step.start_pos);
    }
    CHECK(want.size() == 2 * 9);  // the chunk [0, 196) and 8 decode steps
    CHECK(events == want);
}

TEST_CASE("PerLayer: a probe key no point reads throws std::logic_error naming it") {
    Shared& s = shared();
    PerLayer driver(*s.stack, s.moe, s.engram, s.s2, 21);
    const Schedule one{{{Shape::Rows32, 0, 32}}, 0};
    const std::vector<ProbeKey> keys{{21, "no.such.point"}};
    CHECK_THROWS_WITH_AS(collect(driver, one, keys), doctest::Contains("no.such.point"), std::logic_error);

    // The run injected layer 21 only; after it, even one that threw, the hooks inject every layer again.
    cold(s, 39, 0, 1);
    const std::vector<float> got = routed(s, 32);
    const std::vector<float> want = s.s2.routed_out(39, 0, 1).data;
    CHECK(differing(std::span(got).first(want.size()), want) == 0);
}

TEST_CASE("Forced on s2 Score16: the optional overrides unreached, every position's logits arrive once") {
    Shared& s = shared();
    Forced driver(*s.stack, s.moe, s.engram, s.s2);
    std::vector<int> seen(static_cast<std::size_t>(s.s2.end()), 0);
    bool sizes = true;
    const std::vector<ProbeKey> keys{{39, "routed.out"}};
    std::vector<float> routed;  // routed.out at 39, in position order
    driver.run(
        s2_schedule(Shape::Score16),
        keys,
        [&](const ProbeKey&, const Probe& p) {
            routed.insert(routed.end(), p.values.data.begin(), p.values.data.end());
        },
        [&](std::span<const std::int64_t> positions, std::span<const float> logits) {
            sizes = sizes && logits.size() == positions.size() * std::size_t{kVocab};
            for (std::int64_t p : positions) {
                ++seen.at(static_cast<std::size_t>(p));
            }
        });
    CHECK(sizes);
    CHECK(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    CHECK(differing(routed, s.s2.routed_out(39, 0, s.s2.end()).data) == 0);
}
