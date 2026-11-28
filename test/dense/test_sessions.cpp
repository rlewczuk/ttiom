// SPDX-License-Identifier: Apache-2.0

// dense_sessions (002-ENGINE/BATCH/ROWS/SESSIONS-TEST): the 40-layer stack, every stage real, zero MoE and Engram
// under the Padding hooks, serving several Sessions in mixed steps. Case 1 (4 Sessions): every step's logits and the
// final KV traced = eager, and each Session's logits rows and state rows the same bits as that Session's run alone in
// another slot (docs/architecture.md § 8.2.7 row 4). Case 2 (32 Sessions): the 81 captures in the trace region and
// § 4.3's no allocation inside a step. Each case opens its own stack: they are two configurations. The cases share one
// upload of the weights and one embedding table (testing::OpenOptions::weights, 006-CACHE/DEVICE-TESTS-241S), so only
// the first open of the binary reads them from the Device Pack. A host case checks the plans first.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "alloc_check.hpp"
#include "dense/embedding.hpp"
#include "dense/layer_table.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "padding_hooks.hpp"
#include "sessions.hpp"
#include "stack_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::dense::Config;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using namespace ttiom::test::dense;  // NOLINT(google-build-using-namespace)
namespace testing = ttiom::dense::testing;

namespace {

constexpr int kVocab = 129'280;
constexpr std::int64_t kContext = 4'096;
constexpr int kChunkTokens = 2'048;

Config config(int sessions) {
    return Config{.context_length = kContext, .chunk_tokens = kChunkTokens, .sessions = sessions};
}

// Case 1's plan (spec § Case 1): M1, M2, the chunk C, M3, reset(0), M4 (Session 0's restart on stream 4), M5.
Plan case1_plan(TokenFn tokens) {
    Plan p(std::move(tokens));
    p.step({{0, Mode::Prefill, 0, 20}, {1, Mode::Prefill, 0, 12}}, Logits::All);  // M1
    p.step({{0, Mode::Decode, 20, 1}, {1, Mode::Score, 12, 16}, {2, Mode::Prefill, 0, 15, false}},
           Logits::All);                                    // M2
    p.step({{2, Mode::Prefill, 15, 1'100}}, Logits::Last);  // C: past 512 compressed rows at both ratios
    p.step(
        {{0, Mode::Decode, 21, 1}, {1, Mode::Decode, 28, 1}, {2, Mode::Decode, 1'115, 1}, {3, Mode::Prefill, 0, 29}},
        Logits::All);  // M3: even and odd positions in one step
    p.reset(0);
    p.step(
        {{0, Mode::Prefill, 0, 16, true, 4},
         {1, Mode::Decode, 29, 1},
         {2, Mode::Decode, 1'116, 1},
         {3, Mode::Decode, 29, 1}},
        Logits::All);  // M4
    p.step(
        {{0, Mode::Decode, 16, 1, true, 4},
         {1, Mode::Decode, 30, 1},
         {2, Mode::Decode, 1'117, 1},
         {3, Mode::Decode, 30, 1}},
        Logits::All);  // M5: Session 2's odd row pools with the state slot M4's even row left
    return p;
}
constexpr std::int64_t kCase1End[4] = {17, 31, 1'118, 31};  // each Session's position after M5
constexpr std::int64_t kCase1Logits[4] = {39, 31, 4, 31};   // each Session's logits rows

// Case 2's plan (spec § Case 2): B1, the mixed step B2, the chunk B3.
Plan case2_plan(TokenFn tokens) {
    Plan p(std::move(tokens));
    p.step({{0, Mode::Prefill, 0, 8}, {7, Mode::Prefill, 0, 8}, {19, Mode::Prefill, 0, 12}}, Logits::All);
    p.step(
        {{0, Mode::Decode, 8, 1}, {7, Mode::Score, 8, 16}, {19, Mode::Prefill, 12, 12}, {31, Mode::Prefill, 0, 3}},
        Logits::All);
    p.step({{19, Mode::Prefill, 24, 500}}, Logits::Last);
    return p;
}

std::int32_t synthetic(int stream, std::int64_t p) {
    return static_cast<std::int32_t>(((std::int64_t{stream} * 7'919) + (p * 37)) % 50'000) + 3;
}

// l1-inject's prompt ids (as dense_128k), stream k from offset 997 · k.
std::int32_t prompt_token(int stream, std::int64_t p) {
    static const std::vector<std::int32_t> prompt = [] {
        const Golden g = Golden::open("l1-inject");
        return std::vector<std::int32_t>(g.tokens().begin(), g.tokens().begin() + g.n_tokens());
    }();
    return prompt[static_cast<std::size_t>(
        ((std::int64_t{997} * stream) + p) % static_cast<std::int64_t>(prompt.size()))];
}

// check_step over the plan's entries, each Session's position tracked as the stack does.
void check_plan(const Plan& plan, int sessions) {
    const Config c = config(sessions);
    std::vector<std::int64_t> positions(static_cast<std::size_t>(sessions), 0);
    const std::vector<Step> steps = plan.steps();
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        for (const int s : plan.resets_before(i)) {
            positions.at(static_cast<std::size_t>(s)) = 0;
        }
        CHECK_NOTHROW(ttiom::dense::check_step(steps[i], positions, c, kVocab));
        ttiom::dense::advance_positions(steps[i], positions);
    }
}

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ttiom::ModelDir::open(path);
    }();
    return dir;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// One upload of the 40 layers' weights for both cases (testing::OpenOptions::weights), made on first use so that
// either case runs alone, and released before the device closes.
std::shared_ptr<const ttiom::dense::Weights> shared_weights() {
    static std::shared_ptr<const ttiom::dense::Weights> weights = [] {
        const auto t0 = std::chrono::steady_clock::now();
        auto w = std::make_shared<const ttiom::dense::Weights>(device(), model_dir().device_pack(), std::nullopt, true);
        std::cout << std::format("dense_sessions weights (40 layers, both cases): {:.1f} s\n", seconds_since(t0));
        before_device_close([] { weights.reset(); });
        return w;
    }();
    return weights;
}

// One embedding table for both opens.
std::shared_ptr<const ttiom::dense::EmbeddingTable> embedding() {
    static const auto table =
        std::make_shared<const ttiom::dense::EmbeddingTable>(model_dir().device_pack(), model_dir().embedding());
    return table;
}

// The stack of a case, all 40 layers with every stage real, the Padding hooks over zero MoE and Engram (junk zero),
// on the shared weights and embedding: checked to be those, with every layer and the top, so a short Weights cannot
// turn stages into identity.
struct Rig {
    explicit Rig(int sessions) {
        (void)model_dir();  // the Model Directory (or the skip) before the device
        const testing::OpenOptions options{.embedding = embedding(), .weights = shared_weights()};
        const auto t0 = std::chrono::steady_clock::now();
        stack = testing::open(device(), model_dir(), config(sessions), moe, &engram, options);
        std::cout << std::format(
            "dense_sessions open at {} Sessions (weights shared): {:.1f} s\n", sessions, seconds_since(t0));
        const ttiom::dense::Weights& w = testing::weights(*stack);
        CHECK(&w == shared_weights().get());
        const int layers = testing::layer_table(*stack).num_layers();
        CHECK(layers == 40);
        for (int L = 0; L < layers; ++L) {
            CAPTURE(L);
            CHECK(w.has_layer(L));
        }
        CHECK(w.has_top());
    }
    CallLog log;
    ZeroMoeHook zero_moe;
    ZeroEngramHook zero_engram;
    PaddingMoeHook moe{log, zero_moe};
    PaddingEngramHook engram{log, zero_engram};
    std::unique_ptr<LayerStack> stack;
};

// session_state's bytes from the layout: per layer min(p, 128) ring rows; at a KV source n = ceil(p / r) compressed
// rows and index keys, n / 32 · 32 TILE-copy rows as bf16, and at ratio 2 two fp32 state rows.
std::size_t state_bytes(const ttiom::dense::LayerTable& table, std::int64_t p) {
    std::size_t sum = 0;
    for (int l = 0; l < table.num_layers(); ++l) {
        const ttiom::dense::LayerInfo& info = table[l];
        sum += static_cast<std::size_t>(std::min<std::int64_t>(p, 128)) * 512 * 2;
        if (info.owns_kv) {
            const auto n = static_cast<std::size_t>((p + info.compress_ratio - 1) / info.compress_ratio);
            sum += (n * 512 * 2) + (n * 128 * 2) + (n / 32 * 32 * 128 * 2) + (info.compress_ratio == 2 ? 2 * 4'096 : 0);
        }
    }
    return sum;
}

}  // namespace

TEST_CASE("Plan: case 1's and case 2's plans and their alone plans pass check_step") {
    const Plan one = case1_plan(synthetic);
    check_plan(one, 4);
    for (int s = 0; s < 4; ++s) {
        CAPTURE(s);
        CHECK(one.logit_rows_of(s) == kCase1Logits[s]);
        check_plan(one.alone(s, 3 - s), 4);
        CHECK(one.alone(s, 3 - s).logit_rows_of(3 - s) == kCase1Logits[s]);
    }
    const Plan two = case2_plan(synthetic);
    check_plan(two, 32);
    for (const int s : {0, 7, 19, 31}) {
        check_plan(two.alone(s, 31 - s), 32);
    }

    // Session 2 alone in slot 1: M2's unmarked prompt reads no logits, then C, M3, M4, M5; no reset; stream 2's tokens.
    const Plan a2 = one.alone(2, 1);
    REQUIRE(a2.entries().size() == 5);
    CHECK(a2.entries()[0].logits == Logits::None);
    CHECK(a2.entries()[1].logits == Logits::Last);
    CHECK(a2.entries()[1].tokens.size() == 1'100);
    for (const Plan::Entry& e : a2.entries()) {
        CHECK(!e.reset);
        CHECK(e.logit_rows.empty());
        for (std::size_t r = 0; r < e.tokens.size(); ++r) {
            CHECK(e.sessions[r] == 1);
            CHECK(e.tokens[r] == synthetic(2, e.positions[r]));
        }
    }
    // Session 0 alone in slot 3: its reset between M3 and M4, the restart on stream 4.
    const Plan a0 = one.alone(0, 3);
    REQUIRE(a0.entries().size() == 6);
    CHECK(a0.entries()[3].reset == 3);
    CHECK(a0.resets_before(3) == std::vector<int>{3});
    CHECK(a0.entries()[4].tokens.front() == synthetic(4, 0));
    CHECK(one.resets_before(3) == std::vector<int>{});
    CHECK(one.resets_before(4) == std::vector<int>{0});
    // M2's marks: the decode row and the score window, not Session 2's prompt.
    const Plan::Entry& m2 = one.entries()[1];
    REQUIRE(m2.logit_rows.size() == 32);
    CHECK(std::count(m2.logit_rows.begin(), m2.logit_rows.end(), 1) == 17);
    CHECK(m2.logit_rows[17] == 0);
}

// Spec § Case 1. 20.1 s in a Quickcheck at load 1.5-4.5, io full avg60 4.4-8.0 (2026-11-28,
// 006-CACHE/DEVICE-TESTS-241S; 20.2 s at load 10-13.5): the shared weights' upload on first use (13.9 s), the open at 4
// Sessions on them (1.4 s), the plan's eager and traced passes (3.5 s) and the four alone runs (2.3 s). 20.2 s with its
// own 40-layer open (14.3 s), io 5-9, 2026-11-21.
TEST_CASE("Case 1: 4 Sessions in mixed steps: traced = eager, and each Session the same bits as alone in slot 3 - s") {
    Rig rig(4);
    LayerStack& stack = *rig.stack;
    const Plan plan = case1_plan(prompt_token);
    const std::vector<Step> steps = plan.steps();

    Record multi;
    std::vector<Snapshot> multi_state(4);
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<ReplayMismatch> mismatches = replay_mismatches(
        stack,
        steps,
        {},
        nullptr,
        [&](bool replay, std::size_t i) {
            rig.log.calls.clear();
            if (!replay) {
                return;
            }
            record_step(stack, plan, i, multi);
            if (i + 1 == steps.size()) {
                for (int s = 0; s < 4; ++s) {
                    CHECK(stack.position(s) == kCase1End[s]);
                    multi_state[static_cast<std::size_t>(s)] = session_state(stack, s, kCase1End[s]);
                }
            }
        },
        [&](bool, std::size_t i) {
            for (const int s : plan.resets_before(i)) {
                stack.reset(s);
            }
        });
    std::cout << std::format("dense_sessions eager and traced passes: {:.1f} s\n", seconds_since(t0));
    for (const ReplayMismatch& m : mismatches) {
        INFO(std::format("step {}, {}", m.step, m.name));
        FAIL_CHECK("replayed differs from eager at " << m.where);
    }

    t0 = std::chrono::steady_clock::now();
    const ttiom::dense::LayerTable& table = testing::layer_table(stack);
    for (int s = 0; s < 4; ++s) {
        CAPTURE(s);
        const int slot = 3 - s;
        const Record alone = run(stack, plan.alone(s, slot));
        rig.log.calls.clear();
        expect_equal(multi, s, alone, slot);
        CHECK(stack.position(slot) == kCase1End[s]);
        const Snapshot state = session_state(stack, slot, kCase1End[s]);
        expect_equal(multi_state[static_cast<std::size_t>(s)], state);
        const std::size_t bytes = bytes_of(state);
        std::cout << std::format(
            "dense_sessions: S{} {} logits rows, {} state bytes compared\n", s, multi.rows_of(s), bytes);
        CHECK(multi.rows_of(s) == plan.logit_rows_of(s));
        CHECK(alone.rows_of(slot) == plan.logit_rows_of(s));
        CHECK(bytes > 0);
        CHECK(bytes == state_bytes(table, kCase1End[s]));
    }
    std::cout << std::format("dense_sessions alone runs: {:.1f} s\n", seconds_since(t0));
}

// Spec § Case 2. 4.3 s (the same Quickcheck): the open at 32 Sessions on the shared weights (1.5 s) and the plan
// twice; alone, it uploads them first (+12.7 s). 14.8 s quiet with its own 40-layer open (13.5 s), 2026-11-14.
TEST_CASE("Case 2: 32 Sessions: the 81 captures fit the trace region, and a step allocates nothing") {
    Rig rig(32);
    LayerStack& stack = *rig.stack;
    ttnn::MeshDevice& dev = stack.device();

    const ttiom::dense::TraceStats& stats = testing::trace_stats(stack);
    std::ostringstream summary;
    stats.print_summary(summary);
    std::cout << std::format(
        "dense_sessions traces: {} B ({:.1f} MiB); {}",
        stats.total_bytes,
        static_cast<double>(stats.total_bytes) / (1 << 20),
        summary.str());
    CHECK(stats.bytes.size() == 81);
    CHECK(stats.total_bytes <= ttiom::dense::DeviceConfig{}.trace_region_bytes);

    const Plan plan = case2_plan(prompt_token);
    (void)run(stack, plan);  // warm-up
    rig.log.calls.clear();
    const std::vector<Step> steps = plan.steps();
    const auto step = [&](const Step& s) {
        stack.run(s);
        stack.logits();
    };
    step(steps.at(0));
    for (std::size_t i = 1; i < steps.size(); ++i) {
        const bool chunk = steps[i].tokens.size() > 32;
        const std::string name = chunk ? "B3 chunk" : "B2 mixed";
        CAPTURE(name);
        GraphPeak peak{};
        const auto [before, after] =
            allocation_around(dev, [&] { peak = graph_peak(dev, [&] { step(steps[i]); }); }, name);
        std::cout << std::format(
            "dense_sessions graph peak, {}: {} buffer allocations, dram peak {} B, l1 peak {} B\n",
            name,
            peak.buffer_allocations,
            peak.dram_peak_bytes,
            peak.l1_peak_bytes);
        CHECK(after.dram == before.dram);
        CHECK(after.l1 == before.l1);
        if (chunk) {
            CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
        } else {
            CHECK(peak.buffer_allocations == 0);
        }
        rig.log.calls.clear();
    }
}
