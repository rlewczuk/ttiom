// SPDX-License-Identifier: Apache-2.0

// dense_sessions_model (002-ENGINE/BATCH/ROWS/MODEL-RUNS): the 40-layer stack at Config{.context_length = 16,384,
// .sessions = 32}, every stage real, zero MoE and Engram under the Padding hooks. 32 Sessions prefill P_k = 12,000 −
// 373 · k tokens in round-robin chunks, decode 64 steps together, then the 4 checked Sessions 16 more. Sessions 0, 1,
// 16 and 31 (both parities, the longest, the last slot) give the same logits bits as each alone in slot (c + 16) mod
// 32 (docs/architecture.md § 8.2.5, 8.2.7 row 9). It prints each phase's step walls: the throughput at 32, 4 and 1
// Sessions decoding. A host case checks the plans first.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "model_stack.hpp"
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
constexpr int kSessions = 32;
constexpr int kChunk = 2'048;
constexpr int kDecode32 = 64, kDecode4 = 16;
constexpr int kChecked[] = {0, 1, 16, 31};
const Config kConfig{.context_length = 16'384, .chunk_tokens = kChunk, .sessions = kSessions};

std::int64_t prompt_length(int k) { return 12'000 - (373 * static_cast<std::int64_t>(k)); }

// The chunks of a prompt (rule 5 of § 8.2.5): ⌊P / 2,048⌋ of 2,048, then the tail. Every tail here is over 32 rows
// (71 .. 1,943), so it is a chunk too; the host case checks it.
std::vector<int> chunks(std::int64_t p) {
    std::vector<int> out(static_cast<std::size_t>(p / kChunk), kChunk);
    if (p % kChunk != 0) {
        out.push_back(static_cast<int>(p % kChunk));
    }
    return out;
}

// Spec § dense_sessions_model: the chunks round-robin over the Sessions with prompt left (Logits::None but each
// Session's last, Logits::Last), 64 decode steps of all 32 Sessions (the checked Sessions' rows marked), then 16 of
// the checked Sessions only.
Plan model_plan(TokenFn tokens) {
    Plan p(std::move(tokens));
    std::vector<std::int64_t> done(kSessions, 0);
    for (bool left = true; left;) {
        left = false;
        for (int k = 0; k < kSessions; ++k) {
            const std::int64_t total = prompt_length(k), at = done[static_cast<std::size_t>(k)];
            if (at == total) {
                continue;
            }
            const int rows = static_cast<int>(std::min<std::int64_t>(kChunk, total - at));
            p.step({{k, Mode::Prefill, at, rows}}, at + rows == total ? Logits::Last : Logits::None);
            done[static_cast<std::size_t>(k)] = at + rows;
            left = true;
        }
    }
    const auto checked = [](int k) {
        return std::find(std::begin(kChecked), std::end(kChecked), k) != std::end(kChecked);
    };
    for (int i = 0; i < kDecode32; ++i) {
        std::vector<Part> parts;
        parts.reserve(kSessions);
        for (int k = 0; k < kSessions; ++k) {
            parts.push_back({k, Mode::Decode, prompt_length(k) + i, 1, checked(k)});
        }
        p.step(std::move(parts), Logits::All);
    }
    for (int i = kDecode32; i < kDecode32 + kDecode4; ++i) {
        std::vector<Part> parts;
        for (const int k : kChecked) {
            parts.push_back({k, Mode::Decode, prompt_length(k) + i, 1});
        }
        p.step(std::move(parts), Logits::All);
    }
    return p;
}

std::size_t prefill_steps() {
    std::size_t n = 0;
    for (int k = 0; k < kSessions; ++k) {
        n += chunks(prompt_length(k)).size();
    }
    return n;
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

// check_step over the plan's steps, each Session's position tracked as the stack does; the final positions.
std::vector<std::int64_t> check_plan(const Plan& plan) {
    std::vector<std::int64_t> positions(kSessions, 0);
    const std::vector<Step> steps = plan.steps();
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(i);
        REQUIRE(plan.resets_before(i).empty());
        CHECK_NOTHROW(ttiom::dense::check_step(steps[i], positions, kConfig, kVocab));
        ttiom::dense::advance_positions(steps[i], positions);
    }
    return positions;
}

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_MODEL_DIR"));
    return dir;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// A phase's step walls [first, last) of a record: median, p10, p90 and rows/s at `rows` a step.
void print_phase(const std::string& name, const Record& r, std::size_t first, std::size_t last, double rows) {
    std::vector<double> ms(
        r.step_ms.begin() + static_cast<std::ptrdiff_t>(first), r.step_ms.begin() + static_cast<std::ptrdiff_t>(last));
    std::sort(ms.begin(), ms.end());
    const auto at = [&](double q) {
        return ms[static_cast<std::size_t>(std::lround(q * static_cast<double>(ms.size() - 1)))];
    };
    double sum = 0;
    for (const double m : ms) {
        sum += m;
    }
    std::cout << std::format(
        "dense_sessions_model {}: {} steps, step wall median {:.2f} ms, p10 {:.2f}, p90 {:.2f}, sum {:.1f} s, {:.1f} "
        "rows/s at the median\n",
        name,
        ms.size(),
        at(0.5),
        at(0.1),
        at(0.9),
        sum / 1e3,
        rows * 1e3 / at(0.5));
}

// The stack: all 40 layers, every stage real, the Padding hooks over zero MoE and Engram (junk zero).
struct Rig {
    Rig() {
        (void)model_dir();
        const auto t0 = std::chrono::steady_clock::now();
        stack = testing::open(device(), model_dir(), kConfig, moe, &engram, {});
        std::cout << std::format("dense_sessions_model open: {:.1f} s\n", seconds_since(t0));
        stack->memory().print(std::cout);
    }
    CallLog log;
    ZeroMoeHook zero_moe;
    ZeroEngramHook zero_engram;
    PaddingMoeHook moe{log, zero_moe};
    PaddingEngramHook engram{log, zero_engram};
    std::unique_ptr<LayerStack> stack;
};

}  // namespace

TEST_SUITE("dense_sessions_model") {
    TEST_CASE("dense_sessions_model: the plan and its alone plans pass check_step") {
        const Plan plan = model_plan(synthetic);
        CHECK(prefill_steps() == 113);
        CHECK(plan.steps().size() == 113 + kDecode32 + kDecode4);
        for (int k = 0; k < kSessions; ++k) {
            CAPTURE(k);
            CHECK(chunks(prompt_length(k)).back() > 32);  // no short-prompt part
        }
        const std::vector<std::int64_t> end = check_plan(plan);
        for (int k = 0; k < kSessions; ++k) {
            const bool checked = std::find(std::begin(kChecked), std::end(kChecked), k) != std::end(kChecked);
            CHECK(end[static_cast<std::size_t>(k)] == prompt_length(k) + kDecode32 + (checked ? kDecode4 : 0));
        }
        CHECK(end[0] < kConfig.context_length);
        for (const Plan::Entry& e : plan.entries()) {
            if (e.parts.size() > 1) {
                CHECK(e.logits == Logits::All);
            }
        }
        for (const int c : kChecked) {
            CAPTURE(c);
            const int slot = (c + 16) % kSessions;
            CHECK(plan.logit_rows_of(c) == 1 + kDecode32 + kDecode4);
            const Plan alone = plan.alone(c, slot);
            const std::vector<std::int64_t> alone_end = check_plan(alone);
            CHECK(alone_end[static_cast<std::size_t>(slot)] == end[static_cast<std::size_t>(c)]);
            CHECK(alone.logit_rows_of(slot) == 1 + kDecode32 + kDecode4);
            CHECK(alone.steps().size() == chunks(prompt_length(c)).size() + kDecode32 + kDecode4);
        }
    }

    // Spec § Budget: ≈ 10 min, under 22.5 (the registration's comment).
    TEST_CASE("dense_sessions_model: 32 Sessions at 16K, each checked Session the same bits as alone") {
        const auto t_all = std::chrono::steady_clock::now();
        std::cout << "dense_sessions_model start: " << machine_state() << "\n";
        Rig rig;
        LayerStack& stack = *rig.stack;
        const auto after = [&](std::size_t) { rig.log.calls.clear(); };

        const Plan plan = model_plan(prompt_token);
        const std::size_t n_prefill = prefill_steps();
        auto t0 = std::chrono::steady_clock::now();
        const Record multi = run(stack, plan, after);
        std::cout << std::format("dense_sessions_model multi run: {:.1f} s\n", seconds_since(t0));
        double prefill_s = 0, prefill_rows = 0;
        for (std::size_t i = 0; i < n_prefill; ++i) {
            prefill_s += multi.step_ms[i] / 1e3;
        }
        for (int k = 0; k < kSessions; ++k) {
            prefill_rows += static_cast<double>(prompt_length(k));
        }
        // The prefill phase ends on a Logits::Last chunk, which syncs: its sum is the phase's wall.
        std::cout << std::format(
            "dense_sessions_model prefill phase: {} chunks, {:.1f} s, {:.1f} rows/s\n",
            n_prefill,
            prefill_s,
            prefill_rows / prefill_s);
        print_phase("prefill chunks", multi, 0, n_prefill, kChunk);
        print_phase("decode, 32 Sessions", multi, n_prefill, n_prefill + kDecode32, 32);
        print_phase("decode, 4 Sessions", multi, n_prefill + kDecode32, multi.step_ms.size(), 4);

        t0 = std::chrono::steady_clock::now();
        for (const int c : kChecked) {
            CAPTURE(c);
            const int slot = (c + 16) % kSessions;
            const Plan alone = plan.alone(c, slot);
            const Record rec = run(stack, alone, after);
            expect_equal(multi, c, rec, slot);
            CHECK(multi.rows_of(c) == 1 + kDecode32 + kDecode4);
            CHECK(rec.rows_of(slot) == 1 + kDecode32 + kDecode4);
            std::cout << std::format(
                "dense_sessions_model: S{} alone in slot {}: {} logits rows compared ({} last-chunk, {} decode)\n",
                c,
                slot,
                multi.rows_of(c),
                1,
                kDecode32 + kDecode4);
            const std::size_t n_chunks = chunks(prompt_length(c)).size();
            print_phase(std::format("S{} alone, chunks", c), rec, 0, n_chunks, kChunk);
            print_phase(std::format("S{} alone, decode, 1 Session", c), rec, n_chunks, rec.step_ms.size(), 1);
        }
        std::cout << std::format("dense_sessions_model alone runs: {:.1f} s\n", seconds_since(t0));
        std::cout << std::format(
            "dense_sessions_model end: {}; total {:.1f} s\n", machine_state(), seconds_since(t_all));
    }
}
