// SPDX-License-Identifier: Apache-2.0

// dense_head_full (long): HEAD's breadth (HEAD spec § _full) on dense-fast's 9 layers, so the seed repeat runs the
// real stages there: golden s2 and c1 over every dense-fast schedule, REF's `per-layer` logits printed for s2, and
// the seed repeat on c1.

#include <doctest/doctest.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

#include "block_checks.hpp"
#include "fixture.hpp"
#include "head_checks.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Sampling;
using ttiom::dense::Step;

namespace {

constexpr std::int64_t kPrompt = 1776;
constexpr int kDecodeSteps = 256;

// One c1 run: a chunk [0, 1776) with Logits::Last, then 256 traced Decode steps to 2,032, each fed the token sample()
// drew after the step before. The Ref hooks inject by position, whatever the tokens.
std::vector<std::int32_t> seed_run(Blocks& b) {
    const Sampling settings{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
    Step prefill = golden_step(b.c1, Mode::Prefill, 0, kPrompt);
    prefill.logits = Logits::Last;
    b.stack.run(prefill);
    std::vector<std::int32_t> tokens{b.stack.sample(settings)};
    std::array<std::int32_t, 1> fed{};
    for (int i = 0; i < kDecodeSteps; ++i) {
        fed[0] = tokens.back();
        b.stack.run(Step{.mode = Mode::Decode, .tokens = fed, .start_pos = b.stack.position(), .logits = Logits::Last});
        tokens.push_back(b.stack.sample(settings));
    }
    return tokens;
}

}  // namespace

TEST_SUITE("head") {
    TEST_CASE("HEAD full: golden s2 and c1") {
        BlocksCase c;
        const Timed t("HEAD full: golden s2 and c1");
        for (const Golden* g : {&c->s2, &c->c1}) {
            CAPTURE(g->set());
            check_head_golden(*c, *g, schedules_of(g->set()), g == &c->s2);
        }
    }

    // ≈ 42 s at load 1.4 (spec estimate 15-20 s): 512 traced Decode steps at ≈ 70 ms with the Ref hooks' host work, and
    // two 1,776-row chunks; opt-in for it (spec § _full).
    TEST_CASE("HEAD full: seed repeat") {
        BlocksCase c;
        c->ref_moe.use(c->c1);
        c->ref_engram.use(c->c1);
        const auto start = std::chrono::steady_clock::now();
        const std::vector<std::int32_t> first = seed_run(*c);
        c->stack.reset();
        const std::vector<std::int32_t> second = seed_run(*c);
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        std::clog << "HEAD full: seed repeat, two runs of " << first.size() << " tokens: " << took.count() << " s\n";
        CHECK(first == second);
    }
}
