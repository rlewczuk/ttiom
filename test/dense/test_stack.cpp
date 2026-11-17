// SPDX-License-Identifier: Apache-2.0

// dense_stack: STACK's default cases (002-ENGINE/DENSE/STACK spec § Default cases) on the fixture's stack opened at all
// 40 layers with Config{} (context 131,072), every stage real, on the golden set s2 (T 200, D 204). Expected values
// are the golden points and REF's reports (per-layer, forced), the trace contract (replayed = eager, bitwise) and the
// Epic's hook contract; the padding run is compared with its own zero-junk run.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <vector>

#include "block_checks.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "stack_cases.hpp"

using namespace ttiom::test::dense;
namespace testing = ttiom::dense::testing;

namespace {

constexpr std::int64_t kChunk = 150;  // the padded chunk of allocation and hooks and padding

[[maybe_unused]] const bool configured = [] {
    configure_stack();
    return true;
}();

}  // namespace

TEST_SUITE("stack") {
    // The entry's one open: 40 layers of dense weights, the embedding, the chunk warm-up and the 81 captures with
    // every stage real (23.2 s quiet, 243 s at io full avg60 40–48 during a 289 GB write to the Model Directory disk,
    // 004-IQUANTS/QUICKCHECK-SLOW-UNDER-CODED-PACK-IO; the entry's recorded exception at its registration).
    TEST_CASE("STACK: open") {
        const auto start = std::chrono::steady_clock::now();
        StackCase c;
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        check_open(*c, took.count());
    }

    // forced and per-layer at 0 and 20 run in dense_stack_full only (plan.md Decision 10).
    TEST_CASE("STACK: per-layer s2 at 2") {
        StackCase c;
        const Timed t("STACK: per-layer s2 at 2");
        check_per_layer(*c, c->s2, "s2", 2, schedules_of("s2"));
    }

    // From position 0: a Score Window and 8 Decode steps, no chunk (plan.md Decision 10). 30.9 s quiet: each of the 9
    // steps runs once eagerly at 40 layers (~3 s each); the traced run is ms.
    TEST_CASE("STACK: replay = eager") {
        StackCase c;
        const Timed t("STACK: replay = eager");
        check_replay_equals_eager(*c, c->s2, sequence(c->s2.tokens(), 0, 0, 8));
    }

    // The chunk [0,150) that hooks and padding runs too, a Score Window [150,166) and a Decode step at 166. 15.4 s
    // quiet: the eager chunk twice (warm-up, then measured under graph capture).
    TEST_CASE("STACK: allocation") {
        StackCase c;
        const Timed t("STACK: allocation");
        check_allocation(*c, c->s2, sequence(c->s2.tokens(), kChunk, 0, 1));
    }

    // docs/architecture.md § 4.3 item 5 after a prefill chunk with the real stages and the Padding hooks.
    TEST_CASE("STACK: transients") {
        StackCase c;
        const Timed t("STACK: transients");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->stack.run(golden_step(c->s2, ttiom::dense::Mode::Prefill, 0, 200));
        expect_no_buffer_in_transients(device(), c.log(), testing::trace_ids(c->stack));
    }

    // The allocation case's chunk [0,150), Prefill [150,175), Score Window [175,191), Decode at 191: all four kinds.
    // 28.5 s quiet: the four steps eagerly at 40 layers, twice (zero junk, then junk).
    TEST_CASE("STACK: hooks and padding") {
        StackCase c;
        const Timed t("STACK: hooks and padding");
        check_hooks_and_padding(*c, c->s2, sequence(c->s2.tokens(), kChunk, 25, 1));
    }
}
