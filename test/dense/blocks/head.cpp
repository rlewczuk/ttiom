// SPDX-License-Identifier: Apache-2.0

// HEAD's default cases in dense_blocks (HEAD spec § Default cases): golden s2, ttnn::argmax's ties, logits() and
// sample() on the traced path, replay = eager and no allocation, on the fixture's stack. dense_head_full runs the
// golden check (head_checks.hpp) on more sets and the seed repeat.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/sampling.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "fixture.hpp"
#include "head_checks.hpp"
#include "metrics.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::EagerMode;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Sampling;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

// After a traced step: logits() has the size Step::logits asks for; sample() at temperature 0 is argmax_out's one
// value, which is the host argmax of the last valid row's logits; sample() with settings is sample_logits over that row
// at position(), with logits() called before (read_first) or not.
void check_logits_and_sample(Blocks& b, const Step& step, bool read_first) {
    const auto rows = static_cast<std::size_t>(step.tokens.size());
    CAPTURE(step.start_pos);
    b.stack.run(step);
    std::vector<float> last;
    if (read_first) {
        const auto logits = b.stack.logits();
        const std::size_t want = step.logits == Logits::All ? rows * kVocab : step.logits == Logits::Last ? kVocab : 0;
        REQUIRE(logits.size() == want);
        last.assign(logits.end() - kVocab, logits.end());
    } else {
        REQUIRE(b.stack.logits().empty());
    }
    const Sampling settings{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
    const std::int32_t drawn = b.stack.sample(settings);  // before any further read in this step
    const std::int32_t greedy = b.stack.sample(Sampling{.temperature = 0.0f});
    ttiom::dense::Buffers& buffers = testing::buffers(b.stack, 32);
    const std::vector<std::uint32_t> ids = buffers.get("argmax_out").to_vector<std::uint32_t>();
    if (!read_first) {
        const std::vector<float> all = buffers.get("logits_rm").to_vector<float>();
        last.assign(
            all.begin() + static_cast<std::ptrdiff_t>((rows - 1) * kVocab),
            all.begin() + static_cast<std::ptrdiff_t>(rows * kVocab));
    }
    REQUIRE(ids.size() == 1);
    CHECK(greedy == static_cast<std::int32_t>(ids[0]));
    CHECK(greedy == argmax(last));
    CHECK(drawn == ttiom::dense::sample_logits(last, settings, b.stack.position()));
    CHECK(b.stack.position() == step.start_pos + static_cast<std::int64_t>(rows));
}

}  // namespace

TEST_SUITE("head") {
    // ≈ 2.0 s quiet: 28 eager steps, 16.5 MB of logits read back at each 32-row step. The host compare (KL over 409
    // rows in double) overlaps the next schedule's steps (head_checks.cpp).
    TEST_CASE("HEAD: golden s2") {
        BlocksCase c;
        Timed t("HEAD: golden s2");
        check_head_golden(*c, c->s2, schedules_of("s2"));
    }

    // HEAD's crucial path: the argmax runs on the step's last valid row only, and ttnn::argmax gives ties to the lower
    // id (spec § Head). Two eager 2-row Prefills at R = 32 (plan.md Decision 6): row 0 holds a larger decoy maximum at
    // id 500, which catches a wrong row; row 1 is tied at ids 3 and 129,279, then at 70,000 and 70,001.
    TEST_CASE("HEAD: greedy ties") {
        BlocksCase c;
        Timed t("HEAD: greedy ties");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        struct Tie {
            std::size_t a, b;
            std::int32_t want;
        };
        for (const Tie tie : {Tie{3, kVocab - 1, 3}, Tie{70'000, 70'001, 70'000}}) {
            CAPTURE(tie.want);
            std::vector<float> logits(std::size_t{2} * kVocab, -1.0f);
            logits[500] = 2.0f;
            logits[kVocab + tie.a] = 1.0f;
            logits[kVocab + tie.b] = 1.0f;
            EagerMode mode;
            mode.only_layer(39);
            mode.override("logits", kTop, logits);
            mode.probe("argmax", kTop);
            {
                Eager eager(c->stack, mode);
                c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 2));
            }
            const std::span<const std::int32_t> got = mode.probed_indices("argmax", kTop);
            REQUIRE(got.size() == 1);
            CHECK(got[0] == tie.want);
        }
    }

    // The only default device check of sample()'s two paths and of logits()'s sizes on the traced stack (spec § Default
    // cases): a Decode step with Last, a Score Window with All, one with None (sample() reads the row itself).
    TEST_CASE("HEAD: logits and sample") {
        BlocksCase c;
        Timed t("HEAD: logits and sample");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        const Golden& g = c->s2;
        c->stack.run(golden_step(g, Mode::Prefill, 0, 20));
        Step decode = golden_step(g, Mode::Decode, 20, 1);
        decode.logits = Logits::Last;
        check_logits_and_sample(*c, decode, true);
        Step all = golden_step(g, Mode::Score, 21, 16);
        all.logits = Logits::All;
        check_logits_and_sample(*c, all, true);
        check_logits_and_sample(*c, golden_step(g, Mode::Score, 37, 16), false);
    }

    // Replay and allocation: one run each, shared with the other parts' cases of the same name (block_checks.hpp).
    TEST_CASE("HEAD: replay equals eager") {
        BlocksCase c;
        check_replay(*c, "head");
    }

    TEST_CASE("HEAD: no allocation") {
        BlocksCase c;
        check_no_allocation(*c);
    }
}
