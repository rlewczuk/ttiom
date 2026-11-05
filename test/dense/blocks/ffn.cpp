// SPDX-License-Identifier: Apache-2.0

// FFN's default cases in dense_blocks (FFN spec § Default cases): the router, the Shared Expert and Shared + routed
// at layer 0 against golden s2, the padding rows, Shared + routed bitwise at every fixture layer, replay = eager and
// no allocation, on the fixture's stack. The router and the Shared Expert take the same path at every layer, so one
// layer is enough for the golden case; dense_ffn_full runs the same checks (ffn_checks.hpp) at more layers and sets.

#include <doctest/doctest.h>

#include <vector>

#include "block_checks.hpp"
#include "ffn_checks.hpp"
#include "fixture.hpp"

using namespace ttiom::test::dense;

TEST_SUITE("ffn") {
    // ~4.6-4.9 s quiet (load 1-7), the same cold (s2's golden files evicted), ~5.6-6.8 s at load 4.5-22: it pays for
    // golden_run at 0 (~4.1-4.4 s of device runs; the golden reads and reference scores ~0.47 s, warm or cold), which
    // HC: golden s2 at 0 reads too (block_checks.hpp); no faster version keeps its coverage
    // (002-ENGINE/DENSE/BLOCKS-CASES-OVER-5S-UNDER-LOAD, 002-ENGINE/DENSE/HC-GOLDEN-SLOW-OUTLIER).
    TEST_CASE("FFN: golden s2 at 0") {
        BlocksCase c;
        check_golden(*c, c->s2, 0, schedules_of("s2"));
    }

    // ~3.9-4.2 s quiet (load 3-7), ~4.7-5.2 s at load 6-22, up to ~6.5 s at load 9-12: 3 steps, each run eager twice
    // over the 40 layers (~90 % of it); no faster version keeps its coverage
    // (002-ENGINE/DENSE/BLOCKS-CASES-OVER-5S-UNDER-LOAD).
    TEST_CASE("FFN: padding rows") {
        BlocksCase c;
        check_padding(*c, padding_steps(c->s2), padding_layers(*c));
    }

    TEST_CASE("FFN: Shared + routed is bitwise") {
        BlocksCase c;
        const std::vector<ttiom::dense::Step> steps{
            golden_step(c->s2, ttiom::dense::Mode::Decode, 0, 1),
            golden_step(c->s2, ttiom::dense::Mode::Prefill, 0, 200)};
        check_shared_plus_routed(*c, steps, c->layers);
    }

    // Replay and allocation: one run each shared with every part's case of the same name, and the replay run with
    // BLOCKS: smoke too (block_checks.hpp).
    TEST_CASE("FFN: replay equals eager") {
        BlocksCase c;
        check_replay(*c, "ffn");
    }

    TEST_CASE("FFN: no allocation") {
        BlocksCase c;
        check_no_allocation(*c);
    }
}
