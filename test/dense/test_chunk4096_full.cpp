// SPDX-License-Identifier: Apache-2.0

// dense_chunk4096_full: the dense stack at a grown chunk shape (005-SSD-STREAMING/PREFILL-WINDOW): BLOCKS-ENTRY's
// fixture opened at dense-fast's 9 layers with Config{4096, 4096}, STACK's per-layer check (block `out` against REF
// at every layer, kBlockOutBound) on s2 and c1 over their schedules with a Chunk segment. Their chunks (2,048 rows in
// s2, 2,000 in c1) run at the R = 4,096 shape with padding rows. Expected values as in dense_stack_full.

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "block_checks.hpp"
#include "stack_cases.hpp"

using namespace ttiom::test::dense;

namespace {

[[maybe_unused]] const bool configured = [] {
    configure_blocks(BlocksConfig{.layers = kFullLayers, .config = ttiom::dense::Config{4096, 4096}});
    return true;
}();

std::vector<Schedule> with_chunk(const std::string& set) {
    std::vector<Schedule> out;
    for (const Schedule& s : schedules_of(set)) {
        if (std::any_of(
                s.segments.begin(), s.segments.end(), [](const Segment& g) { return g.shape == Shape::Chunk; })) {
            out.push_back(s);
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("stack") {
    TEST_CASE("chunk 4096: per-layer on s2 and c1 at the R = 4,096 shape") {
        BlocksCase c;
        const Timed t("chunk 4096: per-layer");
        REQUIRE(c->ref_moe.chunk_tokens() == 4096);
        for (const Golden* g : {&c->s2, &c->c1}) {
            const std::vector<Schedule> schedules = with_chunk(g->set());
            REQUIRE_FALSE(schedules.empty());
            for (const int L : kFullLayers) {
                CAPTURE(g->set());
                CAPTURE(L);
                check_per_layer(*c, *g, g->set(), L, schedules);
            }
        }
    }
}
