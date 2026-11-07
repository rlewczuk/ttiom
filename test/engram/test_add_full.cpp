// SPDX-License-Identifier: Apache-2.0

// engram_full (ADD spec § Tests): the Device add checks of engram_device over every dense_fast() schedule of s2 and
// c1, at blocks 1 and 14, on the same once-opened stack (fixture.hpp).

#include <doctest/doctest.h>

#include <cstddef>
#include <string>

#include "add_checks.hpp"
#include "fixture.hpp"
#include "selection.hpp"

using namespace ttiom::test::engram;

TEST_SUITE("engram_full") {
    TEST_CASE("ENGRAM: device add over dense-fast") {
        for (const ttiom::test::dense::Run& run : ttiom::test::dense::dense_fast().runs) {
            Engram& e = engram();
            const ttiom::test::dense::Golden& g = run.set == "s2" ? e.s2 : e.c1;
            REQUIRE(g.set() == run.set);
            for (const int layer : {1, 14}) {
                for (std::size_t s = 0; s < run.schedules.size(); ++s) {
                    const std::string where = run.set + " L" + std::to_string(layer) + " schedule " + std::to_string(s);
                    CAPTURE(where);
                    EngramCase per;
                    check_device_add(*per, g, layer, run.schedules[s]);
                }
            }
        }
    }
}
