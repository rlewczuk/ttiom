// SPDX-License-Identifier: Apache-2.0

// The waves planner alone (005-SSD-STREAMING/HOST-TIER/OFFLINE-MISS/WAVES) against hand-built plans.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "moe/waves.hpp"

using ttiom::HostSlot;
using ttiom::moe::plan_waves;
using ttiom::moe::SlotExpert;
using ttiom::moe::Wave;

namespace {

HostSlot slot(std::uint8_t cls, std::uint32_t index) { return {.cls = cls, .index = index, .data = nullptr}; }

// Heat by expert: 384 entries of `rest`, then the given ones.
std::vector<float> heat_of(const std::vector<std::pair<int, float>>& set, float rest = 1.0f) {
    std::vector<float> h(384, rest);
    for (const auto& [e, v] : set) {
        h[static_cast<std::size_t>(e)] = v;
    }
    return h;
}

std::vector<Wave> plan(
    const std::vector<SlotExpert>& first, const std::vector<int>& rest, const std::vector<float>& heat) {
    std::vector<SlotExpert> holders;
    std::vector<Wave> out;
    plan_waves(first, rest, heat, holders, out);
    return out;
}

}  // namespace

TEST_CASE("waves: full waves, each re-sorted coldest first by the heat of the expert each slot holds") {
    const HostSlot a = slot(0, 4), b = slot(0, 9);
    // Wave 1: b (3, heat 0.2) before a (1, 0.5). Wave 2: 5 -> b, 7 -> a; then a (7, 0.1) before b (5, 0.9).
    const auto heat = heat_of({{1, 0.5f}, {3, 0.2f}, {5, 0.9f}, {7, 0.1f}});
    const std::vector<Wave> want = {
        {.slot = b, .after = 3, .expert = 5},
        {.slot = a, .after = 1, .expert = 7},
        {.slot = a, .after = 7, .expert = 9},
        {.slot = b, .after = 5, .expert = 11},
    };
    CHECK(plan({{a, 1}, {b, 3}}, {5, 7, 9, 11}, heat) == want);
}

TEST_CASE("waves: a partial last wave goes on the coldest slots") {
    const HostSlot a = slot(1, 0), b = slot(1, 1), c = slot(1, 2);
    // Wave 1 order: c (0.1), a (0.3), b (0.6). Wave 2: 10 -> c, 11 -> a, 12 -> b; holders' heat 0.8, 0.05, 0.4:
    // the order a (11), b (12), c (10), and the one expert of wave 3 goes on a.
    const auto heat = heat_of({{2, 0.3f}, {4, 0.6f}, {6, 0.1f}, {10, 0.8f}, {11, 0.05f}, {12, 0.4f}});
    const std::vector<Wave> want = {
        {.slot = c, .after = 6, .expert = 10},
        {.slot = a, .after = 2, .expert = 11},
        {.slot = b, .after = 4, .expert = 12},
        {.slot = a, .after = 11, .expert = 13},
    };
    CHECK(plan({{a, 2}, {b, 4}, {c, 6}}, {10, 11, 12, 13}, heat) == want);
    // A partial second wave: the coldest of the first.
    CHECK(plan({{a, 2}, {b, 4}, {c, 6}}, {10}, heat) == std::vector<Wave>{{.slot = c, .after = 6, .expert = 10}});
}

TEST_CASE("waves: heat ties go to the lower id") {
    const HostSlot a = slot(0, 0), b = slot(0, 1);
    const auto heat = heat_of({});  // all equal
    // Wave 1 order: a (1), b (3); wave 2: 5 -> a, 6 -> b; then a (5), b (6) again.
    const std::vector<Wave> want = {
        {.slot = a, .after = 1, .expert = 5},
        {.slot = b, .after = 3, .expert = 6},
        {.slot = a, .after = 5, .expert = 8},
    };
    CHECK(plan({{b, 3}, {a, 1}}, {5, 6, 8}, heat) == want);
    // A tie of the colder pair only: 2 and 3 tie below 1.
    const HostSlot c = slot(0, 2);
    const std::vector<Wave> want_tie{{.slot = c, .after = 2, .expert = 7}, {.slot = b, .after = 3, .expert = 8}};
    CHECK(plan({{a, 1}, {b, 3}, {c, 2}}, {7, 8}, heat_of({{1, 0.5f}, {2, 0.1f}, {3, 0.1f}})) == want_tie);
}

TEST_CASE("waves: no rest gives no entries; out is appended to") {
    const HostSlot a = slot(0, 0);
    std::vector<SlotExpert> holders;
    std::vector<Wave> out = {{.slot = a, .after = 0, .expert = 1}};
    plan_waves(std::vector<SlotExpert>{{a, 2}}, {}, heat_of({}), holders, out);
    CHECK(out.size() == 1);
    plan_waves(std::vector<SlotExpert>{}, {}, heat_of({}), holders, out);
    CHECK(out.size() == 1);
    CHECK_THROWS_AS(
        plan_waves(std::vector<SlotExpert>{}, std::vector<int>{3}, heat_of({}), holders, out), std::invalid_argument);
}

TEST_CASE("waves: two classes planned separately, one call each into the same list") {
    const HostSlot a0 = slot(0, 0), b0 = slot(0, 1), a1 = slot(1, 0);
    const auto heat = heat_of({{2, 0.9f}, {4, 0.1f}, {3, 0.5f}});
    std::vector<SlotExpert> holders;
    std::vector<Wave> out;
    out.reserve(8);
    holders.reserve(8);
    const std::vector<SlotExpert> even = {{a0, 2}, {b0, 4}};
    const std::vector<SlotExpert> odd = {{a1, 3}};
    plan_waves(even, std::vector<int>{6, 8, 10}, heat, holders, out);
    plan_waves(odd, std::vector<int>{5, 7}, heat, holders, out);
    // Even: b0 (4) before a0 (2): 6 -> b0, 8 -> a0; then 6 and 8 tie at 1.0, so b0 (6) takes 10. Odd: one slot.
    const std::vector<Wave> want = {
        {.slot = b0, .after = 4, .expert = 6},
        {.slot = a0, .after = 2, .expert = 8},
        {.slot = b0, .after = 6, .expert = 10},
        {.slot = a1, .after = 3, .expert = 5},
        {.slot = a1, .after = 5, .expert = 7},
    };
    CHECK(out == want);
}
