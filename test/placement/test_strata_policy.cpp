// SPDX-License-Identifier: Apache-2.0

// StrataPolicy and StaticPolicy on hand-written cases: the slot counts of
// docs/architecture.md § 5.1, small budgets, the fill and load order, the heat
// threshold and the contract's errors.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

// docs/architecture.md § 5.1: the slot bytes of its table, layer by layer.
std::vector<std::uint64_t> table_5_1() {
    const std::uint64_t a = 19'906'560, b = 25'804'800, c = 31'703'040, d = 37'601'280;
    return {a, a, a, a, a, a, a, a, b, d, b, b, d, a, b, a, b, d, b, a,
            a, b, b, d, d, d, d, d, b, b, c, c, b, a, b, a, a, a, d, b};
}

// A shipped-only UsageProfile with the given counts (empty: counts 1000 - e in every layer).
UsageProfile profile(const std::string& name, std::vector<std::uint64_t> counts = {}) {
    ProfileFile p;
    if (counts.empty()) {
        for (std::size_t l = 0; l < 40; ++l) {
            for (std::size_t e = 0; e < 384; ++e) {
                counts.push_back(1000 - e);
            }
        }
    }
    p.counts = std::move(counts);
    const fs::path path = scratch_dir() / ("policy-" + name + ".profile");
    write_file(path, p.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

Budgets uniform(std::uint64_t cache_bytes, std::uint64_t slot = 20'000'000) {
    return {cache_bytes, std::vector<std::uint64_t>(40, slot)};
}

// Layer 0: expert 0 counts 384 and expert 1 counts 128, so their heat is exactly 384 and 128;
// every other count is 0. With 2 slots per layer: one Hot Expert (expert 0) and a spare.
struct Threshold {
    UsageProfile profile;
    Budgets budgets = uniform(std::uint64_t{80} * 20'000'000 + 10'000'000);
    explicit Threshold(const std::string& name) : profile(make(name)) {}
    static UsageProfile make(const std::string& name) {
        std::vector<std::uint64_t> counts(std::size_t{40} * 384, 0);
        counts[0] = 384;
        counts[1] = 128;
        return ::profile(name, counts);
    }
};

// One step of `layer` whose picks are `n` times `expert`, padded with -1 (none) to whole
// tokens, all run on the CPU.
struct Picks {
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;
    std::uint32_t tokens;
    Picks(Expert expert, std::size_t n) : tokens(static_cast<std::uint32_t>((n + 5) / 6)) {
        experts.assign(std::size_t{tokens} * 6, -1);
        std::fill_n(experts.begin(), n, expert);
        weights.assign(experts.size(), 0.1f);
        on_device.assign(experts.size(), 0);
    }
    LayerStep view(Phase phase, std::uint16_t layer = 0) const {
        return {1, phase, 0, tokens, layer, experts, weights, on_device};
    }
};

// The Results of all of a Placement's loads, done except those listed.
std::vector<Result> load_results(const Placement& p, std::vector<std::uint32_t> failed = {}) {
    std::vector<Result> out;
    for (const Promotion& load : p.loads) {
        const bool fail = std::find(failed.begin(), failed.end(), load.id) != failed.end();
        out.push_back({load.id, fail ? Result::Status::failed : Result::Status::done, 0, 0, 0, 0});
    }
    return out;
}

std::size_t total(const std::vector<std::uint16_t>& v) { return std::accumulate(v.begin(), v.end(), std::size_t{0}); }

}  // namespace

TEST_SUITE("policy") {
    TEST_CASE("the § 5.1 budget gives 38 slots to layer 0 and 14 to every other layer") {
        const std::vector<std::uint64_t> slot_bytes = table_5_1();
        REQUIRE(std::accumulate(slot_bytes.begin(), slot_bytes.end(), std::uint64_t{0}) == 1'055'784'960);
        const UsageProfile p = profile("table");
        StrataPolicy strata;
        const Placement s = strata.initial({15'268'395'008, slot_bytes}, p);
        std::vector<std::uint16_t> want(40, 14);
        want[0] = 38;
        CHECK(s.slots == want);
        CHECK(s.spare == std::vector<std::uint8_t>(40, 1));
        CHECK(s.loads.size() == 544);

        StaticPolicy fixed;
        const Placement f = fixed.initial({15'268'395'008, slot_bytes}, p);
        CHECK(f.slots == want);
        CHECK(f.spare == std::vector<std::uint8_t>(40, 0));
        CHECK(f.loads.size() == 584);
    }

    TEST_CASE("a budget of 0 gives no slots and no loads") {
        StrataPolicy strata;
        const Placement s = strata.initial(uniform(0), profile("zero"));
        CHECK(s.slots == std::vector<std::uint16_t>(40, 0));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 0));
        CHECK(s.loads.empty());
    }

    TEST_CASE("one slot per layer keeps no spare and loads the most-counted expert") {
        StrataPolicy strata;
        const Placement s = strata.initial(uniform(std::uint64_t{40} * 20'000'000 + 10'000'000), profile("one"));
        CHECK(s.slots == std::vector<std::uint16_t>(40, 1));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 0));
        REQUIRE(s.loads.size() == 40);
        for (const Promotion& load : s.loads) {
            CHECK(load.expert == 0);  // count 1000, the largest
            CHECK(load.replaces == -1);
        }
    }

    TEST_CASE("two slots per layer keep one spare") {
        StrataPolicy strata;
        const Placement s = strata.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), profile("two"));
        CHECK(s.slots == std::vector<std::uint16_t>(40, 2));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 1));
        CHECK(s.loads.size() == 40);
    }

    TEST_CASE("whole leftover slots go to the lowest layer first, never more than fit") {
        StrataPolicy strata;
        // 1.5 slots per layer: 1 each, then the 20 left over to layer 0.
        const Placement s = strata.initial(uniform(std::uint64_t{60} * 20'000'000), profile("leftover"));
        CHECK(s.slots[0] == 21);
        CHECK(s.slots[1] == 1);
        CHECK(total(s.slots) == 60);
    }

    TEST_CASE("every expert fits: 384 slots per layer, no spare") {
        StrataPolicy strata;
        const Placement s = strata.initial(uniform(std::uint64_t{400} * 40 * 20'000'000), profile("full"));
        CHECK(s.slots == std::vector<std::uint16_t>(40, 384));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 0));
        CHECK(s.loads.size() == 40 * 384);
    }

    TEST_CASE("loads are filled by count, ties to the lower id, and ordered by scaled heat") {
        // Layer 0: experts 5 and 3 count 100, expert 7 counts 300; every other expert 0.
        // Layer 1: expert 2 counts 50, expert 9 counts 50. Layers 2-39: all 0.
        std::vector<std::uint64_t> counts(std::size_t{40} * 384, 0);
        counts[5] = 100;
        counts[3] = 100;
        counts[7] = 300;
        counts[384 + 2] = 50;
        counts[384 + 9] = 50;
        StrataPolicy strata;
        // 3 slots per layer: 2 Hot Experts and a spare.
        const Placement s =
            strata.initial(uniform(std::uint64_t{120} * 20'000'000 + 10'000'000), profile("fill", counts));
        REQUIRE(s.loads.size() == 80);
        // Layer 0's heat: 300·512/500 = 307.2, 100·512/500 = 102.4; layer 1's: 256 each.
        // Load order by heat: (0, 7), (1, 2), (1, 9), (0, 3); then the zero-heat layers 2-39,
        // by layer, each with experts 0 and 1.
        CHECK(s.loads[0] == Promotion{1, 0, 7, -1});
        CHECK(s.loads[1] == Promotion{2, 1, 2, -1});
        CHECK(s.loads[2] == Promotion{3, 1, 9, -1});
        CHECK(s.loads[3] == Promotion{4, 0, 3, -1});
        CHECK(s.loads[4] == Promotion{5, 2, 0, -1});
        CHECK(s.loads[5] == Promotion{6, 2, 1, -1});
        CHECK(s.loads[79] == Promotion{80, 39, 1, -1});
        CHECK(strata.heat()[7] == 307.2f);
        CHECK(strata.heat()[3] == 102.4f);
        CHECK(strata.heat()[384 + 9] == 256.0f);
        CHECK(strata.heat()[std::size_t{2} * 384] == 0.0f);
    }

    TEST_CASE("initial() called again restarts the ids at 1") {
        const UsageProfile p = profile("again");
        StrataPolicy strata;
        (void)strata.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), p);
        const Placement s = strata.initial(uniform(std::uint64_t{120} * 20'000'000 + 10'000'000), p);
        REQUIRE(s.loads.size() == 80);
        CHECK(s.loads.front().id == 1);
        CHECK(s.loads.back().id == 80);
        StaticPolicy fixed;
        (void)fixed.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), p);
        CHECK(fixed.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), p).loads.front().id == 1);
    }

    TEST_CASE("budgets whose layer count differs from the profile's are refused") {
        StrataPolicy strata;
        CHECK_THROWS_AS(
            strata.initial({1'000'000'000, std::vector<std::uint64_t>(39, 1)}, profile("39")), std::invalid_argument);
        StaticPolicy fixed;
        CHECK_THROWS_AS(
            fixed.initial({1'000'000'000, std::vector<std::uint64_t>(41, 1)}, profile("41")), std::invalid_argument);
    }

    TEST_CASE("make_policy makes the policy that placement.policy names") {
        CHECK(make_policy(Config{})->name() == "strata");
        Config c;
        c.policy = "static";
        CHECK(make_policy(c)->name() == "static");
    }

    TEST_CASE("a candidate exactly at heat_victim x 1.25 + 1 is not promoted; one above is") {
        Threshold t("threshold");
        StrataPolicy strata;
        const Placement p = strata.initial(t.budgets, t.profile);
        REQUIRE(p.loads.front() == Promotion{1, 0, 0, -1});
        strata.observe(Picks(1, 353).view(Phase::prefill));  // 128 + 353 = 481 = 384 x 1.25 + 1
        const std::vector<Result> loads = load_results(p);
        CHECK(strata.tick({Phase::prefill, 60, loads, {}}).promote.empty());
        strata.observe(Picks(1, 1).view(Phase::decode));  // 482
        CHECK(strata.tick({Phase::decode, 1, {}, {}}).promote == std::vector<Promotion>{{41, 0, 1, 0}});
    }

    TEST_CASE("the next float above the threshold is promoted") {
        Threshold t("next-float");
        StrataConfig c;
        c.bonus = 1.0f - std::ldexp(1.0f, -15);  // 384 x 1.25 + bonus: the float just below 481
        REQUIRE(384.0f * c.margin + c.bonus == std::nextafter(481.0f, 0.0f));
        StrataPolicy strata(c);
        const Placement p = strata.initial(t.budgets, t.profile);
        strata.observe(Picks(1, 352).view(Phase::prefill));  // 480: below
        const std::vector<Result> loads = load_results(p);
        CHECK(strata.tick({Phase::prefill, 59, loads, {}}).promote.empty());
        strata.observe(Picks(1, 1).view(Phase::decode));  // 481: the next float above the threshold
        CHECK(strata.tick({Phase::decode, 1, {}, {}}).promote == std::vector<Promotion>{{41, 0, 1, 0}});
    }

    TEST_CASE("an empty slot left by a failed load is the victim, with replaces -1") {
        Threshold t("empty-slot");
        StrataPolicy strata;
        const Placement p = strata.initial(t.budgets, t.profile);
        strata.observe(Picks(1, 1).view(Phase::decode));  // 129 > 0 x 1.25 + 1
        const std::vector<Result> loads = load_results(p, {1});
        CHECK(strata.tick({Phase::decode, 1, loads, {}}).promote == std::vector<Promotion>{{41, 0, 1, -1}});
    }

    TEST_CASE("a layer does not swap before all its loads have Results") {
        Threshold t("gated");
        StrataPolicy strata;
        const Placement p = strata.initial(t.budgets, t.profile);
        strata.observe(Picks(1, 1000).view(Phase::prefill));
        CHECK(strata.tick({Phase::prefill, 167, {}, {}}).promote.empty());
        strata.observe(Picks(1, 1).view(Phase::decode));
        const std::vector<Result> loads = load_results(p);
        CHECK(strata.tick({Phase::decode, 1, loads, {}}).promote.size() == 1);
    }

    TEST_CASE("an unknown or repeated Result id throws") {
        Threshold t("unknown-id");
        StrataPolicy strata;
        const Placement p = strata.initial(t.budgets, t.profile);
        const std::vector<Result> unknown{{999, Result::Status::done, 0, 0, 0, 0}};
        CHECK_THROWS_AS(strata.tick({Phase::decode, 1, unknown, {}}), std::logic_error);
        const std::vector<Result> first{{1, Result::Status::done, 0, 0, 0, 0}};
        (void)strata.tick({Phase::decode, 1, first, {}});
        CHECK_THROWS_AS(strata.tick({Phase::decode, 1, first, {}}), std::logic_error);

        StaticPolicy fixed;
        (void)fixed.initial(t.budgets, t.profile);
        CHECK_THROWS_AS(fixed.tick({Phase::decode, 1, unknown, {}}), std::logic_error);
        (void)fixed.tick({Phase::decode, 1, first, {}});
        CHECK_THROWS_AS(fixed.tick({Phase::decode, 1, first, {}}), std::logic_error);
    }

    TEST_CASE("observe() and tick() before initial() throw") {
        StrataPolicy strata;
        CHECK_THROWS_AS(strata.observe(Picks(1, 6).view(Phase::decode)), std::logic_error);
        CHECK_THROWS_AS(strata.tick({Phase::decode, 1, {}, {}}), std::logic_error);
        StaticPolicy fixed;
        CHECK_THROWS_AS(fixed.observe(Picks(1, 6).view(Phase::decode)), std::logic_error);
        CHECK_THROWS_AS(fixed.tick({Phase::decode, 1, {}, {}}), std::logic_error);
    }

    TEST_CASE("a layer or expert out of range throws") {
        Threshold t("range");
        StrataPolicy strata;
        (void)strata.initial(t.budgets, t.profile);
        CHECK_THROWS_AS(strata.observe(Picks(1, 6).view(Phase::decode, 40)), std::invalid_argument);
        CHECK_THROWS_AS(strata.observe(Picks(384, 6).view(Phase::decode)), std::invalid_argument);
        CHECK_THROWS_AS(strata.observe(Picks(384, 6).view(Phase::prefill)), std::invalid_argument);
    }
}
