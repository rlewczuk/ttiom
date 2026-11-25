// SPDX-License-Identifier: Apache-2.0

// StrataPolicy and StaticPolicy on hand-written cases: the slot counts of
// docs/architecture.md § 5.1, small budgets, the fill and load order, the heat
// threshold and the contract's errors.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

// docs/architecture.md § 5.1: the slot bytes of every layer, 3 × 5,760 pages × 1,088 B.
std::vector<std::uint64_t> table_5_1() { return std::vector<std::uint64_t>(40, 18'800'640); }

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
    return one_card(cache_bytes, std::vector<std::uint64_t>(40, slot));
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
std::vector<Result> load_results(const CardPlacement& p, std::vector<std::uint32_t> failed = {}) {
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
    TEST_CASE("the § 5.1 budget gives 26 slots to layer 0 and 20 to every other layer") {
        const std::vector<std::uint64_t> slot_bytes = table_5_1();
        REQUIRE(std::accumulate(slot_bytes.begin(), slot_bytes.end(), std::uint64_t{0}) == 752'025'600);
        const UsageProfile p = profile("table");
        // strata_oracle.py's CACHE_5_1: § 5.1's free DRAM less 28 slots' scan outputs.
        StrataPolicy strata;
        const CardPlacement s = strata.initial(one_card(15'163'661'312, slot_bytes), p).cards.at(0);
        std::vector<std::uint16_t> want(40, 20);
        want[0] = 26;
        CHECK(s.slots == want);
        CHECK(s.spare == std::vector<std::uint8_t>(40, 1));
        CHECK(s.loads.size() == 766);

        StaticPolicy fixed;
        const CardPlacement f = fixed.initial(one_card(15'163'661'312, slot_bytes), p).cards.at(0);
        CHECK(f.slots == want);
        CHECK(f.spare == std::vector<std::uint8_t>(40, 0));
        CHECK(f.loads.size() == 806);
    }

    TEST_CASE("synthetic unequal slot bytes: the leftover slots go to layer 0 at its own slot bytes") {
        // Not § 5.1: 20 layers of 30,000,000 B slots, then 20 of 20,000,000 B. strata_oracle.py's slot_counts
        // gives 12 per layer, then layer 0 11 more (12,330,000,000 B used); the 15,678,901 B left fit no slot.
        std::vector<std::uint64_t> slot_bytes(40, 20'000'000);
        std::fill_n(slot_bytes.begin(), 20, 30'000'000);
        StrataPolicy strata;
        const CardPlacement s = strata.initial(one_card(12'345'678'901, slot_bytes), profile("synthetic")).cards.at(0);
        std::vector<std::uint16_t> want(40, 12);
        want[0] = 23;
        CHECK(s.slots == want);
        CHECK(total(s.slots) == 491);
    }

    TEST_CASE("a budget of 0 gives no slots and no loads") {
        StrataPolicy strata;
        const CardPlacement s = strata.initial(uniform(0), profile("zero")).cards.at(0);
        CHECK(s.slots == std::vector<std::uint16_t>(40, 0));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 0));
        CHECK(s.loads.empty());
    }

    TEST_CASE("one slot per layer keeps no spare and loads the most-counted expert") {
        StrataPolicy strata;
        const CardPlacement s =
            strata.initial(uniform(std::uint64_t{40} * 20'000'000 + 10'000'000), profile("one")).cards.at(0);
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
        const CardPlacement s =
            strata.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), profile("two")).cards.at(0);
        CHECK(s.slots == std::vector<std::uint16_t>(40, 2));
        CHECK(s.spare == std::vector<std::uint8_t>(40, 1));
        CHECK(s.loads.size() == 40);
    }

    TEST_CASE("whole leftover slots go to the lowest layer first, never more than fit") {
        StrataPolicy strata;
        // 1.5 slots per layer: 1 each, then the 20 left over to layer 0.
        const CardPlacement s =
            strata.initial(uniform(std::uint64_t{60} * 20'000'000), profile("leftover")).cards.at(0);
        CHECK(s.slots[0] == 21);
        CHECK(s.slots[1] == 1);
        CHECK(total(s.slots) == 60);
    }

    TEST_CASE("every expert fits: 384 slots per layer, no spare") {
        StrataPolicy strata;
        const CardPlacement s =
            strata.initial(uniform(std::uint64_t{400} * 40 * 20'000'000), profile("full")).cards.at(0);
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
        const CardPlacement s =
            strata.initial(uniform(std::uint64_t{120} * 20'000'000 + 10'000'000), profile("fill", counts)).cards.at(0);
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
        const CardPlacement s = strata.initial(uniform(std::uint64_t{120} * 20'000'000 + 10'000'000), p).cards.at(0);
        REQUIRE(s.loads.size() == 80);
        CHECK(s.loads.front().id == 1);
        CHECK(s.loads.back().id == 80);
        StaticPolicy fixed;
        (void)fixed.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), p);
        CHECK(fixed.initial(uniform(std::uint64_t{80} * 20'000'000 + 10'000'000), p).cards.at(0).loads.front().id == 1);
    }

    TEST_CASE("budgets whose layer count differs from the profile's are refused") {
        StrataPolicy strata;
        CHECK_THROWS_AS(
            strata.initial(one_card(1'000'000'000, std::vector<std::uint64_t>(39, 1)), profile("39")),
            std::invalid_argument);
        StaticPolicy fixed;
        CHECK_THROWS_AS(
            fixed.initial(one_card(1'000'000'000, std::vector<std::uint64_t>(41, 1)), profile("41")),
            std::invalid_argument);
    }

    TEST_CASE("budgets with other than one card are refused") {
        const UsageProfile p = profile("cards");
        Budgets none = uniform(std::uint64_t{80} * 20'000'000);
        none.cards.clear();
        Budgets two = uniform(std::uint64_t{80} * 20'000'000);
        two.cards.push_back(two.cards[0]);
        for (const Budgets* b : {&none, &two}) {
            CAPTURE(b->cards.size());
            StrataPolicy strata;
            CHECK_THROWS_AS(strata.initial(*b, p), std::invalid_argument);
            StaticPolicy fixed;
            CHECK_THROWS_AS(fixed.initial(*b, p), std::invalid_argument);
        }
    }

    TEST_CASE("a profile whose layers or experts differ from the budgets' is refused") {
        const Budgets budgets = uniform(std::uint64_t{80} * 20'000'000);
        for (const auto& [layers, experts] :
             std::vector<std::pair<std::uint32_t, std::uint32_t>>{{41, 384}, {40, 383}}) {
            CAPTURE(layers);
            CAPTURE(experts);
            ProfileFile f;
            f.layers = layers;
            f.experts = experts;
            const fs::path path =
                scratch_dir() / ("policy-dims-" + std::to_string(layers) + "x" + std::to_string(experts));
            write_file(path, f.bytes());
            const UsageProfile p =
                UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
            StrataPolicy strata;
            CHECK_THROWS_AS(strata.initial(budgets, p), std::invalid_argument);
            StaticPolicy fixed;
            CHECK_THROWS_AS(fixed.initial(budgets, p), std::invalid_argument);
        }
    }

    TEST_CASE("observe() refuses a step at other dimensions than the budgets'") {
        const UsageProfile p = profile("observe-dims");
        const Budgets budgets = uniform(std::uint64_t{80} * 20'000'000);
        StrataPolicy strata;
        StaticPolicy fixed;
        (void)strata.initial(budgets, p);
        (void)fixed.initial(budgets, p);
        const std::vector<Expert> five{1, 2, 3, 4, 5};  // one token of 5 picks
        const std::vector<float> w5(5, 0.2f);
        const std::vector<std::uint8_t> on5(5, 0);
        const std::vector<Expert> six{1, 2, 3, 4, 5, 6};
        const std::vector<Expert> past{1, 2, 3, 4, 5, 384};
        const std::vector<float> w6(6, 0.2f);
        const std::vector<std::uint8_t> on6(6, 0);
        for (Policy* policy : std::initializer_list<Policy*>{&strata, &fixed}) {
            CAPTURE(policy->name());
            CHECK_THROWS_AS(policy->observe({1, Phase::decode, 0, 1, 0, five, w5, on5}), std::invalid_argument);
            CHECK_THROWS_AS(policy->observe({1, Phase::decode, 0, 1, 40, six, w6, on6}), std::invalid_argument);
            CHECK_THROWS_AS(policy->observe({1, Phase::decode, 0, 1, 0, past, w6, on6}), std::invalid_argument);
            CHECK_NOTHROW(policy->observe({1, Phase::decode, 0, 1, 39, six, w6, on6}));
        }
    }

    TEST_CASE("make_policy makes the policy that placement.policy names") {
        CHECK(make_policy(Config{})->name() == "strata");
        Config c;
        c.policy = "static";
        CHECK(make_policy(c)->name() == "static");
        c.policy = "tiered";
        CHECK(make_policy(c)->name() == "tiered");
    }

    TEST_CASE("a candidate exactly at heat_victim x 1.25 + 1 is not promoted; one above is") {
        Threshold t("threshold");
        StrataPolicy strata;
        const CardPlacement p = strata.initial(t.budgets, t.profile).cards.at(0);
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
        const CardPlacement p = strata.initial(t.budgets, t.profile).cards.at(0);
        strata.observe(Picks(1, 352).view(Phase::prefill));  // 480: below
        const std::vector<Result> loads = load_results(p);
        CHECK(strata.tick({Phase::prefill, 59, loads, {}}).promote.empty());
        strata.observe(Picks(1, 1).view(Phase::decode));  // 481: the next float above the threshold
        CHECK(strata.tick({Phase::decode, 1, {}, {}}).promote == std::vector<Promotion>{{41, 0, 1, 0}});
    }

    TEST_CASE("an empty slot left by a failed load is the victim, with replaces -1") {
        Threshold t("empty-slot");
        StrataPolicy strata;
        const CardPlacement p = strata.initial(t.budgets, t.profile).cards.at(0);
        strata.observe(Picks(1, 1).view(Phase::decode));  // 129 > 0 x 1.25 + 1
        const std::vector<Result> loads = load_results(p, {1});
        CHECK(strata.tick({Phase::decode, 1, loads, {}}).promote == std::vector<Promotion>{{41, 0, 1, -1}});
    }

    TEST_CASE("a layer does not swap before all its loads have Results") {
        Threshold t("gated");
        StrataPolicy strata;
        const CardPlacement p = strata.initial(t.budgets, t.profile).cards.at(0);
        strata.observe(Picks(1, 1000).view(Phase::prefill));
        CHECK(strata.tick({Phase::prefill, 167, {}, {}}).promote.empty());
        strata.observe(Picks(1, 1).view(Phase::decode));
        const std::vector<Result> loads = load_results(p);
        CHECK(strata.tick({Phase::decode, 1, loads, {}}).promote.size() == 1);
    }

    TEST_CASE("an unknown or repeated Result id throws") {
        Threshold t("unknown-id");
        StrataPolicy strata;
        const CardPlacement p = strata.initial(t.budgets, t.profile).cards.at(0);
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

    TEST_CASE("observe over per-row phases equals observing each run alone") {
        // 11 rows of 6 picks: decode rows 0-1, prefill rows 2-5 (request 2) and 6-8 (request 3), score rows 9-10.
        // The profile's heats are fractions, so +1 per pick and +count per expert round differently.
        const std::vector<Phase> phases{
            Phase::decode,
            Phase::decode,
            Phase::prefill,
            Phase::prefill,
            Phase::prefill,
            Phase::prefill,
            Phase::prefill,
            Phase::prefill,
            Phase::prefill,
            Phase::score,
            Phase::score};
        const std::vector<std::uint32_t> sessions{1, 4, 2, 2, 2, 2, 3, 3, 3, 5, 5};
        const std::vector<std::uint64_t> positions{9, 3, 0, 1, 2, 3, 40, 41, 42, 16, 17};
        const std::size_t rows = phases.size();
        std::vector<Expert> experts;
        std::vector<std::uint8_t> on_device;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < 6; ++j) {
                experts.push_back(static_cast<Expert>(j < 3 ? 5 + (r + j) % 4 : 20 + (3 * r + j) % 11));
                on_device.push_back(static_cast<std::uint8_t>((r + j) % 3 == 0 ? 1 : 0));
            }
        }
        const std::vector<float> weights(experts.size(), 0.25f);
        const UsageProfile p = profile("per-row");
        const Budgets budgets = uniform(std::uint64_t{80} * 20'000'000 + 10'000'000);  // 2 slots a layer

        StrataPolicy mixed;
        const CardPlacement placement = mixed.initial(budgets, p).cards.at(0);
        for (std::uint16_t layer = 0; layer < 2; ++layer) {
            LayerStep s{2, Phase::decode, 9, static_cast<std::uint32_t>(rows), layer, experts, weights, on_device};
            s.sessions = sessions;
            s.positions = positions;
            s.phases = phases;
            mixed.observe(s);
        }
        StrataPolicy alone;
        (void)alone.initial(budgets, p);
        const std::vector<std::pair<std::size_t, std::size_t>> runs{{0, 1}, {1, 2}, {2, 6}, {6, 9}, {9, 10}, {10, 11}};
        for (std::uint16_t layer = 0; layer < 2; ++layer) {
            for (const auto& [a, b] : runs) {
                const std::span<const Expert> e = std::span<const Expert>(experts).subspan(a * 6, (b - a) * 6);
                const std::span<const float> w = std::span<const float>(weights).subspan(a * 6, (b - a) * 6);
                const std::span<const std::uint8_t> on =
                    std::span<const std::uint8_t>(on_device).subspan(a * 6, (b - a) * 6);
                alone.observe(
                    {sessions[a], phases[a], positions[a], static_cast<std::uint32_t>(b - a), layer, e, w, on});
            }
        }
        REQUIRE(mixed.heat().size() == alone.heat().size());
        CHECK(std::memcmp(mixed.heat().data(), alone.heat().data(), mixed.heat().size_bytes()) == 0);
        const std::vector<Result> loads = load_results(placement);
        const Decisions a = mixed.tick({Phase::decode, 4, loads, {}});
        const Decisions b = alone.tick({Phase::decode, 4, loads, {}});
        CHECK(a.promote.size() == 2);  // one per observed layer
        CHECK(a.promote == b.promote);
    }

    TEST_CASE("tiers are ignored: the same steps with tiers empty and set make the same Decisions") {
        const UsageProfile p = profile("tiers");
        const Budgets budgets = uniform(std::uint64_t{80} * 20'000'000 + 10'000'000);  // 2 slots a layer
        StrataPolicy plain, tiered;
        const CardPlacement placement = plain.initial(budgets, p).cards.at(0);
        (void)tiered.initial(budgets, p);
        std::vector<Decisions> a, b;
        for (std::uint32_t step = 0; step < 6; ++step) {
            for (std::uint16_t layer = 0; layer < 3; ++layer) {
                std::vector<Expert> experts;
                std::vector<std::uint8_t> on_device;
                std::vector<Tier> tiers;
                for (std::size_t j = 0; j < 12; ++j) {
                    experts.push_back(static_cast<Expert>(30 + ((step + j + layer) % 5)));
                    on_device.push_back(static_cast<std::uint8_t>(j % 4 == 0 ? 1 : 0));
                    tiers.push_back(on_device.back() == 1 ? Tier::device : (j % 2 == 0 ? Tier::host : Tier::offline));
                }
                const std::vector<float> weights(experts.size(), 0.25f);
                LayerStep s{1, Phase::decode, step, 2, layer, experts, weights, on_device};
                plain.observe(s);
                s.tiers = tiers;
                tiered.observe(s);
            }
            const std::vector<Result> loads = step == 0 ? load_results(placement) : std::vector<Result>{};
            a.push_back(plain.tick({Phase::decode, 2, loads, {}}));
            b.push_back(tiered.tick({Phase::decode, 2, loads, {}}));
        }
        std::size_t promoted = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            CAPTURE(i);
            CHECK(a[i].promote == b[i].promote);
            CHECK(a[i].evict == b[i].evict);
            CHECK(a[i].prefetch == b[i].prefetch);
            CHECK(a[i].cancel == b[i].cancel);
            promoted += a[i].promote.size();
        }
        CHECK(promoted > 0);  // the steps make Decisions to compare
        REQUIRE(plain.heat().size() == tiered.heat().size());
        CHECK(std::memcmp(plain.heat().data(), tiered.heat().data(), plain.heat().size_bytes()) == 0);
    }

    TEST_CASE("per-row spans of another length than tokens, or set in part, throw") {
        Threshold t("per-row-size");
        StrataPolicy strata;
        (void)strata.initial(t.budgets, t.profile);
        const Picks picks(1, 12);
        LayerStep s = picks.view(Phase::decode);
        const std::vector<std::uint32_t> sessions{1};
        const std::vector<std::uint64_t> positions{0};
        const std::vector<Phase> phases{Phase::decode};
        s.sessions = sessions;
        s.positions = positions;
        s.phases = phases;
        CHECK_THROWS_AS(strata.observe(s), std::invalid_argument);
        // Sessions and positions of the right length without phases: set together or not at all, as the trace says.
        const std::vector<std::uint32_t> two_sessions{1, 2};
        const std::vector<std::uint64_t> two_positions{0, 5};
        LayerStep partial = picks.view(Phase::decode);
        REQUIRE(partial.tokens == 2);
        partial.sessions = two_sessions;
        partial.positions = two_positions;
        CHECK_THROWS_AS(strata.observe(partial), std::invalid_argument);
    }
}
