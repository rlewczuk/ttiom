// SPDX-License-Identifier: Apache-2.0

// static and strata in three tiers (005-SSD-STREAMING/POLICY-IFACE): the Host Cache fill each gives under a capped
// Host budget, the transients each tick releases, and the Host Results each accepts.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

constexpr std::size_t kRecords = std::size_t{40} * 384;

// Every layer's counts are a permutation of 1…384, so every layer sums the same and the scaled heat orders the
// records as the counts do; equal counts in different layers tie, which the lower layer wins.
std::vector<std::uint64_t> permuted_counts() {
    std::vector<std::uint64_t> c(kRecords);
    for (std::size_t l = 0; l < 40; ++l) {
        for (std::size_t e = 0; e < 384; ++e) {
            c[l * 384 + e] = 1 + (e * 7 + l * 13) % 384;
        }
    }
    return c;
}

UsageProfile load(const std::string& name, const std::vector<std::uint64_t>& counts) {
    ProfileFile f;
    f.counts = counts;
    const fs::path path = scratch_dir() / ("three-tier-" + name + ".profile");
    write_file(path, f.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

// Two classes: even experts in class 0 ({slots, floor} = even), odd ones in class 1.
HostBudget hand_budget(std::pair<std::uint32_t, std::uint32_t> even, std::pair<std::uint32_t, std::uint32_t> odd) {
    HostBudget b;
    b.classes = {
        {.slot_bytes = 4096, .slots = even.first, .reserve_floor = even.second},
        {.slot_bytes = 8192, .slots = odd.first, .reserve_floor = odd.second}};
    b.record_class.resize(kRecords);
    for (std::size_t i = 0; i < kRecords; ++i) {
        b.record_class[i] = static_cast<std::uint8_t>(i % 2);
    }
    return b;
}

// 2 slots per layer at 20,000,000 B: strata loads one Hot Expert and keeps a spare, static loads two.
Budgets budgets_with(HostBudget host) {
    Budgets b = one_card(std::uint64_t{80} * 20'000'000 + 10'000'000, std::vector<std::uint64_t>(40, 20'000'000));
    b.host = std::move(host);
    return b;
}

// The expected fill, computed apart from the library: the records by (−count, index), those `skip` marks left out,
// each class cut at slots − reserve_floor; ids from kFirstPrefetchId.
std::vector<Prefetch> expected_fill(
    const HostBudget& b, const std::vector<std::uint64_t>& counts, const std::vector<std::uint8_t>& skip) {
    std::vector<std::uint32_t> order(kRecords);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](std::uint32_t x, std::uint32_t y) {
        return counts[x] != counts[y] ? counts[x] > counts[y] : x < y;
    });
    std::vector<std::uint32_t> left;
    left.reserve(b.classes.size());
    for (const HostClass& c : b.classes) {
        left.push_back(c.slots - c.reserve_floor);
    }
    std::vector<Prefetch> out;
    for (const std::uint32_t i : order) {
        if ((!skip.empty() && skip[i] != 0) || left[b.record_class[i]] == 0) {
            continue;
        }
        --left[b.record_class[i]];
        out.push_back(
            {kFirstPrefetchId + static_cast<std::uint32_t>(out.size()),
             static_cast<std::uint16_t>(i / 384),
             static_cast<Expert>(i % 384)});
    }
    return out;
}

std::vector<std::uint8_t> hot_of(const CardPlacement& p) {
    std::vector<std::uint8_t> hot(kRecords, 0);
    for (const Promotion& load : p.loads) {
        hot[std::size_t{load.layer} * 384 + static_cast<std::size_t>(load.expert)] = 1;
    }
    return hot;
}

std::vector<Result> done_results(const Placement& p) {
    std::vector<Result> out;
    for (const Promotion& load : p.cards.at(0).loads) {
        out.push_back({load.id, Result::Status::done, 0, 0, 0, 0});
    }
    for (const Prefetch& load : p.host_loads) {
        out.push_back({load.id, Result::Status::done, 1, 0, 2, 0});
    }
    return out;
}

// 0…12 transients for tick t, distinct, as the Host Cache lists them.
std::vector<ExpertRef> transients_at(std::uint32_t t) {
    std::vector<ExpertRef> out;
    out.reserve(t % 13);
    for (std::uint32_t j = 0; j < t % 13; ++j) {
        out.push_back({static_cast<std::uint16_t>((t + j) % 40), static_cast<Expert>((t * 31 + j * 29) % 384)});
    }
    return out;
}

bool only_release(const Decisions& d) {
    return d.promote.empty() && d.evict.empty() && d.prefetch.empty() && d.cancel.empty() && d.admit.empty() &&
           d.host_evict.empty() && d.tail_set.empty() && d.tail_clear.empty();
}

}  // namespace

TEST_SUITE("three_tier") {
    TEST_CASE("static fills the Host Cache with the non-Hot experts in rank order, per class") {
        const std::vector<std::uint64_t> counts = permuted_counts();
        const UsageProfile profile = load("static-rank", counts);
        const HostBudget host = hand_budget({300, 17}, {120, 3});
        StaticPolicy policy;
        const Placement p = policy.initial(budgets_with(host), profile);
        const std::vector<std::uint8_t> hot = hot_of(p.cards.at(0));
        REQUIRE(std::count(hot.begin(), hot.end(), 1) == 80);
        CHECK(p.host_loads == expected_fill(host, counts, hot));
        CHECK(p.host_loads.size() == 283 + 117);
        for (const Prefetch& load : p.host_loads) {
            CHECK(hot[std::size_t{load.layer} * 384 + static_cast<std::size_t>(load.expert)] == 0);
        }
        // heat(): the scaled profile, bit for bit.
        const std::vector<float> want = profile_heat(profile);
        REQUIRE(policy.heat().size() == want.size());
        CHECK(std::equal(want.begin(), want.end(), policy.heat().begin()));
    }

    TEST_CASE("static and strata fill by the rank under a capped budget from host_classes") {
        const std::vector<std::uint64_t> counts = permuted_counts();
        const UsageProfile profile = load("capped-classes", counts);
        const std::vector<std::uint64_t> slots = iq2xs_slots();
        const std::uint64_t all = std::accumulate(slots.begin(), slots.end(), std::uint64_t{0});
        const HostBudget host = host_classes(all / 2, slots, 17, profile);
        REQUIRE(host.classes.size() == 7);
        StaticPolicy fixed;
        const Placement s = fixed.initial(budgets_with(host), profile);
        CHECK(s.host_loads == expected_fill(host, counts, hot_of(s.cards.at(0))));
        StrataPolicy strata;
        const Placement t = strata.initial(budgets_with(host), profile);
        CHECK(t.host_loads == expected_fill(host, counts, {}));
        std::uint32_t capacity = 0;
        for (const HostClass& c : host.classes) {
            capacity += c.slots - c.reserve_floor;
        }
        CHECK(t.host_loads.size() == capacity);  // host_classes sized the classes by the same rank
        CHECK(t.host_loads.size() < kRecords);
    }

    TEST_CASE("strata fills by the rank over every expert, Hot ones included") {
        const std::vector<std::uint64_t> counts = permuted_counts();
        const UsageProfile profile = load("strata-rank", counts);
        const HostBudget host = hand_budget({50, 2}, {40, 4});
        StrataPolicy policy;
        const Placement p = policy.initial(budgets_with(host), profile);
        CHECK(p.host_loads == expected_fill(host, counts, {}));
        const std::vector<std::uint8_t> hot = hot_of(p.cards.at(0));
        CHECK(std::any_of(p.host_loads.begin(), p.host_loads.end(), [&](const Prefetch& load) {
            return hot[std::size_t{load.layer} * 384 + static_cast<std::size_t>(load.expert)] != 0;
        }));
    }

    TEST_CASE("empty classes: no host_loads, and the same Decisions as with the classes") {
        const UsageProfile profile = load("empty-classes", permuted_counts());
        StrataPolicy plain, capped;
        const Placement a = plain.initial(budgets_with({}), profile);
        const Placement b = capped.initial(budgets_with(hand_budget({50, 2}, {40, 4})), profile);
        CHECK(a.host_loads.empty());
        StaticPolicy fixed;
        CHECK(fixed.initial(budgets_with({}), profile).host_loads.empty());
        REQUIRE(a.cards.at(0).loads == b.cards.at(0).loads);
        const std::vector<Result> ra = done_results(a), rb = done_results(b);
        std::vector<Expert> experts(6);
        const std::vector<float> weights(6, 0.25f);
        const std::vector<std::uint8_t> on_device(6, 0);
        for (std::uint32_t t = 0; t < 200; ++t) {
            for (std::uint16_t l = 0; l < 40; ++l) {
                for (std::size_t j = 0; j < 6; ++j) {
                    experts[j] = static_cast<Expert>((t * 5 + l + j * 61) % 384);
                }
                const LayerStep s{1, Phase::decode, t, 1, l, experts, weights, on_device};
                plain.observe(s);
                capped.observe(s);
            }
            const Decisions da = plain.tick({Phase::decode, 1, t == 0 ? ra : std::vector<Result>{}, {}});
            const Decisions db = capped.tick({Phase::decode, 1, t == 0 ? rb : std::vector<Result>{}, {}});
            CAPTURE(t);
            REQUIRE(da.promote == db.promote);
            CHECK(db.prefetch.empty());
        }
    }

    TEST_CASE("static over 10,000 ticks releases each tick's transients and decides nothing else") {
        const UsageProfile profile = load("static-ticks", permuted_counts());
        StaticPolicy policy;
        const Placement p = policy.initial(budgets_with(hand_budget({300, 17}, {120, 3})), profile);
        const std::vector<Result> loads = done_results(p);
        std::size_t released = 0;
        for (std::uint32_t t = 0; t < 10'000; ++t) {
            const std::vector<ExpertRef> transients = transients_at(t);
            const std::span<const Result> results = t == 1 ? std::span<const Result>(loads) : std::span<const Result>{};
            const Decisions d = policy.tick({Phase::decode, 1, results, {}, transients, {}});
            CAPTURE(t);
            REQUIRE(d.release == transients);
            REQUIRE(only_release(d));
            released += d.release.size();
        }
        CHECK(released > 50'000);
    }

    TEST_CASE("strata releases every transient and never admits, evicts from the Host Cache or prefetches") {
        const UsageProfile profile = load("strata-ticks", permuted_counts());
        StrataPolicy policy;
        const Placement p = policy.initial(budgets_with(hand_budget({50, 2}, {40, 4})), profile);
        const std::vector<Result> loads = done_results(p);
        std::vector<Expert> experts(12);
        const std::vector<float> weights(12, 0.25f);
        const std::vector<std::uint8_t> on_device(12, 0);
        std::vector<Tier> tiers(12);
        std::size_t promotions = 0;
        for (std::uint32_t t = 0; t < 2'000; ++t) {
            for (std::uint16_t l = 0; l < 40; ++l) {
                for (std::size_t j = 0; j < 12; ++j) {
                    experts[j] = static_cast<Expert>((t * 3 + l * 7 + j * 31) % 384);
                    tiers[j] = j % 3 == 0 ? Tier::offline : Tier::host;
                }
                LayerStep s{1, Phase::decode, t, 2, l, experts, weights, on_device};
                s.tiers = tiers;
                policy.observe(s);
            }
            const std::vector<ExpertRef> transients = transients_at(t);
            const std::span<const Result> results = t == 0 ? std::span<const Result>(loads) : std::span<const Result>{};
            const Decisions d = policy.tick({Phase::decode, 2, results, {}, transients, {}});
            CAPTURE(t);
            REQUIRE(d.release == transients);
            REQUIRE(d.admit.empty());
            REQUIRE(d.host_evict.empty());
            REQUIRE(d.prefetch.empty());
            promotions += d.promote.size();
            // Promotions answer at the next tick, done.
            std::vector<Result> next;
            next.reserve(d.promote.size());
            for (const Promotion& x : d.promote) {
                next.push_back({x.id, Result::Status::done, 0, 0, 0, 0});
            }
            if (!next.empty()) {
                (void)policy.tick({Phase::decode, 0, next, {}});
            }
        }
        CHECK(promotions > 0);
    }

    TEST_CASE("Host Results are accepted once; an unknown or repeated id is std::logic_error") {
        const UsageProfile profile = load("host-results", permuted_counts());
        const Budgets budgets = budgets_with(hand_budget({50, 2}, {40, 4}));
        StrataPolicy strata;
        StaticPolicy fixed;
        for (Policy* policy : std::initializer_list<Policy*>{&strata, &fixed}) {
            CAPTURE(policy->name());
            const Placement p = policy->initial(budgets, profile);
            REQUIRE(p.host_loads.size() == 48 + 36);
            CHECK(p.host_loads.front().id == kFirstPrefetchId);
            CHECK(p.host_loads.back().id == kFirstPrefetchId + 83);
            const std::vector<Result> first{
                {kFirstPrefetchId, Result::Status::done, 1, 0, 1, 0},
                {kFirstPrefetchId + 83, Result::Status::cancelled, 0, 0, 0, 0}};
            CHECK_NOTHROW((void)policy->tick({Phase::decode, 1, first, {}}));
            CHECK_THROWS_AS((void)policy->tick({Phase::decode, 1, first, {}}), std::logic_error);
            const std::vector<Result> unknown{{kFirstPrefetchId + 84, Result::Status::done, 0, 0, 0, 0}};
            CHECK_THROWS_AS((void)policy->tick({Phase::decode, 1, unknown, {}}), std::logic_error);
        }
    }

    TEST_CASE("strata refuses a tier array that is not one entry per pick") {
        StrataPolicy policy;
        (void)policy.initial(budgets_with({}), load("tiers-size", permuted_counts()));
        const std::vector<Expert> experts{1, 2, 3, 4, 5, 6};
        const std::vector<float> weights(6, 0.25f);
        const std::vector<std::uint8_t> on_device(6, 0);
        const std::vector<Tier> five(5, Tier::host);
        LayerStep s{1, Phase::decode, 0, 1, 0, experts, weights, on_device};
        s.tiers = five;
        CHECK_THROWS_AS(policy.observe(s), std::invalid_argument);
    }
}
