// SPDX-License-Identifier: Apache-2.0

// The skip rule of one row (005-SSD-STREAMING/OFFLINE-SKIP, src/moe/skip.hpp), on hand-built rows. Weights are
// powers of two over a sum of 1 (or 1.5, the router's scale), so every mass and budget comparison is exact.

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "moe/skip.hpp"

namespace {

using ttiom::SkipCandidates;
using ttiom::moe::PickClass;
using ttiom::moe::SkipRule;

constexpr PickClass H = PickClass::hot, R = PickClass::resident, O = PickClass::offline;

// Masses 1/2, 1/4, 1/8, 1/16, 1/32, 1/32 at the router's scale 1.5.
constexpr std::array<float, 6> kWeights{0.75f, 0.375f, 0.1875f, 0.09375f, 0.046875f, 0.046875f};

struct Row {
    std::vector<std::uint8_t> skipped = std::vector<std::uint8_t>(6);
    std::vector<std::int32_t> stand_in = std::vector<std::int32_t>(6);
    std::vector<float> weight = std::vector<float>(6);
    int n = 0;
};

Row run(
    const SkipRule& rule,
    std::array<PickClass, 6> classes,
    const std::vector<float>& alt_weights = {},
    const std::vector<PickClass>& alt_classes = {},
    std::array<float, 6> weights = kWeights) {
    Row r;
    r.n = ttiom::moe::skip_row(
        rule,
        weights,
        classes,
        alt_weights,
        alt_classes,
        {.skipped = r.skipped, .stand_in = r.stand_in, .weight = r.weight});
    return r;
}

std::vector<std::uint8_t> skips(std::initializer_list<int> picks) {
    std::vector<std::uint8_t> s(6);
    for (const int j : picks) {
        s.at(static_cast<std::size_t>(j)) = 1;
    }
    return s;
}

// kWeights with the skipped picks at 0.
std::vector<float> kept(const std::vector<std::uint8_t>& skipped) {
    std::vector<float> w(kWeights.begin(), kWeights.end());
    for (std::size_t j = 0; j < 6; ++j) {
        w[j] = skipped[j] != 0 ? 0.0f : w[j];
    }
    return w;
}

}  // namespace

TEST_SUITE("skip") {
    TEST_CASE("skip rule: candidates offline skip only Offline picks, cold every non-Hot pick; Hot never") {
        const std::array<PickClass, 6> classes{H, R, O, R, O, H};
        SkipRule rule{.candidates = SkipCandidates::offline, .threshold = 1.0, .min_keep = 1};
        Row r = run(rule, classes);
        CHECK(r.skipped == skips({2, 4}));
        CHECK(r.n == 2);
        CHECK(r.weight == kept(r.skipped));
        CHECK(r.stand_in == std::vector<std::int32_t>(6, -1));
        rule.candidates = SkipCandidates::cold;
        r = run(rule, classes);
        CHECK(r.skipped == skips({1, 2, 3, 4}));
        CHECK(r.weight == kept(r.skipped));
        rule.candidates = SkipCandidates::off;
        r = run(rule, classes);
        CHECK(r.n == 0);
        CHECK(r.weight == kept(skips({})));
        r = run({.candidates = SkipCandidates::cold, .threshold = 1.0, .min_keep = 1}, {H, H, H, H, H, H});
        CHECK(r.n == 0);
    }

    TEST_CASE("skip rule: the threshold rule, a per-layer override above and below the global value") {
        ttiom::SkipConfig c{.candidates = SkipCandidates::cold, .min_keep = 1};
        c.threshold.assign(40, 0.1f);  // global: 1/16 and both 1/32
        c.threshold[3] = 0.2f;         // above: 1/8 too
        c.threshold[7] = 0.04f;        // below: both 1/32 only
        c.threshold[9] = 0.0f;         // off
        const std::array<PickClass, 6> all{O, O, O, O, O, O};
        CHECK(run(ttiom::moe::rule_of(c, 0), all).skipped == skips({3, 4, 5}));
        CHECK(run(ttiom::moe::rule_of(c, 3), all).skipped == skips({2, 3, 4, 5}));
        CHECK(run(ttiom::moe::rule_of(c, 7), all).skipped == skips({4, 5}));
        CHECK(run(ttiom::moe::rule_of(c, 9), all).n == 0);
        // Strictly below: a mass equal to the threshold stays.
        CHECK(
            run({.candidates = SkipCandidates::cold, .threshold = 0.0625, .min_keep = 1}, all).skipped ==
            skips({4, 5}));
    }

    TEST_CASE("skip rule: the budget in ascending mass, ties to the later rank, stopping at the budget") {
        const std::array<PickClass, 6> all{O, O, O, O, O, O};
        SkipRule rule{.candidates = SkipCandidates::offline, .mass_budget = 0.05, .min_keep = 1};
        CHECK(run(rule, all).skipped == skips({5}));  // the tie of 4 and 5: the later rank first
        rule.mass_budget = 0.0625;                    // exactly both 1/32
        CHECK(run(rule, all).skipped == skips({4, 5}));
        rule.mass_budget = 0.15;  // 1/32 + 1/32 + 1/16 = 0.125; 1/8 more does not fit
        CHECK(run(rule, all).skipped == skips({3, 4, 5}));
        // A Hot pick is no candidate: the budget walks past it.
        CHECK(run(rule, {O, O, O, O, H, O}).skipped == skips({3, 5}));
        // The threshold set's mass counts toward the budget.
        rule.threshold = 0.1;  // {3, 4, 5}: 0.125
        rule.mass_budget = 0.2;
        CHECK(run(rule, all).skipped == skips({3, 4, 5}));
        rule.mass_budget = 0.25;
        CHECK(run(rule, all).skipped == skips({2, 3, 4, 5}));
        rule.mass_budget = 0.1;  // the threshold set alone is over it: nothing added, nothing removed
        CHECK(run(rule, all).skipped == skips({3, 4, 5}));
    }

    TEST_CASE("skip rule: min_keep 1, 2 and 6 trim the highest mass first") {
        const std::array<PickClass, 6> all{O, O, O, O, O, O};
        SkipRule rule{.candidates = SkipCandidates::offline, .mass_budget = 1.0, .min_keep = 1};
        CHECK(run(rule, all).skipped == skips({1, 2, 3, 4, 5}));
        rule.min_keep = 2;
        CHECK(run(rule, all).skipped == skips({2, 3, 4, 5}));
        rule.min_keep = 6;
        CHECK(run(rule, all).n == 0);
        // Ties trim the earlier rank first: with 4 and 5 both candidates and room for one skip, 5 stays skipped.
        rule.min_keep = 5;
        CHECK(run(rule, all).skipped == skips({5}));
    }

    TEST_CASE("skip rule: renormalisation off keeps the computed weights, on restores the row's sum") {
        const std::array<PickClass, 6> all{O, O, O, O, O, O};
        SkipRule rule{.candidates = SkipCandidates::offline, .mass_budget = 0.15, .min_keep = 1};
        Row r = run(rule, all);
        CHECK(r.weight == kept(skips({3, 4, 5})));
        rule.renormalize = true;
        r = run(rule, all);
        double sum = 0.0;
        for (const float w : r.weight) {
            sum += w;
        }
        CHECK(std::abs(sum - 1.5) <= 1e-6 * 1.5);
        CHECK(r.weight[3] == 0.0f);
        CHECK(r.weight[0] / r.weight[1] == doctest::Approx(2.0).epsilon(1e-6));
    }

    TEST_CASE("skip rule: substitution keeps ranks 1-2, takes each eligible alternate once, in rank order") {
        const std::array<PickClass, 6> all{O, O, O, O, O, O};
        const std::vector<float> alt_w{0.04f, 0.03f, 0.02f, 0.01f};
        const std::vector<PickClass> alt{O, H, R, H};
        SkipRule rule{.candidates = SkipCandidates::offline, .threshold = 1.0, .min_keep = 1, .substitute = true};
        Row r = run(rule, all, alt_w, alt);
        CHECK(r.skipped == skips({2, 3, 4, 5}));  // ranks 1-2 are no candidates
        CHECK(r.stand_in == std::vector<std::int32_t>{-1, -1, 1, 2, 3, -1});
        CHECK(r.weight == std::vector<float>{0.75f, 0.375f, 0.03f, 0.02f, 0.01f, 0.0f});
        // Under cold a Host-resident alternate is a candidate itself: only Hot stand-ins.
        rule.candidates = SkipCandidates::cold;
        r = run(rule, all, alt_w, alt);
        CHECK(r.stand_in == std::vector<std::int32_t>{-1, -1, 1, 3, -1, -1});
        CHECK(r.weight == std::vector<float>{0.75f, 0.375f, 0.03f, 0.01f, 0.0f, 0.0f});
        // No eligible alternate: the pick stays skipped, at weight 0.
        r = run(rule, all, {0.04f}, {R});
        CHECK(r.skipped == skips({2, 3, 4, 5}));
        CHECK(r.stand_in == std::vector<std::int32_t>(6, -1));
        // Without substitution, rank 2 is a candidate like any other.
        rule.substitute = false;
        CHECK(run(rule, all, alt_w, alt).skipped == skips({1, 2, 3, 4, 5}));
        // With renormalisation the stand-ins count in the computed sum.
        rule = {
            .candidates = SkipCandidates::offline,
            .threshold = 1.0,
            .min_keep = 1,
            .renormalize = true,
            .substitute = true};
        r = run(rule, all, alt_w, alt);
        double sum = 0.0;
        for (const float w : r.weight) {
            sum += w;
        }
        CHECK(std::abs(sum - 1.5) <= 1e-6 * 1.5);
        CHECK(r.weight[2] > 0.03f);
    }
}
