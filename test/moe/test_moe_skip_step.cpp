// SPDX-License-Identifier: Apache-2.0

// MoeStep's skip rule (005-SSD-STREAMING/OFFLINE-SKIP) on the miss path's rig (HostRig: the real HostCache, fake
// reads, RecordingPolicy, the World log): what is read, computed and observed per row phase, and the counters.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fakes.hpp"

namespace {

using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using Tier = ttiom::placement::Tier;
using ttiom::SkipCandidates;

// Masses 1/2, 1/4, 1/8, 1/16, 1/32, 1/32 at the router's scale 1.5: exact in float and double.
constexpr std::array<float, 6> kWeights{0.75f, 0.375f, 0.1875f, 0.09375f, 0.046875f, 0.046875f};
constexpr int kHot = 10, kHotAlt = 11;  // device slots 0 and 1
constexpr int kRes1 = 20, kRes3 = 21;   // Host-resident picks (ranks 2 and 4), every layer
constexpr int kResAlt = 22;             // a Host-resident alternate
constexpr int kLoadingAlt = 24;         // an alternate whose fill read stays open (loading)

// Offline pick i (ranks 3, 5, 6) of a row at `pos`: distinct per position below 46, even (class 0).
int offline(std::int64_t pos, int i) { return 100 + (((static_cast<int>(pos) * 6) + (2 * i)) % 280); }

int pick(int, std::int64_t pos, int j) {
    switch (j) {
        case 0: return kHot;
        case 1: return kRes1;
        case 2: return offline(pos, 0);
        case 3: return kRes3;
        case 4: return offline(pos, 1);
        default: return offline(pos, 2);
    }
}

ttiom::MoeOptions skip_options(SkipCandidates c, double budget, bool substitute = false) {
    ttiom::MoeOptions o;
    o.skip.candidates = c;
    o.skip.mass_budget = budget;
    o.skip.substitute = substitute;
    return o;
}

// 130 slots a class; the resident picks and alternates filled in every layer, kLoadingAlt's fill read left open.
struct Rig {
    HostRig rig;
    Driver d;
    explicit Rig(const ttiom::MoeOptions& options) : rig({130, 2}, {130, 2}, options), d(make()) {}
    Driver make() {
        rig.world.slot = [](int, int e) { return e == kHot ? 0 : e == kHotAlt ? 1 : -1; };
        std::vector<ttiom::placement::Prefetch> fill;
        for (const int e : {kRes1, kRes3, kResAlt, kLoadingAlt}) {
            for (int l = 0; l < kLayers; ++l) {
                fill.push_back(
                    {.id = static_cast<std::uint32_t>(1 + fill.size()),
                     .layer = static_cast<std::uint16_t>(l),
                     .expert = static_cast<ttiom::placement::Expert>(e)});
            }
        }
        rig.world.host_fill_loads = fill;
        rig.prepare();
        rig.land_fill(fill.size(), [](const ttiom::FileRange& r) {
            return (r.offset / 12288) % 384 == static_cast<std::uint64_t>(kLoadingAlt);
        });
        rig.world.on_cold_wait = [this](int) { rig.complete_demands(); };
        Driver driver = rig.driver();
        driver.picks = pick;
        driver.weights = [](int, std::int64_t, int j) { return kWeights.at(static_cast<std::size_t>(j)); };
        return driver;
    }
};

// A decode, a score and a prefill row in one 3-row step: Sessions 0, 1, 2 at positions 5, 3 and 0.
const std::vector<Row> kMixed{{0, 5, Mode::Decode}, {1, 3, Mode::Score}, {2, 0, Mode::Prefill}};

using Computed = std::set<std::tuple<int, int, float>>;  // (row, expert, weight)

Computed cold_of(const HostRig& rig, int layer) {
    Computed c;
    for (const ColdRun& run : rig.world.cold_runs) {
        if (run.layer == layer) {
            for (const auto& p : run.picks) {
                c.insert({p.row, p.expert, p.weight});
            }
        }
    }
    return c;
}

Computed hot_of(const HostRig& rig, int layer) {
    Computed c;
    for (const WritePicks& w : rig.world.write_picks) {
        if (w.layer == layer) {
            for (const auto& p : w.picks) {
                c.insert({p.row, p.expert, p.weight});
            }
        }
    }
    return c;
}

std::size_t demands(const HostRig& rig, int layer, int expert) {
    return rig.world.count("demand " + std::to_string(layer) + " " + std::to_string(expert));
}

}  // namespace

TEST_SUITE("skip_step") {
    TEST_CASE("MOE skip: a mixed step skips in decode and score rows only; reads, computed picks, observe, counters") {
        Rig r(skip_options(SkipCandidates::offline, 0.1));  // skips ranks 5 and 6 (1/16), not rank 3 (3/16)
        r.d.run_rows(kMixed);
        for (const int l : {0, 17, 39}) {
            CAPTURE(l);
            for (const std::int64_t pos : {5, 3}) {
                CHECK(demands(r.rig, l, offline(pos, 0)) == 1);
                CHECK(demands(r.rig, l, offline(pos, 1)) == 0);
                CHECK(demands(r.rig, l, offline(pos, 2)) == 0);
                CHECK(r.rig.world.count("lease " + std::to_string(l) + " " + std::to_string(offline(pos, 1))) == 0);
            }
            for (int i = 0; i < 3; ++i) {
                CHECK(demands(r.rig, l, offline(0, i)) == 1);  // the prefill row's
            }
            const Computed cold{
                {0, kRes1, 0.375f},
                {0, offline(5, 0), 0.1875f},
                {0, kRes3, 0.09375f},
                {1, kRes1, 0.375f},
                {1, offline(3, 0), 0.1875f},
                {1, kRes3, 0.09375f},
                {2, kRes1, 0.375f},
                {2, offline(0, 0), 0.1875f},
                {2, kRes3, 0.09375f},
                {2, offline(0, 1), 0.046875f},
                {2, offline(0, 2), 0.046875f}};
            CHECK(cold_of(r.rig, l) == cold);
            CHECK(hot_of(r.rig, l) == Computed{{0, kHot, 0.75f}, {1, kHot, 0.75f}, {2, kHot, 0.75f}});
            // observe (and so the trace) sees the router's true picks, weights and tiers.
            const ObservedStep& s = r.rig.policy->observed.at(static_cast<std::size_t>(l));
            std::vector<ttiom::placement::Expert> experts;
            std::vector<float> weights;
            std::vector<Tier> tiers;
            for (const Row& row : kMixed) {
                for (int j = 0; j < kK; ++j) {
                    experts.push_back(static_cast<ttiom::placement::Expert>(pick(l, row.pos, j)));
                    weights.push_back(kWeights.at(static_cast<std::size_t>(j)));
                }
                tiers.insert(
                    tiers.end(), {Tier::device, Tier::host, Tier::offline, Tier::host, Tier::offline, Tier::offline});
            }
            CHECK(s.experts == experts);
            CHECK(s.weights == weights);
            CHECK(s.tiers == tiers);
        }
        const auto total = r.rig.step->counters();
        CHECK(total.routed_picks == 3 * kLayers * kK);
        CHECK(total.skipped_picks == 2 * kLayers * 2);
        CHECK(total.substituted_picks == 0);
        CHECK(total.hot_picks + total.host_picks + total.offline_picks + total.skipped_picks == total.routed_picks);
        for (const int s : {0, 1}) {
            CAPTURE(s);
            const auto c = r.rig.step->counters(s);
            CHECK(c.routed_picks == kLayers * kK);
            CHECK(c.skipped_picks == kLayers * 2);
            CHECK(c.hot_picks == kLayers);
            CHECK(c.host_picks == kLayers * 2);
            CHECK(c.offline_picks == kLayers);
        }
        const auto p = r.rig.step->counters(2);
        CHECK(p.skipped_picks == 0);
        CHECK(p.offline_picks == kLayers * 3);

        // A chunk step is prefill throughout: nothing skipped.
        r.rig.world.log.clear();
        r.d.run(Mode::Prefill, 0, kChunk);
        CHECK(r.rig.step->counters().skipped_picks == total.skipped_picks);
        CHECK(r.rig.world.count("wave_read 0 " + std::to_string(offline(1, 2))) == 1);  // streamed (§ 10.7)
    }

    TEST_CASE("MOE skip: candidates cold skip Host-resident picks too; renormalised weights") {
        ttiom::MoeOptions o = skip_options(SkipCandidates::cold, 0.15);  // ranks 6, 5, 4: 1/8 of mass
        o.skip.renormalize = true;
        Rig r(o);
        r.d.run_rows({{0, 5, Mode::Decode}});
        const float scale = 1.5f / (0.75f + 0.375f + 0.1875f);
        CHECK(demands(r.rig, 3, offline(5, 0)) == 1);
        CHECK(demands(r.rig, 3, offline(5, 1)) == 0);
        const Computed cold = cold_of(r.rig, 3);
        REQUIRE(cold.size() == 2);
        CHECK(std::get<1>(*cold.begin()) == kRes1);
        CHECK(std::get<2>(*cold.begin()) == doctest::Approx(0.375f * scale).epsilon(1e-6));
        const auto c = r.rig.step->counters(0);
        CHECK(c.skipped_picks == kLayers * 3);
        CHECK(c.host_picks == kLayers);
    }

    TEST_CASE(
        "MOE skip: stand-ins, Hot or Host-resident under offline, Hot only under cold; never loading or Offline") {
        // Per row: a loading alternate, an Offline one, a Hot one, a Host-resident one, in rank order.
        const auto alternates = [](int, std::int64_t pos, int a) {
            const std::array<std::pair<int, float>, 4> alts{
                {{kLoadingAlt, 0.03f}, {300 + static_cast<int>(pos), 0.025f}, {kHotAlt, 0.02f}, {kResAlt, 0.015f}}};
            return alts.at(static_cast<std::size_t>(a));
        };
        for (const SkipCandidates c : {SkipCandidates::offline, SkipCandidates::cold}) {
            CAPTURE(static_cast<int>(c));
            Rig r(skip_options(c, 0.1, true));  // skips ranks 5 and 6 under both
            r.d.alternates_n = 4;
            r.d.alternate = alternates;
            r.d.run_rows(kMixed);
            const bool offline_class = c == SkipCandidates::offline;
            for (const int l : {0, 39}) {
                CAPTURE(l);
                Computed hot{
                    {0, kHot, 0.75f}, {1, kHot, 0.75f}, {2, kHot, 0.75f}, {0, kHotAlt, 0.02f}, {1, kHotAlt, 0.02f}};
                CHECK(hot_of(r.rig, l) == hot);
                const Computed cold = cold_of(r.rig, l);
                CHECK(cold.count({0, kResAlt, 0.015f}) == (offline_class ? 1 : 0));
                CHECK(cold.count({1, kResAlt, 0.015f}) == (offline_class ? 1 : 0));
                CHECK(cold.size() == (offline_class ? 13 : 11));
                for (const int e : {kLoadingAlt, 300, 303, 305, kHotAlt, kResAlt}) {
                    CHECK(demands(r.rig, l, e) == 0);
                }
                // The router's picks only: stand-ins are not observed.
                const ObservedStep& s = r.rig.policy->observed.at(static_cast<std::size_t>(l));
                CHECK(std::count(s.experts.begin(), s.experts.end(), kHotAlt) == 0);
                CHECK(std::count(s.experts.begin(), s.experts.end(), kResAlt) == 0);
            }
            const std::uint64_t per_row = offline_class ? 2 : 1;
            CHECK(r.rig.step->counters().substituted_picks == std::uint64_t{2} * kLayers * per_row);
            CHECK(r.rig.step->counters(0).substituted_picks == kLayers * per_row);
            CHECK(r.rig.step->counters(2).substituted_picks == 0);
            CHECK(r.rig.step->counters().skipped_picks == 2 * kLayers * 2);
            const auto t = r.rig.step->counters();
            CHECK(t.hot_picks + t.host_picks + t.offline_picks + t.skipped_picks == t.routed_picks);
        }
    }

    TEST_CASE("MOE skip: with no eligible alternate a skipped pick stays skipped; the same alternate not twice") {
        Rig r(skip_options(SkipCandidates::offline, 0.1, true));
        r.d.alternates_n = 3;
        r.d.alternate = [](int, std::int64_t, int a) {
            return std::pair{a == 0 ? kLoadingAlt : a == 1 ? 301 : kHotAlt, 0.02f};
        };
        r.d.run_rows({{0, 5, Mode::Decode}});
        // Ranks 5 and 6 skipped; one Hot alternate: it stands in for rank 5 only.
        CHECK(hot_of(r.rig, 7) == Computed{{0, kHot, 0.75f}, {0, kHotAlt, 0.02f}});
        CHECK(r.rig.step->counters(0).substituted_picks == kLayers);
        CHECK(r.rig.step->counters(0).skipped_picks == 2 * kLayers);
        CHECK(demands(r.rig, 7, 301) == 0);
    }

    TEST_CASE("MOE skip: candidates off does no skip work, whatever the other keys; outputs as without them") {
        ttiom::MoeOptions o;
        o.skip.threshold.assign(kLayers, 1.0f);
        o.skip.mass_budget = 1.0;
        o.skip.substitute = true;
        Rig a(o);
        Rig b(ttiom::MoeOptions{});
        for (Rig* r : {&a, &b}) {
            r->d.alternates_n = 2;
            r->d.alternate = [](int, std::int64_t, int i) { return std::pair{i == 0 ? kHotAlt : kResAlt, 0.01f}; };
            r->d.run_rows(kMixed);
        }
        CHECK(a.rig.world.log == b.rig.world.log);
        for (int l = 0; l < kLayers; ++l) {
            CHECK(cold_of(a.rig, l) == cold_of(b.rig, l));
            CHECK(hot_of(a.rig, l) == hot_of(b.rig, l));
        }
        CHECK(a.rig.step->counters().skipped_picks == 0);
        CHECK(a.rig.step->counters().offline_picks == b.rig.step->counters().offline_picks);
    }
}
