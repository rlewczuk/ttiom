// SPDX-License-Identifier: Apache-2.0

// TieredPolicy at the Policy seam, one case per rule of docs/architecture.md § 10.2, tiered, on hand-sized budgets
// whose Decisions are computed by hand: 2-5 layers of 8 experts, k = 2, every layer's counts
// 200, 81, 80, 60, 40, 30, 15, 6 (sum 512, so the heat is the count). Three Expert Cache slots per layer: experts 0
// and 1 Hot and a spare. One Host class of 4 KiB slots, by default 4 · layers + 1 slots with floor 1, so the fill
// holds experts 1-4 of every layer and the gates are on. StrataConfig margin 1, bonus 0: expert 2 is promoted over
// expert 1 (heat 81) once its heat is 82. Every Decisions passes the Host Cache contract helper below.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/tiered_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

constexpr std::uint16_t kExperts = 8;
constexpr std::uint64_t kCardSlot = 10'000;  // R: the credit's cap is 40,000
constexpr std::uint64_t kHostSlot = 4096;
constexpr std::uint32_t F = kFirstPrefetchId;

struct Setup {
    std::uint16_t layers = 2;
    std::optional<std::uint32_t> slots{};  // default 4 · layers + 1
    std::uint32_t floor = 1;
    bool feed = false;  // copies_feed_promotions: MXFP4
    StrataConfig strata{.margin = 1.0f, .bonus = 0.0f};
    TieredConfig tiered{};
    std::vector<std::uint64_t> counts{};  // per (layer, expert); empty: every layer 200, 81, ..., 6
};

UsageProfile profile(std::uint16_t layers, const std::vector<std::uint64_t>& counts = {}) {
    ProfileFile f{.layers = layers, .experts = kExperts, .k = 2};
    for (std::uint16_t l = 0; l < layers && counts.empty(); ++l) {
        for (const std::uint64_t c : {200, 81, 80, 60, 40, 30, 15, 6}) {
            f.counts.push_back(c);
        }
    }
    f.counts.insert(f.counts.end(), counts.begin(), counts.end());
    const fs::path path =
        scratch_dir() / ("tiered-" + std::to_string(layers) + (counts.empty() ? "" : "-custom") + ".profile");
    write_file(path, f.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

Budgets budgets(const Setup& s) {
    Budgets b{
        .layers = s.layers,
        .experts = kExperts,
        .picks = 2,
        .cards = {{3 * kCardSlot * s.layers, std::vector<std::uint64_t>(s.layers, kCardSlot)}}};
    b.host.copies_feed_promotions = s.feed;
    b.host.classes = {
        {.slot_bytes = kHostSlot, .slots = s.slots.value_or(4u * s.layers + 1), .reserve_floor = s.floor}};
    b.host.record_class.assign(std::size_t{s.layers} * kExperts, 0);
    return b;
}

// A policy and the Host Cache as the contract sees it: every Decisions is checked against the conditions of
// HostCache::check (host_cache.cpp), then applied to this mirror.
struct Rig {
    enum State : std::uint8_t { none, loading, resident };
    Setup setup;
    TieredPolicy policy;
    Placement placement;
    std::vector<std::uint8_t> state, tail;
    std::vector<std::pair<std::uint32_t, std::size_t>> prefetches;  // id, record

    explicit Rig(Setup s = {}) : setup(s), policy(s.strata, s.tiered) {
        placement = policy.initial(budgets(setup), profile(setup.layers, setup.counts));
        state.assign(std::size_t{setup.layers} * kExperts, none);
        tail.assign(state.size(), 0);
        for (const Prefetch& p : placement.host_loads) {
            state.at(rec(p.layer, p.expert)) = loading;
        }
    }
    static std::size_t rec(std::uint16_t l, Expert e) {
        return std::size_t{l} * kExperts + static_cast<std::size_t>(e);
    }
    static std::size_t rec(const ExpertRef& r) { return rec(r.layer, r.expert); }

    // n picks of `e` in one step of ceil(n / 2) rows (decode: heat + 1 each), padded with -1; prefill: one chunk of
    // 40 rows (> 32: a chunk step).
    void picks(std::uint16_t layer, Expert e, std::size_t n, bool on_device = false, Phase phase = Phase::decode) {
        const std::uint32_t tokens = phase == Phase::prefill ? 40 : static_cast<std::uint32_t>((n + 1) / 2);
        std::vector<Expert> experts(std::size_t{tokens} * 2, -1);
        std::fill_n(experts.begin(), n, e);
        const std::vector<float> weights(experts.size(), 0.5f);
        const std::vector<std::uint8_t> device(experts.size(), on_device ? 1 : 0);
        policy.observe({1, phase, 0, tokens, layer, experts, weights, device});
    }

    // The Results of the Expert Cache's loads and the Host Cache fill, done except the listed records' fill loads.
    std::vector<Result> fill(const std::vector<ExpertRef>& failed = {}) const {
        std::vector<Result> out;
        for (const Promotion& p : placement.cards.at(0).loads) {
            out.push_back({p.id, Result::Status::done, 0, 0, 0, 0});
        }
        for (const Prefetch& p : placement.host_loads) {
            const bool fail = std::find(failed.begin(), failed.end(), ExpertRef{p.layer, p.expert}) != failed.end();
            out.push_back({p.id, fail ? Result::Status::failed : Result::Status::done, kHostSlot, 0, 0, 0});
        }
        return out;
    }

    Decisions tick(
        const std::vector<Result>& results,
        const std::vector<ExpertRef>& transients = {},
        std::uint32_t tokens = 1,
        std::uint64_t queued_promotion_bytes = 0) {
        for (const Result& r : results) {  // the Host Cache's commit
            if (r.id < F) {
                continue;
            }
            for (const Prefetch& p : placement.host_loads) {
                if (p.id == r.id) {
                    state.at(rec(p.layer, p.expert)) = r.status == Result::Status::done ? resident : none;
                }
            }
            for (const auto& [id, r2] : prefetches) {
                if (id == r.id) {
                    state.at(r2) = r.status == Result::Status::done ? resident : none;
                }
            }
        }
        Tick t{Phase::decode, tokens, results, {}, transients, {}};
        t.io.queued = {0, queued_promotion_bytes, 0};
        const Decisions d = policy.tick(t);
        check(d, transients);
        return d;
    }

    // HostCache::check's conditions (host_cache.cpp), then the apply: tail_set, tail_clear, admit, host_evict,
    // release, prefetches.
    void check(const Decisions& d, const std::vector<ExpertRef>& transients) {
        std::multiset<std::size_t> named;
        for (const auto* list : {&d.admit, &d.release}) {
            for (const ExpertRef& r : *list) {
                named.insert(rec(r));
            }
        }
        std::multiset<std::size_t> want;
        for (const ExpertRef& r : transients) {
            want.insert(rec(r));
        }
        REQUIRE_MESSAGE(named == want, "admit and release must name each transient exactly once");
        for (const ExpertRef& r : d.tail_set) {
            REQUIRE(std::find(d.tail_clear.begin(), d.tail_clear.end(), r) == d.tail_clear.end());
            tail.at(rec(r)) = 1;
        }
        for (const ExpertRef& r : d.tail_clear) {
            tail.at(rec(r)) = 0;
        }
        for (const ExpertRef& r : d.admit) {
            state.at(rec(r)) = resident;
        }
        std::set<std::size_t> evicted;
        for (const ExpertRef& r : d.host_evict) {
            REQUIRE_MESSAGE(state.at(rec(r)) != loading, "host_evict of a loading expert");
            REQUIRE_MESSAGE(tail.at(rec(r)) == 0, "host_evict of a tail duplicate");
            REQUIRE_MESSAGE(
                std::find(d.admit.begin(), d.admit.end(), r) == d.admit.end(), "host_evict of an admission");
            REQUIRE_MESSAGE(state.at(rec(r)) == resident, "host_evict of an expert that is not resident");
            REQUIRE(evicted.insert(rec(r)).second);
            state.at(rec(r)) = none;
        }
        for (const Prefetch& p : d.prefetch) {
            REQUIRE_MESSAGE(state.at(rec(p.layer, p.expert)) == none, "a prefetch of an expert with a copy");
            state.at(rec(p.layer, p.expert)) = loading;
            prefetches.emplace_back(p.id, rec(p.layer, p.expert));
        }
    }
};

using Refs = std::vector<ExpertRef>;
using Promotions = std::vector<Promotion>;

Result done(std::uint32_t id) { return {id, Result::Status::done, 0, 0, 0, 0}; }

}  // namespace

TEST_SUITE("tiered") {
    TEST_CASE("make_policy forwards placement.tiered to tiered") {
        // tail_keep 0 through make_policy: no tail_set at the fill's Results (the default sets (0, 1), (1, 1)).
        Config c;
        c.policy = "tiered";
        c.tiered.tail_keep = 0;
        const std::unique_ptr<Policy> policy = make_policy(c);
        const Setup s;
        const Placement p = policy->initial(budgets(s), profile(s.layers));
        std::vector<Result> r;
        for (const Promotion& x : p.cards.at(0).loads) {
            r.push_back(done(x.id));
        }
        for (const Prefetch& x : p.host_loads) {
            r.push_back({x.id, Result::Status::done, kHostSlot, 0, 0, 0});
        }
        CHECK(policy->tick({Phase::decode, 1, r, {}}).tail_set.empty());
    }

    TEST_CASE("gates switch on iff a class cannot hold its records above the floor") {
        CHECK(Rig{}.policy.gates());                                       // 9 slots - 1 < 16 records
        CHECK(Rig{Setup{.slots = 16}}.policy.gates());                     // 15 < 16
        CHECK_FALSE(Rig{Setup{.slots = 17}}.policy.gates());               // 16 = 16
        CHECK_FALSE(Rig{Setup{.slots = 30, .floor = 13}}.policy.gates());  // 17 > 16
        TieredPolicy plain;
        Budgets b = budgets({});
        b.host = {};  // no classes: every Host Variant resident
        (void)plain.initial(b, profile(2));
        CHECK_FALSE(plain.gates());
    }

    TEST_CASE("gates stay off through the fill's Offline Experts: no tails, StrataPolicy's swaps") {
        Rig rig{Setup{.slots = 17}};
        StrataPolicy strata(rig.setup.strata);
        (void)strata.initial(budgets(rig.setup), profile(2));
        // The Expert Cache's loads land; the Host Cache fill does not, so every record is Offline (loading).
        std::vector<Result> loads;
        for (const Promotion& p : rig.placement.cards[0].loads) {
            loads.push_back(done(p.id));
        }
        for (int t = 0; t < 3; ++t) {
            rig.picks(0, 2, 2);
            rig.picks(1, 3, 2);
            const std::vector<Result> r = t == 0 ? loads : std::vector<Result>{};
            strata.observe(
                {1,
                 Phase::decode,
                 0,
                 1,
                 0,
                 std::vector<Expert>{2, 2},
                 std::vector<float>{0.5f, 0.5f},
                 std::vector<std::uint8_t>{0, 0}});
            strata.observe(
                {1,
                 Phase::decode,
                 0,
                 1,
                 1,
                 std::vector<Expert>{3, 3},
                 std::vector<float>{0.5f, 0.5f},
                 std::vector<std::uint8_t>{0, 0}});
            const Decisions d = rig.tick(r);
            const Decisions s = strata.tick({Phase::decode, 1, r, {}});
            CAPTURE(t);
            CHECK(d.promote == s.promote);
            CHECK(d.tail_set.empty());
            CHECK(d.prefetch.empty());
            CHECK(d.host_evict.empty());
        }
        // The victim (0, 1) has no Host copy, which G3 would refuse: the gates are off.
        CHECK(rig.state[Rig::rec(0, 1)] == Rig::loading);
    }

    TEST_CASE("the fill: the rank over the non-Hot experts and the tails, then the other Hot Experts coldest first") {
        // Rank: heat 81 (l, 1) [the tails], 80 (l, 2), 60, 40, 30, 15, 6, the lower record on ties; then (0, 0),
        // (1, 0) (both 200, the lower record first) while slots remain.
        const Refs ranked{
            {0, 1},
            {1, 1},
            {0, 2},
            {1, 2},
            {0, 3},
            {1, 3},
            {0, 4},
            {1, 4},
            {0, 5},
            {1, 5},
            {0, 6},
            {1, 6},
            {0, 7},
            {1, 7}};
        const auto refs = [](const Placement& p) {
            Refs out;
            for (std::size_t i = 0; i < p.host_loads.size(); ++i) {
                CHECK(p.host_loads[i].id == F + i);
                out.push_back({p.host_loads[i].layer, p.host_loads[i].expert});
            }
            return out;
        };
        CHECK(refs(Rig{}.placement) == Refs(ranked.begin(), ranked.begin() + 8));
        Refs all = ranked;
        all.push_back({0, 0});
        CHECK(refs(Rig{Setup{.slots = 16}}.placement) == all);
        all.push_back({1, 0});
        CHECK(refs(Rig{Setup{.slots = 17}}.placement) == all);
        // tail_keep 0: no tails among the initial loads, so the rank starts at (l, 2) and (l, 1) come last.
        Rig none{Setup{.slots = 15, .tiered = {.tail_keep = 0}}};
        CHECK(
            refs(none.placement) == Refs{
                                        {0, 2},
                                        {1, 2},
                                        {0, 3},
                                        {1, 3},
                                        {0, 4},
                                        {1, 4},
                                        {0, 5},
                                        {1, 5},
                                        {0, 6},
                                        {1, 6},
                                        {0, 7},
                                        {1, 7},
                                        {0, 1},
                                        {1, 1}});
        // tail_keep 2: both Hot Experts are tails, ranked by heat: (0, 0) and (1, 0) first.
        Rig two{Setup{.tiered = {.tail_keep = 2}}};
        CHECK(refs(two.placement) == Refs{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}});
    }

    TEST_CASE("tails: tail_set at the loads' Results, tail_clear when a swap changes the coldest Hot Expert") {
        Rig rig;
        const Decisions d1 = rig.tick(rig.fill());
        CHECK(d1.tail_set == Refs{{0, 1}, {1, 1}});
        CHECK(d1.tail_clear.empty());
        rig.picks(0, 2, 2);  // 82 > 81
        const Decisions d2 = rig.tick({});
        REQUIRE(d2.promote == Promotions{{5, 0, 2, 1}});
        CHECK(d2.tail_set.empty());
        const Decisions d3 = rig.tick({done(5)});  // Hot {0, 2}: the tail is now 2 (82)
        CHECK(d3.tail_set == Refs{{0, 2}});
        CHECK(d3.tail_clear == Refs{{0, 1}});
    }

    TEST_CASE("G1 (MXFP4): the hottest Cold hit with a Host copy, resident or transient") {
        for (const bool feed : {false, true}) {
            CAPTURE(feed);
            Rig rig{Setup{.feed = feed}};
            (void)rig.tick(rig.fill({{0, 2}}));  // (0, 2) has no Host copy
            // One chunk: expert 2 picked 3 times (83), expert 3 22 times (82), both on the CPU.
            std::vector<Expert> experts(80, -1);
            std::fill_n(experts.begin(), 3, 2);
            std::fill_n(experts.begin() + 3, 22, 3);
            const std::vector<float> w(80, 0.5f);
            const std::vector<std::uint8_t> cpu(80, 0);
            rig.policy.observe({1, Phase::prefill, 0, 40, 0, experts, w, cpu});
            const Decisions d = rig.tick({});
            // IQ2_XS: no G1, expert 2. MXFP4: 2 has no copy, so 3, the hottest hit that has one.
            CHECK(d.promote == Promotions{{5, 0, static_cast<Expert>(feed ? 3 : 2), 1}});
        }
        // MXFP4: a transient copy passes G1.
        Rig rig{Setup{.feed = true}};
        (void)rig.tick(rig.fill({{0, 2}}));
        rig.picks(0, 2, 2);
        CHECK(rig.tick({}).promote.empty());
        rig.picks(0, 2, 1);
        const Decisions d = rig.tick({}, {{0, 2}});
        CHECK(d.promote == Promotions{{5, 0, 2, 1}});
        CHECK(d.admit == Refs{{0, 2}});  // case 1: free 2 - 1 >= target 1
    }

    TEST_CASE("G2 credit: accrual of swap_io_budget per token, a refusal until it pays the Coded record") {
        Rig rig{Setup{.tiered = {.swap_io_budget = 3000}}};
        (void)rig.tick(rig.fill());  // credit 3,000
        for (int t = 2; t <= 4; ++t) {
            rig.picks(0, 2, 1);  // 81, 82, 83: eligible from tick 3
            const Decisions d = rig.tick({});
            CAPTURE(t);
            // IQ2_XS: 10,000 B; credit 9,000 at tick 3, 12,000 at 4. The new tail (0, 2) has a copy.
            CHECK(d.promote == (t < 4 ? Promotions{} : Promotions{{5, 0, 2, 1}}));
        }
    }

    TEST_CASE("G2 credit: capped at 4 records") {
        // 15,000 B per token over 10 ticks would be 150,000; the cap keeps 40,000 = 4 swaps of 10,000 B.
        Rig rig{Setup{.layers = 5, .tiered = {.swap_io_budget = 15'000}}};
        (void)rig.tick(rig.fill());
        for (int t = 0; t < 9; ++t) {
            (void)rig.tick({});
        }
        for (std::uint16_t l = 0; l < 5; ++l) {
            rig.picks(l, 2, 2);
        }
        // Equal gains (1): the lower layer first; the fifth is refused.
        CHECK(rig.tick({}).promote == Promotions{{11, 0, 2, 1}, {12, 1, 2, 1}, {13, 2, 2, 1}, {14, 3, 2, 1}});
    }

    TEST_CASE("G2 gain order: descending heat_c - margin · heat_v - bonus, not ascending layers") {
        Rig rig{Setup{.tiered = {.swap_io_budget = 12'000}}};
        rig.picks(0, 2, 2);  // gain 1
        rig.picks(1, 2, 3);  // gain 2
        const Decisions d = rig.tick(rig.fill());
        CHECK(d.promote == Promotions{{5, 1, 2, 1}});  // 12,000 pays one swap: layer 1's
    }

    TEST_CASE("G2: a swap the credit cannot pay stops the tick's swaps; it pays the new tail's record too") {
        Rig rig{Setup{.tiered = {.swap_io_budget = 12'000}}};
        rig.picks(0, 2, 3);  // gain 2, but (0, 2), the new tail, has no copy: 10,000 + 4,096 > 12,000
        rig.picks(1, 2, 2);  // gain 1, 10,000 would fit
        const Decisions d = rig.tick(rig.fill({{0, 2}}));
        CHECK(d.promote.empty());
        CHECK(d.prefetch.empty());  // the tails (0, 1), (1, 1) have copies
    }

    TEST_CASE("G2 backlog: no swap while Tick.io's unstarted Promotion bytes exceed swap_backlog_records records") {
        for (const std::uint64_t queued : {20'001, 20'000}) {
            CAPTURE(queued);
            Rig rig;
            rig.picks(0, 2, 2);
            const Decisions d = rig.tick(rig.fill(), {}, 1, queued);
            CHECK(d.promote == (queued > 20'000 ? Promotions{} : Promotions{{5, 0, 2, 1}}));
        }
    }

    TEST_CASE("G3: the victim waits for its Host copy, which the tail prefetch brings") {
        Rig rig;
        rig.picks(0, 2, 2);
        const Decisions d1 = rig.tick(rig.fill({{0, 1}}));
        CHECK(d1.promote.empty());                                   // the victim (0, 1) has no copy
        CHECK(d1.prefetch == std::vector<Prefetch>{{F + 8, 0, 1}});  // free 2 - 1 >= target 1
        rig.picks(0, 2, 1);
        CHECK(rig.tick({}).promote.empty());  // still loading
        rig.picks(0, 2, 1);
        const Decisions d3 = rig.tick({{F + 8, Result::Status::done, kHostSlot, 0, 0, 0}});
        CHECK(d3.promote == Promotions{{5, 0, 2, 1}});
        CHECK(d3.prefetch.empty());
    }

    TEST_CASE("tail prefetch: at most one per tick, ascending layers") {
        Rig rig;
        const Decisions d1 = rig.tick(rig.fill({{0, 1}, {1, 1}}));
        CHECK(d1.prefetch == std::vector<Prefetch>{{F + 8, 0, 1}});
        const Decisions d2 = rig.tick({});
        CHECK(d2.prefetch == std::vector<Prefetch>{{F + 9, 1, 1}});
        CHECK(rig.tick({}).prefetch.empty());
    }

    TEST_CASE("tail prefetch: paid from the credit; none while the credit is below its record") {
        Rig rig{Setup{.tiered = {.swap_io_budget = 3000}}};
        CHECK(rig.tick(rig.fill({{0, 1}})).prefetch.empty());                  // 3,000 < 4,096
        CHECK(rig.tick({}).prefetch == std::vector<Prefetch>{{F + 8, 0, 1}});  // 6,000
    }

    TEST_CASE("tail prefetch: a unique gives way only below strata's margin · heat + bonus") {
        // Target 2 (two transients: ema 1, ⌈1.5⌉), free 2: no room without an eviction, and no duplicate to evict
        // ((1, 1) is a tail). The coldest unique is (0, 4) at 40 against the tail (0, 1) at 81.
        for (const float margin : {1.0f, 2.5f}) {
            CAPTURE(margin);
            Rig rig{Setup{.strata = {.margin = margin, .bonus = 0.0f}, .tiered = {.reserve_max = 1.0}}};
            rig.picks(0, 7, 1);
            rig.picks(1, 7, 1);
            const Decisions d = rig.tick(rig.fill({{0, 1}}), {{0, 7}, {1, 7}});
            CHECK(d.release == Refs{{0, 7}, {1, 7}});  // 7 > 40 + 1 fails
            CHECK(d.admit.empty());
            if (margin == 1.0f) {  // 81 > 40
                CHECK(d.host_evict == Refs{{0, 4}});
                CHECK(d.prefetch == std::vector<Prefetch>{{F + 8, 0, 1}});
            } else {  // 81 > 100 fails
                CHECK(d.host_evict.empty());
                CHECK(d.prefetch.empty());
            }
        }
    }

    TEST_CASE(
        "admission cases 1 and 3: a free slot above the target, then heat_t > host_margin · heat_u + host_bonus") {
        Rig rig;
        (void)rig.tick(rig.fill({{1, 4}}));  // free 2, target 1
        rig.picks(0, 5, 13);                 // 43
        rig.picks(1, 5, 11);                 // 41
        const Decisions d2 = rig.tick({}, {{1, 5}, {0, 5}});
        CHECK(d2.admit == Refs{{0, 5}});    // the hotter first: case 1
        CHECK(d2.release == Refs{{1, 5}});  // free 1: case 3 against (0, 4) at 40: 41 > 41 fails
        CHECK(d2.host_evict.empty());
        rig.picks(1, 5, 1);  // 42
        const Decisions d3 = rig.tick({}, {{1, 5}});
        CHECK(d3.admit == Refs{{1, 5}});
        CHECK(d3.host_evict == Refs{{0, 4}});
        CHECK(d3.release.empty());
    }

    TEST_CASE("admission case 2: a non-tail duplicate, the hottest first, the lower record on ties") {
        // No tails, and failed loads of (0, 1) and (1, 1): each layer swaps expert 2 into its empty slot, so (0, 2)
        // and (1, 2) become duplicates at 81.
        Rig rig{Setup{.tiered = {.tail_keep = 0}}};
        std::vector<Result> r = rig.fill();
        for (Result& x : r) {
            x.status = x.id == 3 || x.id == 4 ? Result::Status::failed : x.status;
        }
        rig.picks(0, 2, 1);
        rig.picks(1, 2, 1);
        REQUIRE(rig.tick(r).promote == Promotions{{5, 0, 2, -1}, {6, 1, 2, -1}});
        (void)rig.tick({done(5), done(6)});
        rig.picks(0, 7, 1);
        rig.picks(1, 6, 1);
        const Decisions d = rig.tick({}, {{0, 7}, {1, 6}});  // 7 and 16: (1, 6) first; free 1, target 1
        CHECK(d.admit == Refs{{1, 6}, {0, 7}});
        CHECK(d.host_evict == Refs{{0, 2}, {1, 2}});
    }

    TEST_CASE("unique protection: a unique is never evicted for a colder expert") {
        Rig rig;  // the duplicates (l, 1) are tails
        (void)rig.tick(rig.fill());
        rig.picks(0, 7, 30);  // 36 < 40 + 1
        const Decisions d = rig.tick({}, {{0, 7}});
        CHECK(d.admit.empty());
        CHECK(d.host_evict.empty());
        CHECK(d.release == Refs{{0, 7}});
    }

    TEST_CASE("release names the transients not admitted, in Tick.transients order") {
        Rig rig;
        (void)rig.tick(rig.fill({{0, 3}}));  // free 2: one admission by case 1
        rig.picks(1, 6, 1);
        rig.picks(0, 5, 1);
        const Decisions d = rig.tick({}, {{1, 7}, {1, 6}, {0, 7}, {0, 5}});  // (1, 7), (0, 7) not picked
        CHECK(d.admit == Refs{{0, 5}});
        CHECK(d.release == Refs{{1, 7}, {1, 6}, {0, 7}});
    }

    TEST_CASE("reserve: the EMA per class and the target clamp(⌈gain · ema⌉, floor, max(floor, ⌊max · slots⌋))") {
        // The tails (l, 1) stay; the uniques go coldest first, the lower record on ties.
        Rig rig{Setup{.tiered = {.reserve_max = 1.0}}};
        (void)rig.tick(rig.fill());
        const Refs two{{0, 5}, {1, 5}};
        const Refs six{{0, 5}, {1, 5}, {0, 6}, {1, 6}, {0, 7}, {1, 7}};
        rig.picks(0, 0, 1, true);                             // a decode step on the device: no candidate
        CHECK(rig.tick({}, two).host_evict == Refs{{0, 4}});  // ema 1, target 2, free 1
        rig.picks(0, 0, 1, true);
        CHECK(rig.tick({}, two).host_evict == Refs{{1, 4}});  // ema 1.5, target 3
        rig.picks(0, 0, 1, true);
        CHECK(rig.tick({}, six).host_evict == Refs{{0, 3}, {1, 3}, {0, 2}});  // ema 3.75, target 6
        // reserve_max caps the target at ⌊0.25 · 9⌋ = 2.
        Rig capped{Setup{.tiered = {.reserve_max = 0.25}}};
        (void)capped.tick(capped.fill());
        capped.picks(0, 0, 1, true);
        CHECK(capped.tick({}, six).host_evict == Refs{{0, 4}});
    }

    TEST_CASE("reserve: duplicates first, hottest first, then uniques coldest first, until free reaches the target") {
        // 17 slots hold all 16 records (gates off, no tails): the Hot (l, 0) and (l, 1) are duplicates.
        Rig rig{Setup{.slots = 17u, .tiered = {.reserve_gain = 8.0, .reserve_max = 1.0}}};
        REQUIRE_FALSE(rig.policy.gates());
        (void)rig.tick(rig.fill({{0, 7}, {1, 7}}));
        rig.picks(0, 0, 1, true);  // a decode step on the device: no candidate
        // ema 1, target 8, free 17 - 14 = 3: five evictions
        CHECK(rig.tick({}, Refs{{0, 7}, {1, 7}}).host_evict == Refs{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0, 6}});
    }

    TEST_CASE("eviction never takes a tail, a loading slot or (MXFP4) an in-flight Promotion's source") {
        const Refs four{{0, 5}, {1, 5}, {0, 6}, {1, 6}};  // target ⌈4 · 2⌉ = 8, free 1
        {                                                 // the tails (l, 1) stay: every unique goes
            Rig rig{Setup{.tiered = {.reserve_gain = 4.0, .reserve_max = 1.0}}};
            (void)rig.tick(rig.fill());
            rig.picks(0, 0, 1, true);
            CHECK(rig.tick({}, four).host_evict == Refs{{0, 4}, {1, 4}, {0, 3}, {1, 3}, {0, 2}, {1, 2}});
        }
        {  // the fill still loading: nothing is evictable
            Rig rig{Setup{.tiered = {.reserve_gain = 4.0, .reserve_max = 1.0}}};
            std::vector<Result> loads;
            for (const Promotion& p : rig.placement.cards[0].loads) {
                loads.push_back(done(p.id));
            }
            rig.picks(0, 0, 1, true);
            const Decisions d = rig.tick(loads, four);
            CHECK(d.host_evict.empty());
            CHECK(d.prefetch.empty());
        }
        {  // MXFP4: the swap 2 -> 1 in flight keeps (0, 2)'s copy
            Rig rig{Setup{.feed = true, .tiered = {.reserve_gain = 4.0, .reserve_max = 1.0}}};
            rig.picks(0, 2, 2);
            REQUIRE(rig.tick(rig.fill()).promote == Promotions{{5, 0, 2, 1}});
            rig.picks(0, 0, 1, true);
            CHECK(rig.tick({}, four).host_evict == Refs{{0, 4}, {1, 4}, {0, 3}, {1, 3}, {1, 2}});
        }
    }

    TEST_CASE("chunk steps: their transients are not candidates, and a chunk-only interval evicts nothing") {
        Rig rig{Setup{.tiered = {.reserve_max = 1.0}}};
        (void)rig.tick(rig.fill());
        rig.picks(0, 7, 60, false, Phase::prefill);  // one chunk of 40 rows: heat 66
        const Refs six{{0, 5}, {1, 5}, {0, 6}, {1, 6}, {0, 7}, {1, 7}};
        const Decisions d1 = rig.tick({}, six);  // target 5, free 1
        CHECK(d1.admit.empty());
        CHECK(d1.host_evict.empty());
        CHECK(d1.release == six);
        rig.picks(0, 0, 1, true);  // a decode step: ema 1.5, target 3
        const Decisions d2 = rig.tick({}, {});
        CHECK(d2.host_evict == Refs{{0, 4}, {1, 4}});
    }

    TEST_CASE(
        "a 32-row step of decode, score and short-prompt rows: its transients, the prompt rows' too, are candidates") {
        // BATCH-STREAM: one Session's decode row, another's score window of 16 and a third's short-prompt part of
        // 15 in one step of T = 32 (a 32-row step: decode_rows, rule 4); only the prompt rows pick (0, 5). The same
        // rows as a chunk step (T = 47 > 32) admit nothing. Free 2, target 1: case 1 admits with room, and neither
        // half needs an eviction, so "no chunk step evicts" is the case "chunk steps: … evicts nothing" above.
        const auto step = [](Rig& rig, std::uint32_t prompt_rows) {
            const std::uint32_t tokens = 17 + prompt_rows;
            std::vector<Expert> experts(std::size_t{tokens} * 2, -1);
            std::vector<std::uint32_t> sessions(tokens, 3);
            std::vector<std::uint64_t> positions(tokens);
            std::vector<Phase> phases(tokens, Phase::prefill);
            sessions[0] = 1;
            positions[0] = 50;
            phases[0] = Phase::decode;
            for (std::uint32_t r = 1; r < tokens; ++r) {
                sessions[r] = r <= 16 ? 2 : 3;
                positions[r] = r <= 16 ? 99 + r : r - 17;
                phases[r] = r <= 16 ? Phase::score : Phase::prefill;
                experts[std::size_t{r} * 2] = r <= 16 ? -1 : 5;
            }
            const std::vector<float> weights(experts.size(), 0.5f);
            const std::vector<std::uint8_t> device(experts.size(), 0);
            rig.policy.observe(
                {1, Phase::decode, 50, tokens, 0, experts, weights, device, sessions, positions, phases});
        };
        Rig rig;
        (void)rig.tick(rig.fill({{0, 3}}));
        step(rig, 15);
        const Decisions d = rig.tick({}, {{0, 5}}, 32);
        CHECK(d.admit == Refs{{0, 5}});
        CHECK(d.release.empty());

        Rig chunk;
        (void)chunk.tick(chunk.fill({{0, 3}}));
        step(chunk, 30);
        const Decisions c = chunk.tick({}, {{0, 5}}, 47);
        CHECK(c.admit.empty());
        CHECK(c.release == Refs{{0, 5}});
    }

    TEST_CASE(
        "MXFP4: a swap from a transient released at the same tick, after the tail prefetch counted its slot free") {
        // § 10.2, tiered, "A known interaction": the chunk's transient (0, 5) (heat 82) is no admission candidate, so
        // it is released; G1 takes it as the swap's source, and MOE pins its slot after the prefetch of the tail
        // (1, 1) counted that slot free. The Host Cache may then cancel the prefetch; the tail is prefetched again.
        Rig rig{Setup{.feed = true}};
        rig.picks(0, 5, 52, false, Phase::prefill);
        const Decisions d1 = rig.tick(rig.fill({{1, 1}}), {{0, 5}});
        CHECK(d1.release == Refs{{0, 5}});
        CHECK(d1.prefetch == std::vector<Prefetch>{{F + 8, 1, 1}});  // free 2 - 1 >= target 1
        CHECK(d1.promote == Promotions{{5, 0, 5, 1}});               // 4,096 B for the new tail (0, 5)
        // The prefetch cancelled: now (0, 5)'s pin counts, free 1, so the unique (0, 4) (40 < 81) gives way.
        rig.picks(0, 0, 1, true);
        const Decisions d2 = rig.tick({{F + 8, Result::Status::cancelled, 0, 0, 0, 0}});
        CHECK(d2.host_evict == Refs{{0, 4}});
        CHECK(d2.prefetch == std::vector<Prefetch>{{F + 9, 1, 1}});
    }

    TEST_CASE("heat() is the Hot tier's: StrataPolicy's, bit for bit") {
        Rig rig;
        StrataPolicy strata(rig.setup.strata);
        (void)strata.initial(budgets(rig.setup), profile(2));
        const std::vector<Result> r = rig.fill();
        for (int t = 0; t < 300; ++t) {
            const std::vector<Expert> e{static_cast<Expert>(t % 8), static_cast<Expert>((t * 3 + 1) % 8)};
            const std::vector<float> w{0.5f, 0.5f};
            const std::vector<std::uint8_t> dev{0, 1};
            for (std::uint16_t l = 0; l < 2; ++l) {
                const LayerStep s{1, Phase::decode, 0, 1, l, e, w, dev};
                rig.policy.observe(s);
                strata.observe(s);
            }
            const std::span<const Result> results = t == 0 ? std::span<const Result>(r) : std::span<const Result>{};
            (void)rig.tick(t == 0 ? r : std::vector<Result>{});  // through the contract helper
            (void)strata.tick({Phase::decode, 1, results, {}});
        }
        REQUIRE(rig.policy.heat().size() == 16);
        CHECK(std::equal(rig.policy.heat().begin(), rig.policy.heat().end(), strata.heat().begin()));
    }

    TEST_CASE("G1 and G3 (MXFP4) judge the mirror after the tick's Host evictions, the tail prefetch's included") {
        // § 10.2, tiered, rule 13: the swaps see the mirror after rules 9, 10 and 12. Layer 0's counts all 100 (heat
        // 64 each: Hot 0 and 1, the lower ids), layer 1's 200, 81, ..., 6; 5 slots, floor 1. The fill (4 loads) is the
        // rank over the non-Hot experts and the tails (0, 0) and (1, 1): (1, 1) 81, (1, 2) 80, (0, 0) 64, (0, 2) 64;
        // the load of (1, 1) fails.
        std::vector<std::uint64_t> counts(kExperts, 100);
        for (const std::uint64_t c : {200, 81, 80, 60, 40, 30, 15, 6}) {
            counts.push_back(c);
        }
        Rig rig{Setup{.slots = 5, .feed = true, .counts = counts}};
        REQUIRE(
            rig.placement.host_loads == std::vector<Prefetch>{{F, 1, 1}, {F + 1, 1, 2}, {F + 2, 0, 0}, {F + 3, 0, 2}});
        rig.picks(0, 2, 1);  // 65 > the victim (0, 0) at 64: eligible, and (0, 2) has a copy
        rig.picks(1, 5, 1);  // the tick's transient
        const Decisions d = rig.tick(rig.fill({{1, 1}}), {{1, 5}});
        CHECK(d.admit == Refs{{1, 5}});  // case 1: free 2 - 1 >= target 1
        // The tail (1, 1) has no copy and no room: the unique (0, 2) gives way (81 > 65) ...
        CHECK(d.host_evict == Refs{{0, 2}});
        CHECK(d.prefetch == std::vector<Prefetch>{{F + 4, 1, 1}});
        // ... so G1 no longer finds a copy of (0, 2): no Promotion, though the credit (35,904 B) would pay 4,096.
        CHECK(d.promote.empty());
        // The same tick with the tail's copy loaded: no prefetch, no eviction ((1, 5) at 31 is released against
        // (0, 2) at 65), and the swap goes, 4,096 B for its new tail (0, 1).
        Rig loaded{Setup{.slots = 5, .feed = true, .counts = counts}};
        loaded.picks(0, 2, 1);
        loaded.picks(1, 5, 1);
        const Decisions d2 = loaded.tick(loaded.fill(), {{1, 5}});
        CHECK(d2.release == Refs{{1, 5}});
        CHECK(d2.host_evict.empty());
        CHECK(d2.prefetch.empty());
        CHECK(d2.promote == Promotions{{5, 0, 2, 0}});
    }

    TEST_CASE("the eviction order rescans once a class's 16 coldest uniques are gone") {
        // 5 layers, 31 slots (floor 1): the fill holds (l, 1)-(l, 6) of every layer, 30 records: the tails (l, 1) and
        // 25 uniques, more than the order's first 16. Target ⌈40 · 0.5⌉ = 20 at the one transient, free 31 - 30 = 1:
        // 19 evictions, so the order runs out of its 16 and rescans.
        Rig rig{Setup{.layers = 5, .slots = 31, .tiered = {.reserve_gain = 40.0, .reserve_max = 1.0}}};
        (void)rig.tick(rig.fill());
        rig.picks(0, 0, 1, true);                    // a decode step on the device: no candidate
        const Decisions d = rig.tick({}, {{0, 7}});  // (0, 7) not picked: released
        // The uniques coldest first, the lower record on ties: (l, 6) at 15, (l, 5) at 30, (l, 4) at 40, then the
        // first four of (l, 3) at 60.
        Refs want;
        for (const Expert e : {6, 5, 4, 3}) {
            for (std::uint16_t l = 0; l < 5; ++l) {
                want.push_back({l, e});
            }
        }
        want.pop_back();
        CHECK(d.host_evict == want);
    }

    TEST_CASE("a transient out of range or repeated is std::invalid_argument") {
        Rig rig;
        (void)rig.tick(rig.fill());
        for (const Refs& bad : {Refs{{2, 0}}, Refs{{0, 8}}, Refs{{0, -1}}, Refs{{0, 5}, {0, 5}}}) {
            CHECK_THROWS_AS((void)rig.policy.tick({Phase::decode, 1, {}, {}, bad, {}}), std::invalid_argument);
        }
        CHECK(rig.tick({}, {{0, 5}}).release == Refs{{0, 5}});  // the marks were cleared
    }

    TEST_CASE("a bad transient is std::invalid_argument without Host classes too (rule 2, unconditional)") {
        Setup s;
        TieredPolicy policy(s.strata, s.tiered);
        Budgets b = budgets(s);
        b.host = {};
        (void)policy.initial(b, profile(s.layers, s.counts));
        for (const Refs& bad : {Refs{{2, 0}}, Refs{{0, 8}}, Refs{{0, 5}, {0, 5}}}) {
            CHECK_THROWS_AS((void)policy.tick({Phase::decode, 1, {}, {}, bad, {}}), std::invalid_argument);
        }
    }

    TEST_CASE("a bad transient leaves the tick unapplied: a retry consumes its pending Results") {
        Rig rig;
        const std::vector<Result> results = rig.fill();
        const std::vector<float> before(rig.policy.heat().begin(), rig.policy.heat().end());
        CHECK_THROWS_AS(
            (void)rig.policy.tick({Phase::decode, 300, results, {}, Refs{{0, 5}, {0, 5}}, {}}), std::invalid_argument);
        CHECK(std::equal(before.begin(), before.end(), rig.policy.heat().begin()));  // no decay at 300 tokens
        CHECK_NOTHROW((void)rig.tick(results));                                      // neither id was consumed
    }

    TEST_CASE("an unknown Result id leaves no transient marks for the next tick") {
        Rig rig;
        (void)rig.tick(rig.fill());
        for (const std::uint32_t id : {F + 1000, 1000u}) {  // a Prefetch id, a Promotion id
            CAPTURE(id);
            const std::vector<Result> unknown{{id, Result::Status::done, 0, 0, 0, 0}};
            CHECK_THROWS((void)rig.policy.tick({Phase::decode, 1, unknown, {}, Refs{{0, 5}}, {}}));
            CHECK(rig.tick({}, {{0, 5}}).release == Refs{{0, 5}});  // not "repeated", not admitted
        }
    }

    TEST_CASE("an unknown or repeated Prefetch id is std::logic_error; tick() before initial() too") {
        Rig rig;
        const std::vector<Result> one{{F, Result::Status::done, kHostSlot, 0, 0, 0}};
        CHECK_NOTHROW((void)rig.policy.tick({Phase::decode, 1, one, {}}));
        CHECK_THROWS_AS((void)rig.policy.tick({Phase::decode, 1, one, {}}), std::logic_error);
        const std::vector<Result> unknown{{F + 8, Result::Status::done, kHostSlot, 0, 0, 0}};
        CHECK_THROWS_AS((void)rig.policy.tick({Phase::decode, 1, unknown, {}}), std::logic_error);
        TieredPolicy fresh;
        CHECK_THROWS_AS((void)fresh.tick({Phase::decode, 1, {}, {}}), std::logic_error);
    }
}
