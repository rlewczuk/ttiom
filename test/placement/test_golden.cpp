// SPDX-License-Identifier: Apache-2.0

// The golden replay: every scenario of test/data/placement through make_policy(),
// against strata_oracle.py's expected outputs. The inputs (routing traces, shipped
// profiles, final heat) are in the build tree, written by the placement_oracle test.

#include <doctest/doctest.h>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <span>
#include <variant>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/tiered_policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ttiom::placement;

namespace {

// The capped tiered scenarios (GOLDENS): golden ones at placement.tiered's defaults, and one per key moved off it.
constexpr std::size_t kTieredScenarios = 17;

struct Scenario {
    std::string name;
    json expected;
    fs::path input(const std::string& ext) const { return fs::path(TTIOM_PLACEMENT_INPUTS) / (name + ext); }
};

std::vector<Scenario> scenarios() {
    std::vector<Scenario> out;
    for (const auto& entry : fs::directory_iterator(TTIOM_PLACEMENT_GOLDEN)) {
        if (entry.path().extension() == ".json") {
            std::ifstream f(entry.path());
            out.push_back({entry.path().stem().string(), json::parse(f)});
        }
    }
    std::sort(out.begin(), out.end(), [](const Scenario& a, const Scenario& b) { return a.name < b.name; });
    REQUIRE(out.size() >= 24 + kTieredScenarios);
    return out;
}

// A scenario with a Host budget: the three-tier path, trace 2.1 (ORACLE-HOST).
bool capped(const Scenario& s) { return s.expected["budgets"].contains("host"); }

UsageProfile profile_of(const Scenario& s) {
    const fs::path path = s.input(".profile");
    REQUIRE_MESSAGE(fs::exists(path), path.string() << " is missing: run the placement_oracle test");
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".unused", .shipped_only = true});
}

// The scenario's budgets; a capped one's Host classes from host_classes() over its records' 4 KiB-rounded bytes,
// checked against the oracle's (its Python host_classes).
Budgets budgets_of(const Scenario& s) {
    const json& b = s.expected["budgets"];
    Budgets out = ttiom::test::placement::one_card(
        b["cache_bytes"].get<std::uint64_t>(), b["slot_bytes"].get<std::vector<std::uint64_t>>());
    if (!capped(s)) {
        return out;
    }
    const json& h = b["host"];
    std::vector<std::uint64_t> slots;
    for (const std::uint64_t r : h["record_bytes"].get<std::vector<std::uint64_t>>()) {
        slots.insert(slots.end(), out.experts, (r + 4095) / 4096 * 4096);
    }
    out.host =
        host_classes(h["bytes"].get<std::uint64_t>(), slots, h["reserve_floor"].get<std::uint32_t>(), profile_of(s));
    out.host.copies_feed_promotions = h["copies_feed_promotions"].get<bool>();
    const json& want = h["classes"];
    REQUIRE(out.host.classes.size() == want.size());
    for (std::size_t c = 0; c < want.size(); ++c) {
        CAPTURE(c);
        CHECK(out.host.classes[c].slot_bytes == want[c][0].get<std::uint64_t>());
        CHECK(out.host.classes[c].slots == want[c][1].get<std::uint32_t>());
        CHECK(out.host.classes[c].reserve_floor == want[c][2].get<std::uint32_t>());
    }
    return out;
}

// <name>.hostloads: the oracle's Placement.host_loads, 8 B each (u32 id, u16 layer, i16 expert).
std::vector<Prefetch> read_host_loads(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f, path.string());
    std::vector<Prefetch> out;
    std::uint8_t r[8];
    while (f.read(reinterpret_cast<char*>(r), 8)) {
        Prefetch p{};
        std::memcpy(&p.id, r, 4);
        std::memcpy(&p.layer, r + 4, 2);
        std::memcpy(&p.expert, r + 6, 2);
        out.push_back(p);
    }
    return out;
}

std::string hex(std::uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

// XXH3-64 of a file, streamed.
std::string file_digest(const fs::path& path) {
    XXH3_state_t* state = XXH3_createState();
    XXH3_64bits_reset(state);
    std::ifstream f(path, std::ios::binary);
    std::vector<char> buf(std::size_t{1} << 20);
    while (f.read(buf.data(), static_cast<std::streamsize>(buf.size())) || f.gcount() > 0) {
        XXH3_64bits_update(state, buf.data(), static_cast<std::size_t>(f.gcount()));
    }
    const std::uint64_t d = XXH3_64bits_digest(state);
    XXH3_freeState(state);
    return hex(d);
}

// plan.md Decision 2: the XXH3-64 of the 40 x 384 float32 heat, little-endian, layer-major.
std::string heat_digest(std::span<const float> heat) { return hex(XXH3_64bits(heat.data(), heat.size_bytes())); }

std::vector<float> read_heat(const fs::path& path) {
    std::vector<float> heat(std::size_t{40} * 384);
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(
        f.read(reinterpret_cast<char*>(heat.data()), static_cast<std::streamsize>(heat.size() * 4)), path.string());
    return heat;
}

// The golden scenarios proper, not the config and static ones (strata_oracle.py's flag).
bool golden(const Scenario& s) { return s.expected["golden"].get<bool>(); }

// Strata's constants (ds4_model.cu L1108-1114), which every scenario pins in its config.
StrataConfig strata_constants() {
    return parse_config(nlohmann::json{
                            {"strata",
                             {{"heat_scale", 512.0},
                              {"decay", 0.9},
                              {"decay_tokens", 256},
                              {"margin", 1.25},
                              {"bonus", 1.0},
                              {"max_inflight", 8}}}})
        .strata;
}

// placement.tiered's defaults today (docs/engine.md), as literals: a later default change cannot move a golden.
TieredConfig tiered_constants() {
    return parse_config(nlohmann::json{
                            {"tiered",
                             {{"host_margin", 1.0},
                              {"host_bonus", 1.0},
                              {"tail_keep", 1},
                              {"reserve_gain", 1.5},
                              {"reserve_max", 0.02},
                              {"swap_io_budget", 4'194'304},
                              {"swap_backlog_records", 2}}}})
        .tiered;
}

struct Replay {
    std::size_t ticks = 0, steps = 0, promotions = 0;
    std::map<std::string, std::uint64_t> results;       // the Expert Cache's, by status
    std::map<std::string, std::uint64_t> host_results;  // the Host Cache's (ids from kFirstPrefetchId), by status
    std::map<std::string, std::uint64_t> delays;        // Result tick - Promotion tick - 1
    std::size_t host_ticks = 0, tier_steps = 0, releases = 0;  // ticks with a Host tick record, steps with tiers
    std::size_t host_decisions = 0;  // admit, host_evict, prefetch, cancel, tail_set, tail_clear entries
    std::vector<std::uint64_t> tiers = std::vector<std::uint64_t>(4, 0);  // picks per Tier
};

// Feeds the scenario's trace to the policy, checking every tick against the oracle's
// Promotions and heat digests, and a tick with a Host tick record (2.1) against the
// Decisions the oracle recorded there. `inject`, if given, adds Results to tick t's (from 1).
Replay replay(const Scenario& s, Policy& policy, const std::function<std::vector<Result>(std::size_t t)>& inject = {}) {
    const bool own_heat = policy.name() != "static";  // static's heat() is the profile: no digests
    const json& promotions = s.expected["promotions"];
    const json& digests = s.expected["heat_digests"];
    std::size_t next_promotion = 0, next_digest = 0;
    std::map<std::uint32_t, std::size_t> decided;  // Promotion id -> tick
    Replay out;
    TraceReader reader(s.input(".trace"));
    while (const auto record = reader.next()) {
        if (const auto* step = std::get_if<StepRecord>(&*record)) {
            policy.observe(step->view());
            ++out.steps;
            out.tier_steps += (step->flags & 8) != 0 ? 1 : 0;
            for (const Tier t : step->tiers) {
                ++out.tiers.at(static_cast<std::size_t>(t));
            }
            continue;
        }
        const auto& tick = std::get<TickRecord>(*record);
        const std::size_t t = ++out.ticks;
        CAPTURE(t);
        for (const Result& r : tick.results) {
            ++(r.id >= kFirstPrefetchId ? out.host_results : out.results)
                [r.status == Result::Status::done     ? "done"
                 : r.status == Result::Status::failed ? "failed"
                                                      : "cancelled"];
            if (const auto it = decided.find(r.id); it != decided.end()) {
                ++out.delays[std::to_string(t - it->second - 1)];
            }
        }
        Tick view = tick.view();
        std::vector<Result> results;
        if (inject) {
            results.assign(view.results.begin(), view.results.end());
            const std::vector<Result> more = inject(t);
            results.insert(results.end(), more.begin(), more.end());
            view.results = results;
        }
        const Decisions d = policy.tick(view);
        for (const Promotion& p : d.promote) {
            REQUIRE_MESSAGE(next_promotion < promotions.size(), "an extra Promotion at tick " << t);
            const json& w = promotions[next_promotion++];
            CAPTURE(w.dump());
            REQUIRE(w[0].get<std::size_t>() == t);
            REQUIRE(
                p == Promotion{
                         w[1].get<std::uint32_t>(), w[2].get<std::uint16_t>(), w[3].get<Expert>(), w[4].get<Expert>()});
            decided[p.id] = t;
        }
        REQUIRE_MESSAGE(
            (next_promotion == promotions.size() || promotions[next_promotion][0].get<std::size_t>() > t),
            "a missing Promotion at tick " << t);
        if (tick.host) {  // the oracle's Decisions, recorded in the trace
            ++out.host_ticks;
            const Decisions& w = tick.decisions;
            REQUIRE(d.promote.size() == w.promote.size());
            for (std::size_t i = 0; i < w.promote.size(); ++i) {
                CHECK(d.promote[i] == w.promote[i]);
            }
            CHECK(d.evict == w.evict);
            CHECK(d.prefetch == w.prefetch);
            CHECK(d.cancel == w.cancel);
            CHECK(d.admit == w.admit);
            CHECK(d.host_evict == w.host_evict);
            CHECK(d.release == w.release);
            CHECK(d.tail_set == w.tail_set);
            CHECK(d.tail_clear == w.tail_clear);
            out.releases += d.release.empty() ? 0 : 1;
            out.host_decisions += d.admit.size() + d.host_evict.size() + d.prefetch.size() + d.cancel.size() +
                                  d.tail_set.size() + d.tail_clear.size();
        } else {
            CHECK(d.evict.empty());
            CHECK(d.prefetch.empty());
            CHECK(d.cancel.empty());
            CHECK(d.admit.empty());
            CHECK(d.host_evict.empty());
            CHECK(d.release.empty());
            CHECK(d.tail_set.empty());
            CHECK(d.tail_clear.empty());
        }
        out.promotions += d.promote.size();
        if (own_heat && t % 100 == 0) {
            REQUIRE(next_digest < digests.size());
            REQUIRE(digests[next_digest][0].get<std::size_t>() == t);
            REQUIRE(heat_digest(policy.heat()) == digests[next_digest++][1].get<std::string>());
        }
    }
    CHECK_FALSE(reader.truncated());
    CHECK(next_promotion == promotions.size());
    CHECK(next_digest == digests.size());
    return out;
}

// The Expert Cache's Placement against the oracle's: slots, spare and the initial loads.
void check_card_placement(const Scenario& s, const CardPlacement& p) {
    const json& want = s.expected["placement"];
    CHECK(p.slots == want["slots"].get<std::vector<std::uint16_t>>());
    CHECK(p.spare == want["spare"].get<std::vector<std::uint8_t>>());
    const json& loads = want["loads"];
    REQUIRE(p.loads.size() == loads.size());
    for (std::size_t i = 0; i < loads.size(); ++i) {
        CAPTURE(i);
        REQUIRE(
            p.loads[i] ==
            Promotion{
                loads[i][0].get<std::uint32_t>(), loads[i][1].get<std::uint16_t>(), loads[i][2].get<Expert>(), -1});
    }
}

// The replay's ticks, Promotions, Expert Cache Results by status and their delays against the oracle's totals.
void check_totals(const Scenario& s, const Replay& r) {
    const json& totals = s.expected["totals"];
    CHECK(r.ticks == totals["ticks"].get<std::size_t>());
    CHECK(r.promotions == totals["promotions"].get<std::size_t>());
    for (const char* status : {"done", "failed", "cancelled"}) {
        const auto it = r.results.find(status);
        CHECK((it == r.results.end() ? 0 : it->second) == totals[status].get<std::uint64_t>());
    }
    CHECK(json(r.delays) == s.expected["coverage"]["result_delays"]);
}

// The policy's final heat against the oracle's <name>.heat, bit for bit, and its digest.
void check_final_heat(const Scenario& s, const Policy& policy) {
    const std::vector<float> want = read_heat(s.input(".heat"));
    const std::span<const float> got = policy.heat();
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        CAPTURE(i / 384);  // layer
        CAPTURE(i % 384);  // expert
        REQUIRE(std::bit_cast<std::uint32_t>(got[i]) == std::bit_cast<std::uint32_t>(want[i]));
    }
    CHECK(heat_digest(got) == s.expected["final_heat_digest"].get<std::string>());
}

// The scenario's config with placement.policy tiered; its placement.strata keys kept.
Config as_tiered(const Scenario& s) {
    Config c = parse_config(s.expected["config"]);
    c.policy = "tiered";
    return c;
}

// tiered on an uncapped strata scenario: the oracle's Placement.cards, Promotions, heat digests and final heat.
// `host`: Host classes for the budgets; `inject`: the fill's Results by tick.
void check_equal_to_strata(
    const Scenario& s,
    const HostBudget& host,
    const std::function<void(const Placement&)>& placed,
    const std::function<std::vector<Result>(std::size_t)>& inject) {
    // Through make_policy, as the engine and the sweep build it: the config scenarios' placement.strata reach it.
    const std::unique_ptr<Policy> made = make_policy(as_tiered(s));
    auto* const tiered = dynamic_cast<TieredPolicy*>(made.get());
    REQUIRE(tiered != nullptr);
    TieredPolicy& policy = *tiered;
    Budgets budgets = budgets_of(s);
    budgets.host = host;
    const Placement all = policy.initial(budgets, profile_of(s));
    REQUIRE_FALSE(policy.gates());
    placed(all);
    check_card_placement(s, all.cards.at(0));
    check_totals(s, replay(s, policy, inject));
    check_final_heat(s, policy);
}

// The uncapped strata scenarios: 11 golden and 6 config ones.
std::vector<Scenario> uncapped_strata() {
    std::vector<Scenario> out;
    for (Scenario& s : scenarios()) {
        if (!capped(s) && parse_config(s.expected["config"]).policy == "strata") {
            out.push_back(std::move(s));
        }
    }
    REQUIRE(out.size() == 17);
    return out;
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("every scenario's Placement equals the oracle's") {
        for (const Scenario& s : scenarios()) {
            CAPTURE(s.name);
            const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
            const Placement all = policy->initial(budgets_of(s), profile_of(s));
            if (capped(s)) {  // the Host Cache fill, against <name>.hostloads and its digest
                REQUIRE(file_digest(s.input(".hostloads")) == s.expected["host_loads"]["digest"].get<std::string>());
                const std::vector<Prefetch> want = read_host_loads(s.input(".hostloads"));
                CHECK(want.size() == s.expected["host_loads"]["count"].get<std::size_t>());
                CHECK(all.host_loads == want);
            } else {
                CHECK(all.host_loads.empty());
            }
            check_card_placement(s, all.cards.at(0));
        }
    }

    TEST_CASE("every scenario replays the oracle's Promotions and heat") {
        for (const Scenario& s : scenarios()) {
            CAPTURE(s.name);
            REQUIRE(file_digest(s.input(".trace")) == s.expected["inputs_digest"].get<std::string>());
            REQUIRE(file_digest(s.input(".profile")) == s.expected["profile_digest"].get<std::string>());
            const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
            (void)policy->initial(budgets_of(s), profile_of(s));
            const Replay r = replay(s, *policy);
            if (capped(s)) {  // 2.1: tiers in every step record, a Host tick record after every tick
                CHECK(r.tier_steps == r.steps);
                CHECK(r.host_ticks == r.ticks);
                CHECK(json(r.tiers) == s.expected["coverage"]["tiers"]);
                for (const char* status : {"done", "failed", "cancelled"}) {
                    const auto it = r.host_results.find(status);
                    CHECK(
                        (it == r.host_results.end() ? 0 : it->second) ==
                        s.expected["host_results"][status].get<std::uint64_t>());
                }
                CHECK(r.releases > 0);  // every policy releases the transients it does not admit
                if (policy->name() == "tiered") {
                    CHECK(r.host_decisions > 0);  // admissions, Host evictions, tails, prefetches
                } else {
                    CHECK(r.host_decisions == 0);  // static and strata decide nothing else on the Host side
                }
            } else {
                CHECK(r.host_ticks == 0);
                CHECK(r.host_results.empty());
            }
            CHECK(r.steps == s.expected["totals"]["steps"].get<std::size_t>() * 40);
            check_totals(s, r);

            if (policy->name() == "static") {
                CHECK(s.expected["final_heat_digest"] == "");
                continue;
            }
            check_final_heat(s, *policy);
        }
    }

    TEST_CASE("every strata scenario replays the same under a capped seven-class Host budget") {
        // The IQ2_XS Host Pack's classes at about half its records' bytes: Offline Experts exist, the Expert Cache's
        // decisions must not change (Promotion ids stay below kFirstPrefetchId).
        const std::vector<std::uint64_t> slots = ttiom::test::placement::iq2xs_slots();
        const std::uint64_t half = std::accumulate(slots.begin(), slots.end(), std::uint64_t{0}) / 2;
        std::size_t n = 0;
        for (const Scenario& s : scenarios()) {
            const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
            if (policy->name() != "strata" || capped(s)) {
                continue;
            }
            CAPTURE(s.name);
            ++n;
            const UsageProfile profile = profile_of(s);
            Budgets budgets = budgets_of(s);
            budgets.host = host_classes(half, slots, 17, profile);
            REQUIRE(budgets.host.classes.size() == 7);
            const Placement p = policy->initial(budgets, profile);
            CHECK_FALSE(p.host_loads.empty());
            CHECK(p.host_loads.size() < std::size_t{40} * 384);
            const Replay r = replay(s, *policy);
            const json& totals = s.expected["totals"];
            CHECK(r.promotions == totals["promotions"].get<std::size_t>());
            for (const char* status : {"done", "failed", "cancelled"}) {
                const auto it = r.results.find(status);
                CHECK((it == r.results.end() ? 0 : it->second) == totals[status].get<std::uint64_t>());
            }
            CHECK(heat_digest(policy->heat()) == s.expected["final_heat_digest"].get<std::string>());
        }
        CHECK(n >= 10);
    }

    TEST_CASE("the golden scenarios pin Strata's constants, the six config scenarios each move one") {
        const StrataConfig strata = strata_constants();
        const json pinned = to_json(Config{.strata = strata})["strata"];
        const TieredConfig tiered = tiered_constants();
        const json pinned_tiered = to_json(Config{.tiered = tiered})["tiered"];
        // The keys a non-golden scenario moves off `want`: exactly one.
        const auto moved_key = [](const json& got, const json& want) {
            std::vector<std::string> moved;
            for (const auto& [key, value] : got.items()) {
                if (value != want[key]) {
                    moved.push_back(key);
                }
            }
            REQUIRE(moved.size() == 1);
            return moved[0];
        };
        std::vector<std::string> keys, tiered_keys;
        for (const Scenario& s : scenarios()) {
            CAPTURE(s.name);
            const json& c = s.expected["config"];
            REQUIRE(c["strata"].size() == 6);
            if (c.value("policy", "") == "tiered") {  // Strata's constants, and the seven tiered keys pinned
                CHECK(parse_config(c).strata == strata);
                REQUIRE(c["tiered"].size() == 7);
                if (golden(s)) {
                    CHECK(parse_config(c).tiered == tiered);
                } else {
                    tiered_keys.push_back(moved_key(to_json(parse_config(c))["tiered"], pinned_tiered));
                }
                continue;
            }
            if (golden(s) || c.value("policy", "") == "static") {
                CHECK(parse_config(c).strata == strata);
                continue;
            }
            keys.push_back(moved_key(to_json(parse_config(c))["strata"], pinned));
        }
        std::sort(keys.begin(), keys.end());
        CHECK(
            keys == std::vector<std::string>{"bonus", "decay", "decay_tokens", "heat_scale", "margin", "max_inflight"});
        std::sort(tiered_keys.begin(), tiered_keys.end());
        CHECK(
            tiered_keys == std::vector<std::string>{
                               "host_bonus",
                               "host_margin",
                               "reserve_gain",
                               "reserve_max",
                               "swap_backlog_records",
                               "swap_io_budget",
                               "tail_keep"});
    }

    TEST_CASE("StaticPolicy promotes nothing over 10,000 ticks of its scenario") {
        for (const Scenario& s : scenarios()) {
            if (s.expected["config"].value("policy", "") == "static" && !capped(s)) {
                CHECK(s.expected["totals"]["ticks"].get<std::size_t>() >= 10'000);
                const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
                REQUIRE(policy->name() == "static");
                (void)policy->initial(budgets_of(s), profile_of(s));
                const Replay r = replay(s, *policy);
                CHECK(r.ticks >= 10'000);
                CHECK(r.promotions == 0);
                return;
            }
        }
        FAIL("no static scenario");
    }

    TEST_CASE("the golden scenarios cover the acceptance criteria") {
        std::size_t n = 0, ticks = 0, promotions = 0;
        std::map<std::string, std::uint64_t> cov;
        bool zero = false, one = false, two = false, t51 = false, full = false;
        for (const Scenario& s : scenarios()) {
            if (!golden(s)) {
                continue;
            }
            ++n;
            ticks += s.expected["totals"]["ticks"].get<std::size_t>();
            promotions += s.expected["totals"]["promotions"].get<std::size_t>();
            for (const auto& [key, value] : s.expected["coverage"].items()) {
                if (value.is_number()) {
                    cov[key] += value.get<std::uint64_t>();
                }
            }
            for (const auto& [delay, count] : s.expected["coverage"]["result_delays"].items()) {
                cov["delay " + delay] += count.get<std::uint64_t>();
            }
            for (const char* key : {"failed", "cancelled", "failed_loads"}) {
                cov[key] += s.expected["totals"][key].get<std::uint64_t>();
            }
            const auto slots = s.expected["placement"]["slots"].get<std::vector<int>>();
            const auto bytes = s.expected["budgets"]["slot_bytes"].get<std::vector<std::uint64_t>>();
            const int sum = std::accumulate(slots.begin(), slots.end(), 0);
            zero = zero || sum == 0;
            one = one || slots == std::vector<int>(40, 1);
            two = two || slots == std::vector<int>(40, 2);
            t51 = t51 || (sum == 806 && bytes == std::vector<std::uint64_t>(40, 18'800'640));  // § 5.1 Coded Form
            full = full || *std::min_element(slots.begin(), slots.end()) >= 384;
        }
        CHECK(n >= 10);
        CHECK(ticks >= 20'000);
        CHECK(promotions >= 2'000);
        for (const char* key :
             {"decode_ticks",
              "score_ticks",
              "prompt_ticks",
              "prompt_ticks_over_2x_decay",
              "candidate_ties",
              "victim_ties",
              "load_order_ties",
              "inflight_blocked",
              "delay 0",
              "delay 1",
              "delay 5",
              "failed",
              "cancelled",
              "failed_loads"}) {
            CAPTURE(key);
            CHECK(cov[key] > 0);
        }
        CHECK(zero);
        CHECK(one);
        CHECK(two);
        CHECK(t51);
        CHECK(full);
    }

    TEST_CASE("tiered equals strata on every uncapped strata scenario (POLICY-TIERED, gates off)") {
        for (const Scenario& s : uncapped_strata()) {
            CAPTURE(s.name);
            check_equal_to_strata(s, {}, [](const Placement& p) { CHECK(p.host_loads.empty()); }, {});
        }
    }

    TEST_CASE("tiered equals strata under all-holding Host classes, with the fill's Results over 10 ticks") {
        const std::vector<std::uint64_t> slots = ttiom::test::placement::iq2xs_slots();
        std::uint64_t bytes = std::accumulate(slots.begin(), slots.end(), std::uint64_t{0});
        std::vector<std::uint64_t> distinct = slots;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        for (const std::uint64_t b : distinct) {
            bytes += 17 * b;  // every class's floor
        }
        constexpr std::size_t kRecords = std::size_t{40} * 384;
        for (const Scenario& s : uncapped_strata()) {
            CAPTURE(s.name);
            const HostBudget host = host_classes(bytes, slots, 17, profile_of(s));
            REQUIRE(host.classes.size() == 7);
            std::vector<Prefetch> fill;
            const auto placed = [&](const Placement& p) {
                fill = p.host_loads;
                REQUIRE(fill.size() == kRecords);
                std::vector<std::uint8_t> seen(kRecords, 0);
                for (std::size_t i = 0; i < fill.size(); ++i) {
                    CHECK(fill[i].id == kFirstPrefetchId + i);
                    std::uint8_t& x =
                        seen.at(std::size_t{fill[i].layer} * 384 + static_cast<std::size_t>(fill[i].expert));
                    CHECK(x == 0);
                    x = 1;
                }
            };
            // The fill lands in 10 parts of 1,536 at ticks 1-10.
            const auto inject = [&](std::size_t t) {
                std::vector<Result> out;
                for (std::size_t i = (t - 1) * kRecords / 10; t <= 10 && i < t * kRecords / 10; ++i) {
                    const std::size_t r = std::size_t{fill[i].layer} * 384 + static_cast<std::size_t>(fill[i].expert);
                    out.push_back({fill[i].id, Result::Status::done, slots[r], 0, 1, 0});
                }
                return out;
            };
            check_equal_to_strata(s, host, placed, inject);
        }
    }
}
