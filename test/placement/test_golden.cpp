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
#include <map>
#include <numeric>
#include <span>
#include <variant>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ttiom::placement;

namespace {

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
    REQUIRE(out.size() >= 17);
    return out;
}

Budgets budgets_of(const json& j) {
    return ttiom::test::placement::one_card(
        j["budgets"]["cache_bytes"].get<std::uint64_t>(), j["budgets"]["slot_bytes"].get<std::vector<std::uint64_t>>());
}

UsageProfile profile_of(const Scenario& s) {
    const fs::path path = s.input(".profile");
    REQUIRE_MESSAGE(fs::exists(path), path.string() << " is missing: run the placement_oracle test");
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".unused", .shipped_only = true});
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

struct Replay {
    std::size_t ticks = 0, steps = 0, promotions = 0;
    std::map<std::string, std::uint64_t> results;  // by status
    std::map<std::string, std::uint64_t> delays;   // Result tick - Promotion tick - 1
};

// Feeds the scenario's trace to the policy, checking every tick against the oracle's
// Promotions and heat digests.
Replay replay(const Scenario& s, Policy& policy) {
    const auto* strata = dynamic_cast<const StrataPolicy*>(&policy);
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
            continue;
        }
        const auto& tick = std::get<TickRecord>(*record);
        const std::size_t t = ++out.ticks;
        CAPTURE(t);
        for (const Result& r : tick.results) {
            ++out.results
                  [r.status == Result::Status::done     ? "done"
                   : r.status == Result::Status::failed ? "failed"
                                                        : "cancelled"];
            if (const auto it = decided.find(r.id); it != decided.end()) {
                ++out.delays[std::to_string(t - it->second - 1)];
            }
        }
        const Decisions d = policy.tick(tick.view());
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
        CHECK(d.evict.empty());
        CHECK(d.prefetch.empty());
        CHECK(d.cancel.empty());
        CHECK(d.admit.empty());
        CHECK(d.host_evict.empty());
        CHECK(d.release.empty());
        CHECK(d.tail_set.empty());
        CHECK(d.tail_clear.empty());
        out.promotions += d.promote.size();
        if (strata != nullptr && t % 100 == 0) {
            REQUIRE(next_digest < digests.size());
            REQUIRE(digests[next_digest][0].get<std::size_t>() == t);
            REQUIRE(heat_digest(strata->heat()) == digests[next_digest++][1].get<std::string>());
        }
    }
    CHECK_FALSE(reader.truncated());
    CHECK(next_promotion == promotions.size());
    CHECK(next_digest == digests.size());
    return out;
}

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("every scenario's Placement equals the oracle's") {
        for (const Scenario& s : scenarios()) {
            CAPTURE(s.name);
            const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
            const CardPlacement p = policy->initial(budgets_of(s.expected), profile_of(s)).cards.at(0);
            const json& want = s.expected["placement"];
            CHECK(p.slots == want["slots"].get<std::vector<std::uint16_t>>());
            CHECK(p.spare == want["spare"].get<std::vector<std::uint8_t>>());
            const json& loads = want["loads"];
            REQUIRE(p.loads.size() == loads.size());
            for (std::size_t i = 0; i < loads.size(); ++i) {
                CAPTURE(i);
                const Promotion w{
                    loads[i][0].get<std::uint32_t>(), loads[i][1].get<std::uint16_t>(), loads[i][2].get<Expert>(), -1};
                REQUIRE(p.loads[i] == w);
            }
        }
    }

    TEST_CASE("every scenario replays the oracle's Promotions and heat") {
        for (const Scenario& s : scenarios()) {
            CAPTURE(s.name);
            REQUIRE(file_digest(s.input(".trace")) == s.expected["inputs_digest"].get<std::string>());
            REQUIRE(file_digest(s.input(".profile")) == s.expected["profile_digest"].get<std::string>());
            const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
            (void)policy->initial(budgets_of(s.expected), profile_of(s));
            const Replay r = replay(s, *policy);
            const json& totals = s.expected["totals"];
            CHECK(r.ticks == totals["ticks"].get<std::size_t>());
            CHECK(r.steps == totals["steps"].get<std::size_t>() * 40);
            CHECK(r.promotions == totals["promotions"].get<std::size_t>());
            for (const char* status : {"done", "failed", "cancelled"}) {
                const auto it = r.results.find(status);
                CHECK((it == r.results.end() ? 0 : it->second) == totals[status].get<std::uint64_t>());
            }
            CHECK(json(r.delays) == s.expected["coverage"]["result_delays"]);

            const auto* strata = dynamic_cast<const StrataPolicy*>(policy.get());
            if (strata == nullptr) {
                CHECK(s.expected["final_heat_digest"] == "");
                continue;
            }
            const std::vector<float> want = read_heat(s.input(".heat"));
            const std::span<const float> got = strata->heat();
            REQUIRE(got.size() == want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                CAPTURE(i / 384);  // layer
                CAPTURE(i % 384);  // expert
                REQUIRE(std::bit_cast<std::uint32_t>(got[i]) == std::bit_cast<std::uint32_t>(want[i]));
            }
            CHECK(heat_digest(got) == s.expected["final_heat_digest"].get<std::string>());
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
            if (policy->name() != "strata") {
                continue;
            }
            CAPTURE(s.name);
            ++n;
            const UsageProfile profile = profile_of(s);
            Budgets budgets = budgets_of(s.expected);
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
            CHECK(
                heat_digest(dynamic_cast<const StrataPolicy&>(*policy).heat()) ==
                s.expected["final_heat_digest"].get<std::string>());
        }
        CHECK(n >= 10);
    }

    TEST_CASE("the golden scenarios pin Strata's constants, the six config scenarios each move one") {
        const StrataConfig strata = strata_constants();
        const json pinned = to_json(Config{.strata = strata})["strata"];
        std::vector<std::string> keys;
        for (const Scenario& s : scenarios()) {
            const json& c = s.expected["config"];
            REQUIRE(c["strata"].size() == 6);
            if (golden(s) || c.value("policy", "") == "static") {
                CHECK(parse_config(c).strata == strata);
                continue;
            }
            const json got = to_json(parse_config(c))["strata"];
            std::vector<std::string> moved;
            for (const auto& [key, value] : got.items()) {
                if (value != pinned[key]) {
                    moved.push_back(key);
                }
            }
            REQUIRE(moved.size() == 1);
            keys.push_back(moved[0]);
        }
        std::sort(keys.begin(), keys.end());
        CHECK(
            keys == std::vector<std::string>{"bonus", "decay", "decay_tokens", "heat_scale", "margin", "max_inflight"});
    }

    TEST_CASE("StaticPolicy promotes nothing over 10,000 ticks of its scenario") {
        for (const Scenario& s : scenarios()) {
            if (s.expected["config"].value("policy", "") == "static") {
                CHECK(s.expected["totals"]["ticks"].get<std::size_t>() >= 10'000);
                const std::unique_ptr<Policy> policy = make_policy(parse_config(s.expected["config"]));
                REQUIRE(policy->name() == "static");
                (void)policy->initial(budgets_of(s.expected), profile_of(s));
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
}
