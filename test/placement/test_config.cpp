// SPDX-License-Identifier: Apache-2.0

// parse_config() and to_json() against the Config table of 002-ENGINE/POLICY/spec.md.

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "ttiom/placement/config.hpp"

using nlohmann::json;
using ttiom::placement::Config;
using ttiom::placement::parse_config;

namespace {

// A config with every key of the table away from its default.
json full_override() {
    return json::parse(R"({
        "policy": "static",
        "strata": {"heat_scale": 1000, "decay": 0.5, "decay_tokens": 64, "margin": 1.5, "bonus": 2.5,
                   "max_inflight": 3},
        "profile": {"shipped": "/m/shipped", "learned": "/m/learned", "read_only": true, "shipped_only": true},
        "trace": "/tmp/run.trace"
    })");
}

// The message of the std::invalid_argument that parse_config(j) throws.
std::string error_of(const json& j) {
    try {
        (void)parse_config(j);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "(no exception)";
}

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("an empty placement object gives the table's defaults") {
        const Config c = parse_config(json::object());
        CHECK(c.policy == "strata");
        CHECK(c.strata.heat_scale == 512.0);
        CHECK(c.strata.decay == 0.9f);
        CHECK(c.strata.decay_tokens == 256);
        CHECK(c.strata.margin == 1.25f);
        CHECK(c.strata.bonus == 1.0f);
        CHECK(c.strata.max_inflight == 32);  // PERF/POLICY-TUNE; Strata's 8
        CHECK(c.profile.shipped.empty());
        CHECK(c.profile.learned.empty());
        CHECK_FALSE(c.profile.read_only);
        CHECK_FALSE(c.profile.shipped_only);
        CHECK(c.trace.empty());
    }

    TEST_CASE("every key of the table can be set") {
        const Config c = parse_config(full_override());
        CHECK(c.policy == "static");
        CHECK(c.strata.heat_scale == 1000.0);
        CHECK(c.strata.decay == 0.5f);
        CHECK(c.strata.decay_tokens == 64);
        CHECK(c.strata.margin == 1.5f);
        CHECK(c.strata.bonus == 2.5f);
        CHECK(c.strata.max_inflight == 3);
        CHECK(c.profile.shipped == "/m/shipped");
        CHECK(c.profile.learned == "/m/learned");
        CHECK(c.profile.read_only);
        CHECK(c.profile.shipped_only);
        CHECK(c.trace == "/tmp/run.trace");
    }

    TEST_CASE("an unknown key throws, naming the key") {
        CHECK(error_of(json{{"polcy", "strata"}}).find("placement.polcy") != std::string::npos);
        CHECK(error_of(json{{"strata", {{"heat", 1}}}}).find("placement.strata.heat") != std::string::npos);
        CHECK(error_of(json{{"profile", {{"ro", true}}}}).find("placement.profile.ro") != std::string::npos);
    }

    TEST_CASE("a value outside the table's range throws, naming the key") {
        const auto rejects = [](const json& j, const std::string& key) {
            CAPTURE(j.dump());
            CHECK(error_of(j).find(key) != std::string::npos);
        };
        rejects(json{{"policy", "lru"}}, "placement.policy");
        rejects(json{{"strata", {{"heat_scale", 0}}}}, "placement.strata.heat_scale");
        rejects(json{{"strata", {{"heat_scale", -1.0}}}}, "placement.strata.heat_scale");
        rejects(json{{"strata", {{"decay", 0}}}}, "placement.strata.decay");
        rejects(json{{"strata", {{"decay", 1.01}}}}, "placement.strata.decay");
        rejects(json{{"strata", {{"decay_tokens", 0}}}}, "placement.strata.decay_tokens");
        rejects(json{{"strata", {{"decay_tokens", 2.5}}}}, "placement.strata.decay_tokens");
        rejects(json{{"strata", {{"margin", 0}}}}, "placement.strata.margin");
        rejects(json{{"strata", {{"bonus", -0.5}}}}, "placement.strata.bonus");
        rejects(json{{"strata", {{"max_inflight", 0}}}}, "placement.strata.max_inflight");
        rejects(json{{"strata", {{"max_inflight", -3}}}}, "placement.strata.max_inflight");
    }

    TEST_CASE("the edges of the table's ranges are accepted") {
        const Config c =
            parse_config(json{{"strata", {{"decay", 1}, {"decay_tokens", 1}, {"bonus", 0}, {"max_inflight", 1}}}});
        CHECK(c.strata.decay == 1.0f);
        CHECK(c.strata.decay_tokens == 1);
        CHECK(c.strata.bonus == 0.0f);
        CHECK(c.strata.max_inflight == 1);
    }

    TEST_CASE("a value of the wrong JSON type throws, naming the key") {
        CHECK(error_of(json{{"strata", {{"margin", "1.25"}}}}).find("placement.strata.margin") != std::string::npos);
        CHECK(error_of(json{{"profile", {{"read_only", 1}}}}).find("placement.profile.read_only") != std::string::npos);
        CHECK(error_of(json{{"trace", 5}}).find("placement.trace") != std::string::npos);
        CHECK(error_of(json{{"strata", 1}}).find("placement.strata") != std::string::npos);
        CHECK(error_of(json::array()).find("placement") != std::string::npos);
    }

    TEST_CASE("to_json round-trips the defaults and a fully overridden config") {
        const Config defaults;
        CHECK(parse_config(to_json(defaults)) == defaults);
        const Config full = parse_config(full_override());
        CHECK(parse_config(to_json(full)) == full);
        CHECK(to_json(full) == full_override());
    }

    TEST_CASE("to_json writes the float constants as their shortest decimal") {
        CHECK(to_json(Config{})["strata"]["decay"].dump() == "0.9");
        CHECK(to_json(Config{})["strata"]["margin"].dump() == "1.25");
    }

    TEST_CASE("the learned profile defaults to usage-profile.learned in the Model Directory") {
        CHECK(learned_profile_path(Config{}, "/models/ds") == "/models/ds/usage-profile.learned");
        Config moved;
        moved.profile.learned = "/elsewhere/counts";
        CHECK(learned_profile_path(moved, "/models/ds") == "/elsewhere/counts");
    }
}
