// SPDX-License-Identifier: Apache-2.0

#include "ttiom/placement/config.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ttiom::placement {

namespace {

using nlohmann::json;

[[noreturn]] void fail(const std::string& key, const std::string& what) {
    throw std::invalid_argument("placement config: " + key + ": " + what);
}

// The object at `key`, after checking that it names only `known` keys.
void check_object(const json& j, const std::string& key, std::initializer_list<const char*> known) {
    if (!j.is_object()) {
        fail(key, "must be an object");
    }
    for (const auto& item : j.items()) {
        bool found = false;
        for (const char* k : known) {
            found = found || item.key() == k;
        }
        if (!found) {
            fail(key + "." + item.key(), "unknown key");
        }
    }
}

double number(const json& j, const std::string& key) {
    if (!j.is_number()) {
        fail(key, "must be a number");
    }
    const double v = j.get<double>();
    if (!std::isfinite(v)) {
        fail(key, "must be finite");
    }
    return v;
}

std::uint32_t whole(const json& j, const std::string& key, double min) {
    const double v = number(j, key);
    if (v != std::floor(v)) {
        fail(key, "must be an integer");
    }
    if (v < min || v > std::numeric_limits<std::uint32_t>::max()) {
        fail(key, "out of range");
    }
    return static_cast<std::uint32_t>(v);
}

// An integer up to 2^53, so the JSON double holds it exactly.
std::uint64_t whole64(const json& j, const std::string& key) {
    const double v = number(j, key);
    if (v != std::floor(v)) {
        fail(key, "must be an integer");
    }
    if (v < 0 || v > 9'007'199'254'740'992.0) {
        fail(key, "out of range");
    }
    return static_cast<std::uint64_t>(v);
}

// The number obj[name], key prefix + name, checked by `ok` on the JSON double, before any cast.
double in_range(const json& obj, const std::string& prefix, const char* name, bool (*ok)(double)) {
    const std::string key = prefix + name;
    const double v = number(obj[name], key);
    if (!ok(v)) {
        fail(key, "out of range");
    }
    return v;
}

std::string text(const json& j, const std::string& key) {
    if (!j.is_string()) {
        fail(key, "must be a string");
    }
    return j.get<std::string>();
}

bool flag(const json& j, const std::string& key) {
    if (!j.is_boolean()) {
        fail(key, "must be true or false");
    }
    return j.get<bool>();
}

// The float's shortest decimal, as a double: 0.9f is written 0.9, not 0.8999999761581421.
double shortest(float f) {
    char buf[32];
    const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf) - 1, f);
    if (ec != std::errc()) {
        return f;
    }
    *end = '\0';
    return std::strtod(buf, nullptr);
}

}  // namespace

Config parse_config(const json& placement) {
    check_object(placement, "placement", {"policy", "strata", "tiered", "profile", "trace"});
    Config c;
    if (placement.contains("policy")) {
        c.policy = text(placement["policy"], "placement.policy");
        if (c.policy != "strata" && c.policy != "static" && c.policy != "tiered") {
            fail("placement.policy", "must be strata, static or tiered, not " + c.policy);
        }
    }
    if (placement.contains("strata")) {
        const json& s = placement["strata"];
        check_object(s, "placement.strata", {"heat_scale", "decay", "decay_tokens", "margin", "bonus", "max_inflight"});
        if (s.contains("heat_scale")) {
            c.strata.heat_scale = in_range(s, "placement.strata.", "heat_scale", [](double v) { return v > 0; });
        }
        if (s.contains("decay")) {
            c.strata.decay =
                static_cast<float>(in_range(s, "placement.strata.", "decay", [](double v) { return v > 0 && v <= 1; }));
        }
        if (s.contains("decay_tokens")) {
            c.strata.decay_tokens = whole(s["decay_tokens"], "placement.strata.decay_tokens", 1);
        }
        if (s.contains("margin")) {
            c.strata.margin = static_cast<float>(
                in_range(s, "placement.strata.", "margin", [](double v) { return v > 0 && v < 1e30; }));
        }
        if (s.contains("bonus")) {
            c.strata.bonus = static_cast<float>(
                in_range(s, "placement.strata.", "bonus", [](double v) { return v >= 0 && v < 1e30; }));
        }
        if (s.contains("max_inflight")) {
            c.strata.max_inflight = whole(s["max_inflight"], "placement.strata.max_inflight", 1);
        }
    }
    if (placement.contains("tiered")) {
        const json& t = placement["tiered"];
        check_object(
            t,
            "placement.tiered",
            {"host_margin",
             "host_bonus",
             "tail_keep",
             "reserve_gain",
             "reserve_max",
             "swap_io_budget",
             "swap_backlog_records"});
        if (t.contains("host_margin")) {
            c.tiered.host_margin = static_cast<float>(
                in_range(t, "placement.tiered.", "host_margin", [](double v) { return v >= 1 && v < 1e30; }));
        }
        if (t.contains("host_bonus")) {
            c.tiered.host_bonus = static_cast<float>(
                in_range(t, "placement.tiered.", "host_bonus", [](double v) { return v >= 0 && v < 1e30; }));
        }
        if (t.contains("tail_keep")) {
            c.tiered.tail_keep = whole(t["tail_keep"], "placement.tiered.tail_keep", 0);
            if (c.tiered.tail_keep > 2) {
                fail("placement.tiered.tail_keep", "out of range");
            }
        }
        if (t.contains("reserve_gain")) {
            c.tiered.reserve_gain =
                in_range(t, "placement.tiered.", "reserve_gain", [](double v) { return v > 0 && v < 1e30; });
        }
        if (t.contains("reserve_max")) {
            c.tiered.reserve_max =
                in_range(t, "placement.tiered.", "reserve_max", [](double v) { return v >= 0 && v <= 1; });
        }
        if (t.contains("swap_io_budget")) {
            c.tiered.swap_io_budget = whole64(t["swap_io_budget"], "placement.tiered.swap_io_budget");
        }
        if (t.contains("swap_backlog_records")) {
            c.tiered.swap_backlog_records =
                whole(t["swap_backlog_records"], "placement.tiered.swap_backlog_records", 0);
        }
    }
    if (placement.contains("profile")) {
        const json& p = placement["profile"];
        check_object(p, "placement.profile", {"shipped", "learned", "read_only", "shipped_only"});
        if (p.contains("shipped")) {
            c.profile.shipped = text(p["shipped"], "placement.profile.shipped");
        }
        if (p.contains("learned")) {
            c.profile.learned = text(p["learned"], "placement.profile.learned");
        }
        if (p.contains("read_only")) {
            c.profile.read_only = flag(p["read_only"], "placement.profile.read_only");
        }
        if (p.contains("shipped_only")) {
            c.profile.shipped_only = flag(p["shipped_only"], "placement.profile.shipped_only");
        }
    }
    if (placement.contains("trace")) {
        c.trace = text(placement["trace"], "placement.trace");
    }
    return c;
}

json to_json(const Config& c) {
    return json{
        {"policy", c.policy},
        {"strata",
         {{"heat_scale", c.strata.heat_scale},
          {"decay", shortest(c.strata.decay)},
          {"decay_tokens", c.strata.decay_tokens},
          {"margin", shortest(c.strata.margin)},
          {"bonus", shortest(c.strata.bonus)},
          {"max_inflight", c.strata.max_inflight}}},
        {"tiered",
         {{"host_margin", shortest(c.tiered.host_margin)},
          {"host_bonus", shortest(c.tiered.host_bonus)},
          {"tail_keep", c.tiered.tail_keep},
          {"reserve_gain", c.tiered.reserve_gain},
          {"reserve_max", c.tiered.reserve_max},
          {"swap_io_budget", c.tiered.swap_io_budget},
          {"swap_backlog_records", c.tiered.swap_backlog_records}}},
        {"profile",
         {{"shipped", c.profile.shipped.string()},
          {"learned", c.profile.learned.string()},
          {"read_only", c.profile.read_only},
          {"shipped_only", c.profile.shipped_only}}},
        {"trace", c.trace.string()},
    };
}

std::filesystem::path learned_profile_path(const Config& c, const std::filesystem::path& model_dir) {
    return c.profile.learned.empty() ? model_dir / "usage-profile.learned" : c.profile.learned;
}

}  // namespace ttiom::placement
