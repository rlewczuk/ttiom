// SPDX-License-Identifier: Apache-2.0

#include "config.hpp"

#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace ttiom::fake {

namespace {

// The keys of the spec's key table that have a default.
const std::vector<std::pair<std::string, json>>& defaults() {
    static const std::vector<std::pair<std::string, json>> d = {
        {"sessions", 1},
        {"context_length", 131072},
        {"step_timeout_ms", 120000},
        {"prefill.chunk_tokens", 2048},
        {"input.max_line_bytes", 8388608},
        {"fake.step_ms", 0},
        {"fake.eos_after", 16},
        {"fake.hang_at_step", -1},
        {"fake.throw_at_step", -1},
        {"fake.warn_at_step", -1},
    };
    return d;
}

// `--config`'s nesting by prefix; fake.script's object is a value, not a prefix.
void flatten(const json& object, const std::string& prefix, json& out) {
    for (const auto& [key, value] : object.items()) {
        const std::string name = prefix.empty() ? key : std::format("{}.{}", prefix, key);
        if (value.is_object() && name != "fake.script") {
            flatten(value, name, out);
        } else {
            out[name] = value;
        }
    }
}

json set_value(const std::string& text) {
    json v = json::parse(text, nullptr, false);
    return v.is_discarded() ? json(text) : v;
}

}  // namespace

std::int64_t Config::get_int(std::string_view key, std::int64_t min) const {
    const auto it = values.find(key);
    if (it == values.end()) {
        throw ConfigError(std::string(key) + ": missing");
    }
    if (!it->is_number_integer()) {
        throw ConfigError(std::string(key) + ": not an integer");
    }
    if (it->is_number_unsigned() && it->get<std::uint64_t>() > std::numeric_limits<std::int64_t>::max()) {
        throw ConfigError(std::string(key) + ": out of range");
    }
    const auto v = it->get<std::int64_t>();
    if (v < min) {
        throw ConfigError(std::string(key) + ": below " + std::to_string(min));
    }
    return v;
}

Config parse_command_line(const std::vector<std::string>& args) {
    Config c;
    for (const auto& [key, value] : defaults()) {
        c.values[key] = value;
        c.sources[key] = "default";
    }
    json file = json::object();
    std::vector<std::pair<std::string, json>> sets;
    bool have_config = false;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--fake-backend") {
            continue;
        }
        if (a != "--set" && a != "--config" && a != "--model-dir") {
            throw ConfigError("unknown option " + a);
        }
        if (i + 1 >= args.size()) {
            throw ConfigError(a + ": missing value");
        }
        const std::string& value = args[++i];
        if (a == "--model-dir") {
            continue;
        }
        if (a == "--set") {
            const auto eq = value.find('=');
            if (eq == std::string::npos || eq == 0) {
                throw ConfigError("--set " + value + ": not KEY=VALUE");
            }
            sets.emplace_back(value.substr(0, eq), set_value(value.substr(eq + 1)));
            continue;
        }
        if (have_config) {
            throw ConfigError("--config: given twice");
        }
        have_config = true;
        std::ifstream in(value);
        if (!in) {
            throw ConfigError("--config " + value + ": cannot be read");
        }
        std::stringstream text;
        text << in.rdbuf();
        const json j = json::parse(text.str(), nullptr, false);
        if (j.is_discarded() || !j.is_object()) {
            throw ConfigError("--config " + value + ": not a JSON object");
        }
        flatten(j, "", file);
    }
    for (const auto& [key, value] : file.items()) {
        c.values[key] = value;
        c.sources[key] = "file";
    }
    for (auto& [key, value] : sets) {
        c.values[key] = std::move(value);
        c.sources[key] = "set";
    }
    return c;
}

}  // namespace ttiom::fake
