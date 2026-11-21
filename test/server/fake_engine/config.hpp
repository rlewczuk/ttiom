// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// ttiom-fake-engine's command line (docs/engine.md § Command line syntax): flat dotted keys with their sources. Every
// key is accepted; only the keys of the spec's key table have an effect.
namespace ttiom::fake {

using nlohmann::json;

// A bad command line or config: fatal bad_config, exit 2.
struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Config {
    json values = json::object();   // flat, dotted; fake.script keeps its object whole
    json sources = json::object();  // "default", "file" or "set"

    // The integer `key`, at least `min`; throws ConfigError naming the key.
    std::int64_t get_int(std::string_view key, std::int64_t min) const;
    bool has(std::string_view key) const { return values.contains(key); }
};

// argv[0] is skipped. Throws ConfigError.
Config parse_command_line(const std::vector<std::string>& args);

}  // namespace ttiom::fake
