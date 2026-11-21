// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/config.hpp"

namespace ttiom::server {

// The HTTP layer's settings: limits.*, the API keys, log.access, log.traffic. Plain fields; tests set them.
struct HttpSettings {
    std::int64_t connections = 128;
    std::int64_t body_bytes = std::int64_t{32} * 1024 * 1024;
    std::chrono::duration<double> header_timeout{10}, idle_timeout{30}, send_timeout{30};
    std::vector<std::string> keys;  // empty: auth off
    bool access = true;
    bool traffic = false;  // log.traffic != off
};

// ConfigError("auth.keys_file", …) when the keys file cannot be read.
HttpSettings http_settings(const Config& config);

// Keys from a keys file's text: one per line, trimmed, blank lines and '#' lines skipped.
std::vector<std::string> parse_keys_file(std::string_view text);

// Whether an Authorization value is "Bearer <one of keys>" (scheme case-insensitive). Constant time in the key:
// every key is compared in full, with no early exit.
bool authorized(const std::vector<std::string>& keys, std::optional<std::string_view> authorization);

}  // namespace ttiom::server
