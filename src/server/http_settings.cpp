// SPDX-License-Identifier: Apache-2.0

#include "server/http_settings.hpp"

#include <openssl/crypto.h>

#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>

#include "server/http_parser.hpp"

namespace ttiom::server {

std::vector<std::string> parse_keys_file(std::string_view text) {
    std::vector<std::string> keys;
    while (!text.empty()) {
        const std::size_t nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }
        line = http::trim(line);
        if (!line.empty() && line.front() != '#') {
            keys.emplace_back(line);
        }
        if (nl == std::string_view::npos) {
            break;
        }
        text.remove_prefix(nl + 1);
    }
    return keys;
}

HttpSettings http_settings(const Config& config) {
    HttpSettings s;
    s.connections = config.get_int("limits.connections");
    s.body_bytes = config.get_int("limits.body_bytes");
    s.header_timeout = std::chrono::duration<double>(config.get_number("limits.header_timeout_s"));
    s.idle_timeout = std::chrono::duration<double>(config.get_number("limits.idle_timeout_s"));
    s.send_timeout = std::chrono::duration<double>(config.get_number("limits.send_timeout_s"));
    s.keys = config.get_strings("auth.keys");
    s.access = config.get_bool("log.access");
    s.traffic = config.get_string("log.traffic") != "off";
    const std::string file = config.get_string("auth.keys_file");
    if (!file.empty()) {
        std::ifstream in(file, std::ios::binary);
        std::ostringstream text;
        if (!in || !(text << in.rdbuf())) {
            // NOLINTNEXTLINE(concurrency-mt-unsafe): startup, one thread
            throw ConfigError("auth.keys_file", "cannot read " + file + ": " + std::strerror(errno));
        }
        for (auto& key : parse_keys_file(text.str())) {
            s.keys.push_back(std::move(key));
        }
    }
    return s;
}

bool authorized(const std::vector<std::string>& keys, std::optional<std::string_view> authorization) {
    if (!authorization) {
        return false;
    }
    std::string_view value = http::trim(*authorization);
    const std::size_t space = value.find(' ');
    if (space == std::string_view::npos || !http::iequals(value.substr(0, space), "Bearer")) {
        return false;
    }
    const std::string_view token = http::trim(value.substr(space + 1));
    if (token.empty()) {
        return false;
    }
    int match = 0;
    for (const auto& key : keys) {
        if (key.size() == token.size()) {
            match |= static_cast<int>(CRYPTO_memcmp(key.data(), token.data(), key.size()) == 0);
        }
    }
    return match != 0;
}

}  // namespace ttiom::server
