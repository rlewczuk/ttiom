// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>

// ttiom_protocol's private helpers: UTF-8 code points and integer readers over nlohmann json.
namespace ttiom::protocol::detail {

using nlohmann::json;

// Code points of valid UTF-8: the bytes that do not continue a character.
inline std::size_t code_points(std::string_view s) {
    return static_cast<std::size_t>(
        std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

// The string as one line of serialize() carries it: invalid UTF-8 replaced by U+FFFD, the way dump() replaces it.
inline std::string replaced(const std::string& s) {
    return json::parse(json(s).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
}

// A JSON integer (never a float) in [min, max], or nullopt.
inline std::optional<std::int64_t> integer_in(const json& v, std::int64_t min, std::int64_t max) {
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            return std::nullopt;
        }
        const auto i = static_cast<std::int64_t>(u);
        return i >= min && i <= max ? std::optional(i) : std::nullopt;
    }
    if (v.is_number_integer()) {
        const auto i = v.get<std::int64_t>();
        return i >= min && i <= max ? std::optional(i) : std::nullopt;
    }
    return std::nullopt;
}

// One protocol line: compact JSON, sorted keys (nlohmann's object order), invalid UTF-8 replaced, '\n'.
inline std::string line_of(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace) + '\n'; }

}  // namespace ttiom::protocol::detail
