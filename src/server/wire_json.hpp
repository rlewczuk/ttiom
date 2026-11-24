// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <variant>

#include "server/generation.hpp"
#include "server/scheduler.hpp"

// What the API leaves (chat_completions, responses) share: the JSON accessors of request parsing with their wire-error
// `param` paths, the route's error reply and response ids. Internal to src/server.
namespace ttiom::server::wire {

// dump() for wire bodies: compact, invalid UTF-8 replaced.
std::string dump(const nlohmann::ordered_json& j);

// A request body: a JSON object nested at most chat::max_json_depth levels, else 400 invalid_value.
std::variant<nlohmann::ordered_json, generation::ApiError> parse_body_object(std::string_view body);

// ---- request parsing: every rule violation throws Fail, caught once by the leaf's builder ----

struct Fail {
    generation::ApiError error;
};

[[noreturn]] void invalid(const std::string& param, const std::string& message);  // 400 invalid_value
[[noreturn]] void unsupported(const std::string& code, const std::string& param, const std::string& message);

// Param paths: at("a", "b") = "a.b" (or "b" with an empty base), at("a", 2) = "a[2]".
std::string at(const std::string& base, std::string_view key);
std::string at(const std::string& base, std::size_t i);

// A field's value; nullptr when absent or null (null counts as absent everywhere).
const nlohmann::ordered_json* field(const nlohmann::ordered_json& o, std::string_view key);

// Typed fields: none when absent or null, invalid(at(base, key)) on a wrong type. number_of and integer_of are for
// top-level fields only (their param is the key).
std::optional<std::string> string_of(const nlohmann::ordered_json& o, std::string_view key, const std::string& base);
std::string required_string(const nlohmann::ordered_json& o, std::string_view key, const std::string& base);
std::optional<bool> bool_of(const nlohmann::ordered_json& o, std::string_view key, const std::string& base);
std::optional<double> number_of(const nlohmann::ordered_json& o, std::string_view key);
std::optional<std::int64_t> integer_of(const nlohmann::ordered_json& o, std::string_view key);
const nlohmann::ordered_json* object_of(const nlohmann::ordered_json& o, std::string_view key, const std::string& base);
const nlohmann::ordered_json& required_object(
    const nlohmann::ordered_json& o, std::string_view key, const std::string& base);
const nlohmann::ordered_json* array_of(const nlohmann::ordered_json& o, std::string_view key, const std::string& base);

nlohmann::ordered_json or_null(const std::optional<std::string>& s);

// ---- the route ----

// The HTTP error reply of an ApiError, with Retry-After when it has one.
ErrorReply reply_of(const generation::ApiError& e);

// Response and item ids: the prefix plus 24 random alphanumerics. Thread-safe.
class Ids {
public:
    std::string next(std::string_view prefix);

private:
    std::mutex mutex_;
    std::mt19937_64 rng_{std::random_device{}()};
};

}  // namespace ttiom::server::wire
