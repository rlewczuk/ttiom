// SPDX-License-Identifier: Apache-2.0

#include "server/wire_json.hpp"

#include <utility>

namespace ttiom::server::wire {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;

std::string dump(const ordered_json& j) { return j.dump(-1, ' ', false, ordered_json::error_handler_t::replace); }

void invalid(const std::string& param, const std::string& message) {
    throw Fail{gen::invalid_value(param, param + ": " + message)};
}
void unsupported(const std::string& code, const std::string& param, const std::string& message) {
    throw Fail{{400, "invalid_request_error", code, param, message, std::nullopt}};
}

std::string at(const std::string& base, std::string_view key) {
    return base.empty() ? std::string(key) : base + "." + std::string(key);
}
std::string at(const std::string& base, std::size_t i) { return base + "[" + std::to_string(i) + "]"; }

const ordered_json* field(const ordered_json& o, std::string_view key) {
    const auto it = o.find(key);
    return it == o.end() || it->is_null() ? nullptr : &*it;
}

std::optional<std::string> string_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_string()) {
        invalid(at(base, key), "must be a string");
    }
    return v->get<std::string>();
}
std::string required_string(const ordered_json& o, std::string_view key, const std::string& base) {
    auto s = string_of(o, key, base);
    if (!s) {
        invalid(at(base, key), "is required");
    }
    return std::move(*s);
}
std::optional<bool> bool_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_boolean()) {
        invalid(at(base, key), "must be a boolean");
    }
    return v->get<bool>();
}
std::optional<double> number_of(const ordered_json& o, std::string_view key) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_number()) {
        invalid(std::string(key), "must be a number");
    }
    return v->get<double>();
}
std::optional<std::int64_t> integer_of(const ordered_json& o, std::string_view key) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_number_integer()) {
        invalid(std::string(key), "must be an integer");
    }
    return v->get<std::int64_t>();
}
const ordered_json* object_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v != nullptr && !v->is_object()) {
        invalid(at(base, key), "must be an object");
    }
    return v;
}
const ordered_json& required_object(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = object_of(o, key, base);
    if (v == nullptr) {
        invalid(at(base, key), "is required");
    }
    return *v;
}
const ordered_json* array_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v != nullptr && !v->is_array()) {
        invalid(at(base, key), "must be an array");
    }
    return v;
}

ordered_json or_null(const std::optional<std::string>& s) { return s ? ordered_json(*s) : ordered_json(nullptr); }

ErrorReply reply_of(const gen::ApiError& e) {
    ErrorReply r{e.status, e.type, e.code, e.param, e.message, {}};
    if (e.retry_after_s) {
        r.headers.emplace_back("Retry-After", std::to_string(*e.retry_after_s));
    }
    return r;
}

std::string Ids::next(std::string_view prefix) {
    static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::string id(prefix);
    const std::lock_guard lock(mutex_);
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    for (int i = 0; i < 24; ++i) {
        id += alphabet[pick(rng_)];
    }
    return id;
}

}  // namespace ttiom::server::wire
