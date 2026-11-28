// SPDX-License-Identifier: Apache-2.0

#include "server/cache_identity.hpp"

#include <array>
#include <optional>
#include <utility>

namespace ttiom::server::cache {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;

namespace {

constexpr std::size_t max_entry_bytes = 128;
constexpr std::size_t max_group_bytes = 256;
constexpr std::int64_t retention_24h_s = 86400;

const ordered_json* present(const ordered_json& o, const char* key) {
    const auto it = o.find(key);
    return it == o.end() || it->is_null() ? nullptr : &*it;
}

gen::ApiError bad_entry(std::string param) {
    std::string message = param + " must be 1-128 bytes of ASCII letters, digits, '_', '.', ':' or '-'";
    return gen::invalid_value(std::move(param), std::move(message));
}

// "sid:<value>" of the first present header; an empty value or a name that fails the rule is ignored, and no later
// header is tried (a subagent must not fall through to its parent's id).
template <std::size_t N>
std::optional<std::string> session_name(
    const server::Request& http, const std::array<const char*, N>& headers, std::vector<std::string>* ignored) {
    for (const char* h : headers) {
        const auto v = http.header(h);
        if (!v) {
            continue;
        }
        std::string name = "sid:" + std::string(*v);
        if (!v->empty() && valid_entry_name(name)) {
            return name;
        }
        if (ignored != nullptr) {
            ignored->emplace_back(h);
        }
        return std::nullopt;
    }
    return std::nullopt;
}

}  // namespace

bool valid_entry_name(std::string_view s) {
    if (s.empty() || s.size() > max_entry_bytes) {
        return false;
    }
    for (const char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == ':' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::variant<gen::CacheIdentity, gen::ApiError> resolve_identity(
    const ordered_json& body, const server::Request& http, std::vector<std::string>* ignored) {
    gen::CacheIdentity id;

    // Rank 1: an explicit Entry.
    if (const ordered_json* tc = present(body, "ttiom:cache")) {
        if (!tc->is_object()) {
            return gen::invalid_value("ttiom:cache", "ttiom:cache must be an object");
        }
        if (const ordered_json* e = present(*tc, "entry")) {
            if (!e->is_string() || !valid_entry_name(e->get_ref<const std::string&>())) {
                return bad_entry("ttiom:cache.entry");
            }
            id.entry = e->get<std::string>();
        }
    }
    if (!id.entry) {
        if (const auto h = http.header("X-Ttiom-Cache-Entry")) {
            if (!valid_entry_name(*h)) {
                return bad_entry("X-Ttiom-Cache-Entry");
            }
            id.entry = std::string(*h);
        }
    }
    // Rank 2: the Conversation's session header.
    if (!id.entry) {
        id.entry = session_name(http, std::array{"x-opencode-session-id", "X-Session-Id", "session-id"}, ignored);
    }
    id.parent = session_name(http, std::array{"x-opencode-parent-session-id", "x-parent-session-id"}, ignored);

    // Rank 3: the Cache Group.
    const char* key = "prompt_cache_key";
    const ordered_json* k = present(body, key);
    if (k == nullptr) {
        key = "promptCacheKey";
        k = present(body, key);
    }
    if (k != nullptr) {
        if (!k->is_string()) {
            return gen::invalid_value(key, std::string(key) + " must be a string");
        }
        const auto& s = k->get_ref<const std::string&>();
        if (!s.empty() && s.size() <= max_group_bytes) {
            id.group = s;
        } else if (ignored != nullptr) {
            ignored->emplace_back(key);
        }
    }

    if (const ordered_json* r = present(body, "prompt_cache_retention"); r != nullptr && *r == "24h") {
        id.ttl_s = protocol::Ttl{retention_24h_s};
    }
    return id;
}

}  // namespace ttiom::server::cache
