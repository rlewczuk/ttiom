// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "server/generation.hpp"
#include "server/request.hpp"

// A Request's Prompt Cache identities (docs/SERVER.md § Prompt cache identities): its Cache Entry, Cache Group, parent
// and TTL from the body's "ttiom:cache", session headers, prompt_cache_key and prompt_cache_retention. Pure; the
// handlers run it after the body parse. The server keeps no cache state.
namespace ttiom::server::cache {

// 1–128 bytes, each an ASCII letter, digit or one of `_ . : -`.
bool valid_entry_name(std::string_view);

// The identity, or 400 invalid_value for a rejected entry, "ttiom:cache" or cache key. `ignored`, when given, receives
// the source (header or field name) of each value left out for failing its rule (the handler's debug line).
std::variant<generation::CacheIdentity, generation::ApiError> resolve_identity(
    const nlohmann::ordered_json& body, const server::Request& http, std::vector<std::string>* ignored = nullptr);

}  // namespace ttiom::server::cache
