// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/request.hpp"
#include "server/router.hpp"
#include "server/scheduler.hpp"
#include "ttiom/protocol/request.hpp"

// The Harness API of the Prompt Cache (docs/SERVER.md § Prompt cache API): ttiom:cache's ttl and marks, the
// response's ttiom:cache object and the /v1/ttiom/cache endpoints over the engine's cache.* commands.
namespace ttiom::server::cache {

// "<n><s|m|h|d>" with n >= 1, at most 365 days; JSON null is no expiry. Else 400 invalid_value naming `param`.
std::variant<protocol::Ttl, generation::ApiError> parse_ttl(
    const nlohmann::ordered_json& value, const std::string& param);

// ttiom:cache's ttl (winning over prompt_cache_retention) and marks into `id`, and id.echo. item_messages: the message
// index of each item a mark may name (-1: the Anchor); its size is the item count. A bad value: 400 invalid_value.
std::optional<generation::ApiError> request_field(
    const nlohmann::ordered_json& body,
    const server::Request& http,
    const std::vector<std::int64_t>& item_messages,
    generation::CacheIdentity& id);

// The response's ttiom:cache object; null when id.echo is false.
nlohmann::ordered_json response_object(const generation::CacheIdentity& id, const generation::Usage& usage);

// GET /v1/ttiom/cache and GET, PUT, DELETE /v1/ttiom/cache/{entry}.
void add_routes(Router& router, Scheduler& scheduler, Log& log);

}  // namespace ttiom::server::cache
