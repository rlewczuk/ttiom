// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "server/http_parser.hpp"

namespace ttiom::server {

// A request as a handler sees it: the whole body read and checked.
struct Request {
    std::string method, target, path, query;                              // path: target before '?', as sent
    Headers headers;                                                      // in order, names as sent
    std::optional<std::string_view> header(std::string_view name) const;  // case-insensitive, first
    std::map<std::string, std::string> params;                            // route captures, percent-decoded
    std::string body;                                                     // de-chunked, valid UTF-8
    std::string scheme, client;                                           // "http"/"https"; "ip:port"
};

// The access line's fields above HTTP's own (method, path, status, client, scheme, conn, ms, aborted).
struct AccessRecord {
    std::string id;                                                                  // SCHEDULER: the engine request id
    std::optional<double> queue_ms, prefill_ms, decode_ms;                           // SCHEDULER
    std::optional<std::int64_t> prompt_tokens, completion_tokens, reasoning_tokens;  // GENERATION
    std::optional<std::int64_t> cached_tokens;                                       // GENERATION, with prompt_tokens
    std::optional<std::string> cache_tier;  // GENERATION: the admission progress's cache.tier
    std::optional<double> restore_ms;       // GENERATION: when the admission progress had a cache
    std::string finish_reason, error_code;  // GENERATION; error_code also error_response
};

}  // namespace ttiom::server
