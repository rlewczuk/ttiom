// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/router.hpp"

// POST /v1/chat/completions (003-SERVER/CHAT-COMPLETIONS spec): the Chat Completions wire format over GENERATION's
// neutral core. Three pure layers (the request parser, the chunk stream, the one-body completion) under one route.
namespace ttiom::server::chat_completions {

struct WireRequest {
    generation::Request request;
    std::string model;                       // as given: chunks and bodies echo it
    bool include_usage = false;              // stream_options.include_usage, only with stream
    bool max_completion_tokens = false;      // the max field given was max_completion_tokens
    std::vector<std::string> dropped_tools;  // the types of tools left out
};

// The wire checks (types, shapes, enums) with JSON-path params, and the mapping onto the neutral Request; ranges
// and the neutral rules are GENERATION's.
std::variant<WireRequest, generation::ApiError> parse_request(std::string_view body);
std::variant<WireRequest, generation::ApiError> parse_request_body(
    const nlohmann::ordered_json& body);  // the body parsed
// GENERATION's error with its neutral param renamed to the wire's.
generation::ApiError wire_error(generation::ApiError error, const WireRequest& wire);

// One response's streaming chunks: each method returns the data: payloads (without "data: ") it produces.
class ChunkStream {
public:
    ChunkStream(std::string id, std::int64_t created, std::string model, bool include_usage);

    std::optional<std::string> reasoning(std::string_view text);
    std::optional<std::string> content(std::string_view text);
    std::optional<std::string> tool_call_start(const generation::ToolCallStart& start);
    std::optional<std::string> tool_call_arguments(int index, std::string_view delta);
    std::optional<std::string> tool_call_done(int index, std::string_view input);
    // Then [DONE]. ttiom_cache: the ttiom:cache object of the finish_reason chunk; null: none.
    std::vector<std::string> finish(
        generation::Finish finish, const generation::Usage& usage, const nlohmann::ordered_json& ttiom_cache = nullptr);
    std::optional<std::string> keepalive(std::int64_t prompt_tokens) const;  // none: an SSE comment
    static std::string error(const generation::ApiError& error);             // the in-stream error

private:
    std::string chunk(nlohmann::ordered_json delta, std::optional<std::string_view> finish = std::nullopt);
    nlohmann::ordered_json chunk_json(nlohmann::ordered_json delta, std::optional<std::string_view> finish);
    nlohmann::ordered_json head() const;

    std::string id_, model_;
    std::int64_t created_;
    bool include_usage_;
    bool role_sent_ = false;
    struct Held {
        int index;
        std::string id, name;
    };
    std::vector<Held> custom_;  // custom calls until their done
};

// The non-streaming chat.completion: the events accumulated, one body at the end.
class Completion {
public:
    void reasoning(std::string_view text) { reasoning_ += text; }
    void content(std::string_view text) { content_ += text; }
    void tool_call_start(const generation::ToolCallStart& start);
    void tool_call_arguments(int index, std::string_view delta);
    void tool_call_done(int index, std::string_view input);
    std::string body(
        std::string_view id,
        std::int64_t created,
        std::string_view model,
        generation::Finish finish,
        const generation::Usage& usage,
        bool thinking,
        const nlohmann::ordered_json& ttiom_cache = nullptr) const;  // null: no ttiom:cache

private:
    struct Call {
        int index;
        std::string id, name, arguments;
        bool custom = false, done = false;
    };
    Call* call(int index);

    std::string reasoning_, content_;
    std::vector<Call> calls_;
};

nlohmann::ordered_json usage_json(const generation::Usage& usage);

// POST /v1/chat/completions on the Generation (which must outlive the router's server).
void add_routes(Router& router, generation::Generation& generation, Log& log);

}  // namespace ttiom::server::chat_completions
