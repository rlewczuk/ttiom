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

// The Responses request (003-SERVER/RESPONSES spec § Request): the wire checks with JSON-path params and the mapping
// onto GENERATION's neutral Request, plus what the response object echoes. Pure; ranges are GENERATION's.
namespace ttiom::server::responses {

struct Note {          // something left out, for the handler to log at debug
    std::string what;  // tool_dropped, item_ignored, reasoning_undecodable, compaction_undecodable
    std::string detail;
};

struct WireRequest {
    generation::Request request;
    // The echoes: as given (JSON null or absent → the response's default).
    std::optional<std::string> model;
    std::optional<std::string> instructions;
    nlohmann::ordered_json tools = nlohmann::ordered_json::array();  // the kept tools, every key of their schema
    nlohmann::ordered_json tool_choice = "auto";
    nlohmann::ordered_json text_format = {{"type", "text"}};
    nlohmann::ordered_json truncation = "disabled";
    nlohmann::ordered_json metadata = nlohmann::ordered_json::object();
    std::optional<double> temperature, top_p, presence_penalty, frequency_penalty;
    std::optional<std::int64_t> max_output_tokens, max_tool_calls;
    std::optional<std::string> effort, safety_identifier, prompt_cache_key;
    bool parallel_tool_calls = true;
    bool include_encrypted = false;  // include: reasoning.encrypted_content
    std::vector<Note> notes;
    // One per `input` item (a string input is item 0): the index of the message it is part of. An item that renders
    // nothing takes the message before it, -1 when there is none (ttiom:cache.marks).
    std::vector<std::int64_t> item_messages;
};

// The bytes into a JSON object; bad JSON or another type → invalid_value.
std::variant<nlohmann::ordered_json, generation::ApiError> parse_body(std::string_view body);
// The body (and the items a store would prepend to `input`, "history[i]" in params) onto the neutral Request.
std::variant<WireRequest, generation::ApiError> build_request(
    const nlohmann::ordered_json& body, const nlohmann::ordered_json& history = nlohmann::ordered_json::array());
// GENERATION's error with its neutral param renamed to the Responses wire path.
generation::ApiError wire_error(generation::ApiError error);

}  // namespace ttiom::server::responses
