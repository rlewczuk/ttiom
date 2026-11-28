// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/start.hpp"
#include "ttiom/protocol/request.hpp"

// DeepSeek-V4.1's chat template (a C++ port of encoding/encoding.py) plus the server's prompt additions, rendering a
// neutral chat into a `parts` prompt: template text becomes special-token items, client text always stays plain.
namespace ttiom::chat {

using ordered_json = nlohmann::ordered_json;

enum class Role : std::uint8_t { system, developer, user, assistant, tool, latest_reminder };
enum class Task : std::uint8_t { action, query, authority, domain, title, read_url };  // golden fidelity only
struct Block {
    enum class Kind : std::uint8_t { text, image } kind = Kind::text;  // image: the placeholder only
    std::string text;
};
struct ToolCall {
    std::string id, name, ns, arguments;  // arguments: the JSON text as sent; ns may be ""
};
struct Message {
    Role role;
    std::vector<Block> content{};             // a string is one text block
    std::optional<std::string> reasoning{};   // assistant; missing and empty render alike
    std::vector<ToolCall> tool_calls{};       // assistant
    std::string tool_call_id{};               // tool
    ordered_json tools{}, response_format{};  // per message, as encoding.py (null: none); the APIs use Chat's
    std::optional<Task> task{};
    bool prefix = false;  // assistant, last message only: an open prefix to continue (DeepSeek's prefix completion)
};
enum class Mode : std::uint8_t { chat, thinking };
struct ToolChoice {
    enum class Kind : std::uint8_t { auto_, none, required, named } kind = Kind::auto_;
    std::string name;  // named: the qualified name (ns::name when namespaced)
};
struct ResponseFormat {
    enum class Kind : std::uint8_t { text, json_object, json_schema } kind = Kind::text;
    ordered_json schema;
};
struct Chat {
    std::vector<Message> messages;
    ordered_json tools = ordered_json::array();  // OpenAI Chat function tools: {type, function{name,…}, namespace?}
    Mode mode = Mode::thinking;
    int effort = 75;  // 1..100, rendered in thinking mode only
    bool drop_thinking = true;
    ToolChoice tool_choice;
    ResponseFormat response_format;
    // Set when the Request's Output Constraint covers them (the grammar enforces what the prompt then leaves out):
    // calls: no tool_choice none sentence, forced calls keep the mode and get no DSML opener; json: no JSON-only
    // sentence, and json_object gets its Response Format block.
    bool constrain_calls = false, constrain_json = false;
};
// One rendered piece of the prompt. Every segment starts a new parts item, so its end is an item boundary.
struct Segment {
    enum class Kind : std::uint8_t {
        header,
        system,
        tools,
        tool_schema,
        user,
        tool_result,
        latest_reminder,
        reasoning,
        content,
        tool_call,
        eos,
        turn_instruction,
        generation_prompt
    };
    Kind kind;
    std::int64_t end;  // the boundary at its end
    int message = -1;  // its Chat::messages index; -1: header, an inserted message, generation_prompt
    std::string tool;  // tool_schema, tool_call: the qualified name; tool_result: the answered call's name, or ""
    bool operator==(const Segment&) const = default;
};
std::string_view name(Segment::Kind);  // the wire names: "header", "system", …, "generation_prompt"

// Boundaries count prompt.parts items before the point.
struct Rendered {
    protocol::Prompt prompt;  // in its parts form
    Start start;
    std::vector<ConstraintTool> tools;       // every declared tool, in render order, as `invoke name` names it
    std::vector<Segment> segments;           // in prompt order; ends strictly increasing, the last = parts.size()
    std::optional<std::int64_t> anchor;      // end of system + tools
    std::int64_t history_end = 0;            // just before the per-Request trailer
    std::vector<std::int64_t> message_ends;  // one per Chat::messages entry
};
struct RenderError : std::invalid_argument {
    RenderError(std::string param, const std::string& message) :
        std::invalid_argument(message), param(std::move(param)) {}
    std::string param;  // e.g. "tool_choice", "messages[3].tool_calls[0]"
};

Rendered render(const Chat&);  // throws RenderError

}  // namespace ttiom::chat
