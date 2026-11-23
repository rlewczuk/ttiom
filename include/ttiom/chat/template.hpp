// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
    bool parallel_tool_calls = true;
    ResponseFormat response_format;
};
struct Rendered {
    protocol::Prompt prompt;  // in its parts form
    Start start;
};
struct RenderError : std::invalid_argument {
    RenderError(std::string param, const std::string& message) :
        std::invalid_argument(message), param(std::move(param)) {}
    std::string param;  // e.g. "tool_choice", "messages[3].tool_calls[0]"
};

Rendered render(const Chat&);  // throws RenderError

}  // namespace ttiom::chat
