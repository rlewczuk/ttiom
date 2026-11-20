// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/request.hpp"

// The port of encoding.py's encode_messages (no server additions), under render(). The golden and oracle tests call
// encode_messages directly: it reproduces encoding.py's output, EOS on a final assistant message included.
namespace ttiom::chat::detail {

// encoding.py's special-token strings: template text is split on them, client text never is.
const std::vector<std::string_view>& special_tokens();

// Builds coalesced parts: adjacent plain strings merged, empty ones dropped.
class PartsBuilder {
public:
    void tmpl(std::string_view text);   // template text: split on special_tokens()
    void plain(std::string_view text);  // client text: one plain string, never split
    void special(std::string_view token);
    const protocol::Parts& parts() const { return parts_; }
    protocol::Parts take() { return std::move(parts_); }

private:
    protocol::Parts parts_;
};

// A message with the flags only render() sets.
struct Item {
    Message msg;
    bool tools_gap = true;        // false: no "\n\n" before "## Tools" (a system message inserted for request tools)
    bool open = false;            // no EOS after an assistant message (encoding.py's wo_eos)
    int index = -1;               // the position in Chat::messages, for RenderError::param; -1 for inserted messages
    int request_tools_from = -1;  // msg.tools[j] for j >= this are Chat::tools[j - this]
};

// encoding.py's encode_messages(messages, thinking_mode, drop_thinking=drop_thinking, reasoning_effort=effort),
// appended to out. Throws RenderError.
void encode(PartsBuilder& out, std::vector<Item> items, Mode mode, int effort, bool drop_thinking);
protocol::Parts encode_messages(const std::vector<Message>& messages, Mode mode, int effort, bool drop_thinking);

// The qualified names (ns::name) tools_from_openai_format gives the item's tools. Throws RenderError.
std::vector<std::string> tool_names(const Item& item);

}  // namespace ttiom::chat::detail
