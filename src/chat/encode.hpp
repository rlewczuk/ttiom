// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <string_view>
#include <vector>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/request.hpp"

// The port of encoding.py's encode_messages (no server additions), under render(). The golden and oracle tests call
// encode_messages directly: it reproduces encoding.py's output, EOS on a final assistant message included.
namespace ttiom::chat::detail {

// encoding.py's special-token strings: template text is split on them, client text never is.
const std::vector<std::string_view>& special_tokens();

// Builds parts coalesced unless cut: adjacent plain strings merged, empty ones dropped.
class PartsBuilder {
public:
    void tmpl(std::string_view text);   // template text: split on special_tokens()
    void plain(std::string_view text);  // client text: one plain string, never split
    void special(std::string_view token);
    void cut() { cut_ = true; }  // the next plain text starts a new string item
    const protocol::Parts& parts() const { return parts_; }
    protocol::Parts take() { return std::move(parts_); }

private:
    protocol::Parts parts_;
    bool cut_ = false;
};

// A message with the flags only render() sets.
struct Item {
    Message msg;
    bool open = false;            // no EOS after an assistant message (encoding.py's wo_eos)
    int index = -1;               // the position in Chat::messages, for RenderError::param; -1 for inserted messages
    int request_tools_from = -1;  // msg.tools[j] for j >= this are Chat::tools[j - this]
    bool instruction = false;     // the inserted turn-instruction message
};

// render()'s segment recording: begin() cuts the parts and notes where the next segment starts. A segment ends where
// the next one starts; empty ones are dropped afterwards.
struct Recorder {
    struct Start {
        Segment::Kind kind;
        std::int64_t start;
        int message;
        std::string tool;
    };
    explicit Recorder(PartsBuilder& out) : out(out) {}
    void begin(Segment::Kind kind, int message, std::string tool = {});
    bool in(Segment::Kind kind, int message) const {  // the current segment is this one
        return !starts.empty() && starts.back().kind == kind && starts.back().message == message;
    }

    PartsBuilder& out;
    std::vector<Start> starts;
    std::vector<std::pair<std::string, std::string>> calls;  // the latest assistant turn's calls: id, qualified name
};

// encoding.py's encode_messages(messages, thinking_mode, drop_thinking=drop_thinking, reasoning_effort=effort),
// appended to out, recording segments into rec when given (out must be rec's). Throws RenderError.
void encode(
    PartsBuilder& out, std::vector<Item> items, Mode mode, int effort, bool drop_thinking, Recorder* rec = nullptr);
protocol::Parts encode_messages(const std::vector<Message>& messages, Mode mode, int effort, bool drop_thinking);

// The item's tools as tools_from_openai_format gives them: qualified name (ns::name) and parameters (null when
// absent). Throws RenderError.
std::vector<ConstraintTool> constraint_tools(const Item& item);

}  // namespace ttiom::chat::detail
