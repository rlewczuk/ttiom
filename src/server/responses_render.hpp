// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "server/generation.hpp"
#include "server/responses_request.hpp"

// The Responses output (003-SERVER/RESPONSES spec § Output, § Streaming): GENERATION's sink calls into output
// items, the response object and its SSE events. Pure.
namespace ttiom::server::responses {

enum class Dialect : std::uint8_t { openai, openresponses };  // only the reasoning delta names differ

struct Event {
    std::string type;             // the SSE event: name, = data["type"]
    nlohmann::ordered_json data;  // with type and sequence_number
};

// A new id with its prefix (resp_, rs_, msg_, fc_, ctc_); tests pass a counter.
using NewId = std::function<std::string(std::string_view prefix)>;

nlohmann::ordered_json usage_json(const generation::Usage& usage);
nlohmann::ordered_json message_item(std::string_view id, std::string_view text, std::string_view status);

// One response, streaming or not. Each method returns the events it produces, numbered from 0; the first call that
// produces any puts response.created and response.in_progress before them. At most one item is open: output of
// another item closes it (its .done events and output_item.done) first.
class Responder {
public:
    // compress_reasoning: encrypted_content as tag 1 (zlib) instead of tag 0 (responses.compress_reasoning).
    Responder(
        const WireRequest& wire,
        std::string model,
        std::int64_t created_at,
        Dialect dialect,
        NewId new_id,
        bool compress_reasoning = false);

    std::vector<Event> reasoning(std::string_view text);
    // The end of a thinking-mode Request's reasoning, before its first content, call or finish: with no reasoning
    // so far, an empty reasoning item (content [], with encrypted_content under the include), so a client that sends
    // the turn back renders <think></think> as generated; otherwise nothing, and the open item stays open.
    std::vector<Event> reasoning_end();
    std::vector<Event> content(std::string_view text);
    std::vector<Event> tool_call_start(const generation::ToolCallStart& start);
    std::vector<Event> tool_call_arguments(int index, std::string_view delta);
    std::vector<Event> tool_call_done(int index, std::string_view input);
    // A call the parser ended incomplete: its item closes with status incomplete, keeping the arguments (or input)
    // so far; the response's status still follows finish().
    std::vector<Event> tool_call_incomplete(int index, std::string_view input);
    // completed, or incomplete for length (the open item closed with status incomplete).
    std::vector<Event> finish(generation::Finish finish, const generation::Usage& usage, std::int64_t completed_at);
    // The error event, then response.failed (an open item marked incomplete, without its .done events).
    std::vector<Event> error(const generation::ApiError& error);

    const std::string& id() const { return id_; }
    nlohmann::ordered_json response_json() const;  // the response object as it stands

private:
    enum class Kind : std::uint8_t { reasoning, message, function_call, custom_tool_call };
    struct Open {
        Kind kind;
        int call_index = -1;
        std::string text;  // reasoning, content or arguments so far
    };

    void open(std::vector<Event>& out, Kind kind, nlohmann::ordered_json item, int call_index = -1);
    void close(std::vector<Event>& out, std::string_view status, std::string_view input = {});
    void start(std::vector<Event>& out);  // response.created and .in_progress, once
    void emit(std::vector<Event>& out, std::string type, nlohmann::ordered_json fields);
    nlohmann::ordered_json lifecycle() const;  // {response}
    nlohmann::ordered_json part(Kind kind, std::string_view text) const;
    std::string_view item_id() const;
    int output_index() const { return static_cast<int>(output_.size()) - 1; }

    const WireRequest& wire_;
    std::string id_, model_;
    std::int64_t created_at_;
    Dialect dialect_;
    NewId new_id_;
    bool compress_reasoning_;
    int sequence_ = 0;
    bool started_ = false, reasoned_ = false;  // reasoned_: a reasoning item was opened
    std::string status_ = "in_progress";
    std::optional<std::int64_t> completed_at_;
    nlohmann::ordered_json incomplete_details_, error_;
    std::optional<generation::Usage> usage_;
    std::vector<nlohmann::ordered_json> output_;
    std::optional<Open> open_;
};

}  // namespace ttiom::server::responses
