// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "ttiom/chat/start.hpp"
#include "ttiom/protocol/event.hpp"

// The incremental output parser (003-SERVER/OUTPUT-PARSER): one Request's engine `token` events in, reasoning,
// content and tool-call events out as they arrive. `</think>`, DSML markers and EOS are read from flagged tokens
// only (docs/adr/003-server.md, "Prompts are sent as parts"); the tool-call grammar and the arguments format are
// encoding.py's parse_tool_calls and decode_dsml_to_arguments.
namespace ttiom::chat {

struct ParserOptions {
    Start start;
    std::optional<std::set<std::string>> allowed_tools;  // qualified names; nullopt: every call allowed
    bool single_call = false;                            // parallel_tool_calls false
};

struct ReasoningDelta {
    std::string text;
    bool operator==(const ReasoningDelta&) const = default;
};
struct ContentDelta {
    std::string text;
    bool operator==(const ContentDelta&) const = default;
};
struct CallStart {
    int index;
    std::string name, ns;  // ns "" when the name has no "::"
    bool operator==(const CallStart&) const = default;
};
struct ArgsDelta {
    int index;
    std::string text;  // concatenation = the call's arguments
    bool operator==(const ArgsDelta&) const = default;
};
struct CallDone {
    int index;
    std::string arguments;
    bool complete;
    bool operator==(const CallDone&) const = default;
};
struct Warning {
    std::string code, detail;  // GENERATION logs it at `warning`
    bool operator==(const Warning&) const = default;
};
using OutputEvent = std::variant<ReasoningDelta, ContentDelta, CallStart, ArgsDelta, CallDone, Warning>;

struct ParseSummary {
    int reasoning_tokens = 0;
    int complete_calls = 0;
    bool malformed = false;
};

// `index` counts returned calls only, from 0, without gaps; every CallStart is followed by its CallDone. No event
// carries empty text; adjacent deltas of one push or finish are merged.
class OutputParser {
public:
    explicit OutputParser(ParserOptions);
    ~OutputParser();
    OutputParser(OutputParser&&) noexcept;
    OutputParser& operator=(OutputParser&&) noexcept;

    void push(const protocol::TokenEvent&, std::vector<OutputEvent>& out);  // one token event, in order
    // After the `final` (length: its finish_reason); flushes held text, closes an open call.
    void finish(bool length, std::vector<OutputEvent>& out);
    const ParseSummary& summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::chat
