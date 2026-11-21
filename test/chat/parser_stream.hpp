// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "ttiom/chat/output_parser.hpp"
#include "ttiom/protocol/event.hpp"

// The output parser tests' streams: tokens as the engine writes them, the parser run over them, the events shown.
namespace ttiom::test::chat {

inline const std::string EOS = "<｜end▁of▁sentence｜>";
inline const std::string DSML = "｜DSML｜";
inline const std::string THINK_END = "</think>";

ttiom::protocol::TokenEvent tok(std::string text);   // plain
ttiom::protocol::TokenEvent flag(std::string text);  // special

struct Run {
    std::vector<ttiom::chat::OutputEvent> events;
    std::vector<std::size_t> after;  // events.size() after each push (the last entry: after finish)
    ttiom::chat::ParseSummary summary;
};
// push per token, then finish(length).
Run run(
    const ttiom::chat::ParserOptions& options,
    const std::vector<ttiom::protocol::TokenEvent>& tokens,
    bool length = false);

// One line per event, a newline in a text shown as ↵: R"…" C"…" S<i>:<name>:<ns> A<i>"…" D<i>+"…" (complete) or
// D<i>-"…", W:<code>:<detail>.
std::string show(const std::vector<ttiom::chat::OutputEvent>& events);

ttiom::chat::ParserOptions chat_mode();
ttiom::chat::ParserOptions thinking_mode();

}  // namespace ttiom::test::chat
