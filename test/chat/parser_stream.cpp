// SPDX-License-Identifier: Apache-2.0

#include "parser_stream.hpp"

#include <type_traits>
#include <utility>
#include <variant>

namespace ttiom::test::chat {

using namespace ttiom::chat;

ttiom::protocol::TokenEvent tok(std::string text) {
    ttiom::protocol::TokenEvent t;
    t.text = std::move(text);
    return t;
}

ttiom::protocol::TokenEvent flag(std::string text) {
    auto t = tok(std::move(text));
    t.special = true;
    return t;
}

Run run(const ParserOptions& options, const std::vector<ttiom::protocol::TokenEvent>& tokens, bool length) {
    OutputParser parser(options);
    Run r;
    for (const auto& t : tokens) {
        parser.push(t, r.events);
        r.after.push_back(r.events.size());
    }
    parser.finish(length, r.events);
    r.after.push_back(r.events.size());
    r.summary = parser.summary();
    return r;
}

namespace {
std::string visible(const std::string& t) {  // a newline as ↵, so that one event stays one line
    std::string s;
    for (const char c : t) {
        if (c == '\n') {
            s += "↵";
        } else {
            s += c;
        }
    }
    return s;
}
}  // namespace

std::string show(const std::vector<OutputEvent>& events) {
    std::string s;
    for (const auto& e : events) {
        std::visit(
            [&](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, ReasoningDelta>) {
                    s += "R\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, ContentDelta>) {
                    s += "C\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, CallStart>) {
                    s += "S" + std::to_string(v.index) + ":" + v.name + ":" + v.ns;
                } else if constexpr (std::is_same_v<T, ArgsDelta>) {
                    s += "A" + std::to_string(v.index) + "\"" + visible(v.text) + "\"";
                } else if constexpr (std::is_same_v<T, CallDone>) {
                    s += "D" + std::to_string(v.index) + (v.complete ? "+" : "-") + "\"" + visible(v.arguments) + "\"";
                } else {
                    s += "W:" + v.code + ":" + v.detail;
                }
            },
            e);
        s += "\n";
    }
    return s;
}

ParserOptions chat_mode() { return ParserOptions{Start{Start::Kind::content, {}}, std::nullopt, false}; }
ParserOptions thinking_mode() { return ParserOptions{Start{Start::Kind::reasoning, {}}, std::nullopt, false}; }

}  // namespace ttiom::test::chat
