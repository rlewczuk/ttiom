// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <vector>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/request.hpp"

// The tests' side of encoding.py: load_cases' JSON shape as Messages, and an independent splitter for the checks.
namespace ttiom::test::chat {

struct Case {
    std::vector<ttiom::chat::Message> messages;
    ttiom::chat::Mode mode = ttiom::chat::Mode::chat;
    int effort = 75;
    bool drop_thinking = true;
};

// One case of DeepSeek's tests/ (or the oracle's): top-level tools onto messages[0], thinking_mode chat by default,
// effort names low/high/max as 50/75/100, an optional drop_thinking; unknown keys ignored.
Case load_case(const ttiom::chat::ordered_json& j);
std::string read_file(const std::string& path);

// The expected text split on encoding.py's special-token strings (this file's own list), coalesced.
ttiom::protocol::Parts split(const std::string& text);
// Adjacent strings merged, empty ones dropped: render()'s parts as one text per run of strings.
ttiom::protocol::Parts coalesced(ttiom::protocol::Parts parts);
// Both checks of a golden or oracle case: joined parts equal the text, and the parts equal split(text).
void check_case(const ttiom::protocol::Parts& parts, const std::string& expected);

}  // namespace ttiom::test::chat
