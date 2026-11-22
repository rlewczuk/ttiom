// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>

namespace ttiom::server::generation {

// The content filter of response_format json_object/json_schema (GENERATION spec § Request rules): a leading fence
// (optional whitespace, three backticks, an info string, a newline) and, after it, a trailing fence (three backticks,
// optional whitespace) are dropped. Only the bytes that could still be a fence are held back.
class JsonFence {
public:
    std::string push(std::string_view piece);  // the text to emit now
    struct End {
        std::string rest;     // the held text that turned out not to be a fence
        bool valid;           // the whole stripped content parses as JSON
        std::string content;  // the whole stripped content
    };
    End finish();

private:
    enum class State : unsigned char { lead, fenced, plain };
    std::string release(std::string text);

    State state_ = State::lead;
    std::string held_, out_;  // out_: everything emitted, for the JSON check
};

}  // namespace ttiom::server::generation
