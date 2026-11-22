// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The trim at a request's stop strings (docs/ENGINE-JSONL.md § Stop strings and held text): the unsent tail that
// could begin a stop is held, and only the text before a match is emitted. Shared by the engine and the scripted
// fake engine, so the two cannot drift.
namespace ttiom::protocol {

class StopMatcher {
public:
    explicit StopMatcher(std::vector<std::string> stops);  // the request's stop strings, possibly empty, in order
    struct Step {
        std::string text;                 // to emit in this token's event (may be "")
        std::optional<std::string> stop;  // the matched stop string; the request ends with stop
    };
    // One token's decoded piece. A special piece is never searched or held: it comes out after the held text, and
    // no match spans it. After a match the matcher is done.
    Step push(std::string_view piece, bool special);
    std::string release();  // the held text, at an end without a stop match

private:
    std::vector<std::string> stops_;
    std::size_t longest_ = 0;  // of the stops
    std::string held_;         // always a proper prefix of some stop
};

}  // namespace ttiom::protocol
