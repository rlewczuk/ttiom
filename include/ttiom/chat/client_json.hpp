// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <string_view>

// The depth-checked parse of client JSON text (003-SERVER): the request bodies and tool-call `arguments`.
namespace ttiom::chat {

// nlohmann's parse and destructor are iterative, but copying, dump() and == recurse once per level, so a client
// value nested this deep is refused at parse, before anything walks it. An object or array opening at depth
// max_json_depth (the top level is depth 0) is too deep.
inline constexpr int max_json_depth = 256;

struct ParsedJson {
    nlohmann::ordered_json value;  // discarded when not JSON or too deep
    bool too_deep = false;
};

ParsedJson parse_json(std::string_view text);

}  // namespace ttiom::chat
