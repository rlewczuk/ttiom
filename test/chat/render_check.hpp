// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ttiom/chat/template.hpp"

// A cache.check_render answer as the engine builds it (006-CACHE/RENDER-CHECK/CHECK-ENGINE § Interfaces), on
// ByteCodec's token model (break_event.hpp): the head is the prompt plus the completion (template text, split on the
// special tokens), the render is next's parts from prompt.history_end to the end of its turn message (the one before
// its last). point is null, point_status out_of_reach.
namespace ttiom::test::chat {

struct CheckCase {
    nlohmann::json result;       // the command final's result
    std::int64_t sent_from = 0;  // prompt.history_end, the parts index the sent slice starts at in next
    std::int64_t P = 0;          // the prompt's tokens
};
CheckCase render_check(
    const ttiom::chat::Rendered& prompt, std::string_view completion, const ttiom::chat::Rendered& next);

}  // namespace ttiom::test::chat
