// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

// The cause of a cache_break (006-CACHE/BREAK-LOG § Cause classifier): ordered rules over the event's facts and the
// server's render of the new prompt, the first that fits wins. Pure: reads only its arguments, never throws.
namespace ttiom::chat {

enum class CauseKind : std::uint8_t {
    tools_added,
    tools_removed,
    tools_reordered,
    tools_edited,
    system_edited,
    reasoning_dropped,
    reasoning_changed,
    tool_args_reserialized,
    tool_result_edited,
    instruction_moved,
    history_compacted,
    message_inserted,
    message_removed,
    unknown
};
struct BreakCause {
    CauseKind kind;
    std::string detail;  // "" when none: timestamp, effort (system_edited), pruned, truncated
};
std::string_view name(CauseKind);  // the enumerator's name

// new_render: the render whose parts the new side's segment indices count (generate.cache.segments, one-to-one).
BreakCause classify_break(const protocol::CacheBreakEvent& event, const Rendered& new_render);

}  // namespace ttiom::chat
