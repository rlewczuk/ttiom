// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

// The cause of a cache_break (006-CACHE/BREAK-LOG § Cause classifier): ordered rules over the event's facts and the
// server's render of the new prompt, the first that fits wins. Pure: reads only its arguments, never throws. Beside it,
// the cause of a render mismatch (006-CACHE/RENDER-CHECK/CHECK-CAUSE).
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
    side_request,
    token_merge,
    unknown
};
struct BreakCause {
    CauseKind kind;
    std::string detail;  // "" when none: timestamp, effort (system_edited), pruned, truncated, branch
};
std::string_view name(CauseKind);  // the enumerator's name

// new_render: the render whose parts the new side's segment indices count (generate.cache.segments, one-to-one).
BreakCause classify_break(const protocol::CacheBreakEvent& event, const Rendered& new_render);

// A cache.check_render answer, the command final's result (006-CACHE/RENDER-CHECK/CHECK-ENGINE § Interfaces).
struct RenderCheck {
    enum class Result : std::uint8_t { match, mismatch, stale } result = Result::match;
    std::string entry;
    std::int64_t start = 0;              // H
    std::optional<std::int64_t> offset;  // D − H; mismatch only
    std::string before;
    struct Side {
        std::int64_t tokens = 0;
        std::string after;
    } old_side, new_side;
    std::int64_t part = 0, char_offset = 0;  // new.part, new.char_offset
    std::optional<std::int64_t> point;
    std::string point_status;                         // "" unless mismatch
    std::optional<std::array<std::string, 3>> dumps;  // old, new, diff
};
// Strict: throws std::invalid_argument whose message starts with the field's path ("new.part: not an integer").
RenderCheck read_render_check(const nlohmann::json& result);

// Where a render mismatch lies in the produced turn and why (006-CACHE/RENDER-CHECK § Classifier).
enum class RenderCauseKind : std::uint8_t { eos, reasoning_dropped, args_reserialized, whitespace, other };
struct RenderSegment {
    std::string kind, tool, argument;  // "": none
    int message = -1;                  // -1: none
};
struct RenderCause {
    RenderSegment segment;
    RenderCauseKind cause;
};
std::string_view name(RenderCauseKind);  // the enumerator's name
// next: the next-shaped render; sent_from: the parts index the sent slice starts at; P: the generate's prompt_tokens;
// turn: the produced assistant message. Pure, never throws; check.result should be mismatch (else other, no segment).
RenderCause classify_render(
    const RenderCheck& check, const Rendered& next, std::int64_t sent_from, std::int64_t P, const Message& turn);

}  // namespace ttiom::chat
