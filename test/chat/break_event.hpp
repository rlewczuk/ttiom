// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

// A cache_break event as the engine builds it (006-CACHE/BREAK-LOG/BREAK-DETECT spec § Event content), on ByteCodec's
// token model: one token per byte of a plain string, one per special. The old render is the reference head.
// merges stand in for BPE merges: strings that are one token where they occur inside a run of adjacent plain strings
// (the longest at each byte, else one byte). A token spanning two strings starts the later one (ENGINE-JSONL § Prompt
// Cache, Boundaries).
namespace ttiom::test::chat {

// ByteCodec's token model, shared with render_check.hpp.
struct Tok {
    std::string text;
    bool special = false;
    bool operator==(const Tok&) const = default;
};
// Appends parts' tokens to out; starts, when given, gets the token position of each part and of the end.
void append(
    std::vector<Tok>& out,
    const protocol::Parts& parts,
    std::vector<std::int64_t>* starts = nullptr,
    const std::vector<std::string>& merges = {});
// The text of tokens [from, to), clamped to the tokens.
std::string decoded(const std::vector<Tok>& tokens, std::int64_t from, std::int64_t to);
std::int64_t code_points(std::string_view s);

protocol::CacheBreakEvent break_event(
    const ttiom::chat::Rendered& old_r,
    const ttiom::chat::Rendered& new_r,
    const std::vector<std::string>& merges = {});
// The reference head is old_prompt plus a completion (template text, split on the special tokens), its generated span.
protocol::CacheBreakEvent break_event_generated(
    const ttiom::chat::Rendered& old_prompt, std::string_view completion, const ttiom::chat::Rendered& new_r);

}  // namespace ttiom::test::chat
