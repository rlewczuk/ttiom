// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

// A cache_break event as the engine builds it (006-CACHE/BREAK-LOG/BREAK-DETECT spec § Event content), on ByteCodec's
// token model: one token per byte of a plain string, one per special. The old render is the reference head.
namespace ttiom::test::chat {

protocol::CacheBreakEvent break_event(const ttiom::chat::Rendered& old_r, const ttiom::chat::Rendered& new_r);
// The reference head is old_prompt plus a completion (template text, split on the special tokens), its generated span.
protocol::CacheBreakEvent break_event_generated(
    const ttiom::chat::Rendered& old_prompt, std::string_view completion, const ttiom::chat::Rendered& new_r);

}  // namespace ttiom::test::chat
