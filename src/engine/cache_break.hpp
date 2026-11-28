// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "engine/cache_dump.hpp"
#include "engine/cache_lookup.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"

// Break detection at a generate's admission (006-CACHE/BREAK-LOG/BREAK-DETECT; docs/ENGINE-JSONL.md § stderr,
// `cache_break`): a pure function of the final lookup, the reference Entry and the prompt.
namespace ttiom::engine::detail {

struct BreakInput {                                             // all in token positions
    std::span<const std::int32_t> reference;                    // the reference head: prompt + completion ids
    std::span<const prompt_cache::Segment> reference_segments;  // prompt only
    std::int64_t reference_prompt = 0;                          // its last turn's P
    std::span<const std::int32_t> prompt;                       // the new prompt
    std::span<const prompt_cache::Segment> prompt_segments;     // from generate.cache.segments
    const CacheMatch& match;                                    // the final one, after any re-run in begin()
    std::optional<std::string_view> entry;                      // the Request's cache.entry
    const Codec& codec;
    std::int64_t break_tokens = 0;
};

// The event when the prompt drops more than break_tokens of the reference's tokens at D < its length; t and id are
// the caller's.
std::optional<protocol::CacheBreakEvent> detect_break(const BreakInput&);

// A break's dump marks (006-CACHE/BREAK-LOG/BREAK-DUMPS): `<kind>[ m=<message>][ tool=<tool>]` at each segment's
// begin, then `generated` at P when given and B ≥ P, then `break` at B; in that order, so the writer's stable sort puts
// the break marker last at a shared position.
std::vector<DumpMark> break_marks(
    std::span<const prompt_cache::Segment>, std::int64_t B, std::optional<std::int64_t> P);

}  // namespace ttiom::engine::detail
