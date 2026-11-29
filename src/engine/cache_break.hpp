// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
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

// A render check's dump marks (006-CACHE/RENDER-CHECK/CHECK-ENGINE), labelled as break_marks': the old side (the
// Entry's head) every segment, then `generated` at P; the new side (the head before H, then the render) the segments
// beginning before H, then `render` at H.
enum class RenderSide : std::uint8_t { old_side, new_side };
std::vector<DumpMark> render_marks(std::span<const prompt_cache::Segment>, std::int64_t H, std::int64_t P, RenderSide);

// The excerpts of cache_break and cache.check_render (docs/ENGINE-JSONL.md): up to kExcerptBefore ids before D and
// kExcerptAfter from it.
inline constexpr std::int64_t kExcerptBefore = 100, kExcerptAfter = 200;

// The text of ids [begin, end) through one decoder of `codec`, and a UTF-8 text's code points: the excerpts'.
std::string decode(const Codec&, std::span<const std::int32_t> ids, std::int64_t begin, std::int64_t end);
std::int64_t code_points(std::string_view);

}  // namespace ttiom::engine::detail
