// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string_view>

#include "ttiom/engine/codec.hpp"
#include "ttiom/protocol/event.hpp"

// cache.check_render's compare and answer object (006-CACHE/RENDER-CHECK/CHECK-ENGINE; docs/ENGINE-JSONL.md
// § Commands): pure functions of the Entry's head, H and the render's tokens.
namespace ttiom::engine::detail {

struct RenderFacts {
    bool match = false;
    std::int64_t D = 0;  // H + the first index where the render and the head from H differ, or the shorter length
    // The sent part holding D − H, the part count past the render's end; none without part boundaries.
    std::optional<std::int64_t> part;
    std::int64_t part_start = 0;  // the render's token offset where that part starts (part < the count)
};

// `starts`: the render's part boundaries (0, each part's end: boundary_positions', or {0, n} for a text prompt);
// empty when a parts prompt's tokens do not map to its items (a tokenizer that normalizes).
RenderFacts compare_render(
    std::span<const std::int32_t> head,
    std::int64_t H,
    std::span<const std::int32_t> render,
    std::span<const std::int64_t> starts);

// The answer's `result`; on a mismatch `point_status` and `point` (null when none) and the dumps when written.
nlohmann::json render_answer(
    std::string_view entry,
    std::span<const std::int32_t> head,
    std::int64_t H,
    std::span<const std::int32_t> render,
    const RenderFacts&,
    std::string_view point_status,
    std::optional<std::int64_t> point,
    const std::optional<protocol::Dumps>& dumps,
    const Codec&);
nlohmann::json stale_answer(std::string_view entry);

}  // namespace ttiom::engine::detail
