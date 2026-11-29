// SPDX-License-Identifier: Apache-2.0

#include "engine/cache_break.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/prompt_cache.hpp"

namespace ttiom::engine::detail {

namespace pc = ttiom::prompt_cache;

std::string decode(const Codec& codec, std::span<const std::int32_t> ids, std::int64_t begin, std::int64_t end) {
    const auto d = codec.decoder();
    std::string out;
    for (std::int64_t k = begin; k < end; ++k) {
        out += d->push(ids[static_cast<std::size_t>(k)]);
    }
    return out + d->flush();
}

std::int64_t code_points(std::string_view s) {
    return std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; });
}

namespace {

constexpr std::size_t kMaxSegments = 256;

protocol::SegmentAt at(std::span<const pc::Segment> map, std::size_t index) {
    const pc::Segment& s = map[index];
    return {
        .index = static_cast<std::int64_t>(index),
        .start = s.begin,
        .end = s.end,
        .message = s.message >= 0 ? std::optional<std::int64_t>(s.message) : std::nullopt,
        .kind = s.kind,
        .tool = s.tool.empty() ? std::nullopt : std::optional<std::string>(s.tool)};
}

bool tools_kind(const pc::Segment& s) { return s.kind == "tools" || s.kind == "tool_schema"; }

// The entries of the message holding entry h (a message-less tools/tool_schema run: that run; any other message-less
// entry: itself), then the first entry after them, at most kMaxSegments.
std::vector<protocol::SegmentAt> group(std::span<const pc::Segment> map, std::size_t h) {
    const pc::Segment& held = map[h];
    const auto same = [&](const pc::Segment& s) {
        if (held.message >= 0) {
            return s.message == held.message;
        }
        return tools_kind(held) && s.message < 0 && tools_kind(s);
    };
    std::size_t first = h, last = h + 1;
    while (first > 0 && same(map[first - 1])) {
        --first;
    }
    while (last < map.size() && same(map[last])) {
        ++last;
    }
    last = std::min(last + 1, map.size());
    std::vector<protocol::SegmentAt> out;
    for (std::size_t k = first; k < last && out.size() < kMaxSegments; ++k) {
        out.push_back(at(map, k));
    }
    return out;
}

// One side at D: the segment holding it, its message's entries, the offsets from its start and the text from D.
protocol::BreakSide side(
    const Codec& codec,
    std::span<const std::int32_t> ids,
    std::span<const pc::Segment> map,
    std::int64_t D,
    std::optional<std::int64_t> generated_from) {
    protocol::BreakSide out{.tokens = static_cast<std::int64_t>(ids.size())};
    std::int64_t start = 0;
    if (generated_from && D >= *generated_from) {
        start = *generated_from;
        out.segment = protocol::SegmentAt{
            .index = static_cast<std::int64_t>(map.size()), .start = start, .end = out.tokens, .kind = "generated"};
        out.segments = {*out.segment};
    } else {
        const auto it =
            std::find_if(map.begin(), map.end(), [&](const pc::Segment& s) { return s.begin <= D && D < s.end; });
        if (it != map.end()) {
            const auto h = static_cast<std::size_t>(it - map.begin());
            start = it->begin;
            out.segment = at(map, h);
            out.segments = group(map, h);
        }
    }
    out.token_offset = D - start;
    out.char_offset = code_points(decode(codec, ids, start, D));
    out.after = decode(codec, ids, D, std::min(D + kExcerptAfter, out.tokens));
    return out;
}

}  // namespace

std::optional<protocol::CacheBreakEvent> detect_break(const BreakInput& in) {
    const CacheMatch& m = in.match;
    if (!m.reference) {
        return std::nullopt;
    }
    const std::int64_t D = m.reference->common;
    const auto old_tokens = static_cast<std::int64_t>(in.reference.size());
    if (old_tokens - D <= in.break_tokens || D >= static_cast<std::int64_t>(in.prompt.size())) {
        return std::nullopt;
    }
    protocol::CacheBreakEvent e;
    e.kind = in.entry && *in.entry == m.reference->entry ? "break" : m.cached_tokens > 0 ? "branch" : "miss";
    if (in.entry) {
        e.entry = std::string(*in.entry);
    }
    e.reference = m.reference->entry;
    e.offset = D;
    e.matched_tokens = m.matched_tokens;
    e.cached_tokens = m.cached_tokens;
    e.dropped_tokens = old_tokens - D;
    if (m.cached_tokens > 0 && (m.point.live || m.point.kind)) {
        // An orphan point (no Entry names its kind) gets none: the wire has no kind for it.
        e.point = protocol::BreakPoint{
            .position = m.cached_tokens, .kind = m.point.live ? "resident" : point_kind_name(*m.point.kind)};
    }
    if (D >= in.reference_prompt) {
        e.generated_span = protocol::Span{.start = in.reference_prompt, .end = old_tokens};
    }
    e.before = decode(in.codec, in.prompt, std::max<std::int64_t>(0, D - kExcerptBefore), D);
    e.old_side = side(in.codec, in.reference, in.reference_segments, D, in.reference_prompt);
    e.new_side = side(in.codec, in.prompt, in.prompt_segments, D, std::nullopt);
    return e;
}

namespace {

// `<kind>[ m=<message>][ tool=<tool>]` at the begin of each segment beginning before `before`.
std::vector<DumpMark> segment_marks(std::span<const pc::Segment> segments, std::int64_t before) {
    std::vector<DumpMark> marks;
    marks.reserve(segments.size() + 2);
    for (const pc::Segment& s : segments) {
        if (s.begin >= before) {
            continue;
        }
        std::string label = s.kind;
        if (s.message >= 0) {
            label += " m=" + std::to_string(s.message);
        }
        if (!s.tool.empty()) {
            label += " tool=" + s.tool;
        }
        marks.push_back({s.begin, std::move(label)});
    }
    return marks;
}

}  // namespace

std::vector<DumpMark> break_marks(
    std::span<const pc::Segment> segments, std::int64_t B, std::optional<std::int64_t> P) {
    std::vector<DumpMark> marks = segment_marks(segments, std::numeric_limits<std::int64_t>::max());
    if (P && B >= *P) {
        marks.push_back({*P, "generated"});
    }
    marks.push_back({B, "break"});
    return marks;
}

std::vector<DumpMark> render_marks(
    std::span<const pc::Segment> segments, std::int64_t H, std::int64_t P, RenderSide side) {
    if (side == RenderSide::old_side) {
        std::vector<DumpMark> marks = segment_marks(segments, std::numeric_limits<std::int64_t>::max());
        marks.push_back({P, "generated"});
        return marks;
    }
    std::vector<DumpMark> marks = segment_marks(segments, H);
    marks.push_back({H, "render"});
    return marks;
}

}  // namespace ttiom::engine::detail
