// SPDX-License-Identifier: Apache-2.0

// classify_break: 006-CACHE/BREAK-LOG § Cause classifier's rules in order, as BREAK-CAUSE's plan reads them. Texts
// are compared as UTF-8 bytes; char_offset (code points) is converted where a position in a text is needed.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "chat/encode.hpp"
#include "ttiom/chat/cache_cause.hpp"

namespace ttiom::chat {
namespace {

using protocol::BreakSide;
using protocol::CacheBreakEvent;
using protocol::SegmentAt;
using C = CauseKind;

constexpr std::size_t common_run = 8;  // "differing runs" end at the first common run of this many bytes
constexpr std::int64_t head_points = 32;
constexpr std::string_view think_start = "<think>";
constexpr std::string_view think_end = "</think>";
constexpr std::string_view effort_text = "Reasoning Effort: ";
constexpr std::string_view false_value = "string=\"false\">";
constexpr std::string_view param_end = "</｜DSML｜ parameter>";

bool continuation(char c) { return (static_cast<unsigned char>(c) & 0xC0) == 0x80; }

// The byte length of the first n code points of s; nullopt when s has fewer.
std::optional<std::size_t> prefix_bytes(std::string_view s, std::int64_t n) {
    std::size_t i = 0;
    for (; n > 0; --n) {
        if (i >= s.size()) {
            return std::nullopt;
        }
        for (++i; i < s.size() && continuation(s[i]); ++i) {
        }
    }
    return i;
}

// The last n code points of s; nullopt when s has fewer.
std::optional<std::string_view> suffix(std::string_view s, std::int64_t n) {
    std::size_t i = s.size();
    for (; n > 0; --n) {
        if (i == 0) {
            return std::nullopt;
        }
        for (--i; i > 0 && continuation(s[i]); --i) {
        }
    }
    return s.substr(i);
}

// The first head_points code points of s, or all of it.
std::string_view head(std::string_view s) { return s.substr(0, prefix_bytes(s, head_points).value_or(s.size())); }

bool only_specials(std::string_view s) {
    while (!s.empty()) {
        const auto& tokens = detail::special_tokens();
        const auto it =
            std::find_if(tokens.begin(), tokens.end(), [&](std::string_view t) { return s.starts_with(t); });
        if (it == tokens.end()) {
            return false;
        }
        s.remove_prefix(it->size());
    }
    return true;
}

// The old and new excerpts from B up to their first common run (smallest i + j, ties smaller i); the whole texts
// when there is none.
std::pair<std::string_view, std::string_view> differing_runs(std::string_view a, std::string_view b) {
    if (a.size() >= common_run && b.size() >= common_run) {
        const std::size_t ai = a.size() - common_run, bj = b.size() - common_run;
        for (std::size_t s = 0; s <= ai + bj; ++s) {
            for (std::size_t i = s > bj ? s - bj : 0; i <= std::min(s, ai); ++i) {
                if (a.compare(i, common_run, b, s - i, common_run) == 0) {
                    return {a.substr(0, i), b.substr(0, s - i)};
                }
            }
        }
    }
    return {a, b};
}

bool all_of(std::string_view s, std::string_view allowed) {
    return std::all_of(s.begin(), s.end(), [&](char c) { return allowed.find(c) != std::string_view::npos; });
}

bool has_tool(const std::vector<SegmentAt>& segments, const std::optional<std::string>& tool) {
    return std::any_of(segments.begin(), segments.end(), [&](const SegmentAt& s) {
        return s.kind == "tool_schema" && s.tool == tool;
    });
}

// The new render's parts, joined, with the joined position of each segment's start.
struct NewText {
    std::string joined;
    std::vector<std::size_t> segment_starts;                         // one per segment
    std::vector<std::pair<std::size_t, std::size_t>> segment_parts;  // [first, last) part of each segment
};

NewText new_text(const Rendered& r) {
    NewText t;
    const auto* parts = std::get_if<protocol::Parts>(&r.prompt);
    std::vector<std::size_t> part_starts;
    if (parts) {
        for (const protocol::Part& p : parts->parts) {
            part_starts.push_back(t.joined.size());
            if (const auto* s = std::get_if<std::string>(&p)) {
                t.joined += *s;
            } else {
                t.joined += std::get<protocol::Special>(p).name;
            }
        }
    }
    part_starts.push_back(t.joined.size());
    std::size_t first = 0;
    for (const Segment& s : r.segments) {
        const std::size_t last =
            std::min(static_cast<std::size_t>(std::max<std::int64_t>(s.end, 0)), part_starts.size() - 1);
        t.segment_starts.push_back(part_starts[std::min(first, last)]);
        t.segment_parts.emplace_back(std::min(first, last), last);
        first = last;
    }
    return t;
}

struct Facts {
    const CacheBreakEvent& e;
    const Rendered& render;
    const BreakSide& o;
    const BreakSide& n;
    const SegmentAt& os;  // the old side's segment at B
    const SegmentAt& ns;  // the new side's
    std::pair<std::string_view, std::string_view> runs;
};

std::optional<BreakCause> tools(const Facts& f) {
    const bool ot = f.os.kind == "tool_schema", nt = f.ns.kind == "tool_schema";
    if (!ot && !nt) {
        return std::nullopt;
    }
    if (ot && nt && f.os.tool == f.ns.tool) {
        return BreakCause{C::tools_edited, ""};
    }
    if (nt && !has_tool(f.o.segments, f.ns.tool)) {
        return BreakCause{C::tools_added, ""};
    }
    if (ot && !has_tool(f.n.segments, f.os.tool)) {
        return BreakCause{C::tools_removed, ""};
    }
    return BreakCause{C::tools_reordered, ""};
}

// The effort prompt is the header's, so a header break is a system edit too.
std::optional<BreakCause> system(const Facts& f) {
    const bool both_system = f.os.kind == "system" && f.ns.kind == "system" && f.os.message == f.ns.message;
    if (!both_system && !(f.os.kind == "header" && f.ns.kind == "header")) {
        return std::nullopt;
    }
    if (const auto pos = f.e.before.rfind(effort_text);
        pos != std::string::npos &&
        all_of(std::string_view(f.e.before).substr(pos + effort_text.size()), "0123456789")) {
        return BreakCause{C::system_edited, "effort"};
    }
    const auto [a, b] = f.runs;
    if (!a.empty() && a.size() == b.size() && all_of(a, "0123456789-:./TZ ") && all_of(b, "0123456789-:./TZ ")) {
        return BreakCause{C::system_edited, "timestamp"};
    }
    return BreakCause{C::system_edited, ""};
}

bool old_in_reasoning(const Facts& f) {
    if (f.os.kind == "reasoning") {
        return true;
    }
    if (f.os.kind != "generated") {
        return false;
    }
    const auto open = f.e.before.rfind(think_start), close = f.e.before.rfind(think_end);
    if (open != std::string::npos && (close == std::string::npos || open > close)) {
        return true;
    }
    const auto after_close = f.o.after.find(think_end);
    return after_close != std::string::npos && f.o.after.substr(0, after_close).find(think_start) == std::string::npos;
}

std::optional<BreakCause> reasoning(const Facts& f, const NewText& text) {
    if (!old_in_reasoning(f) || !f.ns.message) {
        return std::nullopt;
    }
    const auto& segments = f.render.segments;
    const auto it = std::find_if(segments.begin(), segments.end(), [&](const Segment& s) {
        return s.kind == Segment::Kind::reasoning && s.message == *f.ns.message;
    });
    bool has_text = false;
    if (it != segments.end()) {
        const auto [first, last] = text.segment_parts[static_cast<std::size_t>(it - segments.begin())];
        const auto& parts = std::get<protocol::Parts>(f.render.prompt).parts;
        for (std::size_t k = first; k < last; ++k) {
            const auto* s = std::get_if<std::string>(&parts[k]);
            has_text = has_text || (s && !s->empty());
        }
    }
    if (!has_text) {
        return BreakCause{C::reasoning_dropped, ""};
    }
    if (f.ns.index == it - segments.begin()) {
        return BreakCause{C::reasoning_changed, ""};
    }
    return std::nullopt;
}

// The DSML parameter value around B on one side: from the last string="false"> before B to the next parameter end.
std::optional<std::string> param_value(std::string_view before, std::string_view after) {
    const std::string text = std::string(before) + std::string(after);
    const auto open = std::string_view(before).rfind(false_value);
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    const std::size_t start = open + false_value.size();
    const auto end = text.find(param_end, start);
    if (end == std::string::npos || end < before.size()) {
        return std::nullopt;
    }
    return text.substr(start, end - start);
}

std::optional<BreakCause> tool_args(const Facts& f) {
    if (f.ns.kind != "tool_call") {
        return std::nullopt;
    }
    const auto ov = param_value(f.e.before, f.o.after), nv = param_value(f.e.before, f.n.after);
    if (ov && nv) {
        const auto a = nlohmann::json::parse(*ov, nullptr, false), b = nlohmann::json::parse(*nv, nullptr, false);
        if (!a.is_discarded() && !b.is_discarded() && a == b) {
            return BreakCause{C::tool_args_reserialized, ""};
        }
    }
    const auto [a, b] = f.runs;
    if ((!a.empty() || !b.empty()) && all_of(a, " \t\n\r") && all_of(b, " \t\n\r")) {
        return BreakCause{C::tool_args_reserialized, ""};
    }
    return std::nullopt;
}

std::optional<BreakCause> tool_result(const Facts& f) {
    if (f.os.kind != "tool_result" || f.ns.kind != "tool_result" || f.os.message != f.ns.message ||
        f.os.tool != f.ns.tool) {
        return std::nullopt;
    }
    const bool pruned = 2 * (f.ns.end - f.ns.start) < f.os.end - f.os.start;
    return BreakCause{C::tool_result_edited, pruned ? "pruned" : ""};
}

// B is at a message start on this side: its segment is its message's first entry, with only template special
// tokens before B.
bool at_message_start(const BreakSide& side, const SegmentAt& seg, std::string_view before) {
    if (seg.message) {
        const auto first = std::find_if(
            side.segments.begin(), side.segments.end(), [&](const SegmentAt& s) { return s.message == seg.message; });
        if (first == side.segments.end() || first->index != seg.index) {
            return false;
        }
    }
    const auto text = suffix(before, side.char_offset);
    return text && only_specials(*text);
}

std::optional<BreakCause> history(const Facts& f) {
    if (2 * (f.n.tokens - f.e.offset) >= f.o.tokens - f.e.offset) {
        return std::nullopt;
    }
    const bool truncated = f.o.after.find(head(f.n.after), 1) != std::string::npos;
    return BreakCause{C::history_compacted, truncated ? "truncated" : ""};
}

std::optional<BreakCause> messages(const Facts& f, const NewText& text) {
    const auto at = static_cast<std::size_t>(f.ns.index);
    const auto into = prefix_bytes(std::string_view(text.joined).substr(text.segment_starts[at]), f.n.char_offset);
    if (into && text.joined.find(head(f.o.after), text.segment_starts[at] + *into + 1) != std::string::npos) {
        return BreakCause{C::message_inserted, ""};
    }
    if (f.o.after.find(head(f.n.after), 1) != std::string::npos) {
        return BreakCause{C::message_removed, ""};
    }
    return std::nullopt;
}

}  // namespace

std::string_view name(CauseKind kind) {
    switch (kind) {
        case C::tools_added: return "tools_added";
        case C::tools_removed: return "tools_removed";
        case C::tools_reordered: return "tools_reordered";
        case C::tools_edited: return "tools_edited";
        case C::system_edited: return "system_edited";
        case C::reasoning_dropped: return "reasoning_dropped";
        case C::reasoning_changed: return "reasoning_changed";
        case C::tool_args_reserialized: return "tool_args_reserialized";
        case C::tool_result_edited: return "tool_result_edited";
        case C::instruction_moved: return "instruction_moved";
        case C::history_compacted: return "history_compacted";
        case C::message_inserted: return "message_inserted";
        case C::message_removed: return "message_removed";
        case C::unknown: return "unknown";
    }
    return "";
}

BreakCause classify_break(const CacheBreakEvent& event, const Rendered& new_render) {
    const BreakSide& o = event.old_side;
    const BreakSide& n = event.new_side;
    if (!o.segment || !n.segment || n.segment->index < 0 ||
        n.segment->index >= static_cast<std::int64_t>(new_render.segments.size()) ||
        !std::holds_alternative<protocol::Parts>(new_render.prompt)) {
        return {C::unknown, ""};
    }
    const Facts f{event, new_render, o, n, *o.segment, *n.segment, differing_runs(o.after, n.after)};
    const NewText text = new_text(new_render);
    if (auto c = tools(f)) {
        return *c;
    }
    if (auto c = system(f)) {
        return *c;
    }
    if (auto c = reasoning(f, text)) {
        return *c;
    }
    if (auto c = tool_args(f)) {
        return *c;
    }
    if (auto c = tool_result(f)) {
        return *c;
    }
    if (f.os.kind == "turn_instruction") {
        return {C::instruction_moved, ""};
    }
    if (at_message_start(o, f.os, event.before) && at_message_start(n, f.ns, event.before)) {
        if (auto c = history(f)) {
            return *c;
        }
        if (auto c = messages(f, text)) {
            return *c;
        }
    }
    return {C::unknown, ""};
}

}  // namespace ttiom::chat
