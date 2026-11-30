// SPDX-License-Identifier: Apache-2.0

#include "break_event.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "cases.hpp"

namespace ttiom::test::chat {

void append(
    std::vector<Tok>& out,
    const protocol::Parts& parts,
    std::vector<std::int64_t>* starts,
    const std::vector<std::string>& merges) {
    const auto& ps = parts.parts;
    for (std::size_t i = 0; i < ps.size();) {
        if (const auto* special = std::get_if<protocol::Special>(&ps[i])) {
            if (starts) {
                starts->push_back(std::ssize(out));
            }
            out.push_back(Tok{special->name, true});
            ++i;
            continue;
        }
        // A run of adjacent strings is one text; each part starts after the tokens that end at or before it.
        std::string text;
        std::vector<std::size_t> part_bytes;
        for (; i < ps.size() && std::holds_alternative<std::string>(ps[i]); ++i) {
            part_bytes.push_back(text.size());
            text += std::get<std::string>(ps[i]);
        }
        std::size_t next_part = 0;
        for (std::size_t at = 0; at < text.size();) {
            std::size_t len = 1;
            for (const std::string& m : merges) {
                if (m.size() > len && std::string_view(text).substr(at).starts_with(m)) {
                    len = m.size();
                }
            }
            for (; next_part < part_bytes.size() && part_bytes[next_part] < at + len; ++next_part) {
                if (starts) {
                    starts->push_back(std::ssize(out));
                }
            }
            out.push_back(Tok{text.substr(at, len)});
            at += len;
        }
        for (; next_part < part_bytes.size(); ++next_part) {
            if (starts) {
                starts->push_back(std::ssize(out));
            }
        }
    }
    if (starts) {
        starts->push_back(static_cast<std::int64_t>(out.size()));
    }
}

std::string decoded(const std::vector<Tok>& tokens, std::int64_t from, std::int64_t to) {
    std::string text;
    for (std::int64_t k = std::max<std::int64_t>(from, 0); k < std::min<std::int64_t>(to, std::ssize(tokens)); ++k) {
        text += tokens[static_cast<std::size_t>(k)].text;
    }
    return text;
}

std::int64_t code_points(std::string_view s) {
    return std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; });
}

namespace {

using ttiom::chat::Rendered;
using ttiom::chat::Segment;

// A side's token ids, and its map entries in token positions.
struct Side {
    std::vector<Tok> tokens;
    std::vector<protocol::SegmentAt> map;
};

Side side_of(const Rendered& r, const std::vector<std::string>& merges = {}) {
    Side s;
    std::vector<std::int64_t> starts;  // token position of each part, and of the end
    append(s.tokens, std::get<protocol::Parts>(r.prompt), &starts, merges);
    std::int64_t start = 0;
    for (std::size_t i = 0; i < r.segments.size(); ++i) {
        const Segment& seg = r.segments[i];
        const std::int64_t end = starts.at(static_cast<std::size_t>(seg.end));
        protocol::SegmentAt at{static_cast<std::int64_t>(i), start, end};
        if (seg.message >= 0) {
            at.message = seg.message;
        }
        at.kind = std::string(ttiom::chat::name(seg.kind));
        if (!seg.tool.empty()) {
            at.tool = seg.tool;
        }
        s.map.push_back(at);
        start = end;
    }
    return s;
}

bool tools_kind(const protocol::SegmentAt& at) { return at.kind == "tools" || at.kind == "tool_schema"; }

// The side's segment holding b, the entries of its message plus the first entry after them, offsets and excerpt. A
// holding tools or tool_schema entry on no message (request tools with no system message) takes the whole run of
// such entries around it in place of a message.
void fill(protocol::BreakSide& out, const Side& s, std::int64_t b) {
    out.tokens = std::ssize(s.tokens);
    out.after = decoded(s.tokens, b, b + 200);
    const auto holding =
        std::find_if(s.map.begin(), s.map.end(), [&](const auto& at) { return at.start <= b && b < at.end; });
    if (holding == s.map.end()) {
        out.token_offset = b;
        out.char_offset = code_points(decoded(s.tokens, 0, b));
        return;
    }
    out.segment = *holding;
    out.token_offset = b - holding->start;
    out.char_offset = code_points(decoded(s.tokens, holding->start, b));
    std::size_t last = static_cast<std::size_t>(holding - s.map.begin());
    if (holding->message) {
        for (std::size_t i = 0; i < s.map.size(); ++i) {
            if (s.map[i].message == holding->message) {
                out.segments.push_back(s.map[i]);
                last = i;
            }
        }
    } else if (tools_kind(*holding)) {
        const auto run = [](const protocol::SegmentAt& at) { return !at.message && tools_kind(at); };
        std::size_t first = last;
        while (first > 0 && run(s.map[first - 1])) {
            --first;
        }
        while (last + 1 < s.map.size() && run(s.map[last + 1])) {
            ++last;
        }
        out.segments.insert(
            out.segments.end(),
            s.map.begin() + static_cast<std::ptrdiff_t>(first),
            s.map.begin() + static_cast<std::ptrdiff_t>(last) + 1);
    } else {
        out.segments.push_back(*holding);
    }
    if (last + 1 < s.map.size()) {
        out.segments.push_back(s.map[last + 1]);
    }
    if (out.segments.size() > 256) {
        out.segments.resize(256);
    }
}

protocol::CacheBreakEvent event_of(const Side& old_s, const Side& new_s, std::optional<std::int64_t> prompt_end) {
    std::int64_t b = 0;
    while (b < std::ssize(old_s.tokens) && b < std::ssize(new_s.tokens) &&
           old_s.tokens[static_cast<std::size_t>(b)] == new_s.tokens[static_cast<std::size_t>(b)]) {
        ++b;
    }
    REQUIRE(b < std::ssize(old_s.tokens));
    REQUIRE(b < std::ssize(new_s.tokens));
    protocol::CacheBreakEvent e;
    e.id = "r1";
    e.kind = "break";
    e.entry = "e1";
    e.reference = "e1";
    e.offset = e.matched_tokens = e.cached_tokens = b;
    e.dropped_tokens = std::ssize(old_s.tokens) - b;
    e.before = decoded(old_s.tokens, b - 100, b);
    fill(e.new_side, new_s, b);
    if (prompt_end && b >= *prompt_end) {
        const auto end = std::ssize(old_s.tokens);
        protocol::SegmentAt generated{std::ssize(old_s.map), *prompt_end, end};
        generated.kind = "generated";
        e.old_side.tokens = end;
        e.old_side.after = decoded(old_s.tokens, b, b + 200);
        e.old_side.segment = generated;
        e.old_side.segments = {generated};
        e.old_side.token_offset = b - *prompt_end;
        e.old_side.char_offset = code_points(decoded(old_s.tokens, *prompt_end, b));
        e.generated_span = protocol::Span{*prompt_end, end};
    } else {
        fill(e.old_side, old_s, b);
    }
    return e;
}

}  // namespace

protocol::CacheBreakEvent break_event(
    const Rendered& old_r, const Rendered& new_r, const std::vector<std::string>& merges) {
    return event_of(side_of(old_r, merges), side_of(new_r, merges), std::nullopt);
}

protocol::CacheBreakEvent break_event_generated(
    const Rendered& old_prompt, std::string_view completion, const Rendered& new_r) {
    Side old_s = side_of(old_prompt);
    const auto prompt_end = std::ssize(old_s.tokens);
    append(old_s.tokens, split(std::string(completion)));
    return event_of(old_s, side_of(new_r), prompt_end);
}

}  // namespace ttiom::test::chat
