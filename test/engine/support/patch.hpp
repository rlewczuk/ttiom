// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

// A unified diff applier written from the format (GNU diff's `diff -u` output, no "\ No newline" lines), for the
// dump tests: it checks each hunk's header counts, context and removed lines against the old text.
namespace ttiom::test::engine {

inline std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

inline std::vector<std::string> text_lines(std::string_view text) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (at < text.size()) {
        const std::size_t nl = text.find('\n', at);
        const std::size_t end = nl == std::string_view::npos ? text.size() : nl;
        out.emplace_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

struct Hunk {
    long old_start = 0, old_count = 0, new_start = 0, new_count = 0;
    std::vector<std::string> body;  // with their ' ', '-', '+' prefix
};

struct ParsedDiff {
    std::string old_name, new_name;
    std::vector<Hunk> hunks;
};

// "-a,b" or "-a" (count 1) after the sign.
inline bool parse_range(std::string_view s, long& start, long& count) {
    const std::size_t comma = s.find(',');
    start = std::strtol(std::string(s.substr(0, comma)).c_str(), nullptr, 10);
    count = comma == std::string_view::npos ? 1 : std::strtol(std::string(s.substr(comma + 1)).c_str(), nullptr, 10);
    return true;
}

inline std::optional<ParsedDiff> parse_diff(std::string_view diff) {
    const std::vector<std::string> lines = text_lines(diff);
    if (lines.size() < 2 || lines[0].rfind("--- ", 0) != 0 || lines[1].rfind("+++ ", 0) != 0) {
        return std::nullopt;
    }
    ParsedDiff out{lines[0].substr(4), lines[1].substr(4), {}};
    for (std::size_t i = 2; i < lines.size(); ++i) {
        const std::string& l = lines[i];
        if (l.rfind("@@ -", 0) == 0) {
            const std::size_t plus = l.find(" +"), end = l.find(" @@", plus);
            if (plus == std::string::npos || end == std::string::npos || end + 3 != l.size()) {
                return std::nullopt;
            }
            Hunk h;
            parse_range(std::string_view(l).substr(4, plus - 4), h.old_start, h.old_count);
            parse_range(std::string_view(l).substr(plus + 2, end - plus - 2), h.new_start, h.new_count);
            out.hunks.push_back(std::move(h));
        } else if (!out.hunks.empty() && !l.empty() && (l[0] == ' ' || l[0] == '-' || l[0] == '+')) {
            out.hunks.back().body.push_back(l);
        } else {
            return std::nullopt;
        }
    }
    return out;
}

// The new text, or nullopt when the diff does not apply to `old_text` exactly.
inline std::optional<std::string> apply_diff(std::string_view old_text, std::string_view diff) {
    const std::optional<ParsedDiff> parsed = parse_diff(diff);
    if (!parsed) {
        return std::nullopt;
    }
    const std::vector<std::string> old_lines = text_lines(old_text);
    std::vector<std::string> out;
    std::size_t at = 0;  // the next old line, 0-based
    long shift = 0;      // new line numbers minus old ones so far
    for (const Hunk& h : parsed->hunks) {
        // A count of 0 names the line before the hunk.
        const long first = h.old_count == 0 ? h.old_start : h.old_start - 1;
        if (first < static_cast<long>(at) || first > static_cast<long>(old_lines.size())) {
            return std::nullopt;
        }
        const long new_first = h.new_count == 0 ? h.new_start : h.new_start - 1;
        if (new_first != first + shift) {
            return std::nullopt;
        }
        while (at < static_cast<std::size_t>(first)) {
            out.push_back(old_lines[at++]);
        }
        long olds = 0, news = 0;
        for (const std::string& l : h.body) {
            const std::string text = l.substr(1);
            if (l[0] == '+') {
                out.push_back(text);
                ++news;
                continue;
            }
            if (at >= old_lines.size() || old_lines[at] != text) {
                return std::nullopt;
            }
            ++at;
            ++olds;
            if (l[0] == ' ') {
                out.push_back(text);
                ++news;
            }
        }
        if (olds != h.old_count || news != h.new_count) {
            return std::nullopt;
        }
        shift += news - olds;
    }
    while (at < old_lines.size()) {
        out.push_back(old_lines[at++]);
    }
    std::string text;
    for (const std::string& l : out) {
        text += l + "\n";
    }
    return text;
}

}  // namespace ttiom::test::engine
