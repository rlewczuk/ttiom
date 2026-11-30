// SPDX-License-Identifier: MIT
//
// From llama.cpp src/unicode.cpp at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors. Changed: namespace ttiom::tokenizer_detail and string_view
// arguments; unicode_cpt_from_utf8 also rejects surrogates; the flags table no
// longer sets the case and NFD flags; unicode_cpt_to_byte_map has a fixed size. Removed: every custom splitter, the
// <regex> fallback (std regex and wregex) of unicode_regex_split, the UTF-16 helpers,
// NFD/NFC, unicode_tolower, unicode_cpt_is_han, unicode_cpts_from_utf8 and
// unicode_utf8_to_byte. New: split_joyai (in the style of
// unicode_regex_split_custom_qwen35), unicode_byte_encode, and a
// unicode_regex_split that dispatches to split_joyai only. See
// THIRD_PARTY_NOTICES.md.

#include "tokenizer/unicode.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tokenizer/unicode-data.h"

namespace ttiom::tokenizer_detail {

// NOLINTBEGIN: copied from llama.cpp

size_t unicode_len_utf8(char src) {
    const size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    uint8_t highbits = static_cast<uint8_t>(src) >> 4;
    return lookup[highbits];
}

uint32_t unicode_cpt_from_utf8(std::string_view utf8, size_t& offset) {
    assert(offset < utf8.size());
    if (!(utf8[offset + 0] & 0x80)) {
        auto result = utf8[offset + 0];
        offset += 1;
        return result;
    }
    if (!(utf8[offset + 0] & 0x40)) {
        throw std::invalid_argument("invalid character");
    }
    if (!(utf8[offset + 0] & 0x20)) {
        if (offset + 1 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x1f) << 6) | (utf8[offset + 1] & 0x3f);
        if (result < 0x80) {
            throw std::invalid_argument("invalid character");
        }
        offset += 2;
        return result;
    }
    if (!(utf8[offset + 0] & 0x10)) {
        if (offset + 2 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80) || !((utf8[offset + 2] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x0f) << 12) | ((utf8[offset + 1] & 0x3f) << 6) | (utf8[offset + 2] & 0x3f);
        if (result < 0x800 || (0xd800 <= result && result <= 0xdfff)) {
            throw std::invalid_argument("invalid character");
        }
        offset += 3;
        return result;
    }
    if (!(utf8[offset + 0] & 0x08)) {
        if (offset + 3 >= utf8.size() || !((utf8[offset + 1] & 0xc0) == 0x80) || !((utf8[offset + 2] & 0xc0) == 0x80) ||
            !((utf8[offset + 3] & 0xc0) == 0x80)) {
            throw std::invalid_argument("invalid character");
        }
        auto result = ((utf8[offset + 0] & 0x07) << 18) | ((utf8[offset + 1] & 0x3f) << 12) |
                      ((utf8[offset + 2] & 0x3f) << 6) | (utf8[offset + 3] & 0x3f);
        if (result < 0x10000 || result > 0x10ffff) {
            throw std::invalid_argument("invalid character");
        }
        offset += 4;
        return result;
    }
    throw std::invalid_argument("failed to convert utf8 to codepoint");
}

static std::vector<unicode_cpt_flags> unicode_cpt_flags_array() {
    std::vector<unicode_cpt_flags> cpt_flags(MAX_CODEPOINTS, unicode_cpt_flags::UNDEFINED);

    assert(unicode_ranges_flags.begin()[0].first == 0);
    assert(unicode_ranges_flags.begin()[unicode_ranges_flags.size() - 1].first == MAX_CODEPOINTS);
    for (size_t i = 1; i < unicode_ranges_flags.size(); ++i) {
        const auto range_ini = unicode_ranges_flags.begin()[i - 1];  // codepoint_ini, flags
        const auto range_end = unicode_ranges_flags.begin()[i];      // codepoint_end, flags
        for (uint32_t cpt = range_ini.first; cpt < range_end.first; ++cpt) {
            cpt_flags[cpt] = range_ini.second;
        }
    }

    for (auto cpt : unicode_set_whitespace) {
        cpt_flags[cpt].is_whitespace = true;
    }

    return cpt_flags;
}

static std::unordered_map<uint8_t, std::string> unicode_byte_to_utf8_map() {
    std::unordered_map<uint8_t, std::string> map;
    for (int ch = 0x21; ch <= 0x7E; ++ch) {  // u'!' to u'~'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xA1; ch <= 0xAC; ++ch) {  // u'¡' to u'¬'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    for (int ch = 0xAE; ch <= 0xFF; ++ch) {  // u'®' to u'ÿ'
        assert(0 <= ch && ch < 256);
        map[ch] = unicode_cpt_to_utf8(ch);
    }
    auto n = 0;
    for (int ch = 0; ch < 256; ++ch) {
        if (map.try_emplace(ch, unicode_cpt_to_utf8(256 + n)).second) {
            ++n;
        }
    }
    return map;
}

static std::vector<int> unicode_cpt_to_byte_map() {
    std::vector<int> map(0x200, -1);  // GPT-2's map uses codepoints below U+0144
    for (int ch = 0; ch < 256; ++ch) {
        size_t offset = 0;
        const uint32_t cpt = unicode_cpt_from_utf8(unicode_byte_to_utf8(ch), offset);
        map.at(cpt) = ch;
    }
    return map;
}

std::string unicode_cpt_to_utf8(uint32_t cpt) {
    std::string result;

    if (/* 0x00 <= cpt && */ cpt <= 0x7f) {
        result.push_back(cpt);
        return result;
    }
    if (0x80 <= cpt && cpt <= 0x7ff) {
        result.push_back(0xc0 | ((cpt >> 6) & 0x1f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x800 <= cpt && cpt <= 0xffff) {
        result.push_back(0xe0 | ((cpt >> 12) & 0x0f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }
    if (0x10000 <= cpt && cpt <= 0x10ffff) {
        result.push_back(0xf0 | ((cpt >> 18) & 0x07));
        result.push_back(0x80 | ((cpt >> 12) & 0x3f));
        result.push_back(0x80 | ((cpt >> 6) & 0x3f));
        result.push_back(0x80 | (cpt & 0x3f));
        return result;
    }

    throw std::invalid_argument("invalid codepoint");
}

unicode_cpt_flags unicode_cpt_flags_from_cpt(const uint32_t cpt) {
    static const unicode_cpt_flags undef(unicode_cpt_flags::UNDEFINED);
    static const auto cpt_flags = unicode_cpt_flags_array();
    return cpt < cpt_flags.size() ? cpt_flags[cpt] : undef;
}

std::string unicode_byte_to_utf8(uint8_t byte) {
    static std::unordered_map<uint8_t, std::string> map = unicode_byte_to_utf8_map();
    return map.at(byte);
}

uint8_t unicode_cpt_to_byte(uint32_t cpt) {
    static const std::vector<int> map = unicode_cpt_to_byte_map();
    if (cpt >= map.size() || map[cpt] < 0) {
        throw std::out_of_range("unicode_cpt_to_byte: not a byte token code point");
    }
    return map[cpt];
}

// NOLINTEND

void unicode_byte_encode(std::string_view text, std::string& out) {
    static const auto table = [] {
        std::array<std::string, 256> t;
        for (std::size_t b = 0; b < t.size(); ++b) {
            t[b] = unicode_byte_to_utf8(static_cast<uint8_t>(b));
        }
        return t;
    }();
    for (const char c : text) {
        out += table[static_cast<uint8_t>(c)];
    }
}

namespace {

// What the JoyAI patterns ask of a codepoint, with Oniguruma's (HF's) answers.
enum JoyaiClass : uint8_t {
    NUMBER = 1 << 0,        // \p{N}
    CJK = 1 << 1,           // [一-龥぀-ゟ゠-ヿ]
    LETTER_MARK = 1 << 2,   // [\p{L}\p{M}]
    LETTER = 1 << 3,        // \p{L}
    PUNCT_SYMBOL = 1 << 4,  // [\p{P}\p{S}]
    SPACE = 1 << 5,         // \s
    CR_LF = 1 << 6,         // [\r\n]
    ASCII_PUNCT = 1 << 7,   // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]
};

// Where Oniguruma's classes differ from llama.cpp's tables, HF wins: these
// ranges replace the tables' flags (generated; mostly Unicode 16.0 additions).
struct ClassOverride {
    uint32_t first;
    uint32_t last;
    uint16_t flags;  // unicode_cpt_flags bits
};
constexpr ClassOverride class_overrides[] = {
#include "tokenizer/unicode-overrides.inc"
};

uint8_t joyai_class(const unicode_cpt_flags& flags) {
    uint8_t c = 0;
    c |= flags.is_number ? NUMBER : 0;
    c |= flags.is_letter ? LETTER | LETTER_MARK : 0;
    c |= flags.is_accent_mark ? LETTER_MARK : 0;
    c |= (flags.is_punctuation || flags.is_symbol) ? PUNCT_SYMBOL : 0;
    c |= flags.is_whitespace ? SPACE : 0;
    return c;
}

std::vector<uint8_t> joyai_class_table() {
    std::vector<uint8_t> table(MAX_CODEPOINTS);
    for (uint32_t cpt = 0; cpt < MAX_CODEPOINTS; ++cpt) {
        table[cpt] = joyai_class(unicode_cpt_flags_from_cpt(cpt));
    }
    for (const auto& o : class_overrides) {
        for (uint32_t cpt = o.first; cpt <= o.last; ++cpt) {
            table[cpt] = joyai_class(unicode_cpt_flags(o.flags));
        }
    }
    for (uint32_t cpt = 0x4E00; cpt <= 0x9FA5; ++cpt) {
        table[cpt] |= CJK;
    }
    for (uint32_t cpt = 0x3040; cpt <= 0x30FF; ++cpt) {
        table[cpt] |= CJK;
    }
    table['\r'] |= CR_LF;
    table['\n'] |= CR_LF;
    for (const char ch : std::string_view("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")) {
        table[static_cast<uint8_t>(ch)] |= ASCII_PUNCT;
    }
    return table;
}

bool is_ascii_letter(uint32_t cpt) { return (cpt | 0x20) >= 'a' && (cpt | 0x20) <= 'z'; }

// One Isolated Split: each piece of `pieces` (codepoint lengths) is cut at the
// matches of `match(pos, end)`, which returns the end of the match starting at
// pos or pos when none does. Matches and the gaps between them stay whole.
template <class Match>
std::vector<size_t> split_isolated(const std::vector<size_t>& pieces, Match match) {
    std::vector<size_t> out;
    out.reserve(pieces.size());
    size_t start = 0;
    for (const size_t length : pieces) {
        const size_t end = start + length;
        size_t gap = start;
        size_t pos = start;
        while (pos < end) {
            const size_t match_end = match(pos, end);
            if (match_end == pos) {
                ++pos;
                continue;
            }
            if (gap < pos) {
                out.push_back(pos - gap);
            }
            out.push_back(match_end - pos);
            pos = gap = match_end;
        }
        if (gap < end) {
            out.push_back(end - gap);
        }
        start = end;
    }
    return out;
}

}  // namespace

std::vector<size_t> split_joyai(std::string_view text) {
    static const std::vector<uint8_t> classes = joyai_class_table();

    std::vector<uint32_t> cpts;
    std::vector<size_t> starts;  // byte offset of each codepoint, then text.size()
    cpts.reserve(text.size());
    starts.reserve(text.size() + 1);
    for (size_t offset = 0; offset < text.size();) {
        starts.push_back(offset);
        cpts.push_back(unicode_cpt_from_utf8(text, offset));
    }
    starts.push_back(text.size());
    if (cpts.empty()) {
        return {};
    }

    // The class of codepoint i of the piece ending at end; none past the end, as
    // each Split sees only its piece.
    auto cls = [&](size_t i, size_t end) -> uint8_t { return i < end ? classes[cpts[i]] : 0; };

    // \p{N}{1,3}
    auto pieces = split_isolated({cpts.size()}, [&](size_t pos, size_t end) {
        size_t i = pos;
        while (i < end && i - pos < 3 && (cls(i, end) & NUMBER)) {
            ++i;
        }
        return i;
    });

    // [一-龥぀-ゟ゠-ヿ]+
    pieces = split_isolated(pieces, [&](size_t pos, size_t end) {
        size_t i = pos;
        while (cls(i, end) & CJK) {
            ++i;
        }
        return i;
    });

    pieces = split_isolated(pieces, [&](size_t pos, size_t end) {
        auto c = [&](size_t i) { return cls(i, end); };
        const uint8_t first = c(pos);

        // [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        if ((first & ASCII_PUNCT) && pos + 1 < end && is_ascii_letter(cpts[pos + 1])) {
            size_t i = pos + 1;
            while (i < end && is_ascii_letter(cpts[i])) {
                ++i;
            }
            return i;
        }

        // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+: a mark as the optional first
        // codepoint ends at the same place as one taken by the run.
        if ((c(pos + 1) & LETTER_MARK) && !(first & (CR_LF | LETTER | PUNCT_SYMBOL))) {
            size_t i = pos + 1;
            while (c(i) & LETTER_MARK) {
                ++i;
            }
            return i;
        }
        if (first & LETTER_MARK) {
            size_t i = pos;
            while (c(i) & LETTER_MARK) {
                ++i;
            }
            return i;
        }

        //  ?[\p{P}\p{S}]+[\r\n]*
        size_t i = pos + ((cpts[pos] == ' ' && (c(pos + 1) & PUNCT_SYMBOL)) ? 1 : 0);
        if (c(i) & PUNCT_SYMBOL) {
            while (c(i) & PUNCT_SYMBOL) {
                ++i;
            }
            while (c(i) & CR_LF) {
                ++i;
            }
            return i;
        }

        if (!(first & SPACE)) {
            return pos;
        }
        size_t run_end = pos;
        size_t last_cr_lf_end = 0;
        while (c(run_end) & SPACE) {
            if (c(run_end) & CR_LF) {
                last_cr_lf_end = run_end + 1;
            }
            ++run_end;
        }
        // \s*[\r\n]+: \s* backtracks to the last \r or \n of the run.
        if (last_cr_lf_end > 0) {
            return last_cr_lf_end;
        }
        // \s+(?!\S): the whole run at the piece end, else all but its last
        // codepoint; \s+ takes a single space before a non-space.
        if (run_end == end || run_end - pos == 1) {
            return run_end;
        }
        return run_end - 1;
    });

    std::vector<size_t> bytes;
    bytes.reserve(pieces.size());
    size_t start = 0;
    for (const size_t length : pieces) {
        bytes.push_back(starts[start + length] - starts[start]);
        start += length;
    }
    return bytes;
}

size_t joyai_join_start(std::string_view text) {
    static const std::vector<uint8_t> classes = joyai_class_table();
    const std::vector<size_t> pieces = split_joyai(text);
    size_t start = text.size();
    for (auto piece = pieces.rbegin(); piece != pieces.rend(); ++piece) {
        const size_t begin = start - *piece;
        bool space = true;
        for (size_t offset = begin; space && offset < start;) {
            space = (classes[unicode_cpt_from_utf8(text, offset)] & SPACE) != 0;
        }
        if (!space && piece != pieces.rbegin()) {
            break;  // the piece before the trailing whitespace pieces
        }
        start = begin;
        if (!space) {
            break;  // the last piece, not whitespace-only
        }
    }
    return start;
}

const std::vector<std::string>& joyai_regex_exprs() {
    // llama.cpp's list for LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM (src/llama-vocab.cpp).
    static const std::vector<std::string> exprs = {
        "\\p{N}{1,3}",
        "[一-龥぀-ゟ゠-ヿ]+",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| "
        "?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
    };
    return exprs;
}

std::vector<size_t> unicode_regex_split(std::string_view text, const std::vector<std::string>& regex_exprs) {
    if (regex_exprs != joyai_regex_exprs()) {
        throw std::invalid_argument("unicode_regex_split: only the JoyAI pre-tokenizer is supported");
    }
    return split_joyai(text);
}

}  // namespace ttiom::tokenizer_detail
