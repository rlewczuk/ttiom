// SPDX-License-Identifier: MIT
//
// From llama.cpp src/unicode.h at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors. Changed: namespace ttiom::tokenizer_detail; string_view arguments;
// the flags constructor sets each field on every host (its big-endian branch);
// NFD/NFC, the case maps, unicode_cpt_is_han, unicode_cpts_from_utf8 and
// unicode_utf8_to_byte removed (the flags is_lowercase, is_uppercase and is_nfd
// are never set); unicode_regex_split returns byte lengths and knows only
// JoyAI's pre-tokenizer (split_joyai, new); unicode_byte_encode added. See
// THIRD_PARTY_NOTICES.md.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom::tokenizer_detail {

// NOLINTBEGIN: copied from llama.cpp

// TODO: reimplement this structure in endian-independent way
struct unicode_cpt_flags {
    enum {
        UNDEFINED = 0x0001,
        NUMBER = 0x0002,       // regex: \p{N}
        LETTER = 0x0004,       // regex: \p{L}
        SEPARATOR = 0x0008,    // regex: \p{Z}
        ACCENT_MARK = 0x0010,  // regex: \p{M}
        PUNCTUATION = 0x0020,  // regex: \p{P}
        SYMBOL = 0x0040,       // regex: \p{S}
        CONTROL = 0x0080,      // regex: \p{C}
        MASK_CATEGORIES = 0x00FF,
        WHITESPACE = 0x0100,
        LOWERCASE = 0x0200,
        UPPERCASE = 0x0400,
        NFD = 0x0800,
    };

    // codepoint type
    uint16_t is_undefined : 1;
    uint16_t is_number : 1;       // regex: \p{N}
    uint16_t is_letter : 1;       // regex: \p{L}
    uint16_t is_separator : 1;    // regex: \p{Z}
    uint16_t is_accent_mark : 1;  // regex: \p{M}
    uint16_t is_punctuation : 1;  // regex: \p{P}
    uint16_t is_symbol : 1;       // regex: \p{S}
    uint16_t is_control : 1;      // regex: \p{C}
    // helper flags
    uint16_t is_whitespace : 1;  // regex: \s
    uint16_t is_lowercase : 1;
    uint16_t is_uppercase : 1;
    uint16_t is_nfd : 1;

    // decode from uint16
    inline unicode_cpt_flags(const uint16_t flags = 0) {
        is_undefined = (flags & UNDEFINED) ? 1 : 0;
        is_number = (flags & NUMBER) ? 1 : 0;
        is_letter = (flags & LETTER) ? 1 : 0;
        is_separator = (flags & SEPARATOR) ? 1 : 0;
        is_accent_mark = (flags & ACCENT_MARK) ? 1 : 0;
        is_punctuation = (flags & PUNCTUATION) ? 1 : 0;
        is_symbol = (flags & SYMBOL) ? 1 : 0;
        is_control = (flags & CONTROL) ? 1 : 0;
        is_whitespace = (flags & WHITESPACE) ? 1 : 0;
        is_lowercase = (flags & LOWERCASE) ? 1 : 0;
        is_uppercase = (flags & UPPERCASE) ? 1 : 0;
        is_nfd = (flags & NFD) ? 1 : 0;
    }

    inline uint16_t as_uint() const {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        return *reinterpret_cast<const uint16_t*>(this);
#elif __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        uint16_t result = is_undefined * UNDEFINED + is_number * NUMBER + is_letter * LETTER +
                          is_separator * SEPARATOR + is_accent_mark * ACCENT_MARK + is_punctuation * PUNCTUATION +
                          is_symbol * SYMBOL + is_control * CONTROL + is_whitespace * WHITESPACE +
                          is_lowercase * LOWERCASE + is_uppercase * UPPERCASE + is_nfd * NFD;

        return result;
#else
#error Unexpected or undefined __BYTE_ORDER__
#endif
    }

    inline uint16_t category_flag() const { return this->as_uint() & MASK_CATEGORIES; }
};

size_t unicode_len_utf8(char src);

std::string unicode_cpt_to_utf8(uint32_t cpt);
// Strict: throws std::invalid_argument on an invalid, truncated, overlong or
// surrogate sequence and on values past U+10FFFF.
uint32_t unicode_cpt_from_utf8(std::string_view utf8, size_t& offset);

unicode_cpt_flags unicode_cpt_flags_from_cpt(uint32_t cpt);

std::string unicode_byte_to_utf8(uint8_t byte);
uint8_t unicode_cpt_to_byte(uint32_t cpt);  // throws std::out_of_range for a non-byte codepoint

// NOLINTEND

// GPT-2's byte-to-unicode mapping of every byte of `text`, appended to `out`.
void unicode_byte_encode(std::string_view text, std::string& out);

// llama.cpp's regex list for the JoyAI pre-tokenizer (tokenizer.ggml.pre "joyai-llm").
const std::vector<std::string>& joyai_regex_exprs();

// The pre-tokenizer: the UTF-8 byte lengths of the consecutive pieces of
// `text`. Knows only the regex list of llama.cpp's JoyAI pre-tokenizer and
// throws std::invalid_argument for any other. Throws std::invalid_argument on
// invalid UTF-8.
std::vector<size_t> unicode_regex_split(std::string_view text, const std::vector<std::string>& regex_exprs);

// JoyAI's (DeepSeek-V4.1's) pre-tokenizer, HF's three Isolated Splits
//   \p{N}{1,3}
//   [一-龥぀-ゟ゠-ヿ]+
//   [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
//       ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// applied in order, each within the pieces of the one before, with the classes
// as Oniguruma means them. Returns the UTF-8 byte lengths of the pieces.
std::vector<size_t> split_joyai(std::string_view text);

// ttiom::join_start's: the byte offset of split_joyai's last piece, or of the
// first of the whitespace-only pieces that end the text.
size_t joyai_join_start(std::string_view text);

}  // namespace ttiom::tokenizer_detail
