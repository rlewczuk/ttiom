// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

#include "tokenizer/unicode.h"

namespace ttiom::tokenizer_detail {

// Decodes the UTF-8 in `in` into `out` as Rust's String::from_utf8_lossy (which
// HF uses) does: one U+FFFD per maximal ill-formed subpart (Unicode § 3.9). Unless
// `final`, stops before a trailing sequence that is still incomplete. Returns the
// bytes consumed.
inline std::size_t append_lossy_utf8(std::string_view in, std::string& out, bool final) {
    static constexpr std::string_view replacement = "\xEF\xBF\xBD";
    std::size_t i = 0;
    while (i < in.size()) {
        const auto b0 = static_cast<unsigned char>(in[i]);
        if (b0 < 0x80) {
            out += static_cast<char>(b0);
            ++i;
            continue;
        }
        // The length of the sequence b0 starts, and the range of its second byte.
        std::size_t length = 0;
        unsigned char lo = 0x80;
        unsigned char hi = 0xBF;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            length = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            length = 3;
            lo = b0 == 0xE0 ? 0xA0 : 0x80;
            hi = b0 == 0xED ? 0x9F : 0xBF;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            length = 4;
            lo = b0 == 0xF0 ? 0x90 : 0x80;
            hi = b0 == 0xF4 ? 0x8F : 0xBF;
        }
        std::size_t n = 1;  // bytes of the sequence seen to be well formed so far
        while (length > 0 && n < length && i + n < in.size()) {
            const auto b = static_cast<unsigned char>(in[i + n]);
            if (n == 1 ? (b < lo || b > hi) : (b < 0x80 || b > 0xBF)) {
                break;
            }
            ++n;
        }
        if (n == length) {
            out.append(in.substr(i, n));
        } else if (length > 0 && i + n == in.size() && !final) {
            break;  // may still complete
        } else {
            out += replacement;
        }
        i += n;
    }
    return i;
}

// Throws std::invalid_argument("<caller>: invalid UTF-8 at byte <offset>") at the
// first sequence unicode_cpt_from_utf8 rejects.
inline void check_utf8(std::string_view text, const char* caller) {
    for (std::size_t offset = 0; offset < text.size();) {
        const std::size_t at = offset;
        try {
            unicode_cpt_from_utf8(text, offset);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument(std::string(caller) + ": invalid UTF-8 at byte " + std::to_string(at));
        }
    }
}

}  // namespace ttiom::tokenizer_detail
