// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar::detail {

inline constexpr std::uint32_t max_code_point = 0x10FFFF;
inline constexpr std::uint32_t surrogate_lo = 0xD800;
inline constexpr std::uint32_t surrogate_hi = 0xDFFF;

// The code points `p` can still complete to; false when none is valid (overlong, surrogate, past U+10FFFF).
// Exact as an interval: a surrogate block can only be cut from its end (lead ED), never from its middle.
inline bool narrow(Pending& p, std::uint32_t min_cp, std::uint32_t max_cp) {
    const std::uint32_t shift = 6u * p.remaining;
    std::uint32_t lo = p.value << shift;
    std::uint32_t hi = lo | ((1u << shift) - 1);
    lo = lo < min_cp ? min_cp : lo;
    hi = hi > max_cp ? max_cp : hi;
    if (hi >= surrogate_lo && hi <= surrogate_hi) {
        hi = surrogate_lo - 1;
    }
    if (lo >= surrogate_lo && lo <= surrogate_hi) {
        lo = surrogate_hi + 1;
    }
    if (lo > hi) {
        return false;
    }
    p.lo = lo;
    p.hi = hi;
    return true;
}

// The minimum code point of a character of `remaining + 1` bytes after its lead, i.e. by its total length.
inline std::uint32_t min_of_length(int length) { return length == 2 ? 0x80 : length == 3 ? 0x800 : 0x10000; }
inline std::uint32_t max_of_length(int length) { return length == 2 ? 0x7FF : length == 3 ? 0xFFFF : max_code_point; }

// One byte into the pending state. Returns the completed code point, or nullopt with `p` still pending; `ok` is
// false on invalid UTF-8 (then `p` is unspecified).
struct ByteResult {
    bool ok = false;
    std::optional<std::uint32_t> cp;
};

inline ByteResult step_utf8(Pending& p, std::uint8_t b) {
    if (p.remaining == 0) {
        if (b < 0x80) {
            return {true, b};
        }
        int length = 0;
        if ((b & 0xE0) == 0xC0) {
            length = 2;
            p.value = b & 0x1F;
        } else if ((b & 0xF0) == 0xE0) {
            length = 3;
            p.value = b & 0x0F;
        } else if ((b & 0xF8) == 0xF0) {
            length = 4;
            p.value = b & 0x07;
        } else {
            return {};
        }
        p.remaining = static_cast<std::uint8_t>(length - 1);
        // The length is kept implicit in lo/hi: the narrowed interval stays within the length's range.
        if (!narrow(p, min_of_length(length), max_of_length(length))) {
            return {};
        }
        return {true, std::nullopt};
    }
    if ((b & 0xC0) != 0x80) {
        return {};
    }
    const std::uint32_t lo = p.lo, hi = p.hi;
    p.value = (p.value << 6) | (b & 0x3F);
    --p.remaining;
    if (!narrow(p, lo, hi)) {
        return {};
    }
    if (p.remaining == 0) {
        const std::uint32_t cp = p.value;
        p = {};
        return {true, cp};
    }
    return {true, std::nullopt};
}

// The class of a pending state for the any-text masks: which bytes may follow. 0 nothing pending; 1 one byte
// left; 2-4 two left (any, A0-BF, 80-9F); 5-7 three left (any, 90-BF, 80-8F).
inline constexpr int pending_classes = 8;

inline int pending_class(const Pending& p) {
    if (p.remaining <= 1) {
        return p.remaining;
    }
    Pending low = p, high = p;
    const bool low_ok = step_utf8(low, 0x80).ok;
    const bool high_ok = step_utf8(high, 0xBF).ok;
    const int base = p.remaining == 2 ? 2 : 5;
    return base + (low_ok ? (high_ok ? 0 : 2) : 1);
}

// A representative pending state of each class.
inline Pending pending_of_class(int c) {
    static constexpr std::uint8_t leads[pending_classes] = {0, 0xC2, 0xE1, 0xE0, 0xED, 0xF1, 0xF0, 0xF4};
    Pending p;
    if (c > 0) {
        // cppcheck-suppress arrayIndexOutOfBoundsCond // c is a class index below pending_classes; class 0 has no lead
        step_utf8(p, leads[c]);
    }
    return p;
}

}  // namespace ttiom::grammar::detail
