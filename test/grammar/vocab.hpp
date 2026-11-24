// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/grammar/grammar.hpp"

// Test vocabularies of ttiom_grammar, for its tests and the grammar builders'.
namespace ttiom::test::grammar {

using ttiom::grammar::Token;

inline constexpr std::string_view eos_text = "<｜end▁of▁sentence｜>";

// The ByteCodec-shaped vocabulary, written from include/ttiom/engine/codec.hpp's layout comment: ids 0-2 and
// 259-265 special, 3 + b the byte b; EOS 1.
inline std::vector<Token> byte_tokens() {
    std::vector<Token> t;
    for (const char* s : {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"}) {
        t.push_back({s, true});
    }
    for (int b = 0; b < 256; ++b) {
        t.push_back({std::string(1, static_cast<char>(b)), false});
    }
    for (const char* s :
         {"<｜User｜>",
          "<｜Assistant｜>",
          "<｜System｜>",
          "<｜latest_reminder｜>",
          "<think>",
          "</think>",
          "｜DSML｜"}) {
        t.push_back({s, true});
    }
    return t;
}
inline constexpr std::int32_t byte_eos = 1;

// A small hand vocabulary: every single byte (ids 0-255, id = byte), fused tokens as the real vocabulary has them
// (`.\n\n`, `\n\n`, `</`, `>\n`, ` calls`), a token ending in half a character (`a` + the first two bytes of 中),
// two ids with the same bytes, an empty plain token, and the specials </think>, ｜DSML｜, <｜User｜> (named by no
// test grammar) and EOS.
inline std::vector<Token> hand_tokens() {
    std::vector<Token> t;
    t.reserve(256);
    for (int b = 0; b < 256; ++b) {
        t.push_back({std::string(1, static_cast<char>(b)), false});
    }
    for (const char* s : {"Done", "Do",  "ne",  "ne",  ".\n\n", "\n\n", "</", ">\n", " calls", "a\xE4\xB8",
                          "中",   "{\"", "\":", " \"", "\"}",   "true", "12", "\\n", ", ",     "ab"}) {
        t.push_back({s, false});
    }
    t.push_back({"", false});
    for (std::string_view s :
         {std::string_view("</think>"), std::string_view("｜DSML｜"), std::string_view("<｜User｜>"), eos_text}) {
        t.push_back({std::string(s), true});
    }
    return t;
}
inline constexpr std::int32_t hand_eos = 280;

inline std::int32_t id_of(const std::vector<Token>& tokens, std::string_view bytes, bool special = false) {
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].bytes == bytes && tokens[i].special == special) {
            return static_cast<std::int32_t>(i);
        }
    }
    throw std::invalid_argument("no such test token");
}

// A piece of a test output: plain bytes, or a special token's text.
struct Piece {
    std::string text;
    bool special = false;
};

// Ids for pieces: the plain bytes split greedily by longest match on the plain tokens.
inline std::vector<std::int32_t> encode(const std::vector<Token>& tokens, const std::vector<Piece>& pieces) {
    std::vector<std::int32_t> ids;
    for (const Piece& p : pieces) {
        if (p.special) {
            ids.push_back(id_of(tokens, p.text, true));
            continue;
        }
        std::size_t at = 0;
        while (at < p.text.size()) {
            std::int32_t best = -1;
            std::size_t len = 0;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                const std::string& b = tokens[i].bytes;
                if (!tokens[i].special && b.size() > len && p.text.compare(at, b.size(), b) == 0) {
                    best = static_cast<std::int32_t>(i);
                    len = b.size();
                }
            }
            if (best < 0) {
                throw std::invalid_argument("text not encodable");
            }
            ids.push_back(best);
            at += len;
        }
    }
    return ids;
}

}  // namespace ttiom::test::grammar
