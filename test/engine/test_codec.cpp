// SPDX-License-Identifier: Apache-2.0

// ByteCodec and TokenizerCodec against 002-ENGINE/ENGINE/SEAM's Spec, with Tokenizer and Tokenizer::Decoder on
// TOKENIZER's tiny vocabulary as the reference.

#include <doctest/doctest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../tokenizer/tiny_gguf.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/tokenizer.hpp"

using ttiom::engine::ByteCodec;
using ttiom::engine::TokenizerCodec;
using Ids = std::vector<std::int32_t>;
using Pieces = std::vector<std::string>;

namespace {

const std::string fffd = "\xEF\xBF\xBD";

// Each push's piece, then flush()'s.
Pieces pieces(const ttiom::engine::Codec& codec, const Ids& ids) {
    const auto d = codec.decoder();
    Pieces out;
    for (const auto id : ids) {
        out.push_back(d->push(id));
    }
    out.push_back(d->flush());
    return out;
}

Pieces reference_pieces(const ttiom::Tokenizer& t, const Ids& ids) {
    ttiom::Tokenizer::Decoder d(t);
    Pieces out;
    for (const auto id : ids) {
        out.push_back(d.push(id));
    }
    out.push_back(d.flush());
    return out;
}

// ByteCodec's ids for the bytes of `s`.
Ids byte_ids(std::string_view s) {
    Ids ids;
    for (const char c : s) {
        ids.push_back(3 + static_cast<unsigned char>(c));
    }
    return ids;
}

// The tiny vocabulary's ids for the same bytes (its ids 0-255 are the bytes).
Ids tiny_byte_ids(std::string_view s) {
    Ids ids;
    for (const char c : s) {
        ids.push_back(ttiom::test::tokenizer::tiny::byte(static_cast<unsigned char>(c)));
    }
    return ids;
}

}  // namespace

TEST_SUITE("seam") {
    TEST_CASE("ByteCodec encode: special texts, then bytes at 3 + b") {
        const ByteCodec codec;
        CHECK(codec.encode("a<｜end▁of▁sentence｜>b") == Ids{100, 1, 101});
        CHECK(codec.encode("<｜begin▁of▁sentence｜>") == Ids{0});
        CHECK(codec.encode("<｜▁pad▁｜>x<｜▁pad▁｜>") == Ids{2, 3 + 'x', 2});
        CHECK(codec.encode("é") == Ids{3 + 0xC3, 3 + 0xA9});
        CHECK(codec.encode("<｜end▁of▁sentence") == byte_ids("<｜end▁of▁sentence"));
        CHECK(codec.encode("").empty());
        CHECK_THROWS_AS((void)codec.encode("\xff"), std::invalid_argument);
        CHECK_THROWS_AS((void)codec.encode("a\xC3"), std::invalid_argument);
    }

    TEST_CASE("ByteCodec: the ten special texts, vocabulary 266") {
        const ByteCodec codec;
        CHECK(ByteCodec::vocab == 266);
        const std::vector<std::pair<std::string, std::int32_t>> table = {
            {"<｜begin▁of▁sentence｜>", 0},
            {"<｜end▁of▁sentence｜>", 1},
            {"<｜▁pad▁｜>", 2},
            {"<｜User｜>", 259},
            {"<｜Assistant｜>", 260},
            {"<｜System｜>", 261},
            {"<｜latest_reminder｜>", 262},
            {"<think>", 263},
            {"</think>", 264},
            {"｜DSML｜", 265},
        };
        for (const auto& [text, id] : table) {
            CAPTURE(text);
            CHECK(codec.special(text) == id);
            CHECK(codec.encode(text) == Ids{id});
            CHECK(codec.encode_plain(text) == byte_ids(text));
            CHECK(pieces(codec, {id}) == Pieces{text, ""});
        }
        CHECK_FALSE(codec.special("<｜Foo｜>").has_value());
        CHECK_FALSE(codec.special("a").has_value());
        CHECK_FALSE(codec.special("").has_value());
        for (std::int32_t id = 0; id < ByteCodec::vocab; ++id) {
            CAPTURE(id);
            CHECK(codec.is_special(id) == (id <= 2 || id >= 259));
        }
        CHECK_THROWS_AS((void)codec.is_special(ByteCodec::vocab), std::out_of_range);
        CHECK_THROWS_AS((void)codec.is_special(-1), std::out_of_range);

        CHECK(codec.encode_plain("<｜User｜>").size() == 12);
        CHECK(codec.encode("<｜User｜>") == Ids{259});
        CHECK(codec.encode("a<｜User｜>b</think>") == Ids{100, 259, 101, 264});
        CHECK(codec.encode_plain("a<｜User｜>b") == byte_ids("a<｜User｜>b"));
        CHECK(codec.encode_plain("").empty());
        CHECK_THROWS_AS((void)codec.encode_plain("\xff"), std::invalid_argument);
    }

    TEST_CASE("ByteCodec token_bytes: byte b at 3 + b, the specials' texts") {
        const ByteCodec codec;
        for (int b = 0; b < 256; ++b) {
            CAPTURE(b);
            CHECK(codec.token_bytes(3 + b) == std::string(1, static_cast<char>(b)));
        }
        CHECK(codec.token_bytes(0) == "<｜begin▁of▁sentence｜>");
        CHECK(codec.token_bytes(1) == "<｜end▁of▁sentence｜>");
        CHECK(codec.token_bytes(2) == "<｜▁pad▁｜>");
        const std::vector<std::string> templates = {
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜System｜>",
            "<｜latest_reminder｜>",
            "<think>",
            "</think>",
            "｜DSML｜"};
        for (std::int32_t id = 259; id < 266; ++id) {
            CHECK(codec.token_bytes(id) == templates[static_cast<std::size_t>(id - 259)]);
        }
        CHECK_THROWS_AS((void)codec.token_bytes(-1), std::out_of_range);
        CHECK_THROWS_AS((void)codec.token_bytes(266), std::out_of_range);
    }

    TEST_CASE("ByteCodec decode: complete characters piece by piece") {
        const ByteCodec codec;
        const std::string text = "aé€😀";
        const auto got = pieces(codec, byte_ids(text));
        // a | C3 A9 | E2 82 AC | F0 9F 98 80, then flush.
        const Pieces expected = {"a", "", "é", "", "", "€", "", "", "", "😀", ""};
        CHECK(got == expected);
        std::string joined;
        for (const auto& p : got) {
            joined += p;
        }
        CHECK(joined == text);
    }

    TEST_CASE("ByteCodec decode: special ids render as their text") {
        const ByteCodec codec;
        CHECK(
            pieces(codec, {0, 1, 2}) == Pieces{"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>", ""});
        // After an incomplete character, as the Tokenizer::Decoder: U+FFFD, then the text.
        CHECK(pieces(codec, {3 + 0xE2, 1}) == Pieces{"", fffd + "<｜end▁of▁sentence｜>", ""});
    }

    TEST_CASE("ByteCodec decode: invalid UTF-8 as Tokenizer::Decoder") {
        const ByteCodec codec;
        CHECK(pieces(codec, byte_ids("\x80")) == Pieces{fffd, ""});
        CHECK(pieces(codec, byte_ids("\xE2\x82\x61")) == Pieces{"", "", fffd + "a", ""});
        CHECK(pieces(codec, byte_ids("\xF0\x9F")) == Pieces{"", "", fffd});

        const ttiom::Tokenizer t = ttiom::test::tokenizer::tiny_vocab().tokenizer();
        for (const std::string bytes :
             {"\xC0\xAF",
              "\x80",
              "\xE2\x82\x61",
              "\xF0\x9F",
              "\xED\xA0\x80",
              "\xF4\x90\x80\x80",
              "\xE0\x80\xAF",
              "a\xC3\xC3\xA9",
              "\xF0\x9F\x98"}) {
            CAPTURE(bytes);
            CHECK(pieces(codec, byte_ids(bytes)) == reference_pieces(t, tiny_byte_ids(bytes)));
        }
    }

    TEST_CASE("ByteCodec decode: an id outside the vocabulary throws std::out_of_range") {
        const ByteCodec codec;
        const auto d = codec.decoder();
        CHECK_THROWS_AS((void)d->push(ByteCodec::vocab), std::out_of_range);
        CHECK_THROWS_AS((void)d->push(-1), std::out_of_range);
        CHECK(d->push(3 + 'a') == "a");
    }

    TEST_CASE("TokenizerCodec on the tiny vocabulary follows Tokenizer and Tokenizer::Decoder") {
        namespace tiny = ttiom::test::tokenizer::tiny;
        const ttiom::Tokenizer reference = ttiom::test::tokenizer::tiny_vocab().tokenizer();
        const TokenizerCodec codec(ttiom::test::tokenizer::tiny_vocab().tokenizer());
        CHECK(codec.tokenizer().vocab_size() == reference.vocab_size());

        CHECK(codec.encode("<think>ab") == reference.encode("<think>ab"));
        CHECK(codec.encode("<think>ab") == Ids{tiny::think, tiny::ab});
        CHECK_THROWS_AS((void)codec.encode("\xff"), std::invalid_argument);

        // "a<think>é" with é split over its two byte tokens, then an incomplete character at the end.
        const Ids ids = {tiny::byte('a'), tiny::think, tiny::byte(0xC3), tiny::byte(0xA9), tiny::byte(0xE2)};
        const auto got = pieces(codec, ids);
        CHECK(got == reference_pieces(reference, ids));
        CHECK(got == Pieces{"a", "<think>", "", "é", "", fffd});

        const auto d = codec.decoder();
        CHECK_THROWS_AS((void)d->push(tiny::size), std::out_of_range);
    }

    TEST_CASE("TokenizerCodec: special, is_special and encode_plain follow the Tokenizer") {
        namespace tiny = ttiom::test::tokenizer::tiny;
        const ttiom::Tokenizer reference = ttiom::test::tokenizer::tiny_vocab().tokenizer();
        const TokenizerCodec codec(ttiom::test::tokenizer::tiny_vocab().tokenizer());
        CHECK(codec.special("<s>") == tiny::bos);         // CONTROL
        CHECK(codec.special("</s>") == tiny::eos);        // CONTROL
        CHECK(codec.special("<think>") == tiny::think);   // USER_DEFINED
        CHECK_FALSE(codec.special("abc").has_value());    // a normal token
        CHECK_FALSE(codec.special("<foo>").has_value());  // no token
        for (std::int32_t id = 0; id < tiny::size; ++id) {
            CAPTURE(id);
            CHECK(codec.is_special(id) == reference.is_added(id));
        }
        CHECK_THROWS_AS((void)codec.is_special(tiny::size), std::out_of_range);
        for (const char* text : {"abc<think> the</s>", "<s>ab", ""}) {
            CAPTURE(text);
            CHECK(codec.encode_plain(text) == reference.encode_plain(text));
        }
        CHECK_THROWS_AS((void)codec.encode_plain("\xff"), std::invalid_argument);
        for (std::int32_t id = 0; id < tiny::size; ++id) {
            CAPTURE(id);
            CHECK(codec.token_bytes(id) == reference.token_bytes(id));
        }
        CHECK_THROWS_AS((void)codec.token_bytes(tiny::size), std::out_of_range);
    }
}
