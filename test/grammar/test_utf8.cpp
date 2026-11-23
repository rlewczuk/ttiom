// SPDX-License-Identifier: Apache-2.0

// Partial UTF-8 (acceptance 4): on the ByteCodec-shaped vocabulary every multi-byte character spans tokens.

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Matcher;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

namespace {

const Vocabulary& bytes() {
    static const Vocabulary v(tg::byte_tokens(), tg::byte_eos);
    return v;
}

std::int32_t byte_id(std::uint8_t b) { return 3 + b; }
constexpr std::int32_t think_end = 264;  // </think>

// Accepts the bytes of `s` one token each; false at the first refused one.
bool accept_each(Matcher& m, const std::string& s) {
    for (const char c : s) {
        if (!m.accept(byte_id(static_cast<std::uint8_t>(c)))) {
            return false;
        }
    }
    return true;
}

}  // namespace

TEST_CASE("utf8: a CJK class accepts its characters byte by byte and refuses a byte that leaves it") {
    Matcher m(compile("root ::= [一-鿿]+", bytes()));  // U+4E00-U+9FFF
    CHECK(accept_each(m, "中文"));
    CHECK(m.accepting());
    CHECK(!m.accept(byte_id(0xE3)));   // U+3000-U+3FFF: outside at the lead byte
    REQUIRE(m.accept(byte_id(0xE4)));  // U+4000-U+4FFF: may still complete
    CHECK(!m.accepting());
    const auto after_lead = tg::mask_of(m, bytes());
    CHECK(after_lead == tg::brute_mask(m, bytes()));
    CHECK(!tg::has(after_lead, byte_id(0x80)));  // U+4000-U+403F: no character of the class
    CHECK(tg::has(after_lead, byte_id(0xB8)));   // U+4E00-U+4E3F
    CHECK(tg::has(after_lead, byte_id(0xBF)));
    CHECK(!m.accept(byte_id(0x80)));
    CHECK(!m.accept(byte_id('a')));
    REQUIRE(m.accept(byte_id(0xB8)));
    CHECK(m.accept(byte_id(0xAD)));  // 中
    CHECK(m.accepting());
}

TEST_CASE("utf8: an emoji class, four bytes, refused at the last byte that leaves it") {
    Matcher m(compile("root ::= [\\U0001F600-\\U0001F64F]", bytes()));
    Matcher copy = m;
    CHECK(accept_each(copy, "\xF0\x9F\x98\x80"));  // U+1F600
    CHECK(copy.accepting());
    REQUIRE(accept_each(m, "\xF0\x9F\x99"));  // U+1F640-U+1F67F
    CHECK(tg::mask_of(m, bytes()) == tg::brute_mask(m, bytes()));
    CHECK(m.accept(byte_id(0x8F)) == true);  // U+1F64F
    Matcher n(compile("root ::= [\\U0001F600-\\U0001F64F]", bytes()));
    REQUIRE(accept_each(n, "\xF0\x9F\x99"));
    CHECK(!n.accept(byte_id(0x90)));  // U+1F650
}

TEST_CASE("utf8: invalid UTF-8 is never accepted, even by any text") {
    const auto any = compile("root ::= .*", bytes());
    for (const std::string bad :
         {"\xFF",
          "\xC0\xAF",
          "\xED\xA0\x80",
          "\xF4\x90\x80\x80",
          "\x80",
          "\xF5\x80\x80\x80",
          "\xE0\x80\x80",
          "\xC2\x41"}) {
        CAPTURE(bad);
        Matcher items(any);
        CHECK(!items.accept_bytes(bad));
        Matcher tokens(any);
        CHECK(!accept_each(tokens, bad));
    }
    // After each valid prefix of those, the mask leaves out the byte that makes it invalid.
    Matcher m(any);
    CHECK(!tg::has(tg::mask_of(m, bytes()), byte_id(0xFF)));
    CHECK(!tg::has(tg::mask_of(m, bytes()), byte_id(0xC0)));
    CHECK(!tg::has(tg::mask_of(m, bytes()), byte_id(0x80)));
    REQUIRE(m.accept(byte_id(0xED)));
    auto bits = tg::mask_of(m, bytes());
    CHECK(bits == tg::brute_mask(m, bytes()));
    CHECK(tg::has(bits, byte_id(0x9F)));
    CHECK(!tg::has(bits, byte_id(0xA0)));  // a surrogate
    Matcher f(any);
    REQUIRE(f.accept(byte_id(0xF4)));
    bits = tg::mask_of(f, bytes());
    CHECK(bits == tg::brute_mask(f, bytes()));
    CHECK(tg::has(bits, byte_id(0x8F)));
    CHECK(!tg::has(bits, byte_id(0x90)));     // past U+10FFFF
    REQUIRE(accept_each(f, "\x8F\xBF\xBF"));  // U+10FFFF
    CHECK(f.accepting());
}

TEST_CASE("utf8: no special is accepted or in the mask while a character is pending") {
    for (const std::string text : {"root ::= .* <\"</think>\"> .*", "root ::= [^a]* <\"</think>\"> .*"}) {
        CAPTURE(text);
        Matcher m(compile(text, bytes()));
        CHECK(tg::has(tg::mask_of(m, bytes()), think_end));
        REQUIRE(m.accept(byte_id(0xE4)));
        const auto bits = tg::mask_of(m, bytes());
        CHECK(!tg::has(bits, think_end));
        CHECK(bits == tg::brute_mask(m, bytes()));
        CHECK(!m.accept(think_end));
        REQUIRE(accept_each(m, "\xB8\xAD"));
        CHECK(tg::has(tg::mask_of(m, bytes()), think_end));
        CHECK(m.accept(think_end));
    }
}

TEST_CASE("utf8: on the hand vocabulary, a token ending in half a character where the class can complete it") {
    const auto tokens = tg::hand_tokens();
    const Vocabulary hand(tokens, tg::hand_eos);
    const std::int32_t half = tg::id_of(tokens, "a\xE4\xB8");
    for (const std::string text : {"root ::= \"a\" [中]", "root ::= \"a\" [一-丿]", "root ::= \"a\" .*"}) {
        CAPTURE(text);
        Matcher m(compile(text, hand));
        CHECK(tg::has(tg::mask_of(m, hand), half));
        REQUIRE(m.accept(half));
        CHECK(!m.accepting());
        CHECK(tg::mask_of(m, hand) == tg::brute_mask(m, hand));
        CHECK(m.accept(0xAD));  // the byte token: 中
        CHECK(m.accepting());
    }
    for (const std::string text : {"root ::= \"a\" [가]", "root ::= \"a\" [乀-龥]", "root ::= \"ab\""}) {
        CAPTURE(text);
        Matcher m(compile(text, hand));
        CHECK(!tg::has(tg::mask_of(m, hand), half));
        CHECK(!m.accept(half));
    }
}
