// SPDX-License-Identifier: Apache-2.0

// The language, item by item: for each construct of docs/ENGINE-JSONL.md § Grammars a grammar accepts a
// written-out matching text and refuses a non-matching one; then the item rules of acceptance 3.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Grammar;
using ttiom::grammar::Matcher;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;
using tg::Piece;

namespace {

const Vocabulary& hand() {
    static const Vocabulary v(tg::hand_tokens(), tg::hand_eos);
    return v;
}

// The pieces are accepted item by item and make a complete root.
bool matches(const Grammar& g, const std::vector<Piece>& pieces) {
    Matcher m(g);
    for (const Piece& p : pieces) {
        if (!(p.special ? m.accept_special(p.text) : m.accept_bytes(p.text))) {
            return false;
        }
    }
    return m.accepting();
}

struct Construct {
    const char* name;
    const char* grammar;
    std::vector<std::vector<Piece>> yes, no;
};

}  // namespace

TEST_CASE("language: each construct accepts its texts and refuses others") {
    const std::vector<Construct> constructs = {
        {"rule and ref", "root ::= a a\na ::= \"x\"", {{{"xx"}}}, {{{"x"}}, {{"xxx"}}}},
        {"sequence", "root ::= \"a\" \"b\" \"c\"", {{{"abc"}}}, {{{"ab"}}, {{"acb"}}}},
        {"alternatives", "root ::= \"a\" | \"bc\" | \"\"", {{{"a"}}, {{"bc"}}, {{""}}}, {{{"b"}}, {{"abc"}}}},
        {"| binds loosest", "root ::= \"a\" \"b\" | \"c\"", {{{"ab"}}, {{"c"}}}, {{{"ac"}}, {{"abc"}}}},
        {"group", "root ::= \"a\" ( \"b\" | \"c\" ) \"d\"", {{{"abd"}}, {{"acd"}}}, {{{"ad"}}, {{"abcd"}}}},
        {"*", "root ::= \"a\"* \"b\"", {{{"b"}}, {{"aaab"}}}, {{{"aa"}}, {{"bb"}}}},
        {"+", "root ::= \"ab\"+", {{{"ab"}}, {{"ababab"}}}, {{{""}}, {{"aba"}}}},
        {"?", "root ::= \"a\"? \"b\"", {{{"b"}}, {{"ab"}}}, {{{"aab"}}}},
        {"group stacks postfixes", "root ::= ( \"a\"+ )?", {{{""}}, {{"aaa"}}}, {{{"b"}}}},
        {"string escapes",
         R"(root ::= "\"\\\n\r\t\x41\xE9\u4E2D\U0001F600")",
         {{{"\"\\\n\r\tA\xC3\xA9中\xF0\x9F\x98\x80"}}},
         {{{"\"\\\n\r\tA\xE9中\xF0\x9F\x98\x80"}}}},
        {"raw UTF-8 in a string", "root ::= \"中文\"", {{{"中文"}}}, {{{"中"}}}},
        {"\"\" matches the empty text", "root ::= \"a\" \"\" \"b\"", {{{"ab"}}}, {{{"a b"}}}},
        {"class", "root ::= [a-cx]", {{{"a"}}, {{"b"}}, {{"x"}}}, {{{"d"}}, {{"ab"}}, {{""}}}},
        {"class escapes", R"(root ::= [\]\-\^\\\x41\u4E2D]+)", {{{"]-^\\A中"}}}, {{{"B"}}, {{"a"}}}},
        {"- first or last is literal", "root ::= [-a] [b-]", {{{"--"}}, {{"ab"}}}, {{{"cb"}}}},
        {"complement", "root ::= [^a-c\\n]", {{{"d"}}, {{"中"}}, {{"\xF4\x8F\xBF\xBF"}}}, {{{"b"}}, {{"\n"}}}},
        {"any character", "root ::= . .", {{{"a中"}}, {{"\n\t"}}}, {{{"a"}}, {{"abc"}}}},
        {"any text", "root ::= .*", {{{""}}, {{"any text, 中, \xF0\x9F\x98\x80"}}}, {{{"\xFF"}}, {{"\xE4\xB8"}}}},
        {"special",
         "root ::= \"a\" <\"</think>\"> \"b\"",
         {{{"a"}, {"</think>", true}, {"b"}}},
         {{{"a</think>b"}}, {{"a"}, {"｜DSML｜", true}, {"b"}}}},
        {"special escapes", R"(root ::= <"\uFF5CDSML\uFF5C">)", {{{"｜DSML｜", true}}}, {{{"｜DSML｜"}}}},
        {"bytes of a special's text are bytes", "root ::= \"</think>\"", {{{"</think>"}}}, {{{"</think>", true}}}},
        {"comments and spacing",
         "root ::= a # \"x\" is a comment\n\t| \"[#]\"\na\n  ::=\n\"y\"",
         {{{"y"}}, {{"[#]"}}},
         {{{"x"}}}},
    };
    for (const Construct& c : constructs) {
        CAPTURE(c.name);
        const Grammar g = compile(c.grammar, hand());
        for (const auto& yes : c.yes) {
            CAPTURE(yes.front().text);
            CHECK(matches(g, yes));
        }
        for (const auto& no : c.no) {
            CAPTURE(no.front().text);
            CHECK(!matches(g, no));
        }
    }
}

TEST_CASE("language: the doc's example") {
    const Grammar g = compile(
        "root   ::= .* <\"</think>\"> ( text | object )\n"
        "text   ::= [^{] .*\n"
        "object ::= \"{\" ws? \"\\\"city\\\"\" ws? \":\" ws? string ws? \"}\"\n"
        "string ::= \"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" hex hex hex hex ) )* \"\\\"\"\n"
        "hex    ::= [0-9a-fA-F]\n"
        "ws     ::= [ \\t\\n]+\n",
        hand());
    CHECK(matches(g, {{"thinking </think> as bytes"}, {"</think>", true}, {"Hello"}}));
    CHECK(matches(g, {{"</think>", true}, {"{\"city\": \"Paris \\u00e9\\n\"}"}}));
    CHECK(matches(g, {{"</think>", true}, {"{ \"city\"\n:\"\"\t}"}}));
    CHECK(!matches(g, {{"</think>", true}, {"{\"town\": \"Paris\"}"}}));
    CHECK(!matches(g, {{"</think>", true}, {"{\"city\": \"a\nb\"}"}}));
    CHECK(!matches(g, {{"</think>", true}}));  // text needs one character
    CHECK(!matches(g, {{"no end of reasoning"}}));
}

TEST_CASE("items: a refused accept, accept_bytes or accept_special leaves the state unchanged") {
    const auto tokens = tg::hand_tokens();
    const Grammar g = compile("root ::= \"ab\" <\"</think>\"> [中]", hand());
    Matcher m(g);
    REQUIRE(m.accept_bytes("a"));
    const auto before = tg::mask_of(m, hand());
    CHECK(!m.accept_bytes("bc"));                 // b is fine, c is not: all or nothing
    CHECK(!m.accept(tg::id_of(tokens, "ab")));    // a second a
    CHECK(!m.accept_special("</think>"));         // not yet
    CHECK(!m.accept_special("<not a special>"));  // no special of the vocabulary
    CHECK(!m.accept(tg::hand_eos));
    CHECK(tg::mask_of(m, hand()) == before);
    CHECK(!m.accepting());
    REQUIRE(m.accept_bytes("b"));
    REQUIRE(m.accept_special("</think>"));
    REQUIRE(m.accept_bytes("\xE4"));
    const auto pending = tg::mask_of(m, hand());
    CHECK(!m.accept_bytes("\xB8\x80"));  // 一, not 中
    CHECK(!m.accept_special("</think>"));
    CHECK(tg::mask_of(m, hand()) == pending);
    CHECK(m.accept_bytes(""));  // no items: true, nothing changes
    CHECK(tg::mask_of(m, hand()) == pending);
    CHECK(m.accept_bytes("\xB8\xAD"));
    CHECK(m.accepting());
}

TEST_CASE("items: accepting() exactly at the end of root; after it the mask is empty unless root goes on") {
    const Grammar closed = compile("root ::= \"ab\"", hand());
    Matcher m(closed);
    CHECK(!m.accepting());
    REQUIRE(m.accept_bytes("a"));
    CHECK(!m.accepting());
    REQUIRE(m.accept_bytes("b"));
    CHECK(m.accepting());
    CHECK(tg::count(tg::mask_of(m, hand())) == 0);

    const Grammar open = compile("root ::= \"ab\" \"c\"?", hand());
    Matcher o(open);
    REQUIRE(o.accept_bytes("ab"));
    CHECK(o.accepting());
    const auto bits = tg::mask_of(o, hand());
    CHECK(tg::count(bits) == 1);
    CHECK(tg::has(bits, 'c'));
    REQUIRE(o.accept('c'));
    CHECK(o.accepting());
    CHECK(tg::count(tg::mask_of(o, hand())) == 0);
}

TEST_CASE("items: EOS and unnamed specials are never in a mask; empty plain tokens never accepted") {
    const auto tokens = tg::hand_tokens();
    const std::int32_t user = tg::id_of(tokens, "<｜User｜>", true);
    const std::int32_t empty = tg::id_of(tokens, "");
    for (const std::string text : {"root ::= .*", "root ::= \"\"", "root ::= .* <\"</think>\"> .*"}) {
        CAPTURE(text);
        Matcher m(compile(text, hand()));
        const auto bits = tg::mask_of(m, hand());
        CHECK(!tg::has(bits, tg::hand_eos));
        CHECK(!tg::has(bits, user));
        CHECK(!tg::has(bits, empty));
        CHECK(!m.accept(empty));
        CHECK(!m.accept(user));
        CHECK(!m.accept(tg::hand_eos));
    }
}

TEST_CASE("items: out_of_range, the mask's size, its bits past size() and the span overwritten") {
    Matcher m(compile("root ::= .*", hand()));
    CHECK_THROWS_AS(m.accept(-1), std::out_of_range);
    CHECK_THROWS_AS(m.accept(static_cast<std::int32_t>(hand().size())), std::out_of_range);
    std::vector<std::uint64_t> small(hand().words() - 1), large(hand().words() + 1);
    CHECK_THROWS_AS(m.mask(small), std::invalid_argument);
    CHECK_THROWS_AS(m.mask(large), std::invalid_argument);

    for (const std::string text : {"root ::= .*", "root ::= [a-z]*", "root ::= \"x\""}) {
        CAPTURE(text);
        Matcher n(compile(text, hand()));
        std::vector<std::uint64_t> bits(hand().words(), ~std::uint64_t{0});
        n.mask(bits);
        CHECK(bits == tg::brute_mask(n, hand()));
        CHECK((bits.back() >> (hand().size() % 64)) == 0);
    }
}
