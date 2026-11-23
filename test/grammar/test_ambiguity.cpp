// SPDX-License-Identifier: Apache-2.0

// Ambiguity (acceptance 5): free text then an optional DSML opener, on the hand vocabulary, where `.\n\n` and
// `\n\n` either end the text or start the opener.

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Matcher;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

TEST_CASE("ambiguity: text or opener, then only the opener after ｜DSML｜") {
    const auto tokens = tg::hand_tokens();
    const Vocabulary v(tokens, tg::hand_eos);
    const auto id = [&](const char* bytes) { return tg::id_of(tokens, bytes); };
    const std::int32_t dsml = tg::id_of(tokens, "｜DSML｜", true);
    Matcher m(compile(tg::dsml_grammar, v));

    REQUIRE(m.accept(id("Done")));
    auto bits = tg::mask_of(m, v);
    CHECK(tg::has(bits, id(".\n\n")));
    CHECK(tg::has(bits, id("\n\n")));
    CHECK(m.accepting());

    REQUIRE(m.accept(id(".\n\n")));
    REQUIRE(m.accept('<'));
    bits = tg::mask_of(m, v);
    CHECK(tg::has(bits, dsml));
    CHECK(tg::has(bits, '<'));  // a plain < in the text
    CHECK(tg::has(bits, id("Done")));
    CHECK(tg::has(bits, id("</")));
    CHECK(m.accepting());

    REQUIRE(m.accept(dsml));
    bits = tg::mask_of(m, v);
    CHECK(!m.accepting());
    CHECK(tg::count(bits) == 2);  // " calls>\n" goes on: the byte " " and the token " calls"
    CHECK(tg::has(bits, ' '));
    CHECK(tg::has(bits, id(" calls")));
    REQUIRE(m.accept(id(" calls")));
    bits = tg::mask_of(m, v);
    CHECK(tg::count(bits) == 2);
    CHECK(tg::has(bits, '>'));
    CHECK(tg::has(bits, id(">\n")));
}

TEST_CASE("ambiguity: a chain of 40 two-way nullable items expands without blowing up") {
    // root ::= w w ... w "x", w ::= " "? | "\t"?: every w is empty in two ways, so 2^40 paths lead to each
    // stack. Expansion drops a stack it has already reached, so compile, mask and accept stay quick.
    std::string grammar = "root ::=";
    for (int i = 0; i < 40; ++i) {
        grammar += " w";
    }
    grammar += " \"x\"\nw ::= \" \"? | \"\\t\"?\n";
    const auto tokens = tg::byte_tokens();
    const Vocabulary v(tokens, tg::byte_eos);
    Matcher m(compile(grammar, v));
    for (const char c : std::string(" \t \tx")) {
        const auto bits = tg::mask_of(m, v);
        REQUIRE(bits == tg::brute_mask(m, v));
        REQUIRE(m.accept(tg::id_of(tokens, std::string(1, c))));
    }
    CHECK(m.accepting());
    CHECK(tg::count(tg::mask_of(m, v)) == 0);
}
