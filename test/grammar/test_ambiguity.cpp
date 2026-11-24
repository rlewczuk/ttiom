// SPDX-License-Identifier: Apache-2.0

// Ambiguity (acceptance 5): free text then an optional DSML opener, on the hand vocabulary, where `.\n\n` and
// `\n\n` either end the text or start the opener.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "time_bound.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::GrammarError;
using ttiom::grammar::Matcher;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// GRAMMAR's r-002 R2-1: ambiguity nested in the left corner, 2^n stacks at the start.
std::string doubling_chain(int n) {
    std::string g = "root ::= a0\n";
    for (int i = 0; i < n; ++i) {
        const std::string next = "a" + std::to_string(i + 1);
        g += 'a';
        g += std::to_string(i);
        g += " ::= ";
        g += next;
        g += " \"x\" | ";
        g += next;
        g += " \"y\"\n";
    }
    return g + "a" + std::to_string(n) + " ::= \"z\"\n";
}

}  // namespace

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

TEST_CASE("parse-stack cap: an initial set over 4096 stacks is refused at compile, quickly") {
    const auto tokens = tg::byte_tokens();
    const Vocabulary v(tokens, tg::byte_eos);
    for (const int n : {13, 30, 60}) {
        CAPTURE(n);
        const auto start = Clock::now();
        CHECK_THROWS_WITH_AS(compile(doubling_chain(n), v), doctest::Contains("4096"), GrammarError);
        CHECK(ms_since(start) < 50.0 * ttiom::test::time_scale());
    }
    // n = 12: exactly 4096 stacks, not capped.
    Matcher m(compile(doubling_chain(12), v));
    CHECK(!m.pruned());
    CHECK(tg::mask_of(m, v) == tg::brute_mask(m, v));
    CHECK(tg::count(tg::mask_of(m, v)) == 1);
    REQUIRE(m.accept(tg::id_of(tokens, "z")));
    CHECK(!m.pruned());
}

TEST_CASE("parse-stack cap: a set growing with the output is pruned, the mask stays exact for the kept set") {
    // 3 * 2^k stacks after k '(' : pruned from level 11 (6144) on, not at level 10 (3072).
    const auto tokens = tg::byte_tokens();
    const Vocabulary v(tokens, tg::byte_eos);
    Matcher m(compile("root ::= e\ne ::= \"(\" e \")\" \"x\" | \"(\" e \")\" \"y\" | \"z\"\n", v));
    const std::int32_t open = tg::id_of(tokens, "(");
    for (int level = 1; level <= 40; ++level) {
        CAPTURE(level);
        auto start = Clock::now();
        REQUIRE(m.accept(open));
        CHECK(ms_since(start) < 50.0 * ttiom::test::time_scale());
        CHECK(m.pruned() == (level >= 11));
        start = Clock::now();
        const auto bits = tg::mask_of(m, v);
        CHECK(ms_since(start) < 50.0 * ttiom::test::time_scale());
        CHECK(tg::count(bits) > 0);
        if (level == 11 || level == 20 || level == 40) {
            CHECK(bits == tg::brute_mask(m, v));
        }
    }
    // The highest allowed byte each step (the lowest, '(', never closes) completes root.
    for (int i = 0; i < 200 && !m.accepting(); ++i) {
        const auto bits = tg::mask_of(m, v);
        std::int32_t pick = -1;
        for (std::int32_t id = 0; id < static_cast<std::int32_t>(v.size()); ++id) {
            if (tg::has(bits, id)) {
                pick = id;
            }
        }
        REQUIRE(pick >= 0);
        REQUIRE(m.accept(pick));
    }
    CHECK(m.accepting());
    CHECK(m.pruned());
}
