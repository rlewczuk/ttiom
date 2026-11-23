// SPDX-License-Identifier: Apache-2.0

// Vocabulary: sizes and the constructor's refusals.

#include <doctest/doctest.h>

#include <stdexcept>
#include <vector>

#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::Token;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

TEST_CASE("Vocabulary: size, words and eos") {
    const Vocabulary b(tg::byte_tokens(), tg::byte_eos);
    CHECK(b.size() == 266);
    CHECK(b.words() == 5);
    CHECK(b.eos() == 1);
    const auto hand = tg::hand_tokens();
    CHECK(tg::id_of(hand, tg::eos_text, true) == tg::hand_eos);
    const Vocabulary h(hand, tg::hand_eos);
    CHECK(h.size() == 281);
    CHECK(h.words() == 5);

    std::vector<Token> t(63, Token{"x", false});
    t.push_back({"E", true});
    CHECK(Vocabulary(t, 63).words() == 1);
    t.push_back({"y", false});
    CHECK(Vocabulary(t, 63).words() == 2);
}

TEST_CASE("Vocabulary: invalid_argument for duplicate or empty special texts and a bad eos") {
    const std::vector<Token> ok = {{"a", false}, {"E", true}, {"S", true}};
    CHECK_NOTHROW(Vocabulary(ok, 1));
    CHECK_THROWS_AS(Vocabulary({{"a", false}, {"E", true}, {"E", true}}, 1), std::invalid_argument);
    CHECK_THROWS_AS(Vocabulary({{"a", false}, {"E", true}, {"", true}}, 1), std::invalid_argument);
    CHECK_THROWS_AS(Vocabulary(ok, 0), std::invalid_argument);   // a plain token
    CHECK_THROWS_AS(Vocabulary(ok, 3), std::invalid_argument);   // past the end
    CHECK_THROWS_AS(Vocabulary(ok, -1), std::invalid_argument);  // negative
    // A plain token with the bytes of a special's text, and two plain tokens with the same bytes, are fine.
    CHECK_NOTHROW(Vocabulary({{"E", false}, {"E", true}, {"E", false}}, 1));
}
