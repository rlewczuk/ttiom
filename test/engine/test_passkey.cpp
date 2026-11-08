// SPDX-License-Identifier: Apache-2.0

// passkey_prompt() on ISTA shard 1's tokenizer (002-ENGINE/ENGINE/LONG-CONTEXT § Default checks): the fast default
// check of the opt-in engine_128k entry. Expected values: the tokenizer's own decode, and an encode of the
// question literal written out here.

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <span>
#include <string>
#include <vector>

#include "support/passkey.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/tokenizer.hpp"

using ttiom::test::engine::passkey_prompt;
using ttiom::test::engine::PasskeyPrompt;

TEST_SUITE("passkey") {
    TEST_CASE("passkey_prompt: size, BOS, the passkey line before token 256, the question last, deterministic") {
        const ttiom::gguf::Reader shard(ttiom::test::require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0));
        const ttiom::Tokenizer tok(shard);
        const PasskeyPrompt p = passkey_prompt(tok);
        CHECK(p.tokens.size() >= 130'000);
        CHECK(p.tokens.size() <= 131'056);
        REQUIRE_FALSE(p.tokens.empty());
        CHECK(p.tokens.front() == tok.bos());

        REQUIRE(p.passkey.size() == 5);
        CHECK(std::all_of(p.passkey.begin(), p.passkey.end(), [](char c) { return std::isdigit(c) != 0; }));
        CHECK(p.passkey_token < 256);
        const std::string line = "The pass key is " + p.passkey + ". Remember it. " + p.passkey + " is the pass key.\n";
        const std::size_t n = std::min<std::size_t>(64, p.tokens.size() - p.passkey_token);
        CHECK(tok.decode(std::span(p.tokens).subspan(p.passkey_token, n)).starts_with(line));

        const std::vector<ttiom::TokenId> question =
            tok.encode("\nWhat is the pass key?<｜Assistant｜></think>The pass key is");
        REQUIRE(question.size() < p.tokens.size());
        CHECK(std::equal(
            question.begin(), question.end(), p.tokens.end() - static_cast<std::ptrdiff_t>(question.size())));

        CHECK(passkey_prompt(tok).tokens == p.tokens);
        CHECK(passkey_prompt(tok, 1).passkey != p.passkey);
    }
}
