// SPDX-License-Identifier: Apache-2.0

// mask equals the per-id accept answers (brute force on a copied Matcher), bit for bit, at every prefix of the
// test texts, on both test vocabularies. The free-text states (.* and .+) take the any-text fast path; the JSON and
// specials grammars have no any-text item, so their masks come from the trie walk.

#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Grammar;
using ttiom::grammar::Matcher;
using ttiom::grammar::Token;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;
using tg::Piece;

namespace {

using Text = std::vector<Piece>;
const Piece dsml{"｜DSML｜", true};
const Piece think{"</think>", true};

void check_texts(const std::string& grammar, const std::vector<Text>& texts) {
    for (const bool byte_vocab : {true, false}) {
        CAPTURE(byte_vocab);
        const std::vector<Token> tokens = byte_vocab ? tg::byte_tokens() : tg::hand_tokens();
        const Vocabulary v(tokens, byte_vocab ? tg::byte_eos : tg::hand_eos);
        const Grammar g = compile(grammar, v);
        for (std::size_t t = 0; t < texts.size(); ++t) {
            CAPTURE(t);
            const std::vector<std::int32_t> ids = tg::encode(tokens, texts[t]);
            Matcher m(g);
            for (std::size_t i = 0;; ++i) {
                CAPTURE(i);
                const auto bits = tg::mask_of(m, v);
                REQUIRE(bits == tg::brute_mask(m, v));
                if (i == ids.size()) {
                    break;
                }
                REQUIRE(tg::has(bits, ids[i]));
                REQUIRE(m.accept(ids[i]));
            }
            CHECK(m.accepting());
        }
    }
}

}  // namespace

TEST_CASE("mask: equals brute force, free text with a DSML opener") {
    check_texts(
        tg::dsml_grammar,
        {
            {{"Done"}},
            {{"Done.\n\n<"},
             dsml,
             {" calls>\n<"},
             dsml,
             {"invoke name=\"get_weather\">city=Paris</"},
             dsml,
             {"invoke>\n</"},
             dsml,
             {" calls>"}},
            {{"中文 a<b\n\n"}},
            {{"\n\n<"},
             dsml,
             {" calls>\n<"},
             dsml,
             {"invoke name=\"x\"></"},
             dsml,
             {"invoke>\n<"},
             dsml,
             {"invoke name=\"y_z\">\n\n</"},
             dsml,
             {"invoke>\n</"},
             dsml,
             {" calls>"}},
            {{"emoji \xF0\x9F\x98\x80 and a\xE4\xB8\xAD."}},
            // The leads E0 and F1-F3 (pending classes 3 and 5): U+0905, U+40000 and U+E0000.
            {{"\xE0\xA4\x85 \xF1\x80\x80\x80 \xF3\xA0\x80\x80."}},
        });
}

TEST_CASE("mask: equals brute force, non-empty free text (.+, the fast path from its first character)") {
    check_texts("root ::= .+", {{{"x"}}, {{"Done.\n\n<"}}, {{"\xE4\xB8\xAD \xF0\x9F\x98\x80"}}});
    check_texts(
        "root ::= <\"</think>\"> .+",
        {{think,
          {"\xF0\x9F\x98\x80"
           "a"}}});
}

TEST_CASE("mask: equals brute force, JSON") {
    check_texts(
        tg::json_grammar,
        {
            {{"{\"a\": [1, 2.5e-3, true], \"b\": {\"c\": null}}"}},
            {{"[]"}},
            {{"\"x\\n\\u00e9中\\\"q\""}},
            {{"-0.5"}},
            {{" { \"k\" : \"v\" , \"n\" : [ { } , [ ] , 12E+0 ] }\n"}},
        });
}

TEST_CASE("mask: equals brute force, specials") {
    check_texts(
        tg::specials_grammar,
        {
            {think, {"x12"}, think},
            {{"x"}, dsml, {"abc"}},
            {think},
            {{"x0x1"}, think, dsml},
            {think, {"x"}, dsml, {"cab"}},
        });
}

TEST_CASE("mask: equals brute force, free text after reasoning") {
    check_texts(
        tg::reasoning_dsml_grammar,
        {
            {think},
            {{"I think."},
             think,
             {"Done.\n\n<"},
             dsml,
             {" calls>\n<"},
             dsml,
             {"invoke name=\"f\">a=1</"},
             dsml,
             {"invoke>\n</"},
             dsml,
             {" calls>"}},
            {{"</think> as text"}, think, {"ok"}},
            {{"a\xE4\xB8\xAD"}, think},
            {think, {"<"}},
        });
}
