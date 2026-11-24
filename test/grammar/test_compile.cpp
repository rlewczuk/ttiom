// SPDX-License-Identifier: Apache-2.0

// compile: every refusal of docs/ENGINE-JSONL.md § Grammars (1-7) throws GrammarError at its offset (plan.md
// decision 5), on used and unused rules; valid grammars compile.

#include <doctest/doctest.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::GrammarError;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

namespace {

const Vocabulary& hand() {
    static const Vocabulary v(tg::hand_tokens(), tg::hand_eos);
    return v;
}

// The offset compile reports, or npos when it compiles.
std::size_t refusal(const std::string& text) {
    try {
        compile(text, hand());
    } catch (const GrammarError& e) {
        const std::string what = e.what();
        CHECK(!what.empty());
        CHECK(what.find('\n') == std::string::npos);
        return e.offset();
    }
    return std::string::npos;
}

struct Case {
    const char* name;
    std::string text;
    std::string needle;  // the expected offset is where it starts, plus delta
    std::size_t delta = 0;
};

void check_cases(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        CAPTURE(c.name);
        CAPTURE(c.text);
        const std::size_t at = c.text.find(c.needle);
        REQUIRE(at != std::string::npos);
        CHECK(refusal(c.text) == at + c.delta);
    }
}

}  // namespace

TEST_CASE("compile: refusal 1, syntax errors and bad escapes, at the faulting byte") {
    check_cases({
        {"unterminated string", "root ::= \"a", "\""},
        {"unterminated class", "root ::= [a", "["},
        {"unclosed group", "root ::= ( \"a\"", "\"a\"", 3},
        {"unopened group", "root ::= \"a\" )", ")"},
        {"two postfixes", "root ::= \"a\"*+", "+"},
        {"two postfixes, spaced", "root ::= \"a\" * ?", "?"},
        {"postfix without item", "root ::= * \"a\"", "*"},
        {"unknown escape", "root ::= \"\\q\"", "\\"},
        {"a CR between items (only spaces, tabs and newlines separate them)", "root ::= \"a\"\r\n", "\r"},
        {"class escape in a string", "root ::= \"\\]\"", "\\"},
        {"short hex", "root ::= \"\\x4\"", "\\"},
        {"short \\u", "root ::= [\\u12]", "\\"},
        {"past U+10FFFF", "root ::= \"\\U00110000\"", "\\"},
        {"surrogate in a string", "root ::= \"\\uD800\"", "\\"},
        {"surrogate in a class", "root ::= [a\\uDFFF]", "\\"},
        {"reversed range", "root ::= [az-a]", "z"},
        {"text before the first rule", "\"a\" root ::= \"b\"", "\""},
        {"no '::=' after the first name", "root \"a\"", "root"},
        {"stray '::='", "root ::= ::=", ":", 4},
        {"special: no quote", "root ::= < \"</think>\">", " \"", 0},
        {"special: no '>'", "root ::= <\"</think>\" >", " >"},
        {"unexpected character", "root ::= \"a\" @", "@"},
        {"invalid UTF-8 in a string", "root ::= \"\xFF\"", "\xFF"},
        {"invalid UTF-8 in a class", "root ::= [\xC0\xAF]", "\xC0"},
        {"name inside a group", "root ::= ( a ::= \"x\" )", "::= \"x\""},
    });
}

TEST_CASE("compile: refusal 2, no root, a rule defined twice, an undefined rule") {
    check_cases({
        {"no root", "a ::= \"x\"", "a"},
        {"empty text", " # only a comment\n", " "},
        {"root twice", "root ::= \"a\"\nroot ::= \"b\"", "root ::= \"b\""},
        {"undefined", "root ::= \"a\" b", "b"},
        {"undefined in an unused rule", "root ::= \"a\"\nunused ::= ( \"x\" | c )", "c )"},
    });
}

TEST_CASE("compile: refusal 3, left recursion, at the ref that closes the cycle") {
    check_cases({
        {"direct", "root ::= root \"x\" | \"y\"", "root \"x\""},
        {"indirect", "root ::= a\na ::= b \"x\" | \"y\"\nb ::= a \"z\"", "a \"z\""},
        {"through a nullable prefix", "root ::= a\na ::= b a \"x\" | \"y\"\nb ::= \"q\"?", "a \"x\""},
        {"through an optional item", "root ::= \"q\"? root \"x\" | \"y\"", "root \"x\""},
        {"through a starred item", "root ::= [a-z]* root | \"y\"", "root |"},
        {"inside a group", "root ::= ( \"w\" | root \"x\" ) | \"y\"", "root \"x\""},
        {"unused rule", "root ::= \"a\"\nx ::= x \"b\" | \"c\"", "x \"b\""},
    });
    // Right recursion and recursion after a terminal are fine.
    CHECK(refusal("root ::= \"x\" root | \"y\"") == std::string::npos);
    CHECK(refusal("root ::= a\na ::= \"(\" a \")\" | \"\"") == std::string::npos);
}

TEST_CASE("compile: refusal 4, * or + on an item that can match the empty text, at the postfix") {
    check_cases({
        {"(\"a\"?)*", "root ::= (\"a\"?)*", ")*", 1},
        {"(.*)+", "root ::= (.*)+", ")+", 1},
        {"\"\"*", "root ::= \"\"*", "*"},
        {"()+", "root ::= ()+", "+"},
        {"nullable rule", "root ::= a*\na ::= \"x\"?", "*"},
        {"nullable alternative", "root ::= (\"x\" | \"\")+", "+"},
        {"unused rule", "root ::= \"a\"\nb ::= (\"x\"*)*", ")*", 1},
    });
    CHECK(refusal("root ::= (\"a\"+)*") == std::string::npos);
}

TEST_CASE("compile: refusal 5, a rule with no finite text at its name, an empty class at its '['") {
    check_cases({
        {"self loop", "root ::= \"x\" root", "root"},
        {"unused loop", "root ::= \"a\"\nb ::= \"x\" b", "b ::="},
        {"two rules", "root ::= a | \"y\"\na ::= \"x\" b\nb ::= \"z\" a", "a ::="},
        {"[]", "root ::= []", "["},
        {"complement of everything", "root ::= [^\\x00-\\U0010FFFF]", "["},
        {"complement of everything but surrogates", "root ::= [^\\x00-\\uD7FF\\uE000-\\U0010FFFF]", "["},
    });
}

TEST_CASE("compile: refusal 6, a special text not in the vocabulary, or EOS's") {
    check_cases({
        {"unknown", "root ::= <\"<nope>\">", "<"},
        {"EOS", "root ::= <\"<｜end▁of▁sentence｜>\">", "<"},
        {"a plain token's bytes", "root ::= <\"Done\">", "<"},
        {"unused rule", "root ::= \"a\"\nx ::= <\"</thinK>\">", "<\""},
    });
    CHECK(refusal("root ::= <\"<｜User｜>\"> <\"\\uFF5CDSML\\uFF5C\">") == std::string::npos);  // escapes apply
}

TEST_CASE("compile: refusal 7, the limits") {
    std::string text = "root ::= \"a\"";
    text.resize(1'048'576, ' ');
    CHECK(refusal(text) == std::string::npos);
    text += ' ';
    CHECK(refusal(text) == 1'048'576);

    std::string rules = "root ::= \"a\"\n";
    for (int i = 1; i < 16'384; ++i) {
        rules += "r" + std::to_string(i) + " ::= \"a\"\n";
    }
    CHECK(refusal(rules) == std::string::npos);
    const std::size_t last = rules.size();
    rules += "over ::= \"a\"\n";
    CHECK(refusal(rules) == last);

    const auto nested = [](int depth) {
        return "root ::= " + std::string(depth, '(') + "\"a\"" + std::string(depth, ')');
    };
    CHECK(refusal(nested(64)) == std::string::npos);
    CHECK(refusal(nested(65)) == 9 + 64);
}

TEST_CASE("compile: valid grammars, every construct and the doc's example") {
    const char* valid[] = {
        "root ::= \"a\"",
        "root::=\"a\"",
        "root ::= \"\"",
        "root ::=",
        "root ::= | \"a\"",
        "root ::= a b\na ::= \"x\" # comment \"(\n  b ::= [a-z_\\-\\]\\^]+ ( \"#\" | \"[\" )?",
        "root ::= [^a-z] . <\"</think>\"> ( \"x\" | \"y\" )* \"\\\"\\\\\\n\\r\\t\\x41\\u4E2D\\U0001F600\"",
        "root ::= [-a] [a-] [\\x00-\\x1F] [中-丽] ( \"a\" )? ( ( \"b\" )+ )* (\"c\")",
        "root ::= (.*)? .+ [^]",
        "Root-2_x ::= \"a\"\nroot ::= Root-2_x",
        // docs/ENGINE-JSONL.md § Grammars' example.
        "# Free reasoning, </think>, then text or {\"city\": \"<string>\"}.\n"
        "root   ::= .* <\"</think>\"> ( text | object )\n"
        "text   ::= [^{] .*\n"
        "object ::= \"{\" ws? \"\\\"city\\\"\" ws? \":\" ws? string ws? \"}\"\n"
        "string ::= \"\\\"\" ( [^\"\\\\\\x00-\\x1F] | \"\\\\\" ( [\"\\\\/bfnrt] | \"u\" hex hex hex hex ) )* \"\\\"\"\n"
        "hex    ::= [0-9a-fA-F]\n"
        "ws     ::= [ \\t\\n]+\n",
    };
    for (const std::string& text : valid) {
        CAPTURE(text);
        CHECK(refusal(text) == std::string::npos);
    }
    static_assert(std::is_base_of_v<std::runtime_error, GrammarError>);
}
