// SPDX-License-Identifier: Apache-2.0

// The real vocabulary (host_grammar_tokenizer): a Vocabulary from ISTA shard 1's Tokenizer, the DSML opener's
// ids (research § DSML tokenization), mask = brute force over all 129,280 ids in six states, and the host
// mask-cost figures (no threshold; recorded in the Issue's findings.md).

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "test_paths.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/tokenizer.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Grammar;
using ttiom::grammar::Matcher;
using ttiom::grammar::Token;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Real {
    ttiom::Tokenizer tok;
    std::vector<Token> tokens;
    double build_ms = 0;
    Vocabulary vocab;
};

Real load() {
    const ttiom::gguf::Reader shard(ttiom::test::require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0));
    ttiom::Tokenizer tok(shard);
    std::vector<Token> tokens;
    tokens.reserve(tok.vocab_size());
    for (std::int32_t id = 0; id < static_cast<std::int32_t>(tok.vocab_size()); ++id) {
        tokens.push_back({tok.token_bytes(id), tok.is_added(id)});
    }
    const auto start = Clock::now();
    Vocabulary vocab(tokens, tok.eos());
    const double build_ms = ms_since(start);
    return Real{std::move(tok), std::move(tokens), build_ms, std::move(vocab)};
}

const Real& real() {
    static const Real r = load();
    return r;
}

constexpr std::int32_t think_end = 128822, dsml = 128825, nn = 271, lt = 30, calls = 10699, gt_nl = 1018, dot_nn = 339;

bool accept_all(Matcher& m, const std::vector<std::int32_t>& ids) {
    for (const std::int32_t id : ids) {
        if (!m.accept(id)) {
            return false;
        }
    }
    return true;
}

// A named state of a test grammar, for the brute force and the figures.
struct State {
    std::string name;
    Matcher matcher;
};

std::vector<State> states() {
    const Real& r = real();
    const Grammar dsml_g = compile(tg::reasoning_dsml_grammar, r.vocab);
    const Grammar json_g = compile(tg::json_grammar, r.vocab);
    std::vector<State> out;
    Matcher free(dsml_g);
    REQUIRE(free.accept(think_end));
    REQUIRE(accept_all(free, r.tok.encode_plain("Hello, the weather")));
    out.push_back({"free text (fast path)", free});
    Matcher str(json_g);
    REQUIRE(accept_all(str, r.tok.encode_plain("{\"city\": \"Par")));
    out.push_back({"inside a JSON string", str});
    Matcher opener(dsml_g);
    REQUIRE(accept_all(opener, {think_end, nn, lt}));
    out.push_back({"after < before ｜DSML｜", opener});
    Matcher after(opener);
    REQUIRE(after.accept(dsml));
    out.push_back({"after ｜DSML｜ (forced ` calls>\\n`)", after});
    out.push_back({"JSON start", Matcher(json_g)});
    out.push_back({"start of .+ (fast path)", Matcher(compile("root ::= .+", r.vocab))});
    return out;
}

}  // namespace

TEST_SUITE("tokenizer") {
    TEST_CASE("tokenizer: the real Vocabulary has 129,280 ids, 1,283 special") {
        const Real& r = real();
        CHECK(r.vocab.size() == 129'280);
        CHECK(r.vocab.words() == 2'020);
        CHECK(r.vocab.eos() == 1);
        std::size_t special = 0;
        for (const Token& t : r.tokens) {
            special += t.special ? 1 : 0;
        }
        CHECK(special == 1'283);
        CHECK(r.tokens[think_end].bytes == "</think>");
        CHECK(r.tokens[dsml].bytes == "｜DSML｜");
        CHECK(r.tokens[nn].bytes == "\n\n");
        CHECK(r.tokens[lt].bytes == "<");
        CHECK(r.tokens[calls].bytes == " calls");
        CHECK(r.tokens[gt_nl].bytes == ">\n");
        CHECK(r.tokens[dot_nn].bytes == ".\n\n");
    }

    TEST_CASE("tokenizer: the DSML openers are accepted id by id, each next id in the mask") {
        const Real& r = real();
        const Grammar g = compile(tg::reasoning_dsml_grammar, r.vocab);
        std::vector<std::int32_t> with_dot = {think_end};
        for (const std::int32_t id : r.tok.encode_plain("Done")) {
            with_dot.push_back(id);
        }
        for (const std::int32_t id : {dot_nn, lt, dsml, calls, gt_nl}) {
            with_dot.push_back(id);
        }
        for (const auto& seq : {std::vector<std::int32_t>{think_end, nn, lt, dsml, calls, gt_nl}, with_dot}) {
            Matcher m(g);
            for (std::size_t i = 0; i < seq.size(); ++i) {
                CAPTURE(i);
                CHECK(tg::has(tg::mask_of(m, r.vocab), seq[i]));
                REQUIRE(m.accept(seq[i]));
            }
            CHECK(!m.accepting());  // inside the calls block
            CHECK(tg::has(tg::mask_of(m, r.vocab), lt));
        }
    }

    TEST_CASE("tokenizer: mask equals brute force over all ids in six states") {
        const Real& r = real();
        for (const State& s : states()) {
            CAPTURE(s.name);
            const auto bits = tg::mask_of(s.matcher, r.vocab);
            CHECK(bits == tg::brute_mask(s.matcher, r.vocab));
            MESSAGE(s.name << ": " << tg::count(bits) << " ids allowed");
        }
    }

    TEST_CASE("tokenizer: host ms per mask, the Vocabulary's build and the largest grammar's compile") {
        const Real& r = real();
        MESSAGE("Vocabulary build: " << r.build_ms << " ms");
        const std::string& largest =
            tg::json_grammar.size() > tg::reasoning_dsml_grammar.size() ? tg::json_grammar : tg::reasoning_dsml_grammar;
        constexpr int reps = 20;
        auto start = Clock::now();
        for (int i = 0; i < reps; ++i) {
            compile(largest, r.vocab);
        }
        MESSAGE(
            "compile of the largest test grammar (" << largest.size() << " bytes): " << ms_since(start) / reps
                                                    << " ms");
        std::vector<std::uint64_t> bits(r.vocab.words());
        for (const State& s : states()) {
            s.matcher.mask(bits);  // warm
            start = Clock::now();
            for (int i = 0; i < reps; ++i) {
                s.matcher.mask(bits);
            }
            MESSAGE("mask, " << s.name << ": " << ms_since(start) / reps << " ms (mean of " << reps << ")");
        }
    }
}
