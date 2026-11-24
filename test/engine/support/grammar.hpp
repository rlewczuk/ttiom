// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/codec.hpp"
#include "ttiom/grammar/grammar.hpp"

// GRAMMAR's view of the fake's vocabulary, built here from ByteCodec's table (not by the engine), for the expected
// refusals and an independent Matcher over an output.
namespace ttiom::test::engine {

inline ttiom::grammar::Vocabulary byte_vocabulary() {
    const ttiom::engine::ByteCodec codec;
    std::vector<ttiom::grammar::Token> tokens;
    tokens.reserve(ttiom::engine::ByteCodec::vocab);
    for (std::int32_t id = 0; id < ttiom::engine::ByteCodec::vocab; ++id) {
        tokens.push_back({.bytes = codec.token_bytes(id), .special = codec.is_special(id)});
    }
    return {std::move(tokens), 1};
}

// The unsupported_grammar message for a grammar GRAMMAR refuses (plan decision 2); "" when it compiles.
inline std::string grammar_refusal(std::string_view text) {
    try {
        (void)ttiom::grammar::compile(text, byte_vocabulary());
    } catch (const ttiom::grammar::GrammarError& e) {
        return std::string("grammar: ") + e.what() + " at byte " + std::to_string(e.offset());
    }
    return "";
}

// § Grammars' refusal (plan decision 1): one final, error unsupported_grammar with `message`, prompt_tokens n,
// tokenize_ms and grammar_ms measured, queue_ms 0 on the reader and measured at admission, every other timing and
// every breakdown phase 0; no progress, token, stderr error or diag with its id.
inline void check_refusal(
    const std::vector<nlohmann::json>& out,
    const std::vector<nlohmann::json>& err,
    const std::string& id,
    std::int64_t n,
    const std::string& message,
    bool at_admission = false) {
    using nlohmann::json;
    const auto count = [&](const std::vector<json>& lines, std::string_view type) {
        return std::count_if(lines.begin(), lines.end(), [&](const json& l) {
            return l.at("type") == type && l.contains("id") && l.at("id") == id;
        });
    };
    CAPTURE(id);
    const auto f_it = std::find_if(
        out.begin(), out.end(), [&](const json& l) { return l.at("type") == "final" && l.at("id") == id; });
    REQUIRE(count(out, "final") == 1);
    const json& f = *f_it;
    CHECK(f.at("finish_reason") == "error");
    CHECK(f.at("error").at("code") == "unsupported_grammar");
    CHECK(f.at("error").at("message") == message);
    CHECK(f.at("prompt_tokens") == n);
    CHECK(f.at("completion_tokens") == 0);
    const json& t = f.at("timings");
    CHECK(t.at("tokenize_ms").get<double>() >= 0.0);
    CHECK(t.at("grammar_ms").get<double>() > 0.0);
    if (at_admission) {
        CHECK(t.at("queue_ms").get<double>() >= 0.0);
    } else {
        CHECK(t.at("queue_ms") == 0.0);
    }
    for (const char* k : {"prefill_ms", "decode_ms", "score_ms", "prefill_tok_s", "decode_tok_s", "mask_ms"}) {
        CAPTURE(k);
        CHECK(t.at(k) == 0.0);
    }
    for (const auto& [phase, p] : t.at("breakdown").items()) {
        CAPTURE(phase);
        CHECK(p.at("steps") == 0);
        CHECK(p.at("total_ms") == 0.0);
    }
    CHECK(f.at("stats").at("routed_picks") == 0);
    CHECK(count(out, "progress") == 0);
    CHECK(count(out, "token") == 0);
    CHECK(count(err, "error") == 0);
    CHECK(count(err, "diag") == 0);
}

}  // namespace ttiom::test::engine
