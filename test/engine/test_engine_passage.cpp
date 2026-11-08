// SPDX-License-Identifier: Apache-2.0

// test/data/engine/passage.txt on ISTA shard 1's tokenizer (002-ENGINE/ENGINE/MODEL § Default checks): the fast
// default check of the passage that engine_score and engine_cancel use. Bounds from the Spec.

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "support/passage.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/tokenizer.hpp"

using namespace ttiom::test::engine;

TEST_SUITE("passage") {
    TEST_CASE("passage.txt: UTF-8 with LF ends, 900-1,100 tokens; the cancel prompt is 8,192 ids from BOS") {
        const ttiom::gguf::Reader shard(ttiom::test::require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0));
        const ttiom::Tokenizer tok(shard);
        const std::string text = passage_text(TTIOM_SOURCE_DIR);
        CHECK_FALSE(text.starts_with("\xEF\xBB\xBF"));
        CHECK(text.find('\r') == std::string::npos);
        CHECK(text.ends_with("\n"));
        CHECK(text.find("\n\n\n") == std::string::npos);
        const std::vector<ttiom::TokenId> body = tok.encode(text);  // throws on invalid UTF-8
        MESSAGE("passage: ", body.size(), " tokens");
        CHECK(body.size() >= 900);
        CHECK(body.size() <= 1100);

        const std::vector<ttiom::TokenId> ids = passage_ids(tok, text);
        REQUIRE(ids.size() == body.size() + 1);
        CHECK(ids.front() == tok.bos());
        const std::vector<ttiom::TokenId> prompt = cancel_prompt(ids);
        REQUIRE(prompt.size() == 8192);
        CHECK(prompt.front() == tok.bos());
        CHECK(prompt[ids.size()] == tok.bos());  // the second copy starts with BOS
        CHECK(prompt.back() == ids[(8192 - 1) % ids.size()]);
    }
}
