// SPDX-License-Identifier: Apache-2.0

// Threads (acceptance 9): compile on 4 threads at once from one Vocabulary, and one Matcher per thread on one
// shared Grammar over the same items; every mask agrees. Run under TSan by hand (plan.md § Verification).

#include <doctest/doctest.h>

#include <cstdint>
#include <thread>
#include <vector>

#include "check.hpp"
#include "grammars.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "vocab.hpp"

using ttiom::grammar::compile;
using ttiom::grammar::Grammar;
using ttiom::grammar::Matcher;
using ttiom::grammar::Vocabulary;
namespace tg = ttiom::test::grammar;

TEST_CASE("threads: compile and match on 4 threads, all masks agree") {
    const auto tokens = tg::hand_tokens();
    const Vocabulary v(tokens, tg::hand_eos);
    const Grammar shared = compile(tg::json_grammar, v);
    const std::vector<std::int32_t> ids =
        tg::encode(tokens, {{"{\"a\": [1, 2.5e-3, true], \"b\": {\"c\": \"x\\n中\"}}"}});

    constexpr int n = 4;
    std::vector<std::vector<std::vector<std::uint64_t>>> masks(n), own(n);
    std::vector<char> ok(n, 1);  // not vector<bool>: its elements share words, so writes from threads would race
    std::vector<std::thread> threads;
    threads.reserve(n);
    for (int t = 0; t < n; ++t) {
        threads.emplace_back([&, t] {
            const Grammar mine = compile(tg::json_grammar, v);
            Matcher a(shared), b(mine);
            for (const std::int32_t id : ids) {
                masks[t].push_back(tg::mask_of(a, v));
                own[t].push_back(tg::mask_of(b, v));
                if (!a.accept(id) || !b.accept(id)) {
                    ok[t] = 0;
                }
            }
            if (!a.accepting() || !b.accepting()) {
                ok[t] = 0;
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    for (int t = 0; t < n; ++t) {
        CHECK(ok[t]);
        CHECK(masks[t] == masks[0]);
        CHECK(own[t] == masks[0]);
    }
    REQUIRE(masks[0].size() == ids.size());
    Matcher m(shared);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        CHECK(masks[0][i] == tg::brute_mask(m, v));
        REQUIRE(m.accept(ids[i]));
    }
}
