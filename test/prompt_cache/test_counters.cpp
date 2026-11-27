// SPDX-License-Identifier: Apache-2.0

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

TEST_CASE("counters: stats() sums what the calls returned") {
    struct Bytes : TierHooks {
        std::int64_t evictions = 0;
        std::uint64_t bytes = 0;
        void stored(const ObjectFacts&, const Payload&) override {}
        bool evicting_host(const ObjectFacts& f, const Payload&) override {
            ++evictions;
            bytes += f.object.bytes;
            return false;
        }
        void dropped(const ObjectRef&) override {}
        void entry_changed(const Entry&) override {}
        void entry_removed(std::string_view) override {}
    } hooks;
    Clock clock;
    Store s(test_ns(), config(clock, 12 * charge));
    s.set_hooks(&hooks);
    std::int64_t lookups = 0, hits = 0, matched = 0, cached = 0, stored = 0;
    const auto look = [&](const Chain& c, LookupOptions o = {}) {
        const Match m = s.lookup(c, o);
        if (o.touch) {
            ++lookups;
            hits += m.cached_tokens > 0;
            matched += m.matched_tokens;
            cached += m.cached_tokens;
        }
    };
    std::vector<Chain> chains;
    for (int i = 0; i < 4; ++i) {
        chains.emplace_back(test_ns(), ids(33, 100 * (i + 1)));
    }
    for (int i = 0; i < 4; ++i) {
        clock.t += 1;
        look(chains[static_cast<std::size_t>(i)]);  // a miss first
        stored += save(s, chains[static_cast<std::size_t>(i)], "e" + std::to_string(i), {13, 29}, 32).stored_tokens;
        look(chains[static_cast<std::size_t>(i)]);
        look(chains[0], {.max_position = 20});
        look(chains[1], dry());  // a dry run counts nothing
        stored += save(s, chains[0], "e0", {31}, 32).stored_tokens;
    }
    const Stats st = s.stats();
    CHECK(st.lookups == lookups);
    CHECK(st.hits == hits);
    CHECK(st.matched_tokens == matched);
    CHECK(st.cached_tokens == cached);
    CHECK(st.stored_tokens == stored);
    CHECK(st.evictions == hooks.evictions);
    CHECK(st.evicted_bytes == hooks.bytes);
    CHECK(hooks.evictions > 0);
    CHECK(stored > 0);
    CHECK(hits > 0);
    CHECK(st.entries == 4);
    CHECK(st.groups == 1);
    CHECK(st.metadata_bytes > 0);
    CHECK(st.ns == test_ns());
}
