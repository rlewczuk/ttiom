// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

std::vector<std::int32_t> positions(const EntryInfo& e) {
    std::vector<std::int32_t> out;
    for (const PointRef& p : e.entry.points) {
        out.push_back(p.position);
    }
    return out;
}

}  // namespace

TEST_CASE("commit: an Entry records its chain, Blocks, points and turn") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(40));
    const Committed out = save(s, c, "a", {20, 37});
    CHECK(out.id == "a");
    CHECK(out.dropped_tokens == 0);
    CHECK(out.stored_tokens == 37);  // the deepest present point
    CHECK(out.expires_at == std::numeric_limits<double>::infinity());
    const auto e = s.entry("a");
    REQUIRE(e);
    CHECK(e->entry.tokens == ids(40));
    CHECK(e->entry.kv_tokens == 40);
    CHECK(e->entry.created == clock.t);
    REQUIRE(e->entry.turns.size() == 1);
    CHECK(e->entry.turns[0].matched == -1);
    CHECK(positions(*e) == std::vector<std::int32_t>{20, 37});
    CHECK(e->block_tiers == std::vector<Tiers>(5, tier_bit(Tier::host)));
    CHECK(e->tiers[0].blocks == 5);
    CHECK(e->tiers[0].points == 2);
    CHECK(e->tiers[0].exclusive == 7 * payload);
    CHECK(s.referrers(ObjectKind::block, c.at(16)) == std::vector<std::string>{"a"});
    CHECK(s.referrers(ObjectKind::point, c.at(37)) == std::vector<std::string>{"a"});
    CHECK(s.stats().entries == 1);
    CHECK(s.stats().blocks[0] == 5);
    CHECK(s.stats().points[0] == 2);
    CHECK(s.stats().stored_tokens == 37);
}

TEST_CASE("commit: a moved head drops the old points past the common prefix") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain first(test_ns(), ids(40));
    save(s, first, "a", {20, 37});
    const auto next_ids = concat(ids(25), ids(15, 900));
    const Chain next(test_ns(), next_ids);
    const Committed out = save(s, next, "a", {39});
    CHECK(out.dropped_tokens == 40 - 25);
    const auto e = s.entry("a");
    REQUIRE(e);
    CHECK(positions(*e) == std::vector<std::int32_t>{20, 39});
    REQUIRE(e->entry.turns.size() == 2);
    CHECK(e->entry.turns[1].matched == 25);
    CHECK(e->entry.points[1].turn == 1);
    // The old Blocks 4 and 5 and the point at 37 are no longer named by `a`.
    CHECK(s.referrers(ObjectKind::block, first.at(32)).empty());
    CHECK(s.referrers(ObjectKind::point, first.at(37)).empty());
    CHECK(s.referrers(ObjectKind::block, first.at(24)) == std::vector<std::string>{"a"});
    CHECK(std::isnan(s.object(ObjectKind::block, first.at(24))->unreferenced_since));
    CHECK(s.object(ObjectKind::block, first.at(32))->unreferenced_since == clock.t);
}

TEST_CASE("commit: a Block committed twice is stored once and the second charge released") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(40));
    save(s, c, "a", {37});
    const std::uint64_t used = s.stats().used_bytes[0];
    CHECK(used == 6 * charge);
    const Committed again = save(s, c, "b", {37});
    CHECK(again.stored_tokens == 0);
    CHECK(s.stats().used_bytes[0] == used);
    CHECK(s.stats().blocks[0] == 5);
    CHECK(s.referrers(ObjectKind::block, c.at(8)) == std::vector<std::string>{"a", "b"});
    CHECK(s.entry("a")->tiers[0].shared == 6 * payload);
    CHECK(s.objects(Tier::host).size() == 6);
    CHECK(s.objects(Tier::host).front().refs == 2);
}

TEST_CASE("commit: a Block saved later joins every chain that names it") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(16));
    Turn t{.id = "a", .chain = &c, .prompt_tokens = 16, .kv_tokens = 16};
    s.commit(std::move(t));
    CHECK(s.entry("a")->block_tiers == std::vector<Tiers>{0, 0});
    save(s, c, "b", {});
    CHECK(s.entry("a")->block_tiers == std::vector<Tiers>(2, tier_bit(Tier::host)));
    CHECK(s.referrers(ObjectKind::block, c.at(16)) == std::vector<std::string>{"a", "b"});
}

TEST_CASE("commit: malformed Turns throw, a Policy that stores nothing makes commit a no-op") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(16));
    CHECK_THROWS_AS(s.commit(Turn{.id = "~x", .chain = &c}), std::invalid_argument);
    CHECK_THROWS_AS(s.commit(Turn{.id = std::string(257, 'x'), .chain = &c}), std::invalid_argument);
    CHECK_THROWS_AS(s.commit(Turn{.id = "a"}), std::invalid_argument);
    CHECK_THROWS_AS(s.commit(Turn{.id = "a", .chain = &c, .prompt_tokens = 4, .kv_tokens = 17}), std::invalid_argument);
    Turn off_boundary = turn(s, c, "a", {});
    off_boundary.objects[0].position = 7;
    CHECK_THROWS_AS(s.commit(std::move(off_boundary)), std::invalid_argument);
    CHECK(s.stats().entries == 0);

    struct Nothing : Policy {
        bool stores(std::int32_t) const override { return false; }
    };
    Store none(test_ns(), config(clock), std::make_unique<Nothing>());
    CHECK_FALSE(none.stores(16));
    const Committed out = save(none, c, "a", {16});
    CHECK(out.id.empty());
    CHECK(none.stats().entries == 0);
    CHECK(none.stats().used_bytes[0] == 0);
}

TEST_CASE("commit: an Entry name is up to 256 code points, whatever its bytes") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(16));
    std::string cjk;
    for (int i = 0; i < 100; ++i) {
        cjk += "\u6f22";  // 3 bytes in UTF-8: 300 bytes in all
    }
    CHECK(save(s, c, cjk, {16}).id == cjk);
    CHECK(s.fork(cjk + "-fork", cjk, {}) == Status::ok);
    CHECK(s.set_ttl(cjk, {.mode = Ttl::fixed, .seconds = 60}) == Status::ok);
    std::string long_name;
    for (int i = 0; i < 257; ++i) {
        long_name += "\u00e9";  // 2 bytes each
    }
    CHECK_THROWS_AS(s.commit(Turn{.id = long_name, .chain = &c}), std::invalid_argument);
    CHECK(s.fork(long_name, cjk, {}) == Status::invalid);
}

TEST_CASE("commit: an anonymous Turn continues the Entry whose last prompt prefixes it") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const auto system = ids(8, 1);
    const auto user1 = concat(system, ids(8, 100));
    const Chain c1(test_ns(), user1);
    const Committed a = save(s, c1, "", {16}, -1, "g");
    CHECK(a.id == "~" + c1.at(16).hex());
    CHECK(s.entry(a.id)->entry.anonymous());

    // The next turn of that Conversation: its prompt extends the first one.
    const Chain c2(test_ns(), concat(user1, ids(8, 200)));
    const Committed a2 = save(s, c2, "", {24}, -1, "g");
    CHECK(a2.id == a.id);
    CHECK(a2.dropped_tokens == 0);
    CHECK(s.entry(a.id)->entry.turns.size() == 2);

    // Another Conversation sharing only the system prompt (one Block) is a new Entry.
    const Chain other(test_ns(), concat(system, ids(8, 300)));
    const Committed b = save(s, other, "", {16}, -1, "g");
    CHECK(b.id != a.id);
    CHECK(s.stats().entries == 2);
    CHECK(s.referrers(ObjectKind::block, c1.at(8)).size() == 2);
    // A new prompt in another group gets the id of its prompt.
    const Chain third(test_ns(), concat(system, ids(8, 400)));
    CHECK(save(s, third, "", {16}, -1, "h").id == "~" + third.at(16).hex());
}

TEST_CASE("commit: an anonymous Turn whose prompt id is taken creates its own Entry with a fresh id") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const auto p = ids(16, 1);
    const Chain first(test_ns(), p);
    const Chain longer(test_ns(), concat(p, ids(16, 100)));
    const Committed a = save(s, first, "", {16}, -1, "g");
    save(s, longer, "", {32}, -1, "g");  // A's head moves past P

    // A second Conversation sends P in the same group: A's last prompt (32 tokens) does not prefix it.
    const Committed b = save(s, first, "", {16}, -1, "g");
    CHECK(b.id != a.id);
    CHECK(b.id.size() == 33);
    CHECK(b.id[0] == '~');
    CHECK(b.id.find_first_not_of("0123456789abcdef", 1) == std::string::npos);
    CHECK(b.dropped_tokens == 0);
    CHECK(s.stats().entries == 2);
    REQUIRE(s.entry(a.id));
    CHECK(s.entry(a.id)->entry.tokens.size() == 32);  // A keeps its Q turn
    CHECK(s.entry(a.id)->entry.turns.size() == 2);
    CHECK(s.referrers(ObjectKind::block, longer.at(32)) == std::vector<std::string>{a.id});

    // The same prompt in group h: an Entry of h, not g's moved back.
    const Committed h = save(s, first, "", {16}, -1, "h");
    CHECK(h.id != a.id);
    CHECK(h.id != b.id);
    CHECK(h.id.size() == 33);
    CHECK(s.stats().entries == 3);
    CHECK(s.stats().groups == 2);
    CHECK(s.entry(h.id)->entry.group == "h");
    CHECK(s.entry(a.id)->entry.group == "g");
    CHECK(s.entry(a.id)->entry.tokens.size() == 32);

    // Each continues as its own Entry.
    const Chain h2(test_ns(), concat(p, ids(8, 500)));
    CHECK(save(s, h2, "", {24}, -1, "h").id == h.id);
    CHECK(s.stats().entries == 3);
}

TEST_CASE("commit: a ninth anonymous Entry in a group removes its least recently used one") {
    Clock clock;
    Store s(test_ns(), config(clock));
    std::vector<std::string> made;
    std::vector<Chain> chains;
    chains.reserve(9);
    for (int i = 0; i < 9; ++i) {
        chains.emplace_back(test_ns(), ids(16, 1000 * (i + 1)));
        clock.t += 1;
        made.push_back(save(s, chains.back(), "", {16}, -1, "g").id);
        if (i == 3) {
            clock.t += 1;
            save(s, chains[0], "", {16}, -1, "g");  // touches the first: the second is now the oldest
        }
    }
    CHECK(s.stats().entries == 8);
    CHECK(s.entry(made[0]));
    CHECK_FALSE(s.entry(made[1]));
    // Its objects stay, unreferenced (the orphan rule decides).
    const auto orphan = s.object(ObjectKind::block, chains[1].at(8));
    REQUIRE(orphan);
    CHECK(orphan->refs == 0);
    CHECK(orphan->unreferenced_since == clock.t);
}

TEST_CASE("commit: named Entries beyond eight in a group remove nothing") {
    Clock clock;
    Store s(test_ns(), config(clock));
    for (int i = 0; i < 10; ++i) {
        const Chain c(test_ns(), ids(16, 1000 * (i + 1)));
        save(s, c, "n" + std::to_string(i), {16}, -1, "g");
    }
    CHECK(s.stats().entries == 10);
    CHECK(s.stats().groups == 1);
}
