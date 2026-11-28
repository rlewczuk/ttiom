// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstring>
#include <string>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

// a and b share 3 Blocks, then diverge by 2 Blocks each, with a point near each end.
struct Forked {
    Clock clock;
    Store s{test_ns(), config(clock)};
    Chain a{test_ns(), concat(ids(24), ids(16, 500))};
    Chain b{test_ns(), concat(ids(24), ids(16, 800))};
    Forked() {
        save(s, a, "a", {37});
        save(s, b, "b", {38});
    }
};

}  // namespace

TEST_CASE("forks: shared Blocks are stored once and removing one fork frees only its own") {
    Forked f;
    Store& s = f.s;
    CHECK(s.stats().used_bytes[0] == 7 * charge + 2 * charge);
    const auto a = s.entry("a");
    REQUIRE(a);
    CHECK(a->tiers[0].shared == 3 * payload);
    CHECK(a->tiers[0].exclusive == 2 * payload + payload);  // its 2 Blocks and its point
    const std::uint64_t b_exclusive = s.entry("b")->tiers[0].exclusive;
    CHECK(b_exclusive == 3 * payload);

    std::uint64_t freed = 0;
    CHECK(s.remove("b", &freed) == Status::ok);
    CHECK(freed == b_exclusive);
    CHECK(s.stats().used_bytes[0] == 6 * charge);
    CHECK_FALSE(s.object(ObjectKind::point, f.b.at(38)));
    CHECK(s.object(ObjectKind::block, f.b.at(24)));
    CHECK(s.entry("a")->tiers[0].exclusive == 6 * payload);
    CHECK(s.lookup(f.a).cached_tokens == 37);
    CHECK(s.remove("b") == Status::not_found);
}

TEST_CASE("forks: remove leaves the held objects it would drop, unreferenced, to the sweep") {
    Forked f;
    Store& s = f.s;
    std::uint64_t freed = 0;
    {
        const Match m = s.lookup(f.b);
        REQUIRE(m.cached_tokens == 38);
        CHECK(s.remove("b", &freed) == Status::ok);
        const auto point = s.object(ObjectKind::point, f.b.at(38));
        REQUIRE(point);  // pinned: kept
        CHECK(point->refs == 0);
        CHECK(point->unreferenced_since == f.clock.t);
        CHECK(freed == payload);  // the unheld Block 5 only: Block 4 and the point are held
        CHECK_FALSE(s.object(ObjectKind::block, f.b.at(40)));
        CHECK(s.object(ObjectKind::block, f.b.at(32)));
    }
    CHECK_FALSE(s.object(ObjectKind::point, f.b.at(38))->pinned);
}

TEST_CASE("forks: fork copies an Entry for no bytes; a replaced fork's own objects become unreferenced") {
    Forked f;
    Store& s = f.s;
    const std::uint64_t used = s.stats().used_bytes[0];
    f.clock.t += 5;
    CHECK(s.fork("c", "a", {}) == Status::ok);
    CHECK(s.stats().used_bytes[0] == used);
    const auto c = s.entry("c");
    REQUIRE(c);
    CHECK(c->entry.parent == "a");
    CHECK(c->entry.tokens == s.entry("a")->entry.tokens);
    CHECK(c->entry.created == f.clock.t);
    CHECK(c->entry.points.size() == 1);
    CHECK(c->tiers[0].shared == 6 * payload);
    CHECK(s.referrers(ObjectKind::point, f.a.at(37)) == std::vector<std::string>{"a", "c"});

    // c grows a Block and a point of its own.
    const Chain longer(test_ns(), concat(concat(ids(24), ids(16, 500)), ids(8, 1200)));
    Turn t{.id = "c", .chain = &longer, .prompt_tokens = 48, .kv_tokens = 48};
    t.points.push_back({.position = 45});
    t.objects.push_back({.kind = ObjectKind::block, .position = 48, .payload = buffer(s)});
    t.objects.push_back({.kind = ObjectKind::point, .position = 45, .payload = buffer(s)});
    s.commit(std::move(t));
    f.clock.t += 5;
    CHECK(s.fork("c", "b", {.mode = Ttl::fixed, .seconds = 60}) == Status::ok);
    CHECK(s.entry("c")->entry.parent == "b");
    CHECK(s.entry("c")->entry.tokens == s.entry("b")->entry.tokens);
    CHECK(s.entry("c")->entry.ttl.mode == Ttl::fixed);
    for (const auto& [kind, r] : {std::pair{ObjectKind::block, 48}, std::pair{ObjectKind::point, 45}}) {
        const auto o = s.object(kind, longer.at(r));
        REQUIRE(o);
        CHECK(o->refs == 0);
        CHECK(o->unreferenced_since == f.clock.t);
    }
    CHECK(s.referrers(ObjectKind::point, f.a.at(37)) == std::vector<std::string>{"a"});

    CHECK(s.fork("a", "a", {.mode = Ttl::never}) == Status::ok);
    CHECK(s.entry("a")->entry.ttl.mode == Ttl::never);
    CHECK(s.entry("a")->entry.parent.empty());
    CHECK(s.fork("~x", "a", {}) == Status::invalid);
    CHECK(s.fork("", "a", {}) == Status::invalid);
    CHECK(s.fork("d", "nope", {}) == Status::not_found);
}

TEST_CASE("forks: discard of a held Block removes it from lookup, the Hold's bytes stay readable") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(40));
    Turn t = turn(s, c, "a", {37});
    std::memset(t.objects[0].payload.span().data(), 0x5a, payload);
    s.commit(std::move(t));
    const Match m = s.lookup(c);
    REQUIRE(m.cached_tokens == 37);
    CHECK(s.discard(ObjectKind::block, c.at(8)) == Status::ok);
    CHECK(s.discard(ObjectKind::block, c.at(8)) == Status::not_found);
    CHECK(s.lookup(c, dry()).blocks == 0);
    CHECK(s.lookup(c, dry()).cached_tokens == 0);
    CHECK(m.hold.objects()[0].host->span()[63] == std::byte{0x5a});
    CHECK(s.stats().used_bytes[0] == 6 * charge);  // the Hold keeps the discarded bytes
}

TEST_CASE("entries: a point that leaves every Tier leaves its Entries") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(40));
    save(s, c, "a", {20, 37});
    save(s, c, "b", {37});
    CHECK(s.discard(ObjectKind::point, c.at(37)) == Status::ok);
    CHECK(s.entry("a")->entry.points.size() == 1);
    CHECK(s.entry("a")->entry.points[0].position == 20);
    CHECK(s.entry("b")->entry.points.empty());
    CHECK(s.referrers(ObjectKind::point, c.at(37)).empty());
}

TEST_CASE("entries: add_points adds to the last turn when the chain matches the head") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(40));
    save(s, c, "a", {37});
    std::vector<NewObject> objects;
    objects.push_back({.kind = ObjectKind::point, .position = 30, .payload = buffer(s)});
    CHECK(s.add_points("a", c, {{.position = 30, .kind = PointKind::render}}, std::move(objects)) == Status::ok);
    const auto e = s.entry("a");
    REQUIRE(e->entry.points.size() == 2);
    CHECK(e->entry.points[1].position == 30);
    CHECK(e->entry.points[1].kind == PointKind::render);
    CHECK(e->entry.points[1].turn == 0);
    CHECK(s.lookup(c, {.max_position = 33, .touch = false, .hold = false}).cached_tokens == 30);

    // A render that differs at 20: the chain must equal the head up to the deepest new point.
    const Chain other(test_ns(), concat(ids(20), ids(20, 900)));
    std::vector<NewObject> bad;
    bad.push_back({.kind = ObjectKind::point, .position = 25, .payload = buffer(s)});
    CHECK(s.add_points("a", other, {{.position = 25, .kind = PointKind::render}}, std::move(bad)) == Status::invalid);
    CHECK(s.add_points("a", other, {{.position = 20, .kind = PointKind::render}}, {}) == Status::ok);
    CHECK(s.add_points("nope", c, {}, {}) == Status::not_found);
    CHECK(s.add_points("a", c, {{.position = 41}}, {}) == Status::invalid);
}

TEST_CASE("entries: set_ttl takes an explicit TTL and is a use; entries() leaves the tokens out") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(16));
    save(s, c, "a", {});
    clock.t += 7;
    CHECK(s.set_ttl("a", {}) == Status::invalid);
    CHECK(s.set_ttl("b", {.mode = Ttl::never}) == Status::not_found);
    CHECK(s.set_ttl("a", {.mode = Ttl::fixed, .seconds = 30}) == Status::ok);
    const auto e = s.entry("a");
    CHECK(e->entry.ttl.mode == Ttl::fixed);
    CHECK(e->entry.ttl.seconds == 30);
    CHECK(e->entry.last_used == clock.t);
    const auto all = s.entries();
    REQUIRE(all.size() == 1);
    CHECK(all[0].entry.tokens.empty());
    CHECK(all[0].head_tokens == 16);
    CHECK(s.entry("a")->head_tokens == 16);
    CHECK(all[0].entry.kv_tokens == 16);
    CHECK(all[0].block_tiers.size() == 2);
}

TEST_CASE("entries: with 1,000 forks of one Entry, each lists the same shared/exclusive bytes as with 2") {
    Forked f;
    Store& s = f.s;
    CHECK(s.fork("c1", "a", {}) == Status::ok);
    const auto two = s.entries();
    for (int k = 2; k <= 1000; ++k) {
        REQUIRE(s.fork("c" + std::to_string(k), "a", {}) == Status::ok);
    }
    const auto many = s.entries();
    REQUIRE(many.size() == 1002);
    for (const EntryInfo& e : many) {
        CAPTURE(e.entry.id);
        const std::string& id = e.entry.id;
        const EntryInfo& want = *std::find_if(two.begin(), two.end(), [&](const EntryInfo& x) {
            return x.entry.id == (id.starts_with("c") ? "c1" : id);
        });
        CHECK(e.tiers[0].shared == want.tiers[0].shared);
        CHECK(e.tiers[0].exclusive == want.tiers[0].exclusive);
        CHECK(e.head_tokens == 40);
    }
    // a and its forks share everything; b keeps its own suffix.
    CHECK(two[0].entry.id == "a");
    CHECK(two[0].tiers[0].exclusive == 0);
    CHECK(two[0].tiers[0].shared == 6 * payload);
}
