// SPDX-License-Identifier: Apache-2.0

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

Key colliding(Key, std::span<const std::int32_t>) { return {.lo = 42, .hi = 42}; }

}  // namespace

TEST_CASE("lookup: Blocks count up to the first absent one") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(48));
    save(s, c, "a", {}, 40);
    CHECK(s.lookup(c, dry()).blocks == 5);
    REQUIRE(s.discard(ObjectKind::block, c.at(24)) == Status::ok);
    const Match m = s.lookup(c, dry());
    CHECK(m.blocks == 2);
    CHECK(m.cached_tokens == 0);
    CHECK(m.matched_tokens == 16);
    CHECK(m.hold.empty());
}

TEST_CASE("lookup: with Blocks 1..5 committed and Block 3 evicted, blocks = 2") {
    // Block 3 ranks first, so the next allocate on a full pool evicts it alone.
    struct Third : Policy {
        int rank(const ObjectFacts& f, double) const override {
            return f.object.kind == ObjectKind::block && f.object.position == 3 * B ? 0 : 1;
        }
    };
    Clock clock;
    Store s(test_ns(), config(clock, 5 * charge), std::make_unique<Third>());
    const Chain c(test_ns(), ids(48));
    save(s, c, "a", {}, 40);
    REQUIRE(s.lookup(c, dry()).blocks == 5);
    const Buffer b = buffer(s);
    CHECK(s.stats().evictions == 1);
    CHECK_FALSE(s.object(ObjectKind::block, c.at(3 * B)));
    const Match m = s.lookup(c, dry());
    CHECK(m.blocks == 2);
    CHECK(m.matched_tokens == 2 * B);
}

TEST_CASE("lookup: the deepest point at even or odd R, within max_position and behind present Blocks") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(48));
    save(s, c, "a", {13, 20, 27, 34}, 40);
    const auto at = [&](std::int32_t max_position) {
        return s.lookup(c, {.max_position = max_position, .touch = false, .hold = false});
    };
    CHECK(s.lookup(c, dry()).cached_tokens == 34);
    CHECK(at(33).cached_tokens == 27);
    CHECK(at(26).cached_tokens == 20);
    CHECK(at(19).cached_tokens == 13);
    CHECK(at(12).cached_tokens == 0);
    const Match m = at(26);
    CHECK(m.blocks == 5);
    CHECK(m.matched_tokens == 40);  // max(m·B, cached)

    // A shorter chain: never beyond its own size − 1.
    const Chain short_chain(test_ns(), ids(28));
    CHECK(s.lookup(short_chain, dry()).cached_tokens == 27);
    CHECK(s.lookup(short_chain, dry()).blocks == 3);

    REQUIRE(s.discard(ObjectKind::block, c.at(24)) == Status::ok);  // 27 and 34 now lack Block 3
    const Match gap = s.lookup(c, dry());
    CHECK(gap.blocks == 2);
    CHECK(gap.cached_tokens == 20);
    CHECK(gap.matched_tokens == 20);
}

TEST_CASE("lookup: under a colliding hasher, differing ids are a miss") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain a(test_ns(), ids(16), colliding);
    save(s, a, "a", {12}, 16);
    // Every Block key collides: the record holds Block 1's ids, so Block 2 of `a` is a mismatch.
    const Match same = s.lookup(a, dry());
    CHECK(same.blocks == 1);
    CHECK(same.cached_tokens == 12);
    // Block 1 shared, then different ids: the point (same key) is a miss.
    const Chain b(test_ns(), concat(ids(8), ids(8, 500)), colliding);
    const Match pb = s.lookup(b, dry());
    CHECK(pb.blocks == 1);
    CHECK(pb.cached_tokens == 0);
    // Different from the start: the Block (same key) is a miss.
    const Chain other(test_ns(), ids(16, 700), colliding);
    CHECK(s.lookup(other, dry()).blocks == 0);
}

TEST_CASE("lookup: covered Blocks are neither required nor held") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(48));
    Turn t{.id = "a", .chain = &c, .prompt_tokens = 40, .kv_tokens = 40};
    t.points.push_back({.position = 35, .kind = PointKind::generation_end});
    t.objects.push_back({.kind = ObjectKind::block, .position = 32, .payload = buffer(s)});
    t.objects.push_back({.kind = ObjectKind::point, .position = 35, .payload = buffer(s)});
    s.commit(std::move(t));

    CHECK(s.lookup(c, dry()).blocks == 0);
    const Match m = s.lookup(c, {.covered = 3 * B});
    CHECK(m.blocks == 4);
    CHECK(m.cached_tokens == 35);
    CHECK(m.tier == Tier::host);
    REQUIRE(m.hold.objects().size() == 2);
    CHECK(m.hold.objects()[0].kind == ObjectKind::block);
    CHECK(m.hold.objects()[0].position == 32);
    CHECK(m.hold.objects()[0].key == c.at(32));
    CHECK(m.hold.objects()[1].kind == ObjectKind::point);
    CHECK(m.hold.objects()[1].position == 35);
    CHECK(m.hold.objects()[0].host);
    const auto ids0 = m.hold.tokens(0), ids1 = m.hold.tokens(1);
    CHECK(std::vector<std::int32_t>(ids0.begin(), ids0.end()) == ids(8, 25));
    CHECK(std::vector<std::int32_t>(ids1.begin(), ids1.end()) == ids(3, 33));
    CHECK(s.object(ObjectKind::block, c.at(32))->pinned);
}

TEST_CASE("lookup: covered Blocks that are present are touched, not held") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(48));
    save(s, c, "a", {37}, 40);
    clock.t += 1000;
    const Match m = s.lookup(c, {.covered = 3 * B});
    CHECK(m.blocks == 5);
    CHECK(m.cached_tokens == 37);
    for (std::int32_t p = B; p <= 5 * B; p += B) {
        CHECK(s.object(ObjectKind::block, c.at(p))->last_used == clock.t);
    }
    CHECK(s.object(ObjectKind::point, c.at(37))->last_used == clock.t);
    REQUIRE(m.hold.objects().size() == 2);  // Block 4 and the point
    CHECK(m.hold.objects()[0].position == 32);
    CHECK_FALSE(s.object(ObjectKind::block, c.at(8))->pinned);
    CHECK(s.object(ObjectKind::block, c.at(32))->pinned);
}

TEST_CASE("lookup: touch refreshes the prefix's objects, hold pins Blocks 1..R/B and the point") {
    Clock clock;
    Store s(test_ns(), config(clock));
    const Chain c(test_ns(), ids(48));
    save(s, c, "a", {20, 37}, 40);
    clock.t += 10;
    CHECK(s.lookup(c, {.max_position = 20, .hold = false}).cached_tokens == 20);
    CHECK(s.object(ObjectKind::block, c.at(40))->last_used == clock.t);  // Blocks 1..m
    CHECK(s.object(ObjectKind::point, c.at(20))->last_used == clock.t);
    CHECK(s.object(ObjectKind::point, c.at(37))->last_used == clock.t - 10);
    {
        const Match m = s.lookup(c);
        CHECK(m.cached_tokens == 37);
        CHECK(m.hold.objects().size() == 5);  // Blocks 1..4 and the point
        CHECK(s.object(ObjectKind::block, c.at(32))->pinned);
        CHECK_FALSE(s.object(ObjectKind::block, c.at(40))->pinned);
        CHECK_FALSE(s.object(ObjectKind::point, c.at(20))->pinned);
    }
    CHECK_FALSE(s.object(ObjectKind::block, c.at(32))->pinned);
}
