// SPDX-License-Identifier: Apache-2.0

#include <map>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

// A lower Tier that queues every evicted payload for writing (and writes it at once: it keeps no Payload).
struct Queue : TierHooks {
    std::vector<std::pair<ObjectRef, std::uint64_t>> writes;
    std::vector<ObjectRef> drops;
    int stored_count = 0;
    void stored(const ObjectFacts&, const Payload&) override { ++stored_count; }
    bool evicting_host(const ObjectFacts& f, const Payload& p) override {
        ObjectRef o = f.object;
        o.host.reset();
        writes.emplace_back(o, p->size());
        return true;
    }
    void dropped(const ObjectRef& o) override { drops.push_back(o); }
    void entry_changed(const Entry&) override {}
    void entry_removed(std::string_view) override {}
};

}  // namespace

TEST_CASE("lower: a queued write is in no Tier until mark reports it") {
    Clock clock;
    Store s(test_ns(), config(clock, 3 * charge));
    Queue q;
    s.set_hooks(&q);
    const Chain c(test_ns(), ids(17));
    save(s, c, "a", {16}, 16);  // Blocks 1, 2 and the point at 16 fill the pool
    CHECK(q.stored_count == 3);
    CHECK(s.lookup(c, dry()).cached_tokens == 16);
    clock.t += 1;
    std::optional<Buffer> b = s.allocate(1);  // evicts the point (deepest, a point first)
    REQUIRE(b);
    REQUIRE(q.writes.size() == 1);
    CHECK(q.writes[0].first.kind == ObjectKind::point);
    CHECK(q.writes[0].second == payload);
    CHECK(s.stats().used_bytes[0] == 3 * charge);  // 2 Blocks and the new Buffer
    const auto queued = s.object(ObjectKind::point, c.at(16));
    REQUIRE(queued);
    CHECK(queued->object.tiers == 0);
    CHECK(s.lookup(c, dry()).cached_tokens == 0);

    q.writes.clear();  // written
    CHECK(s.mark(Tier::ssd, ObjectKind::point, c.at(16), true) == Status::ok);
    CHECK(s.stats().points[1] == 1);
    CHECK(s.stats().used_bytes[1] == payload);
    Match m = s.lookup(c);
    CHECK(m.cached_tokens == 16);
    CHECK(m.tier == Tier::ssd);
    REQUIRE(m.hold.objects().size() == 3);
    CHECK_FALSE(m.hold.objects()[2].host);

    b.reset();
    CHECK(s.attach(m.hold, 2, buffer(s)) == Status::ok);
    CHECK(m.hold.objects()[2].host);
    CHECK(s.object(ObjectKind::point, c.at(16))->object.tiers == (tier_bit(Tier::host) | tier_bit(Tier::ssd)));
    s.set_host_capacity(8 * charge);  // room for the Buffers attach refuses
    CHECK(s.attach(m.hold, 2, buffer(s)) == Status::exists);
    CHECK(s.attach(m.hold, 0, buffer(s)) == Status::exists);

    CHECK(s.mark(Tier::ssd, ObjectKind::block, Key{.lo = 1}, true) == Status::not_found);
    CHECK(s.mark(Tier::ssd, ObjectKind::point, c.at(16), false) == Status::ok);
    CHECK(s.object(ObjectKind::point, c.at(16))->object.tiers == tier_bit(Tier::host));
}

TEST_CASE("lower: a failed write drops the record") {
    Clock clock;
    Store s(test_ns(), config(clock, 3 * charge));
    Queue q;
    s.set_hooks(&q);
    const Chain c(test_ns(), ids(17));
    save(s, c, "a", {16}, 16);
    REQUIRE(s.allocate(1));
    REQUIRE(q.writes.size() == 1);
    CHECK(s.mark(Tier::ssd, ObjectKind::point, c.at(16), false) == Status::ok);
    CHECK_FALSE(s.object(ObjectKind::point, c.at(16)));
    REQUIRE(q.drops.size() == 1);
    CHECK(s.entry("a")->entry.points.empty());
}

TEST_CASE("lower: restored Entries and objects from a lower Tier are found, then attached") {
    Clock clock;
    Store first(test_ns(), config(clock));
    const Chain c(test_ns(), ids(17));
    save(first, c, "a", {16}, 16);
    const Entry saved = first.entry("a")->entry;

    Store s(test_ns(), config(clock));
    s.restore_entry(saved);
    s.insert_lower(Tier::ssd, ObjectKind::block, c.at(8), 8, payload, 900);
    s.insert_lower(Tier::ssd, ObjectKind::block, c.at(16), 16, payload, 900);
    s.insert_lower(Tier::ssd, ObjectKind::point, c.at(16), 16, payload, 900);
    CHECK(s.stats().blocks[1] == 2);
    CHECK(s.stats().used_bytes[0] == 0);
    CHECK(s.entry("a")->block_tiers == std::vector<Tiers>(2, tier_bit(Tier::ssd)));
    CHECK(s.object(ObjectKind::block, c.at(8))->refs == 1);
    CHECK(s.object(ObjectKind::block, c.at(8))->last_used == 900);

    Match m = s.lookup(c);
    CHECK(m.cached_tokens == 16);
    CHECK(m.tier == Tier::ssd);
    REQUIRE(m.hold.objects().size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(s.attach(m.hold, i, buffer(s)) == Status::ok);
    }
    CHECK(s.attach(m.hold, 3, buffer(s)) == Status::invalid);
    CHECK(s.stats().used_bytes[0] == 3 * charge);
    const auto ssd = s.objects(Tier::ssd);
    CHECK(ssd.size() == 3);
    CHECK(ssd[0].pinned);
    // A lower object never named by an Entry is unreferenced from its insertion.
    s.insert_lower(Tier::ssd, ObjectKind::block, Key{.lo = 1, .hi = 2}, 8, payload, 900);
    CHECK(s.object(ObjectKind::block, Key{.lo = 1, .hi = 2})->unreferenced_since == clock.t);
}

TEST_CASE("lower: a restored Entry's turns past its tokens are left out, and its head clamped") {
    Clock clock;
    Store first(test_ns(), config(clock));
    const Chain c(test_ns(), ids(16));
    const Committed out = save(first, c, "", {16}, -1, "g");
    Entry e = first.entry(out.id)->entry;
    e.turns.push_back({.prompt_end = 0, .prompt_tokens = 100, .generation_end = 120, .matched = 16});
    e.prompt_tokens = 100;
    e.kv_tokens = 120;

    Store s(test_ns(), config(clock));
    s.restore_entry(e);
    const auto r = s.entry(out.id);
    REQUIRE(r);
    CHECK(r->entry.turns.size() == 1);
    CHECK(r->entry.prompt_tokens == 16);
    CHECK(r->entry.kv_tokens == 16);
    // The next anonymous turn of that Conversation reads only the kept turn's prompt.
    const Chain next(test_ns(), concat(ids(16), ids(8, 300)));
    CHECK(save(s, next, "", {24}, -1, "g").id == out.id);
}

TEST_CASE("lower: a second Hold over a loaded object takes its payload by attach") {
    Clock clock;
    Store first(test_ns(), config(clock));
    const Chain c(test_ns(), ids(17));
    save(first, c, "a", {16}, 16);
    Store s(test_ns(), config(clock));
    s.restore_entry(first.entry("a")->entry);
    s.insert_lower(Tier::ssd, ObjectKind::block, c.at(8), 8, payload, 900);
    s.insert_lower(Tier::ssd, ObjectKind::block, c.at(16), 16, payload, 900);
    s.insert_lower(Tier::ssd, ObjectKind::point, c.at(16), 16, payload, 900);

    Match a = s.lookup(c), b = s.lookup(c);
    REQUIRE(a.hold.objects().size() == 3);
    CHECK(s.attach(b.hold, 0) == Status::not_found);  // no host payload yet
    CHECK(s.attach(a.hold, 0, buffer(s)) == Status::ok);
    CHECK(s.attach(b.hold, 0) == Status::ok);
    CHECK(b.hold.objects()[0].host == a.hold.objects()[0].host);
    CHECK((b.hold.objects()[0].tiers & tier_bit(Tier::host)) != 0);
    // A raced load: the Buffer is refused, but the Hold gets the payload already there.
    CHECK(s.attach(a.hold, 1, buffer(s)) == Status::ok);
    CHECK_FALSE(b.hold.objects()[1].host);
    CHECK(s.attach(b.hold, 1, buffer(s)) == Status::exists);
    CHECK(b.hold.objects()[1].host == a.hold.objects()[1].host);
    CHECK(s.attach(b.hold, 3) == Status::invalid);
}

TEST_CASE("lower: padded spans the charged bytes, its tail zero") {
    Clock clock;
    Store s(test_ns(), config(clock));
    Buffer b = buffer(s, 5000);
    CHECK(b.padded().size() == 8192);
    CHECK(b.padded().data() == b.span().data());
    const Buffer& cb = b;
    CHECK(cb.padded().size() == 8192);
    CHECK(std::all_of(cb.padded().begin() + 5000, cb.padded().end(), [](std::byte x) { return x == std::byte{0}; }));
}
