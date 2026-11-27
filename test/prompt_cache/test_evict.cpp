// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <random>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

struct Recorder : TierHooks {
    std::vector<ObjectRef> evicted, drops;
    std::vector<std::string> removed;
    int stored_count = 0, changed = 0;
    void stored(const ObjectFacts&, const Payload&) override { ++stored_count; }
    bool evicting_host(const ObjectFacts& f, const Payload&) override {
        evicted.push_back(f.object);
        evicted.back().host.reset();  // keeping the Payload would keep its bytes charged
        return false;
    }
    void dropped(const ObjectRef& o) override { drops.push_back(o); }
    void entry_changed(const Entry&) override { ++changed; }
    void entry_removed(std::string_view id) override { removed.emplace_back(id); }
};

bool same(const ObjectRef& a, const ObjectRef& b) { return a.kind == b.kind && a.key == b.key; }

}  // namespace

TEST_CASE("hold: a held object is never evicted; allocate fails while held and live Buffers fill the pool") {
    Clock clock;
    Store s(test_ns(), config(clock, 10 * charge));
    const Chain c(test_ns(), ids(40));
    save(s, c, "a", {32});  // 5 Blocks and a point
    std::optional<Match> m = s.lookup(c, {.max_position = 32});
    REQUIRE(m->cached_tokens == 32);
    REQUIRE(m->hold.objects().size() == 5);  // Blocks 1..4 and the point: Block 5 is free
    std::vector<Buffer> live;
    for (int i = 0; i < 5; ++i) {
        live.push_back(buffer(s));  // the last one evicts Block 5
    }
    CHECK_FALSE(s.object(ObjectKind::block, c.at(40)));
    CHECK_FALSE(s.allocate(1).has_value());
    CHECK(s.stats().used_bytes[0] == 10 * charge);

    s.set_host_capacity(2 * charge);
    CHECK(s.objects(Tier::host).size() == 5);  // nothing held went
    s.set_host_capacity(10 * charge);
    CHECK_FALSE(s.allocate(1).has_value());

    m.reset();
    CHECK(s.allocate(1).has_value());
    CHECK(s.stats().used_bytes[0] <= 10 * charge);
    CHECK(s.objects(Tier::host).size() == 4);
}

TEST_CASE("eviction: a pool of 40 objects filled with 200 over 5 chains evicts LRU, deeper first") {
    Clock clock;
    const std::uint64_t capacity = 40 * charge;
    Store s(test_ns(), config(clock, capacity));
    Recorder hooks;
    s.set_hooks(&hooks);
    std::vector<Chain> chains;
    for (int i = 0; i < 5; ++i) {
        chains.emplace_back(test_ns(), ids(4 * 72, 100000 * (i + 1)));
    }
    std::mt19937 rng(7);
    std::int64_t evictions = 0;
    std::uint64_t evicted_bytes = 0;

    const auto checked_allocate = [&] {
        std::vector<ObjectSummary> before = s.objects(Tier::host);
        for (ObjectSummary& o : before) {
            o.object.host.reset();  // a kept Payload would keep its bytes
        }
        // The listing is the eviction order: ascending last_used, then deeper first, a point before its Block.
        for (std::size_t i = 1; i < before.size(); ++i) {
            const auto &a = before[i - 1], &b = before[i];
            const bool ordered = a.last_used < b.last_used ||
                                 (a.last_used == b.last_used &&
                                  (a.object.position > b.object.position ||
                                   (a.object.position == b.object.position && a.object.kind == ObjectKind::point)));
            REQUIRE(ordered);
        }
        hooks.evicted.clear();
        Buffer b = buffer(s);
        REQUIRE(hooks.evicted.size() <= before.size());
        for (std::size_t i = 0; i < hooks.evicted.size(); ++i) {
            REQUIRE(same(hooks.evicted[i], before[i].object));
        }
        evictions += static_cast<std::int64_t>(hooks.evicted.size());
        for (const ObjectRef& o : hooks.evicted) {
            evicted_bytes += o.bytes;
        }
        REQUIRE(s.stats().used_bytes[0] <= capacity);
        return b;
    };

    int objects = 0;
    for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < 5; ++i) {
            clock.t += 1;
            const Chain& c = chains[static_cast<std::size_t>(i)];
            const std::int32_t kv = (round + 1) * 72;
            Turn t{.id = "c" + std::to_string(i), .chain = &c, .prompt_tokens = kv, .kv_tokens = kv};
            for (std::int32_t p = kv - 72 + B; p <= kv; p += B) {
                t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = checked_allocate()});
            }
            t.points.push_back({.position = kv - 3, .kind = PointKind::prompt_end});
            t.objects.push_back({.kind = ObjectKind::point, .position = kv - 3, .payload = checked_allocate()});
            objects += static_cast<int>(t.objects.size());
            s.commit(std::move(t));
            REQUIRE(s.stats().used_bytes[0] <= capacity);
            clock.t += 1;
            s.lookup(chains[rng() % 5], {.hold = false});
        }
    }
    CHECK(objects == 200);
    CHECK(s.objects(Tier::host).size() <= 40);
    CHECK(s.stats().evictions == evictions);
    CHECK(s.stats().evicted_bytes == evicted_bytes);
    CHECK(evictions >= 160);
    CHECK(s.stats().evictions_by_rank == std::vector<std::int64_t>{evictions});
    // Every evicted object left the index (no lower Tier took it), and its points left their Entries.
    CHECK(hooks.drops.size() == static_cast<std::size_t>(evictions));
    for (const EntryInfo& e : s.entries()) {
        for (const auto& [tiers, bytes] : e.point_tiers) {
            CHECK(tiers == tier_bit(Tier::host));
        }
    }
    CHECK(hooks.stored_count == 200);
}
