// SPDX-License-Identifier: Apache-2.0

#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "support.hpp"
#include "ttiom/prompt_cache/retention.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

constexpr double day = 86400;
constexpr double inf = std::numeric_limits<double>::infinity();

// Short prompts store, so the cases stay small; min_tokens has its own case.
RetentionConfig small(RetentionConfig c = {}) {
    c.min_tokens = 1;
    return c;
}

std::unique_ptr<Policy> policy(RetentionConfig c, RetentionPolicy::Warn warn = {}) {
    return std::make_unique<RetentionPolicy>(c, std::move(warn));
}

Committed commit(Store& s, const Chain& c, TurnSpec spec) { return s.commit(turn_of(s, c, std::move(spec))); }

int rank_of(const Store& s, ObjectKind kind, Key key) {
    const auto o = s.object(kind, key);
    REQUIRE(o);
    return o->rank;
}

// The keys of the first n objects of the host order (a summary's Payload would keep its bytes charged).
std::vector<Key> host_order(const Store& s, std::size_t n) {
    std::vector<Key> out;
    for (const ObjectSummary& o : s.objects(Tier::host)) {
        if (out.size() < n) {
            out.push_back(o.object.key);
        }
    }
    return out;
}

// Evicts the n first objects of the host order by shrinking the pool, then gives the room back.
void evict(Store& s, std::size_t n) {
    const std::uint64_t used = s.stats().used_bytes[0], capacity = s.stats().host_capacity;
    s.set_host_capacity(used - n * charge);
    s.set_host_capacity(capacity);
}

// A conversation of n turns over the first 16 n tokens of c: turn k's prompt is [0, 16k + 8), its
// generation [16k + 8, 16k + 16), with a segment point at 16k + 4, the end of prompt at 16k + 8 and the end
// of generation at 16k + 16. Each turn's prompt holds the last generation: it supersedes the last end of prompt.
void conversation(Store& s, Clock& clock, const std::vector<std::int32_t>& tokens, std::string id, int n) {
    for (int k = 0; k < n; ++k) {
        const Chain c(test_ns(), std::span(tokens).first(static_cast<std::size_t>(16 * k + 16)));
        commit(
            s,
            c,
            {.id = id,
             .prompt = 16 * k + 8,
             .points = {
                 {.position = 16 * k + 4, .kind = PointKind::segment},
                 {.position = 16 * k + 8, .kind = PointKind::prompt_end},
                 {.position = 16 * k + 16, .kind = PointKind::generation_end},
             }});
        clock.t += 1;
    }
}

// Commits id over a, then over b (which diverges from a at token 24): a's Blocks 32, 40 and its point at
// 37 become orphans.
void orphan(Store& s, const Chain& a, const Chain& b, std::string id) {
    commit(s, a, {.id = id, .points = {{.position = 37}}});
    commit(s, b, {.id = id});
}

std::vector<std::int32_t> diverged(const std::vector<std::int32_t>& a, std::int32_t at, std::int32_t base) {
    std::vector<std::int32_t> b(a.begin(), a.begin() + at);
    return concat(b, ids(static_cast<std::int32_t>(a.size()) - at, base));
}

}  // namespace

TEST_SUITE("retention") {
    TEST_CASE("retention: the defaults are 3 days, 600 s, 1,024 tokens and 4 turns") {
        const RetentionConfig c;
        CHECK(c.ttl_s == 259200);
        CHECK(c.orphan_ttl_s == 600);
        CHECK(c.min_tokens == 1024);
        CHECK(c.segment_turns == 4);
    }

    TEST_CASE("ttl: a default Entry slides from its last use, fixed from its last use, never never") {
        Clock clock;
        clock.t = 0;
        Store s(test_ns(), config(clock), policy(small()));
        const Chain c(test_ns(), ids(16));
        CHECK(commit(s, c, {.id = "slide"}).expires_at == 3 * day);
        clock.t = 2 * day;
        CHECK(commit(s, c, {.id = "slide"}).expires_at == 5 * day);
        CHECK(s.entry("slide")->expires_at == 5 * day);

        clock.t = 4.9 * day;
        s.sweep();
        CHECK(s.entry("slide"));
        clock.t = 5.1 * day;
        s.sweep();
        CHECK_FALSE(s.entry("slide"));

        const Chain f(test_ns(), ids(16, 100));
        const double used = clock.t;
        CHECK(commit(s, f, {.id = "fixed", .ttl = {.mode = Ttl::fixed, .seconds = 3600}}).expires_at == used + 3600);
        const Chain n(test_ns(), ids(16, 200));
        CHECK(commit(s, n, {.id = "never", .ttl = {.mode = Ttl::never}}).expires_at == inf);
        clock.t = used + 3599;
        s.sweep();
        CHECK(s.entry("fixed"));
        clock.t = used + 3601;
        s.sweep();
        CHECK_FALSE(s.entry("fixed"));

        clock.t = 1000 * day;
        s.sweep();
        REQUIRE(s.entry("never"));
        CHECK(s.entry("never")->expires_at == inf);

        // set_ttl makes the TTL explicit, from now.
        REQUIRE(s.set_ttl("never", {.mode = Ttl::fixed, .seconds = 60}) == Status::ok);
        CHECK(s.entry("never")->expires_at == 1000 * day + 60);
    }

    TEST_CASE("ttl: add_points slides the TTL like a commit; fixed slides, never stays") {
        Clock clock;
        clock.t = 0;
        Store s(test_ns(), config(clock), policy(small()));
        const Chain c(test_ns(), ids(16));
        CHECK(commit(s, c, {.id = "slide"}).expires_at == 3 * day);
        clock.t = 2 * day;
        REQUIRE(s.add_points("slide", c, {{.position = 8, .kind = PointKind::render}}, {}) == Status::ok);
        CHECK(s.entry("slide")->expires_at == 5 * day);
        CHECK(s.entry("slide")->entry.last_used == 2 * day);

        // Without the slide, the Entry would be gone after 3 d.
        clock.t = 3.1 * day;
        s.sweep();
        CHECK(s.entry("slide"));
        clock.t = 4.9 * day;
        s.sweep();
        CHECK(s.entry("slide"));
        clock.t = 5.1 * day;
        s.sweep();
        CHECK_FALSE(s.entry("slide"));

        const Chain f(test_ns(), ids(16, 100));
        const double used = clock.t;
        CHECK(commit(s, f, {.id = "fixed", .ttl = {.mode = Ttl::fixed, .seconds = 3600}}).expires_at == used + 3600);
        const Chain n(test_ns(), ids(16, 200));
        CHECK(commit(s, n, {.id = "never", .ttl = {.mode = Ttl::never}}).expires_at == inf);
        clock.t = used + 1800;
        REQUIRE(s.add_points("fixed", f, {{.position = 8, .kind = PointKind::render}}, {}) == Status::ok);
        REQUIRE(s.add_points("never", n, {{.position = 8, .kind = PointKind::render}}, {}) == Status::ok);
        CHECK(s.entry("fixed")->expires_at == used + 5400);
        CHECK(s.entry("never")->expires_at == inf);
        clock.t = used + 3601;
        s.sweep();
        CHECK(s.entry("fixed"));
        CHECK(s.entry("never"));
    }

    TEST_CASE("orphans: a moved head's old suffix is found at 599 s and dropped at 601 s, far from full") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const std::vector<std::int32_t> first = ids(40);
        const Chain a(test_ns(), first), b(test_ns(), diverged(first, 25, 900));
        orphan(s, a, b, "x");
        const double moved = clock.t;
        REQUIRE(s.object(ObjectKind::block, a.at(40))->refs == 0);

        clock.t = moved + 599;
        s.sweep();
        Match m = s.lookup(a, dry());
        CHECK(m.blocks == 5);
        CHECK(m.cached_tokens == 37);

        clock.t = moved + 601;
        s.sweep();
        m = s.lookup(a, dry());
        CHECK(m.blocks == 3);
        CHECK(m.cached_tokens == 0);
        CHECK_FALSE(s.object(ObjectKind::block, a.at(32)));
        CHECK_FALSE(s.object(ObjectKind::point, a.at(37)));
        CHECK(s.objects(Tier::host).size() == 5);  // b's Blocks
        CHECK(s.stats().evictions == 0);
    }

    TEST_CASE("orphans: a lookup that uses the old suffix at 300 s restarts its 600 s") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const std::vector<std::int32_t> first = ids(40);
        const Chain a(test_ns(), first), b(test_ns(), diverged(first, 25, 900));
        orphan(s, a, b, "x");
        const double moved = clock.t;

        clock.t = moved + 300;
        {
            const Match m = s.lookup(a);
            CHECK(m.cached_tokens == 37);
        }
        clock.t = moved + 899;
        s.sweep();
        CHECK(s.lookup(a, dry()).cached_tokens == 37);
        CHECK(s.object(ObjectKind::block, a.at(40)));
        clock.t = moved + 901;
        s.sweep();
        CHECK(s.lookup(a, dry()).cached_tokens == 0);
        CHECK_FALSE(s.object(ObjectKind::block, a.at(40)));
    }

    TEST_CASE("min_tokens: 1,023 tokens store nothing, 1,024 store, a 100-token lookup still restores") {
        Clock clock;
        Store s(test_ns(), config(clock), policy({}));
        CHECK_FALSE(s.stores(1023));
        CHECK(s.stores(1024));

        const std::vector<std::int32_t> tokens = ids(1024);
        const Chain short_chain(test_ns(), std::span(tokens).first(1023));
        const Committed none = commit(s, short_chain, {.id = "a", .points = {{.position = 96}}});
        CHECK(none.id.empty());
        CHECK(none.stored_tokens == 0);
        CHECK_FALSE(s.entry("a"));
        CHECK(s.objects(Tier::host).empty());
        CHECK(s.stats().used_bytes[0] == 0);  // the Turn's payloads were freed uncommitted

        const Chain c(test_ns(), tokens);
        const Committed stored = commit(s, c, {.id = "a", .points = {{.position = 96}}});
        CHECK(stored.id == "a");
        CHECK(stored.stored_tokens == 96);  // restorable: through the point
        REQUIRE(s.entry("a"));

        // A shorter prompt to the same Entry changes nothing.
        const Chain other(test_ns(), diverged(std::vector<std::int32_t>(tokens.begin(), tokens.end() - 1), 500, 5000));
        CHECK(commit(s, other, {.id = "a"}).id.empty());
        const auto e = s.entry("a");
        CHECK(e->entry.turns.size() == 1);
        CHECK(e->entry.prompt_tokens == 1024);
        CHECK(e->entry.points.size() == 1);

        const Chain probe(test_ns(), std::span(tokens).first(100));
        const Match m = s.lookup(probe);
        CHECK(m.blocks == 12);
        CHECK(m.cached_tokens == 96);
    }

    TEST_CASE("ranks: the table's rows and boundaries over hand-built facts") {
        const RetentionConfig cfg = small({.ttl_s = 100, .orphan_ttl_s = 600});
        const RetentionPolicy p(cfg);
        const double now = 10000;
        const auto entry = [&](std::string id, Ttl ttl, std::vector<TurnRecord> turns) {
            Entry e;
            e.id = std::move(id);
            e.ttl = ttl;
            e.last_used = now - 1;
            e.turns = std::move(turns);
            return e;
        };
        const auto rank = [&](std::vector<Ref> refs) {
            return p.rank({.object = {}, .last_used = now, .unreferenced_since = std::nan(""), .refs = refs}, now);
        };
        // Six turns; turn 1 matched through turn 0's generation end (40); turn 3 diverged one token before turn 2's.
        std::vector<TurnRecord> turns(6, {.prompt_end = 8, .prompt_tokens = 8, .generation_end = 16, .matched = 0});
        turns[0] = {.prompt_end = 30, .prompt_tokens = 30, .generation_end = 40, .matched = -1};
        turns[1].matched = 40;
        turns[2].generation_end = 60;
        turns[3].matched = 59;
        const Entry live = entry("live", {}, turns);
        const Entry fixed = entry("fixed", {.mode = Ttl::fixed, .seconds = 3600}, turns);
        const Entry never = entry("never", {.mode = Ttl::never}, turns);
        Entry old = entry("old", {}, turns);
        old.last_used = now - 100;  // expires_at = now

        const PointRef pe0{.position = 30, .kind = PointKind::prompt_end, .turn = 0};
        const PointRef pe2{.position = 50, .kind = PointKind::prompt_end, .turn = 2};
        const PointRef pe5{.position = 90, .kind = PointKind::prompt_end, .turn = 5};
        const PointRef ge0{.position = 40, .kind = PointKind::generation_end, .turn = 0};
        const PointRef seg1{.position = 20, .kind = PointKind::segment, .turn = 1};  // T − 5
        const PointRef seg2{.position = 24, .kind = PointKind::segment, .turn = 2};  // T − 4
        const PointRef render1{.position = 21, .kind = PointKind::render, .turn = 1};
        const PointRef render2{.position = 25, .kind = PointKind::render, .turn = 2};
        const PointRef mark0{.position = 5, .kind = PointKind::mark, .turn = 0};
        const PointRef restored{.position = 7, .kind = PointKind::segment, .turn = 9};  // beyond the Entry's turns

        CHECK(rank({{.entry = &live}}) == kept);
        CHECK(rank({{.entry = &old}}) == expired);
        CHECK(rank({{.entry = &live}, {.entry = &old}}) == kept);  // an expired Entry with a live co-referrer
        CHECK(rank({{.entry = &old, .point = &seg2}}) == expired);
        CHECK(rank({{.entry = &live, .point = &pe0}}) == unreferenced);
        CHECK(rank({{.entry = &live, .point = &pe2}}) == kept);  // matched = generation_end − 1
        CHECK(rank({{.entry = &live, .point = &pe5}}) == kept);  // no later turn
        CHECK(rank({{.entry = &live, .point = &ge0}}) == kept);
        CHECK(rank({{.entry = &live, .point = &seg1}}) == old_segment);
        CHECK(rank({{.entry = &live, .point = &seg2}}) == kept);
        CHECK(rank({{.entry = &live, .point = &render1}}) == old_segment);
        CHECK(rank({{.entry = &live, .point = &render2}}) == kept);
        CHECK(rank({{.entry = &live, .point = &mark0}}) == kept);
        CHECK(rank({{.entry = &live, .point = &restored}}) == kept);
        CHECK(rank({{.entry = &fixed}}) == explicit_ttl);
        CHECK(rank({{.entry = &never}}) == explicit_ttl);
        CHECK(rank({{.entry = &fixed, .point = &seg1}}) == old_segment);  // the first row that matches
        CHECK(rank({{.entry = &fixed, .point = &pe0}}) == unreferenced);
        CHECK(rank({{.entry = &never, .point = &restored}}) == explicit_ttl);
        CHECK(rank({{.entry = &live, .point = &pe0}, {.entry = &never, .point = &pe0}}) == unreferenced);
        CHECK(rank({{.entry = &live, .point = &pe0}, {.entry = &never, .point = &pe5}}) == explicit_ttl);

        // No ref: unreferenced until max(unreferenced_since, last_used) + 600.
        const auto orphan_rank = [&](double since, double used) {
            return p.rank({.last_used = used, .unreferenced_since = since}, now);
        };
        CHECK(orphan_rank(now - 599, now - 5000) == unreferenced);
        CHECK(orphan_rank(now - 600, now - 5000) == expired);
        CHECK(orphan_rank(now - 5000, now - 599) == unreferenced);
        CHECK(orphan_rank(now - 5000, now - 600) == expired);
        CHECK(p.drop_at({.last_used = 1, .unreferenced_since = 2}) == 602);
        CHECK(p.drop_at({.last_used = 1, .unreferenced_since = std::nan("")}) == inf);
    }

    TEST_CASE("ranks: an expired Entry's objects go before unreferenced ones under pressure") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small({.ttl_s = 100})));
        const Chain x(test_ns(), ids(16, 500));
        commit(s, x, {.id = "x", .points = {{.position = 12}}});  // last used 1000, expires 1100
        clock.t = 1001;
        const std::vector<std::int32_t> first = ids(40);
        const Chain a(test_ns(), first), b(test_ns(), diverged(first, 25, 900));
        orphan(s, a, b, "o");  // a's suffix: orphans since 1001, dropped at 1601
        REQUIRE(s.set_ttl("o", {.mode = Ttl::never}) == Status::ok);
        REQUIRE(s.objects(Tier::host).size() == 11);

        // Unswept past the expiry, as an SSD directory's listing is: x's objects rank expired.
        clock.t = 1101;
        CHECK(rank_of(s, ObjectKind::block, x.at(8)) == expired);
        CHECK(rank_of(s, ObjectKind::point, x.at(12)) == expired);
        CHECK(rank_of(s, ObjectKind::block, a.at(40)) == unreferenced);
        CHECK(rank_of(s, ObjectKind::point, a.at(37)) == unreferenced);
        CHECK(host_order(s, 3) == std::vector<Key>{x.at(16), x.at(12), x.at(8)});
        evict(s, 1);
        CHECK_FALSE(s.object(ObjectKind::block, x.at(16)));
        CHECK(s.object(ObjectKind::point, a.at(37)));

        // allocate sweeps first: x's other objects are then orphans since 1100, last used at 1000, and go before
        // a's younger ones.
        clock.t = 1102;
        s.set_host_capacity(s.stats().used_bytes[0]);
        const Buffer one = buffer(s);
        CHECK_FALSE(s.entry("x"));
        CHECK_FALSE(s.object(ObjectKind::point, x.at(12)));
        CHECK(s.object(ObjectKind::block, x.at(8)));
        CHECK(s.object(ObjectKind::point, a.at(37)));
        CHECK(s.object(ObjectKind::block, a.at(40)));
    }

    TEST_CASE("ranks: unreferenced objects and superseded ends of prompt go before old segment points") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const std::vector<std::int32_t> first = ids(40, 5000);
        const Chain a(test_ns(), first), b(test_ns(), diverged(first, 25, 5900));
        orphan(s, a, b, "o");
        clock.t += 1;
        const std::vector<std::int32_t> tokens = ids(96);
        const Chain c(test_ns(), tokens);
        conversation(s, clock, tokens, "talk", 6);
        for (int k = 0; k < 5; ++k) {
            CHECK(rank_of(s, ObjectKind::point, c.at(16 * k + 8)) == unreferenced);
        }
        CHECK(rank_of(s, ObjectKind::point, c.at(88)) == kept);  // the last end of prompt
        CHECK(rank_of(s, ObjectKind::point, c.at(4)) == old_segment);
        CHECK(rank_of(s, ObjectKind::block, a.at(40)) == unreferenced);

        evict(s, 8);  // the 3 orphans and 5 superseded points
        CHECK_FALSE(s.object(ObjectKind::block, a.at(40)));
        CHECK_FALSE(s.object(ObjectKind::point, a.at(37)));
        for (int k = 0; k < 5; ++k) {
            CHECK_FALSE(s.object(ObjectKind::point, c.at(16 * k + 8)));
        }
        CHECK(s.object(ObjectKind::point, c.at(4)));
        CHECK(s.object(ObjectKind::point, c.at(20)));
        CHECK(s.object(ObjectKind::point, c.at(88)));
    }

    TEST_CASE("ranks: old segment points go before kept objects; the last 4 turns' segment points are kept") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const std::vector<std::int32_t> tokens = ids(96);
        const Chain c(test_ns(), tokens);
        conversation(s, clock, tokens, "talk", 6);
        CHECK(rank_of(s, ObjectKind::point, c.at(4)) == old_segment);   // turn 0
        CHECK(rank_of(s, ObjectKind::point, c.at(20)) == old_segment);  // turn 1 = T − 5
        for (int k = 2; k < 6; ++k) {
            CHECK(rank_of(s, ObjectKind::point, c.at(16 * k + 4)) == kept);
        }
        evict(s, 5);  // the superseded ends of prompt
        const std::size_t left = s.objects(Tier::host).size();
        CHECK(host_order(s, 2) == std::vector<Key>{c.at(4), c.at(20)});  // turn 0's segment point is the older
        evict(s, 2);
        CHECK_FALSE(s.object(ObjectKind::point, c.at(4)));
        CHECK_FALSE(s.object(ObjectKind::point, c.at(20)));
        CHECK(s.objects(Tier::host).size() == left - 2);
        for (const ObjectSummary& o : s.objects(Tier::host)) {
            CHECK(o.rank == kept);
        }
    }

    TEST_CASE("ranks: kept objects go least recently used first, deeper first, a point before its Block") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const Chain a(test_ns(), ids(24, 100)), b(test_ns(), ids(24, 200));
        commit(s, a, {.id = "a", .points = {{.position = 20}}});
        clock.t += 1;
        commit(s, b, {.id = "b", .points = {{.position = 20}, {.position = 16, .kind = PointKind::segment}}});
        clock.t += 1;
        s.lookup(a);  // a is now the more recent
        CHECK(
            host_order(s, 9) ==
            std::vector<Key>{b.at(24), b.at(20), b.at(16), b.at(16), b.at(8), a.at(24), a.at(20), a.at(16), a.at(8)});
        const auto first = s.objects(Tier::host);
        CHECK(first[2].object.kind == ObjectKind::point);
        CHECK(first[3].object.kind == ObjectKind::block);
        for (const ObjectSummary& o : first) {
            CHECK(o.rank == kept);
        }
    }

    TEST_CASE("ranks: explicit-TTL objects go last, with one prompt_cache_evict_explicit per Entry per 60 s") {
        Clock clock;
        std::vector<std::pair<std::string, std::string>> warnings;
        Store s(test_ns(), config(clock), policy(small(), [&](std::string_view code, std::string_view message) {
                    warnings.emplace_back(code, message);
                }));
        const Chain e1(test_ns(), ids(32, 300)), e2(test_ns(), ids(16, 400)), k(test_ns(), ids(16, 500));
        commit(s, e1, {.id = "e1", .ttl = {.mode = Ttl::fixed, .seconds = 3600}});
        clock.t += 1;
        commit(s, e2, {.id = "e2", .ttl = {.mode = Ttl::never}});
        clock.t += 1;
        commit(s, k, {.id = "k"});
        CHECK(rank_of(s, ObjectKind::block, e1.at(8)) == explicit_ttl);
        CHECK(rank_of(s, ObjectKind::block, e2.at(8)) == explicit_ttl);
        CHECK(rank_of(s, ObjectKind::block, k.at(8)) == kept);
        CHECK(host_order(s, 3) == std::vector<Key>{k.at(16), k.at(8), e1.at(32)});  // k is the newest, yet first

        evict(s, 2);
        CHECK(warnings.empty());
        evict(s, 1);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].first == "prompt_cache_evict_explicit");
        CHECK(warnings[0].second == "evicting block at 32 of Entry e1 (explicit TTL) from host");
        clock.t += 30;
        evict(s, 1);
        CHECK(warnings.size() == 1);
        clock.t += 31;  // 61 s after the first
        evict(s, 1);
        REQUIRE(warnings.size() == 2);
        CHECK(warnings[1].second == "evicting block at 16 of Entry e1 (explicit TTL) from host");
        evict(s, 1);
        CHECK(warnings.size() == 2);
        evict(s, 1);  // e2 has its own limit
        REQUIRE(warnings.size() == 3);
        CHECK(warnings[2].second == "evicting block at 16 of Entry e2 (explicit TTL) from host");
        CHECK(s.objects(Tier::host).size() == 1);
    }

    TEST_CASE("superseded: matching through turn 1's end of generation unreferences its end of prompt") {
        Clock clock;
        Store s(test_ns(), config(clock), policy(small()));
        const auto talk =
            [&](std::string id, const std::vector<std::int32_t>& one, const std::vector<std::int32_t>& two) {
                const Chain c1(test_ns(), one), c2(test_ns(), two);
                commit(s, c1, {.id = id, .prompt = 16, .points = {{.position = 16}}});
                clock.t += 1;
                commit(s, c2, {.id = id, .prompt = 32, .points = {{.position = 32}}});
                clock.t += 1;
                return c1.at(16);
            };
        const std::vector<std::int32_t> m = ids(24, 100);
        const Key through = talk("m", m, concat(m, ids(16, 150)));
        CHECK(s.entry("m")->entry.turns[1].matched == 24);
        CHECK(rank_of(s, ObjectKind::point, through) == unreferenced);

        const std::vector<std::int32_t> d = ids(24, 600);
        const Key before = talk("d", d, concat(std::vector<std::int32_t>(d.begin(), d.begin() + 16), ids(24, 650)));
        CHECK(s.entry("d")->entry.turns[1].matched == 16);
        CHECK(rank_of(s, ObjectKind::point, before) == kept);
    }

}  // TEST_SUITE
