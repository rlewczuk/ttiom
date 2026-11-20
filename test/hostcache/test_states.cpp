// SPDX-License-Identifier: Apache-2.0

// The Host Cache's map, states, leases, reuse order, lingering hits, waves' remap, flags, pins and heat copy
// (005-SSD-STREAMING/HOST-TIER/HOST-CACHE acceptance.md). Reads are completed by hand through the fake.

#include <doctest/doctest.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "host_cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::hostcache;
using placement::Decisions;

namespace {

Decisions admit_release(std::vector<ExpertRef> admit, std::vector<ExpertRef> release) {
    Decisions d;
    d.admit = std::move(admit);
    d.release = std::move(release);
    return d;
}

bool lists(std::span<const ExpertRef> t, ExpertRef r) { return std::find(t.begin(), t.end(), r) != t.end(); }

std::vector<float> heat_of_layer0(std::vector<float> l0) {
    std::vector<float> h(kLayers * kExperts, 100.0f);
    std::copy(l0.begin(), l0.end(), h.begin());
    return h;
}

}  // namespace

TEST_SUITE("host_cache") {
    TEST_CASE("host_cache: states: every transition with find and flags after each") {
        Fixture f;
        HostCache& c = f.c();
        // Each expert carries a bit, so a slot's flags show whether its map entry is right.
        c.set_hot(0, 0, true);
        c.set_hot(0, 2, true);
        c.set_hot(0, 3, true);
        Decisions tail;
        tail.tail_set = {ref(0, 1)};
        c.apply(tail);
        // free -> transient by lease.
        const HostSlot a = f.leased(0, 0);
        CHECK(c.state(a) == State::transient);
        CHECK(c.find(0, 0) == a);
        CHECK(c.flags(a) == HostCache::duplicate);
        // transient -> resident by admit.
        c.apply(admit_release({ref(0, 0)}, {}));
        CHECK(c.state(a) == State::resident);
        CHECK(c.find(0, 0) == a);
        CHECK(c.flags(a) == HostCache::duplicate);
        // transient -> free (lingering) by release.
        const HostSlot b = f.leased(0, 1);
        CHECK(c.flags(b) == HostCache::tail);
        c.apply(admit_release({}, {ref(0, 1)}));
        CHECK(c.state(b) == State::free);
        CHECK(c.find(0, 1) == b);
        CHECK(c.flags(b) == HostCache::tail);
        // free -> transient by touch.
        c.touch(b);
        CHECK(c.state(b) == State::transient);
        CHECK(c.find(0, 1) == b);
        CHECK(c.flags(b) == HostCache::tail);
        c.apply(admit_release({}, {ref(0, 1)}));
        // resident -> free by host_evict, pinned: the pin stays, the expert's bit leaves with the map entry.
        c.pin(a);
        Decisions evict;
        evict.host_evict = {ref(0, 0)};
        c.apply(evict);
        CHECK(c.state(a) == State::free);
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.flags(a) == HostCache::pinned);
        c.unpin(a);
        CHECK(c.flags(a) == 0);
        // free -> loading by a prefetch; loading -> resident at commit.
        Decisions p;
        p.prefetch = {{5, 0, 2}};
        c.apply(p);
        const auto l = c.find(0, 2);
        REQUIRE(l);
        CHECK(c.state(*l) == State::loading);
        CHECK(c.flags(*l) == HostCache::duplicate);
        f.reads.complete(f.reads.last());
        CHECK(c.state(*l) == State::loading);
        c.commit();
        CHECK(c.state(*l) == State::resident);
        CHECK(c.find(0, 2) == *l);
        CHECK(c.flags(*l) == HostCache::duplicate);
        // loading -> free at commit after a failed read.
        p.prefetch = {{6, 0, 3}};
        c.apply(p);
        const auto g = c.find(0, 3);
        REQUIRE(g);
        CHECK(c.state(*g) == State::loading);
        CHECK(c.flags(*g) == HostCache::duplicate);
        f.reads.complete(f.reads.last(), ReadResult::Status::failed);
        c.commit();
        CHECK(c.state(*g) == State::free);
        CHECK_FALSE(c.find(0, 3));
        CHECK(c.flags(*g) == 0);
    }

    TEST_CASE("host_cache: states: a leased slot released before any read lands does not linger") {
        Fixture f({3, 1, 1});
        HostCache& c = f.c();
        const auto a = c.lease(0, 0);  // never demanded, no wave read
        REQUIRE(a);
        const auto w = c.lease(0, 1);  // read by a wave only: its mark is the wave's
        REQUIRE(w);
        f.reads.complete(f.reads.add(c.wave_read(*w, 0, 5)));
        c.end_waves(std::vector<std::pair<HostSlot, ExpertRef>>{{*w, ref(0, 5)}});
        c.apply(admit_release({}, {ref(0, 0), ref(0, 5)}));
        // No bytes to hit: (0, 0) is Offline, so the split leases it again rather than touching a slot whose read
        // was never submitted (its demand would be refused and its mark never set).
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.state(*a) == State::free);
        CHECK_THROWS_AS(c.touch(*a), std::logic_error);
        CHECK(c.find(0, 5) == *w);  // the wave's landed record lingers
        c.touch(*w);
        CHECK(c.landed(*w).load());
        // The freed slot comes after the never-used one, before the lingering ones.
        CHECK(c.lease(0, 2)->index == 2);
        CHECK(c.lease(0, 3)->index == a->index);
    }

    TEST_CASE("host_cache: states: refused calls throw std::logic_error and change nothing") {
        Fixture f;
        HostCache& c = f.c();
        const HostSlot res = f.leased(0, 0);
        const HostSlot lin = f.leased(0, 1);
        c.apply(admit_release({ref(0, 0)}, {ref(0, 1)}));
        const auto t = c.lease(0, 2);
        REQUIRE(t);
        c.demand(*t);  // submitted, not landed
        const HostSlot never{0, 5, nullptr};
        const Snapshot before = snapshot(f);
        const auto submits = f.reads.submitted().size();

        CHECK_THROWS_AS(c.lease(0, 0), std::logic_error);  // resident
        CHECK_THROWS_AS(c.lease(0, 1), std::logic_error);  // lingering
        CHECK_THROWS_AS(c.lease(0, 2), std::logic_error);  // transient
        CHECK_THROWS_AS(c.touch(res), std::logic_error);
        CHECK_THROWS_AS(c.touch(*t), std::logic_error);
        CHECK_THROWS_AS(c.touch(never), std::logic_error);
        CHECK_THROWS_AS(c.demand(res), std::logic_error);
        CHECK_THROWS_AS(c.demand(lin), std::logic_error);
        CHECK_THROWS_AS(c.demand(*t), std::logic_error);  // already submitted
        CHECK_THROWS_AS(c.demand(never), std::logic_error);
        CHECK_THROWS_AS(c.pin(never), std::logic_error);  // never used: tier 1 takes it by its cursor
        c.pin(res);
        CHECK_THROWS_AS(c.pin(res), std::logic_error);
        c.unpin(res);
        CHECK_THROWS_AS(c.unpin(res), std::logic_error);
        CHECK_THROWS_AS(c.find(3, 0), std::invalid_argument);
        CHECK_THROWS_AS(c.lease(0, 8), std::invalid_argument);
        CHECK_THROWS_AS(c.state(HostSlot{0, 6, nullptr}), std::invalid_argument);

        CHECK(snapshot(f) == before);
        CHECK(f.reads.submitted().size() == submits);
    }

    TEST_CASE("host_cache: reuse order: unmapped, then lingering oldest release first, then computed coldest first") {
        Fixture f;  // class 0: 6 slots, layer 0's 8 experts
        HostCache& c = f.c();
        for (int e = 0; e < 4; ++e) {
            CHECK(f.leased(0, e).index == static_cast<std::uint32_t>(e));  // never used, in index order
        }
        c.apply(admit_release({ref(0, 3)}, {ref(0, 2), ref(0, 0), ref(0, 1)}));
        Decisions d;
        d.host_evict = {ref(0, 3)};  // slot 3: freed
        d.prefetch = {{9, 0, 7}};    // takes never-used slot 4: loading
        c.apply(d);
        REQUIRE(c.find(0, 7));
        CHECK(c.find(0, 7)->index == 4);
        // Now: never used 5; freed 3; lingering 2, 0, 1 (slots of e2, e0, e1).
        auto next = [&](int e) {
            const auto s = c.lease(0, e);
            REQUIRE(s);
            return s->index;
        };
        CHECK(next(4) == 5);
        CHECK(next(5) == 3);
        CHECK(next(6) == 2);
        CHECK_FALSE(c.find(0, 2));
        c.touch(*c.find(0, 0));  // slot 0: touched, skipped
        CHECK(next(2) == 1);
        CHECK_FALSE(c.find(0, 1));
        CHECK_FALSE(c.lease(0, 1));  // the rest: this layer's leases, a touched and a loading slot
        c.end_waves({});
        c.set_heat(heat_of_layer0({0.25f, 100, 2, 100, 1, 1, 3, 0.1f}));
        const auto t = c.transients();
        CHECK(
            std::vector(t.begin(), t.end()) ==
            std::vector<ExpertRef>{ref(0, 0), ref(0, 4), ref(0, 5), ref(0, 2), ref(0, 6)});
        c.pin(*c.find(0, 0));  // coldest, but pinned
        CHECK(next(1) == 5);   // e4 (1) before e5 (1): the lower expert
        CHECK_FALSE(c.find(0, 4));
        CHECK_FALSE(lists(c.transients(), ref(0, 4)));
        CHECK(next(3) == 3);         // e5
        CHECK(next(4) == 1);         // e2
        CHECK(next(5) == 2);         // e6
        CHECK_FALSE(c.lease(0, 2));  // e0 pinned, e7 loading, the rest leased since end_waves
    }

    TEST_CASE("host_cache: lingering hit: touch keeps bytes and mark, leaves the FIFO, waits for end_waves") {
        Fixture f({2, 1, 1});
        HostCache& c = f.c();
        const HostSlot a = f.leased(0, 0);
        CHECK(c.landed(a).load());
        c.apply(admit_release({}, {ref(0, 0)}));
        c.touch(a);
        CHECK(c.state(a) == State::transient);
        CHECK(c.landed(a).load());
        CHECK(a.data[0] == pattern(f.recs[0].offset));
        CHECK(a.data[4095 - 96] == pattern(f.recs[0].offset));
        CHECK(lists(c.transients(), ref(0, 0)));
        const auto b = c.lease(0, 1);  // the other slot
        REQUIRE(b);
        CHECK(b->index == 1);
        CHECK_FALSE(c.lease(0, 2));  // the touched slot is not in the lingering FIFO and not computed
        c.end_waves({});
        const auto r = c.lease(0, 2);
        REQUIRE(r);
        CHECK(r->index == 0);  // e0 (heat 0) before e1 (heat 0): the lower expert
        CHECK_FALSE(c.find(0, 0));
    }

    TEST_CASE("host_cache: waves: end_waves maps each slot to its last wave's expert") {
        Fixture f({2, 1, 1});
        HostCache& c = f.c();
        const HostSlot a = f.leased(0, 0);
        const HostSlot b = f.leased(0, 1);
        const Snapshot before = snapshot(f);
        (void)c.wave_read(a, 0, 5);
        CHECK(snapshot(f) == before);
        CHECK_THROWS_AS((void)c.wave_read(a, 1, 0), std::invalid_argument);  // class 1
        CHECK_THROWS_AS((void)c.wave_read(a, 0, 8), std::invalid_argument);
        // A refused entry remaps nothing, not even the entries before it, and leaves no mark behind.
        using Last = std::vector<std::pair<HostSlot, ExpertRef>>;
        CHECK_THROWS_AS(c.end_waves(Last{{a, ref(0, 6)}, {b, ref(1, 0)}}), std::invalid_argument);  // class 1
        CHECK_THROWS_AS(c.end_waves(Last{{a, ref(0, 6)}, {a, ref(0, 7)}}), std::logic_error);       // a slot twice
        CHECK_THROWS_AS(c.end_waves(Last{{a, ref(0, 6)}, {b, ref(0, 6)}}), std::logic_error);       // an expert twice
        CHECK(snapshot(f) == before);
        c.end_waves(Last{{a, ref(0, 5)}});
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.find(0, 5) == a);
        CHECK(c.state(a) == State::transient);
        CHECK(c.find(0, 1) == b);  // no wave: unchanged
        CHECK(lists(c.transients(), ref(0, 5)));
        CHECK_FALSE(lists(c.transients(), ref(0, 0)));
        // The layer's transients are reusable by later leases: e1 and e5 at heat 0, e1 first.
        const auto r = c.lease(0, 0);
        REQUIRE(r);
        CHECK(r->index == b.index);
        CHECK_FALSE(c.find(0, 1));
        const auto r2 = c.lease(0, 1);
        REQUIRE(r2);
        CHECK(r2->index == a.index);
        CHECK_FALSE(c.find(0, 5));
    }

    TEST_CASE("host_cache: flags and pins: tail and duplicate bits per expert, pinned slots kept") {
        Fixture f({4, 1, 1}, {0, 0, 0});
        HostCache& c = f.c();
        Decisions d;
        d.tail_set = {ref(0, 3)};  // no Host copy yet
        c.apply(d);
        c.set_hot(0, 3, true);
        c.set_hot(0, 3, true);  // a set bit stays set
        d = {};
        d.prefetch = {{1, 0, 3}};
        c.apply(d);
        const auto s = c.find(0, 3);
        REQUIRE(s);
        CHECK(c.flags(*s) == (HostCache::tail | HostCache::duplicate));
        d = {};
        d.tail_set = {ref(0, 3)};  // set again: nothing changes
        c.apply(d);
        CHECK(c.flags(*s) == (HostCache::tail | HostCache::duplicate));
        d = {};
        d.tail_clear = {ref(0, 3)};
        c.apply(d);
        c.apply(d);  // a clear bit stays clear
        CHECK(c.flags(*s) == HostCache::duplicate);
        c.set_hot(0, 3, false);
        c.set_hot(0, 3, false);
        CHECK(c.flags(*s) == 0);
        f.reads.complete(f.reads.last());
        c.commit();
        REQUIRE(c.state(*s) == State::resident);  // e3 in slot 0

        // A pinned lingering slot is never leased.
        const HostSlot lin = f.leased(0, 0);  // slot 1
        c.apply(admit_release({}, {ref(0, 0)}));
        c.pin(lin);
        CHECK(c.flags(lin) == HostCache::pinned);
        CHECK(c.lease(0, 1)->index == 2);
        CHECK(c.lease(0, 2)->index == 3);
        CHECK_FALSE(c.lease(0, 4));
        // ... nor prefetched into (the floor is 0 here).
        d = {};
        d.admit = {ref(0, 1), ref(0, 2)};
        d.prefetch = {{2, 0, 5}};
        c.apply(d);
        CHECK_FALSE(c.find(0, 5));
        CHECK(c.find(0, 0) == lin);
        const auto rs = c.commit();
        REQUIRE(rs.size() == 1);
        CHECK(rs[0].id == 2);
        CHECK(rs[0].status == placement::Result::Status::cancelled);
        // A Host-evicted pinned slot is leasable only after unpin.
        c.pin(*s);
        d = {};
        d.host_evict = {ref(0, 3)};
        c.apply(d);
        CHECK(c.state(*s) == State::free);
        CHECK_FALSE(c.find(0, 3));
        CHECK_FALSE(c.lease(0, 6));
        c.unpin(*s);
        const auto u = c.lease(0, 6);
        REQUIRE(u);
        CHECK(u->index == s->index);
    }

    TEST_CASE("host_cache: heat copy: copied at set_heat, kept on an empty span, refused at a wrong length") {
        Fixture f({3, 1, 1});
        HostCache& c = f.c();
        for (int e = 0; e < 3; ++e) {
            f.leased(0, e);
        }
        std::vector<float> h = heat_of_layer0({3, 1, 2});
        c.set_heat(h);
        const std::vector<ExpertRef> want{ref(0, 1), ref(0, 2), ref(0, 0)};
        auto order = [&] {
            const auto t = c.transients();
            return std::vector(t.begin(), t.end());
        };
        CHECK(order() == want);
        std::reverse(h.begin(), h.begin() + 3);
        CHECK(order() == want);
        c.set_heat({});
        CHECK(order() == want);
        CHECK_THROWS_AS(c.set_heat(std::vector<float>(5, 0.0f)), std::invalid_argument);
        CHECK(order() == want);
    }
}
