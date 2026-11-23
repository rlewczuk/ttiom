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
    std::vector<float> h(std::size_t{kLayers} * kExperts, 100.0f);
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
        const HostSlot l = must(c.find(0, 2));
        CHECK(c.state(l) == State::loading);
        CHECK(c.flags(l) == HostCache::duplicate);
        f.reads.complete(f.reads.last());
        CHECK(c.state(l) == State::loading);
        c.commit();
        CHECK(c.state(l) == State::resident);
        CHECK(c.find(0, 2) == l);
        CHECK(c.flags(l) == HostCache::duplicate);
        // loading -> free at commit after a failed read.
        p.prefetch = {{6, 0, 3}};
        c.apply(p);
        const HostSlot g = must(c.find(0, 3));
        CHECK(c.state(g) == State::loading);
        CHECK(c.flags(g) == HostCache::duplicate);
        f.reads.complete(f.reads.last(), ReadResult::Status::failed);
        c.commit();
        CHECK(c.state(g) == State::free);
        CHECK_FALSE(c.find(0, 3));
        CHECK(c.flags(g) == 0);
    }

    TEST_CASE("host_cache: states: a leased slot released before any read lands does not linger") {
        Fixture f({3, 1, 1});
        HostCache& c = f.c();
        const HostSlot a = must(c.lease(0, 0));  // never demanded, no wave read
        const HostSlot w = must(c.lease(0, 1));  // read by a wave only: its mark is the wave's
        f.reads.complete(f.reads.add(c.wave_read(w, 0, 5)));
        c.end_waves(std::vector<std::pair<HostSlot, ExpertRef>>{{w, ref(0, 5)}});
        c.apply(admit_release({}, {ref(0, 0), ref(0, 5)}));
        // No bytes to hit: (0, 0) is Offline, so the split leases it again rather than touching a slot whose read
        // was never submitted (its demand would be refused and its mark never set).
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.state(a) == State::free);
        CHECK_THROWS_AS(c.touch(a), std::logic_error);
        CHECK(c.find(0, 5) == w);  // the wave's landed record lingers
        c.touch(w);
        CHECK(c.landed(w).load());
        // The freed slot comes after the never-used one, before the lingering ones.
        CHECK(must(c.lease(0, 2)).index == 2);
        CHECK(must(c.lease(0, 3)).index == a.index);
    }

    TEST_CASE("host_cache: states: refused calls throw std::logic_error and change nothing") {
        Fixture f;
        HostCache& c = f.c();
        const HostSlot res = f.leased(0, 0);
        const HostSlot lin = f.leased(0, 1);
        c.apply(admit_release({ref(0, 0)}, {ref(0, 1)}));
        const HostSlot t = must(c.lease(0, 2));
        c.demand(t);  // submitted, not landed
        const HostSlot never{0, 5, nullptr};
        const Snapshot before = snapshot(f);
        const auto submits = f.reads.submitted().size();

        CHECK_THROWS_AS(c.lease(0, 0), std::logic_error);  // resident
        CHECK_THROWS_AS(c.lease(0, 1), std::logic_error);  // lingering
        CHECK_THROWS_AS(c.lease(0, 2), std::logic_error);  // transient
        CHECK_THROWS_AS(c.touch(res), std::logic_error);
        CHECK_THROWS_AS(c.touch(t), std::logic_error);
        CHECK_THROWS_AS(c.touch(never), std::logic_error);
        CHECK_THROWS_AS(c.demand(res), std::logic_error);
        CHECK_THROWS_AS(c.demand(lin), std::logic_error);
        CHECK_THROWS_AS(c.demand(t), std::logic_error);  // already submitted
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
        CHECK(must(c.find(0, 7)).index == 4);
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
        c.touch(must(c.find(0, 0)));  // slot 0: touched, skipped
        CHECK(next(2) == 1);
        CHECK_FALSE(c.find(0, 1));
        CHECK_FALSE(c.lease(0, 1));  // the rest: this layer's leases, a touched and a loading slot
        c.end_waves({});
        c.set_heat(heat_of_layer0({0.25f, 100, 2, 100, 1, 1, 3, 0.1f}));
        const auto t = c.transients();
        CHECK(
            std::vector(t.begin(), t.end()) ==
            std::vector<ExpertRef>{ref(0, 0), ref(0, 4), ref(0, 5), ref(0, 2), ref(0, 6)});
        c.pin(must(c.find(0, 0)));  // coldest, but pinned
        CHECK(next(1) == 5);        // e4 (1) before e5 (1): the lower expert
        CHECK_FALSE(c.find(0, 4));
        CHECK_FALSE(lists(c.transients(), ref(0, 4)));
        CHECK(next(3) == 3);         // e5
        CHECK(next(4) == 1);         // e2
        CHECK(next(5) == 2);         // e6
        CHECK_FALSE(c.lease(0, 2));  // e0 pinned, e7 loading, the rest leased since end_waves
    }

    TEST_CASE("host_cache: stream slots: reuse order without a map entry, out of every list, back to freed") {
        Fixture f;  // class 0: 6 slots, layer 0's 8 experts
        HostCache& c = f.c();
        for (int e = 0; e < 4; ++e) {
            f.leased(0, e);
        }
        c.apply(admit_release({ref(0, 3)}, {ref(0, 2), ref(0, 0), ref(0, 1)}));
        // Now: never used 4, 5; lingering 2, 0, 1 (slots of e2, e0, e1); slot 3 resident.
        const std::size_t submits = f.reads.submitted().size();
        const HostSlot s4 = must(c.stream_slot(0));
        const HostSlot s5 = must(c.stream_slot(0));
        const HostSlot s2 = must(c.stream_slot(0));  // the oldest lingering: its entry goes
        CHECK(std::vector<std::uint32_t>{s4.index, s5.index, s2.index} == std::vector<std::uint32_t>{4, 5, 2});
        CHECK_FALSE(c.find(0, 2));
        CHECK_FALSE(c.landed(s2).load());
        CHECK(c.state(s2) == State::transient);
        CHECK(c.transients().empty());
        CHECK(f.reads.submitted().size() == submits);             // no read submitted
        CHECK_THROWS_AS(c.demand(s4), std::logic_error);          // not leased
        CHECK(must(c.lease(0, 6)).index == 0);                    // the next lingering, not a stream slot
        CHECK_THROWS_AS(c.start_fill({}, {}), std::logic_error);  // a stream slot counts as a lease
        // Its reads are wave reads; a failed one leaves the commit nothing to free.
        ReadRequest q = c.wave_read(s4, 0, 7);
        CHECK_FALSE(c.landed(s4).load());
        f.reads.complete(f.reads.add(std::move(q)), ReadResult::Status::failed);
        CHECK(c.landed(s4).load());
        // Refusals change nothing.
        CHECK_THROWS_AS(c.end_stream(std::vector<HostSlot>{s4, must(c.find(0, 6))}), std::logic_error);
        CHECK_THROWS_AS(c.end_stream(std::vector<HostSlot>{s4, s4}), std::logic_error);
        CHECK_THROWS_AS((void)c.stream_slot(3), std::invalid_argument);
        CHECK(c.state(s4) == State::transient);
        c.end_waves({});
        c.end_stream(std::vector<HostSlot>{s5, s4, s2});
        for (const HostSlot& h : {s4, s5, s2}) {
            CHECK(c.state(h) == State::free);
        }
        CHECK_THROWS_AS(c.end_stream(std::vector<HostSlot>{s4}), std::logic_error);  // already free
        (void)c.commit();
        CHECK(c.state(s4) == State::free);
        CHECK(f.warnings.size() == 1);  // host_load_failed of 0 7
        // The freed FIFO in end_stream's order, then the lingering e1, then the computed transient e6.
        CHECK(must(c.stream_slot(0)).index == 5);
        CHECK(must(c.lease(0, 4)).index == 4);
        CHECK(must(c.stream_slot(0)).index == 2);
        CHECK(must(c.stream_slot(0)).index == 1);
        CHECK_FALSE(c.find(0, 1));
        const HostSlot t = must(c.stream_slot(0));  // tier 3: e6's slot, computed at end_waves
        CHECK(t.index == 0);
        CHECK_FALSE(c.find(0, 6));
        CHECK(c.transients().size() == 1);  // e4 only
        CHECK_FALSE(c.stream_slot(0));      // e4 not computed, slot 3 resident
    }

    TEST_CASE("host_cache: stream head: a touched lingering slot becomes a stream slot, bytes and mark kept") {
        Fixture f;  // class 0: 6 slots, layer 0's 8 experts
        HostCache& c = f.c();
        const HostSlot a = f.leased(0, 0);
        const HostSlot b = f.leased(0, 1);
        c.apply(admit_release({}, {ref(0, 0), ref(0, 1)}));
        c.touch(a);
        CHECK_THROWS_AS(c.stream_head(b), std::logic_error);  // lingering, not touched
        const HostSlot l = must(c.lease(0, 2));
        CHECK_THROWS_AS(c.stream_head(l), std::logic_error);  // leased, its read not done
        c.stream_head(a);
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.state(a) == State::transient);
        CHECK(c.landed(a).load());
        CHECK(a.data[0] == pattern(f.recs[0].offset));
        CHECK_FALSE(lists(c.transients(), ref(0, 0)));        // e0 left the transients
        CHECK_THROWS_AS(c.stream_head(a), std::logic_error);  // already a stream slot
        c.end_waves({});
        c.end_stream(std::vector<HostSlot>{a});
        CHECK(c.state(a) == State::free);
        CHECK_FALSE(c.find(0, 0));
        CHECK(must(c.find(0, 1)).index == b.index);  // the other lingering slot is unchanged
    }

    TEST_CASE("host_cache: resident digest: the resident map entries only") {
        Fixture f;
        HostCache& c = f.c();
        const HostCache::Digest empty = c.resident_digest();
        CHECK(empty.count == 0);
        f.leased(0, 0);
        f.leased(0, 1);
        CHECK(c.resident_digest() == empty);  // transients do not count
        c.apply(admit_release({ref(0, 1)}, {ref(0, 0)}));
        const HostCache::Digest one = c.resident_digest();
        CHECK(one.count == 1);
        CHECK(one.hash != empty.hash);
        (void)must(c.stream_slot(0));  // the lingering e0's slot is not resident: no change
        CHECK(c.resident_digest() == one);
        Decisions d;
        d.host_evict = {ref(0, 1)};
        c.apply(d);
        CHECK(c.resident_digest() == empty);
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
        const HostSlot b = must(c.lease(0, 1));  // the other slot
        CHECK(b.index == 1);
        CHECK_FALSE(c.lease(0, 2));  // the touched slot is not in the lingering FIFO and not computed
        c.end_waves({});
        const HostSlot r = must(c.lease(0, 2));
        CHECK(r.index == 0);  // e0 (heat 0) before e1 (heat 0): the lower expert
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
        const HostSlot r = must(c.lease(0, 0));
        CHECK(r.index == b.index);
        CHECK_FALSE(c.find(0, 1));
        const HostSlot r2 = must(c.lease(0, 1));
        CHECK(r2.index == a.index);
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
        const HostSlot s = must(c.find(0, 3));
        CHECK(c.flags(s) == (HostCache::tail | HostCache::duplicate));
        d = {};
        d.tail_set = {ref(0, 3)};  // set again: nothing changes
        c.apply(d);
        CHECK(c.flags(s) == (HostCache::tail | HostCache::duplicate));
        d = {};
        d.tail_clear = {ref(0, 3)};
        c.apply(d);
        c.apply(d);  // a clear bit stays clear
        CHECK(c.flags(s) == HostCache::duplicate);
        c.set_hot(0, 3, false);
        c.set_hot(0, 3, false);
        CHECK(c.flags(s) == 0);
        f.reads.complete(f.reads.last());
        c.commit();
        REQUIRE(c.state(s) == State::resident);  // e3 in slot 0

        // A pinned lingering slot is never leased.
        const HostSlot lin = f.leased(0, 0);  // slot 1
        c.apply(admit_release({}, {ref(0, 0)}));
        c.pin(lin);
        CHECK(c.flags(lin) == HostCache::pinned);
        CHECK(must(c.lease(0, 1)).index == 2);
        CHECK(must(c.lease(0, 2)).index == 3);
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
        c.pin(s);
        d = {};
        d.host_evict = {ref(0, 3)};
        c.apply(d);
        CHECK(c.state(s) == State::free);
        CHECK_FALSE(c.find(0, 3));
        CHECK_FALSE(c.lease(0, 6));
        c.unpin(s);
        const HostSlot u = must(c.lease(0, 6));
        CHECK(u.index == s.index);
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
