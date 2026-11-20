// SPDX-License-Identifier: Apache-2.0

// The Host Cache at the tick and at begin: check's contract, apply's flips, prefetches and cancels, commit's Results
// and failures (005-SSD-STREAMING/HOST-TIER/HOST-CACHE acceptance.md: Contract, Prefetch and cancel, Failures).

#include <doctest/doctest.h>

#include <stdexcept>
#include <vector>

#include "host_cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::hostcache;
using placement::Decisions;
using placement::Result;
using Status = ReadResult::Status;

namespace {

// Transients (0,0) and (0,1); residents (1,0) and the tail (1,1); (1,2) loading under Prefetch id 50; (0,2)
// lingering.
struct Contract : Fixture {
    Contract() {
        leased(1, 0);
        leased(1, 1);
        leased(0, 2);
        Decisions d;
        d.admit = {ref(1, 0), ref(1, 1)};
        d.release = {ref(0, 2)};
        d.tail_set = {ref(1, 1)};
        d.prefetch = {{50, 1, 2}};
        c().apply(d);
        leased(0, 0);
        leased(0, 1);
    }
    static Decisions valid() {
        Decisions d;
        d.admit = {ref(0, 0)};
        d.release = {ref(0, 1)};
        return d;
    }
    void refused(const Decisions& d) {
        const Snapshot before = snapshot(*this);
        const auto submits = reads.submitted().size();
        CHECK_THROWS_AS(c().check(d), std::invalid_argument);
        CHECK_THROWS_AS(c().apply(d), std::invalid_argument);
        CHECK(snapshot(*this) == before);
        CHECK(reads.submitted().size() == submits);
        CHECK(reads.cancelled().empty());
    }
};

}  // namespace

TEST_SUITE("host_cache") {
    TEST_CASE("host_cache: contract: each violation throws from check and apply and changes nothing") {
        Contract f;
        Decisions d = Contract::valid();
        SUBCASE("a transient in neither admit nor release") { d.release.clear(); }
        SUBCASE("a transient in both") { d.release.push_back(ref(0, 0)); }
        SUBCASE("a transient twice") { d.release.push_back(ref(0, 1)); }
        SUBCASE("admit of a resident") { d.admit.push_back(ref(1, 0)); }
        SUBCASE("release of a lingering transient") { d.release.push_back(ref(0, 2)); }
        SUBCASE("host_evict of a transient") { d.host_evict = {ref(0, 0)}; }
        SUBCASE("host_evict of a lingering transient") { d.host_evict = {ref(0, 2)}; }
        SUBCASE("host_evict of a loading expert") { d.host_evict = {ref(1, 2)}; }
        SUBCASE("host_evict of a tail") { d.host_evict = {ref(1, 1)}; }
        SUBCASE("host_evict of an expert this tail_set makes a tail") {
            d.tail_set = {ref(1, 0)};
            d.host_evict = {ref(1, 0)};
        }
        SUBCASE("one expert in tail_set and tail_clear") {
            d.tail_set = {ref(2, 3)};
            d.tail_clear = {ref(2, 3)};
        }
        SUBCASE("a layer out of range") { d.tail_set = {ref(3, 0)}; }
        SUBCASE("an expert out of range") { d.prefetch = {{60, 2, 8}}; }
        SUBCASE("a repeated Prefetch id") { d.prefetch = {{60, 2, 0}, {60, 2, 1}}; }
        SUBCASE("a pending load's Prefetch id") { d.prefetch = {{50, 2, 0}}; }
        f.refused(d);
    }

    TEST_CASE("host_cache: contract: tail_clear and host_evict of one expert pass, so does a pinned slot's") {
        Contract f;
        Decisions d = Contract::valid();
        d.tail_clear = {ref(1, 1)};
        d.host_evict = {ref(1, 1)};
        const auto pinned = f.c().find(1, 0);
        f.c().pin(*pinned);
        d.host_evict.push_back(ref(1, 0));
        d.cancel = {12345};  // not ours: ignored
        CHECK_NOTHROW(f.c().check(d));
        f.c().apply(d);
        CHECK_FALSE(f.c().find(1, 1));
        CHECK_FALSE(f.c().find(1, 0));
        CHECK(f.c().state(*pinned) == State::free);
        CHECK(f.c().flags(*pinned) == HostCache::pinned);
        CHECK(f.reads.cancelled().empty());
    }

    TEST_CASE("host_cache: prefetch and cancel: Results, take-backs, rejections, cancels") {
        Fixture f({6, 4, 4}, {1, 1, 3});
        HostCache& c = f.c();
        SUBCASE("a prefetch above the floor: one submit, its Result after completion") {
            Decisions d;
            d.prefetch = {{7, 0, 3}};
            c.apply(d);
            const auto sub = f.reads.submitted();
            REQUIRE(sub.size() == 1);
            CHECK(sub[0].priority == reader::Priority::prefetch);
            CHECK(sub[0].cls == reader::ByteClass::prefetch);
            CHECK(sub[0].range == FileRange{f.recs[3].file, f.recs[3].offset, 4096});
            const auto s = c.find(0, 3);
            REQUIRE(s);
            CHECK(sub[0].dst.data() == s->data);
            CHECK(c.commit().empty());
            CHECK(c.state(*s) == State::loading);
            f.reads.complete(sub[0].ticket, Status::done, 1234, 0.25, 2.5);
            const auto rs = c.commit();
            REQUIRE(rs.size() == 1);
            CHECK(rs[0].id == 7);
            CHECK(rs[0].status == Result::Status::done);
            CHECK(rs[0].bytes == 1234);
            CHECK(rs[0].queue_ms == 0.25f);
            CHECK(rs[0].read_ms == 2.5f);
            CHECK(rs[0].upload_ms == 0.0f);
            CHECK(c.state(*s) == State::resident);
            CHECK(c.commit().empty());
        }
        SUBCASE("a prefetch of a lingering expert: no read, resident with 0 bytes") {
            const HostSlot a = f.leased(0, 1);
            Decisions d;
            d.release = {ref(0, 1)};
            c.apply(d);
            const auto submits = f.reads.submitted().size();
            d = {};
            d.prefetch = {{8, 0, 1}};
            c.apply(d);
            CHECK(f.reads.submitted().size() == submits);
            CHECK(c.state(a) == State::loading);
            CHECK(c.landed(a).load());
            const auto rs = c.commit();
            REQUIRE(rs.size() == 1);
            CHECK(rs[0].id == 8);
            CHECK(rs[0].status == Result::Status::done);
            CHECK(rs[0].bytes == 0);
            CHECK(c.state(a) == State::resident);
            CHECK(a.data[0] == pattern(f.recs[1].offset));
        }
        SUBCASE("a prefetch of a mapped expert or below the floor: a cancelled Result, nothing changed") {
            const HostSlot a = f.leased(0, 1);
            Decisions d;
            d.admit = {ref(0, 1)};
            d.prefetch = {{9, 2, 0}};  // class 2: 4 free, floor 3
            c.apply(d);
            f.reads.complete(f.reads.last());
            REQUIRE(c.commit().size() == 1);
            const Snapshot before = snapshot(f);
            const auto submits = f.reads.submitted().size();
            d = {};
            d.prefetch = {{10, 0, 1}, {11, 2, 1}};  // resident; class 2: 3 free
            c.apply(d);
            CHECK(snapshot(f) == before);
            CHECK(f.reads.submitted().size() == submits);
            const auto rs = c.commit();
            REQUIRE(rs.size() == 2);
            CHECK(rs[0].id == 10);
            CHECK(rs[0].status == Result::Status::cancelled);
            CHECK(rs[1].id == 11);
            CHECK(rs[1].status == Result::Status::cancelled);
            CHECK(c.state(a) == State::resident);
        }
        SUBCASE("a cancel of an in-flight load: Reader::cancel once, find empty at once, free at commit") {
            Decisions d;
            d.prefetch = {{12, 1, 3}};
            c.apply(d);
            const auto s = c.find(1, 3);
            REQUIRE(s);
            d = {};
            d.cancel = {12};
            c.apply(d);
            CHECK(f.reads.cancelled() == std::vector<Ticket>{f.reads.last()});
            CHECK_FALSE(c.find(1, 3));
            CHECK(c.commit().empty());
            CHECK(c.state(*s) == State::loading);
            c.apply(d);  // a second cancel of the id: nothing
            CHECK(f.reads.cancelled().size() == 1);
            f.reads.complete(f.reads.last(), Status::done);
            const auto rs = c.commit();
            REQUIRE(rs.size() == 1);
            CHECK(rs[0].id == 12);
            CHECK(rs[0].status == Result::Status::cancelled);
            CHECK(c.state(*s) == State::free);
            CHECK_FALSE(c.find(1, 3));
            CHECK(f.warnings.empty());
        }
    }

    TEST_CASE("host_cache: failures: failed prefetch and demand reads free their slots at commit with a warning") {
        Fixture f;
        HostCache& c = f.c();
        SUBCASE("a failed prefetch read") {
            Decisions d;
            d.prefetch = {{3, 0, 3}};
            c.apply(d);
            const auto s = c.find(0, 3);
            REQUIRE(s);
            f.reads.complete(f.reads.last(), Status::failed);
            const auto rs = c.commit();
            REQUIRE(rs.size() == 1);
            CHECK(rs[0].id == 3);
            CHECK(rs[0].status == Result::Status::failed);
            CHECK(c.state(*s) == State::free);
            CHECK_FALSE(c.find(0, 3));
            REQUIRE(f.warnings.size() == 1);
            CHECK(f.warnings[0].code == "host_load_failed");
            CHECK(f.warnings[0].message == "layer 0 expert 3: failed");
        }
        SUBCASE("a failed demand read") {
            const auto s = c.lease(1, 5);
            REQUIRE(s);
            c.demand(*s);
            f.reads.complete(f.reads.last(), Status::failed);
            CHECK(c.failed(*s));
            Decisions d;
            d.release = {ref(1, 5)};
            c.apply(d);
            CHECK(c.find(1, 5) == *s);  // lingering until the commit
            CHECK(c.commit().empty());
            CHECK(c.state(*s) == State::free);
            CHECK_FALSE(c.find(1, 5));
            REQUIRE(f.warnings.size() == 1);
            CHECK(f.warnings[0].code == "host_load_failed");
            CHECK(f.warnings[0].message == "layer 1 expert 5: failed");
            // Freed, not lingering: a touch is refused, and the slot is leased again before the lingering ones.
            CHECK_THROWS_AS(c.touch(*s), std::logic_error);
        }
    }

    TEST_CASE("host_cache: failures: a prefetch the Reader refuses fails at once, and apply goes on") {
        Fixture f;  // class 0: 6 slots, floor 1
        HostCache& c = f.c();
        Decisions d;
        d.prefetch = {{7, 0, 3}, {8, 0, 4}};
        d.cancel = {8};
        f.reads.refuse();  // the first submit: e.g. a record past the pack's end
        CHECK_NOTHROW(c.apply(d));
        // The refused load leaves nothing behind: no map entry, its slot free and unpinned, nothing pending.
        CHECK_FALSE(c.find(0, 3));
        const HostSlot s0{0, 0, nullptr};
        CHECK(c.state(s0) == State::free);
        CHECK(c.flags(s0) == 0);
        // The later prefetch and the cancel were applied.
        const auto subs = f.reads.submitted();
        REQUIRE(subs.size() == 1);
        CHECK(subs[0].range.offset == f.recs[4].offset);
        CHECK(f.reads.cancelled().size() == 1);
        CHECK_FALSE(c.find(0, 4));
        REQUIRE(f.warnings.size() == 1);
        CHECK(f.warnings[0].code == "host_load_failed");
        CHECK(f.warnings[0].message.rfind("layer 0 expert 3: failed", 0) == 0);
        const auto rs = c.commit();
        REQUIRE(rs.size() == 1);
        CHECK(rs[0].id == 7);
        CHECK(rs[0].status == Result::Status::failed);
        CHECK(rs[0].bytes == 0);
        // The id is no pending load's, and the expert is a plain miss: a demand reads it and lands.
        d = {};
        d.prefetch = {{7, 1, 0}};
        CHECK_NOTHROW(c.check(d));
        const auto m = c.lease(0, 3);
        REQUIRE(m);
        c.demand(*m);
        f.reads.complete(f.reads.last());
        CHECK(c.landed(*m).load());
        f.reads.complete(subs[0].ticket, Status::cancelled);
        const auto rs2 = c.commit();
        REQUIRE(rs2.size() == 1);
        CHECK(rs2[0].id == 8);
        CHECK(rs2[0].status == Result::Status::cancelled);
    }
}
