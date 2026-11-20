// SPDX-License-Identifier: Apache-2.0

// The Host Cache's reads: demand and join, wave reads, landed marks and the failed bit, the destructor's wait
// (005-SSD-STREAMING/HOST-TIER/HOST-CACHE acceptance.md). The fake completes reads by hand, also from other threads.

#include <doctest/doctest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "host_cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::hostcache;
using placement::Decisions;
using Status = ReadResult::Status;

TEST_SUITE("host_cache") {
    TEST_CASE("host_cache: demand and join: one submit of the record into the slot, a raise for a loading slot") {
        Fixture f;
        HostCache& c = f.c();
        const auto s = c.lease(1, 2);  // class 1: 8 KiB slots, 8,096-byte records
        REQUIRE(s);
        CHECK(f.reads.submitted().empty());
        c.demand(*s);
        const auto sub = f.reads.submitted();
        REQUIRE(sub.size() == 1);
        CHECK(sub[0].range == FileRange{f.recs[10].file, f.recs[10].offset, 8192});
        CHECK(sub[0].dst.data() == s->data);
        CHECK(sub[0].dst.size() == 8192);
        CHECK(sub[0].priority == reader::Priority::demand);
        CHECK(sub[0].cls == reader::ByteClass::demand);
        CHECK_FALSE(c.landed(*s).load());
        f.reads.complete(sub[0].ticket);
        CHECK(c.landed(*s).load());
        CHECK(s->data[8191] == pattern(f.recs[10].offset));
        CHECK_FALSE(c.failed(*s));

        Decisions d;
        d.release = {ref(1, 2)};
        d.prefetch = {{4, 1, 4}};
        c.apply(d);
        const auto p = c.find(1, 4);
        REQUIRE(p);
        REQUIRE(c.state(*p) == State::loading);
        const auto before = f.reads.submitted().size();
        c.demand(*p);
        CHECK(f.reads.submitted().size() == before);
        const auto raised = f.reads.raised();
        REQUIRE(raised.size() == 1);
        CHECK(raised[0].first == f.reads.last());
        CHECK(raised[0].second == reader::Priority::demand);
    }

    TEST_CASE("host_cache: waves: wave_read is a demand read of the given expert into the slot") {
        Fixture f;
        HostCache& c = f.c();
        const HostSlot a = f.leased(2, 0);
        CHECK(c.landed(a).load());
        const Snapshot before = snapshot(f);
        reader::ReadRequest q = c.wave_read(a, 2, 5);
        CHECK(snapshot(f) == before);
        CHECK(q.range == FileRange{f.recs[21].file, f.recs[21].offset, 12288});
        CHECK(q.dst.data() == a.data);
        CHECK(q.dst.size() == 12288);
        CHECK(q.priority == reader::Priority::demand);
        CHECK(q.cls == reader::ByteClass::demand);
        CHECK_FALSE(c.landed(a).load());
        const Ticket t = f.reads.add(std::move(q));
        f.reads.complete(t, Status::failed);
        CHECK(c.landed(a).load());
        CHECK(c.failed(a));
        CHECK(c.state(a) == State::transient);
    }

    TEST_CASE("host_cache: landed marks: cleared before each submit, set by every completion with its outcome") {
        Fixture f({2, 1, 1}, {0, 0, 0});
        HostCache& c = f.c();
        int e = 0;
        for (Status st : {Status::done, Status::failed, Status::cancelled}) {
            CAPTURE(static_cast<int>(st));
            const auto s = c.lease(0, e);
            REQUIRE(s);
            CHECK_FALSE(c.landed(*s).load());
            c.demand(*s);
            CHECK_FALSE(c.landed(*s).load());
            f.reads.complete(f.reads.last(), st);
            CHECK(c.landed(*s).load());
            CHECK(c.failed(*s) == (st != Status::done));
            Decisions d;
            d.release = {ref(0, e++)};
            c.apply(d);
            c.commit();  // a failed one is freed here
        }
        // A prefetch clears the mark of the lingering slot it reuses.
        const auto s = c.lease(0, 3);  // slot 1, freed by the cancelled read
        REQUIRE(s);
        c.demand(*s);
        f.reads.complete(f.reads.last());
        Decisions d;
        d.release = {ref(0, 3)};
        c.apply(d);
        CHECK(c.landed(*s).load());
        d = {};
        d.prefetch = {{1, 0, 4}, {2, 0, 5}};  // lingering slot 0 (e0), then slot 1 (e3, landed)
        c.apply(d);
        const auto p = c.find(0, 5);
        REQUIRE(p);
        CHECK(p->index == s->index);
        CHECK_FALSE(c.landed(*p).load());
        // Set with release order: another thread completes, this one reads the bytes after the acquire.
        std::thread t([&f] { f.reads.complete(f.reads.last()); });
        while (!c.landed(*p).load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        CHECK(p->data[0] == pattern(f.recs[5].offset));
        t.join();
    }

    TEST_CASE("host_cache: destructor: returns only after every read in flight has completed") {
        Fixture f;
        HostCache& c = f.c();
        for (int e = 0; e < 2; ++e) {
            c.demand(*c.lease(0, e));
        }
        Decisions d;
        d.release = {ref(0, 0), ref(0, 1)};
        d.prefetch = {{1, 1, 0}};
        c.apply(d);
        const auto sub = f.reads.submitted();
        REQUIRE(sub.size() == 3);
        std::atomic<std::size_t> started{0};  // completions begun
        const auto start = std::chrono::steady_clock::now();
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            for (const auto& s : sub) {
                ++started;
                f.reads.complete(s.ticket);  // done writes into the slot: after an unmap it would fault
            }
        });
        f.cache.reset();
        const auto end = std::chrono::steady_clock::now();
        CHECK(started.load() == 3);  // the last done had begun before the destructor returned
        CHECK(end - start >= std::chrono::milliseconds(50));
        CHECK(f.reads.cancelled().size() == 3);
        CHECK(f.reads.open() == 0);
        t.join();
    }
}
