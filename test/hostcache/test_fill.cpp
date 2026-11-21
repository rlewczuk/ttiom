// SPDX-License-Identifier: Apache-2.0

// The Host Cache's background fill: start_fill's assignment, the fill thread's order and lanes, the claim that
// demand and cancel share with it, its end (populate, report, wait_fill), the destructor and the pinning
// (005-SSD-STREAMING/HOST-TIER/HOST-FILL acceptance.md). The fake completes reads by hand or from its own threads
// after seeded random delays; its hold keeps the fill thread inside a submit.

#include <doctest/doctest.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "host_cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::hostcache;
using placement::Decisions;
using placement::Prefetch;
using Result = placement::Result;
using Status = ReadResult::Status;

namespace {

// The fill's done: how often it ran, its last report, and that it had returned. Declared before the Fixture, so it
// outlives the cache's destructor, which can run done.
struct DoneLog {
    std::mutex m;
    int calls = 0;
    HostCacheLoadReport report{};
    std::atomic<bool> returned{false};
    std::chrono::milliseconds linger{0};  // how long done takes

    std::function<void(const HostCacheLoadReport&)> fn() {
        return [this](const HostCacheLoadReport& r) {
            {
                const std::lock_guard lock(m);
                ++calls;
                report = r;
            }
            std::this_thread::sleep_for(linger);
            returned = true;
        };
    }
    int count() {
        const std::lock_guard lock(m);
        return calls;
    }
    HostCacheLoadReport last() {
        const std::lock_guard lock(m);
        return report;
    }
};

// Polls pred for up to 5 s.
bool eventually(const std::function<bool()>& pred) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!pred()) {
        if (std::chrono::steady_clock::now() > end) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

// A CPU below CPU_SETSIZE that is not configured, or -1.
int unconfigured_cpu() {
    for (int k = CPU_SETSIZE - 1; k >= 0; --k) {
        if (!std::filesystem::exists("/sys/devices/system/cpu/cpu" + std::to_string(k))) {
            return k;
        }
    }
    return -1;
}

std::vector<FakeReads::Submitted> into(const FakeReads& r, const std::byte* dst) {
    std::vector<FakeReads::Submitted> out;
    for (const auto& s : r.submitted()) {
        if (s.dst.data() == dst) {
            out.push_back(s);
        }
    }
    return out;
}

std::size_t raises_of(const FakeReads& r, Ticket t) {
    std::size_t n = 0;
    for (const auto& [ticket, p] : r.raised()) {
        n += ticket == t && p == reader::Priority::demand ? 1 : 0;
    }
    return n;
}

std::size_t cancels_of(const FakeReads& r, Ticket t) {
    std::size_t n = 0;
    for (Ticket c : r.cancelled()) {
        n += c == t ? 1 : 0;
    }
    return n;
}

const Result* result_of(const std::vector<Result>& rs, std::uint32_t id) {
    for (const Result& r : rs) {
        if (r.id == id) {
            return &r;
        }
    }
    return nullptr;
}

void cancel(HostCache& c, std::uint32_t id) {
    Decisions d;
    d.cancel = {id};
    c.apply(d);
}

// Releases the fake's hold whatever way a case leaves.
struct HoldGuard {
    FakeReads& r;
    ~HoldGuard() { r.release(); }
};

// The region's first byte: class 0's base, from a mapped slot of class 0.
std::byte* region_base(const HostSlot& s, const placement::HostBudget& b) {
    REQUIRE(s.cls == 0);
    return s.data - std::uint64_t{s.index} * b.classes[0].slot_bytes;
}

std::uint64_t region_bytes(const placement::HostBudget& b) {
    std::uint64_t n = 0;
    for (const auto& c : b.classes) {
        n += c.slot_bytes * c.slots;
    }
    return n;
}

}  // namespace

TEST_SUITE("host_cache") {
    TEST_CASE("host_cache: fill: Assignment: in order from each class's floor, the misfits cancelled at commit") {
        DoneLog log;
        Fixture f({5, 6}, {2, 3});  // layer 0: class 0 (4 KiB); layers 1 and 2: class 1 (8 KiB)
        HostCache& c = f.c();
        f.reads.set_lanes(100);
        Decisions d;
        d.prefetch = {{1, 0, 7}};  // takes class 0's slot 0, so slot 1 is a never-used reserve slot
        c.apply(d);
        REQUIRE(must(c.find(0, 7)).index == 0);
        const std::vector<Prefetch> loads = {
            {10, 0, 0},
            {11, 1, 0},
            {12, 0, 1},
            {13, 1, 0},  // repeats an expert
            {14, 0, 7},  // a mapped expert
            {15, 1, 1},
            {16, 0, 2},
            {17, 2, 0},
            {18, 0, 3},  // class 0 has no slot left
            {19, 1, 2},  // class 1 has no slot left
            {20, 0, 4},
        };
        c.start_fill(loads, log.fn());
        const std::vector<std::tuple<int, int, std::uint8_t, std::uint32_t>> want = {
            {0, 0, 0, 2}, {1, 0, 1, 3}, {0, 1, 0, 3}, {1, 1, 1, 4}, {0, 2, 0, 4}, {2, 0, 1, 5}};
        for (const auto& [l, e, cls, index] : want) {
            CAPTURE(l);
            CAPTURE(e);
            const HostSlot s = must(c.find(l, e));
            CHECK(s.cls == cls);
            CHECK(s.index == index);
            CHECK(c.state(s) == State::loading);
        }
        for (const auto& [l, e] : std::vector<std::pair<int, int>>{{0, 3}, {0, 4}, {1, 2}}) {
            CHECK_FALSE(c.find(l, e));
        }
        for (std::uint32_t i : {1u}) {
            CHECK(c.state({0, i, nullptr}) == State::free);
        }
        for (std::uint32_t i : {0u, 1u, 2u}) {
            CHECK(c.state({1, i, nullptr}) == State::free);
        }
        const std::vector<Result> rs = c.commit();
        CHECK(rs.size() == 5);
        for (std::uint32_t id : {13u, 14u, 18u, 19u, 20u}) {
            CAPTURE(id);
            const Result* r = result_of(rs, id);
            REQUIRE(r != nullptr);
            CHECK(r->status == Result::Status::cancelled);
        }
        CHECK_THROWS_AS(c.start_fill({}, {}), std::logic_error);
        // The reserve stays first in reuse order: a lease takes class 0's never-used slot 1.
        const HostSlot leased = must(c.lease(0, 5));
        CHECK(leased.index == 1);

        f.reads.wait_submitted(7);
        for (const auto& s : f.reads.submitted()) {
            if (s.cls == reader::ByteClass::fill) {
                f.reads.complete(s.ticket);
            }
        }
        c.wait_fill();
        CHECK(log.count() == 1);
        CHECK(log.last().experts == 6);
        CHECK(log.last().failed == 0);
    }

    TEST_CASE("host_cache: fill: Assignment: a repeated or pending id throws, a second or late start_fill too") {
        {
            Fixture f;
            const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}, {1, 0, 2}};
            const Snapshot before = snapshot(f);
            CHECK_THROWS_AS(f.c().start_fill(loads, {}), std::invalid_argument);
            CHECK(snapshot(f) == before);
            CHECK(f.reads.submitted().empty());
            Decisions d;
            d.prefetch = {{5, 1, 0}};
            f.c().apply(d);
            const Snapshot pending = snapshot(f);
            const std::vector<Prefetch> clash = {{4, 0, 0}, {5, 0, 1}};
            CHECK_THROWS_AS(f.c().start_fill(clash, {}), std::invalid_argument);
            CHECK(snapshot(f) == pending);
            const std::vector<Prefetch> range = {{4, 0, 0}, {6, 3, 0}};
            CHECK_THROWS_AS(f.c().start_fill(range, {}), std::invalid_argument);
            CHECK(snapshot(f) == pending);
            CHECK_THROWS_AS(f.c().wait_fill(), std::logic_error);
        }
        {
            Fixture f;
            f.c().lease(0, 0);
            CHECK_THROWS_AS(f.c().start_fill({}, {}), std::logic_error);
        }
    }

    TEST_CASE("host_cache: fill: Order and class: each read once, in order, prefetch priority, fill bytes") {
        DoneLog log;
        Fixture f;
        HostCache& c = f.c();
        f.reads.set_lanes(100);
        const std::vector<Prefetch> loads = {{1, 2, 3}, {2, 0, 5}, {3, 1, 0}, {4, 0, 1}, {5, 2, 0}, {6, 1, 7}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(loads.size());
        const auto sub = f.reads.submitted();
        REQUIRE(sub.size() == loads.size());
        for (std::size_t i = 0; i < loads.size(); ++i) {
            CAPTURE(i);
            const int l = loads[i].layer, e = loads[i].expert;
            const HostSlot s = must(c.find(l, e));
            const FileRange& rec = f.recs[l * kExperts + e];
            CHECK(sub[i].range == FileRange{rec.file, rec.offset, f.b.classes[s.cls].slot_bytes});
            CHECK(sub[i].dst.data() == s.data);
            CHECK(sub[i].dst.size() == f.b.classes[s.cls].slot_bytes);
            CHECK(sub[i].priority == reader::Priority::prefetch);
            CHECK(sub[i].cls == reader::ByteClass::fill);
        }
        for (const auto& s : sub) {
            f.reads.complete(s.ticket);
        }
        c.wait_fill();
        CHECK(f.reads.submitted().size() == loads.size());
        CHECK(f.reads.raised().empty());
    }

    TEST_CASE("host_cache: fill: Lanes cap: the most fill reads in flight is the lanes exactly") {
        for (int lanes : {1, 2, 3}) {
            CAPTURE(lanes);
            DoneLog log;
            Fixture f({24}, {0});  // every layer in class 0
            HostCache& c = f.c();
            f.reads.set_lanes(lanes);
            std::vector<Prefetch> loads;
            loads.reserve(24);
            for (std::uint32_t e = 0; e < 24; ++e) {
                loads.push_back(
                    {e + 1, static_cast<std::uint16_t>(e / kExperts), static_cast<placement::Expert>(e % kExperts)});
            }
            c.start_fill(loads, log.fn());
            f.reads.wait_submitted(static_cast<std::size_t>(lanes));
            f.reads.start_completer(static_cast<std::uint32_t>(lanes));
            c.wait_fill();
            CHECK(f.reads.max_fill_open() == static_cast<std::size_t>(lanes));
            CHECK(f.reads.submitted().size() == loads.size());
            CHECK(log.last().experts == 24);
        }
    }

    TEST_CASE("host_cache: fill: Claim, deterministic: demand of an unsubmitted fill slot submits it at demand") {
        for (int run = 0; run < 100; ++run) {
            DoneLog log;
            Fixture f;
            HostCache& c = f.c();
            const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
            c.start_fill(loads, log.fn());
            f.reads.wait_submitted(1);  // lanes 1: the fill waits for a lane before it claims (0, 1)
            const HostSlot b = must(c.find(0, 1));
            c.demand(b);
            const auto mine = into(f.reads, b.data);
            REQUIRE(mine.size() == 1);
            CHECK(mine[0].priority == reader::Priority::demand);
            CHECK(mine[0].cls == reader::ByteClass::demand);
            for (const auto& s : f.reads.submitted()) {
                f.reads.complete(s.ticket);
            }
            c.wait_fill();
            CHECK(into(f.reads, b.data).size() == 1);
            CHECK(f.reads.submitted().size() == 2);
            CHECK(f.reads.raised().empty());
            CHECK(log.last().experts == 2);
            CHECK(log.last().bytes == f.b.classes[0].slot_bytes * 2);  // the demand-submitted one's included
            const std::vector<Result> rs = c.commit();
            REQUIRE(result_of(rs, 2) != nullptr);
            CHECK(result_of(rs, 2)->status == Result::Status::done);
            CHECK(c.state(b) == State::resident);
        }
    }

    TEST_CASE("host_cache: fill: Claim, deterministic: demand of a submitted fill read raises it once") {
        for (int run = 0; run < 100; ++run) {
            DoneLog log;
            Fixture f;
            HostCache& c = f.c();
            f.reads.set_lanes(2);
            const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}};
            c.start_fill(loads, log.fn());
            f.reads.wait_submitted(2);  // (0, 1)'s submit has begun, so (0, 0)'s has returned
            const HostSlot a = must(c.find(0, 0));
            const Ticket t = into(f.reads, a.data).at(0).ticket;
            c.demand(a);
            c.demand(a);  // a second demand of the same read raises nothing more
            CHECK(raises_of(f.reads, t) == 1);
            CHECK(f.reads.raised().size() == 1);
            CHECK(f.reads.submitted().size() == 2);
            f.reads.start_completer(static_cast<std::uint32_t>(run));
            c.wait_fill();
            CHECK(into(f.reads, a.data).size() == 1);
            CHECK(f.reads.raised().size() == 1);
        }
    }

    TEST_CASE("host_cache: fill: Claim, deterministic: inside the submit window demand and cancel do not wait") {
        for (int run = 0; run < 100; ++run) {
            for (bool demand : {true, false}) {
                CAPTURE(run);
                CAPTURE(demand);
                DoneLog log;
                Fixture f;
                HostCache& c = f.c();
                const HoldGuard guard{f.reads};
                const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
                c.start_fill(loads, log.fn());
                f.reads.wait_submitted(1);
                const HostSlot b = must(c.find(0, 1));
                f.reads.hold(b.data);
                f.reads.complete(f.reads.last());  // a lane frees: the fill submits (0, 1) and blocks inside
                f.reads.wait_held();
                const Ticket t = f.reads.last();
                if (demand) {
                    c.demand(b);
                    CHECK(f.reads.raised().empty());
                } else {
                    cancel(c, 2);
                    CHECK_FALSE(c.find(0, 1));
                    CHECK(f.reads.cancelled().empty());
                }
                CHECK(f.reads.submitted().size() == 2);
                f.reads.release();
                if (demand) {
                    CHECK(eventually([&] { return raises_of(f.reads, t) == 1; }));
                    f.reads.complete(t);
                } else {
                    CHECK(eventually([&] { return cancels_of(f.reads, t) == 1; }));
                    f.reads.complete(t, Status::cancelled);
                }
                c.wait_fill();
                CHECK(f.reads.raised().size() == (demand ? 1u : 0u));
                CHECK(f.reads.cancelled().size() == (demand ? 0u : 1u));
                CHECK(f.reads.submitted().size() == 2);
                const std::vector<Result> rs = c.commit();
                REQUIRE(result_of(rs, 2) != nullptr);
                CHECK(result_of(rs, 2)->status == (demand ? Result::Status::done : Result::Status::cancelled));
            }
        }
    }

    TEST_CASE(
        "host_cache: fill: Claim, deterministic: a read that completes inside its submit window commits only after "
        "the submit returned") {
        DoneLog log;
        Fixture f;
        HostCache& c = f.c();
        const HoldGuard guard{f.reads};
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(1);
        const HostSlot b = must(c.find(0, 1));
        f.reads.hold(b.data);
        f.reads.complete(f.reads.last());  // a lane frees: the fill submits (0, 1) and blocks inside
        f.reads.wait_held();
        f.reads.complete(f.reads.last(), Status::failed);  // its done runs before the fill thread has its ticket
        std::vector<Result> rs = c.commit();
        REQUIRE(result_of(rs, 1) != nullptr);
        CHECK(result_of(rs, 2) == nullptr);  // freed now, the slot could be reused while its ticket is written
        CHECK(c.state(b) == State::loading);
        f.reads.release();
        c.wait_fill();
        rs = c.commit();
        REQUIRE(result_of(rs, 2) != nullptr);
        CHECK(result_of(rs, 2)->status == Result::Status::failed);
        CHECK_FALSE(c.find(0, 1));
        CHECK(c.state(b) == State::free);
    }

    TEST_CASE("host_cache: fill: Claim, deterministic: cancel of an unsubmitted fill load submits nothing") {
        for (int run = 0; run < 100; ++run) {
            DoneLog log;
            Fixture f;
            HostCache& c = f.c();
            const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
            c.start_fill(loads, log.fn());
            f.reads.wait_submitted(1);
            const HostSlot b = must(c.find(0, 1));
            cancel(c, 2);
            CHECK_FALSE(c.find(0, 1));
            const std::vector<Result> rs = c.commit();
            REQUIRE(rs.size() == 1);
            CHECK(rs[0].id == 2);
            CHECK(rs[0].status == Result::Status::cancelled);
            CHECK(c.state(b) == State::free);
            f.reads.complete(f.reads.last());
            c.wait_fill();
            CHECK(into(f.reads, b.data).empty());
            CHECK(f.reads.cancelled().empty());
            CHECK(log.last().experts == 1);
            CHECK(log.last().failed == 1);
        }
    }

    TEST_CASE("host_cache: fill: Claim, stress: one submit per slot, one raise per demanded fill read, one Result") {
        // 4 layers × 32 experts in 2 classes; each run fills 64 of them in a seeded order.
        const auto start = std::chrono::steady_clock::now();
        constexpr int kRuns = 200, kLoads = 64;
        std::size_t raises = 0, by_demand = 0, unsubmitted = 0, cancels = 0;  // what the runs exercised
        for (int run = 0; run < kRuns; ++run) {
            CAPTURE(run);
            std::mt19937 rng(static_cast<std::uint32_t>(run));
            DoneLog log;
            Fixture f({24, 52}, {2, 2}, false, 4, 32);
            HostCache& c = f.c();
            f.reads.set_lanes(1 + run % 4);
            std::vector<std::uint32_t> experts(std::size_t{4} * 32);
            for (std::uint32_t e = 0; e < experts.size(); ++e) {
                experts[e] = e;
            }
            std::shuffle(experts.begin(), experts.end(), rng);
            std::vector<Prefetch> loads;
            std::uint32_t room[2] = {22, 50};  // each class's slots above its floor
            for (std::uint32_t i = 0; loads.size() < kLoads; ++i) {
                const std::uint32_t e = experts[i];
                if (room[e < 32 ? 0 : 1] == 0) {
                    continue;
                }
                --room[e < 32 ? 0 : 1];
                loads.push_back(
                    {static_cast<std::uint32_t>(100 + i),
                     static_cast<std::uint16_t>(e / 32),
                     static_cast<placement::Expert>(e % 32)});
            }
            f.reads.start_completer(static_cast<std::uint32_t>(run));
            c.start_fill(loads, log.fn());
            std::vector<std::byte*> dst(kLoads);
            for (int i = 0; i < kLoads; ++i) {
                dst[i] = must(c.find(loads[i].layer, loads[i].expert)).data;
            }
            std::set<std::uint32_t> cancelled;  // ids
            std::set<std::byte*> demanded;
            std::map<std::uint32_t, int> results;
            auto take = [&results](const std::vector<Result>& rs) {
                for (const Result& r : rs) {
                    ++results[r.id];
                }
            };
            std::uniform_int_distribution<int> pick(0, kLoads - 1), what(0, 7);
            while (!log.returned.load()) {
                const int i = pick(rng);
                const auto s = c.find(loads[i].layer, loads[i].expert);
                if (s && c.state(*s) == State::loading) {
                    const int w = what(rng);
                    if (w < 3) {
                        c.demand(*s);
                        demanded.insert(s->data);
                    } else if (w == 3) {
                        cancel(c, loads[i].id);
                        cancelled.insert(loads[i].id);
                    }
                }
                take(c.commit());
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            c.wait_fill();
            take(c.commit());
            const auto sub = f.reads.submitted();
            raises += f.reads.raised().size();
            cancels += f.reads.cancelled().size();
            for (int i = 0; i < kLoads; ++i) {
                CAPTURE(i);
                std::vector<FakeReads::Submitted> mine;
                for (const auto& s : sub) {
                    if (s.dst.data() == dst[i]) {
                        mine.push_back(s);
                    }
                }
                REQUIRE(mine.size() <= 1);
                by_demand += !mine.empty() && mine[0].priority == reader::Priority::demand ? 1 : 0;
                unsubmitted += mine.empty() ? 1 : 0;
                if (mine.empty()) {
                    CHECK(cancelled.count(loads[i].id) == 1);
                } else if (mine[0].priority == reader::Priority::prefetch && demanded.count(dst[i]) == 1) {
                    CHECK(raises_of(f.reads, mine[0].ticket) == 1);
                } else {
                    CHECK(raises_of(f.reads, mine[0].ticket) == 0);
                }
                CHECK(results[loads[i].id] == 1);
            }
            CHECK(results.size() == static_cast<std::size_t>(kLoads));
            CHECK(log.count() == 1);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        MESSAGE(
            "fill stress: " << kRuns << " runs of " << kLoads << " loads in " << s << " s; " << raises << " raises, "
                            << by_demand << " demand submits, " << cancels << " Reader cancels, " << unsubmitted
                            << " cancelled unsubmitted");
    }

    TEST_CASE("host_cache: fill: Failure: a failed fill read frees its slot with a failed Result and a warning") {
        DoneLog log;
        Fixture f;
        HostCache& c = f.c();
        f.reads.set_lanes(4);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(2);
        const HostSlot a = must(c.find(0, 0));
        const auto sub = f.reads.submitted();
        f.reads.complete(sub[0].ticket, Status::failed);
        f.reads.complete(sub[1].ticket);
        CHECK(eventually([&] { return log.returned.load(); }));
        const std::vector<Result> rs = c.commit();
        REQUIRE(result_of(rs, 1) != nullptr);
        CHECK(result_of(rs, 1)->status == Result::Status::failed);
        CHECK_FALSE(c.find(0, 0));
        CHECK(c.state(a) == State::free);
        REQUIRE(f.warnings.size() == 1);
        CHECK(f.warnings[0].code == "host_load_failed");
        CHECK(f.warnings[0].message == "layer 0 expert 0: failed");
        CHECK(log.last().failed == 1);
        CHECK(log.last().experts == 1);
        unsigned char vec = 0;
        REQUIRE(mincore(a.data, 4096, &vec) == 0);
        CHECK((vec & 1) == 1);  // populated
    }

    TEST_CASE("host_cache: fill: Failure: a submit the Reader refuses fails the load") {
        DoneLog log;
        Fixture f;
        HostCache& c = f.c();
        f.reads.refuse(1);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(1);
        f.reads.complete(f.reads.last());
        c.wait_fill();
        CHECK(log.last().failed == 1);
        CHECK(log.last().experts == 1);
        const std::vector<Result> rs = c.commit();
        REQUIRE(result_of(rs, 1) != nullptr);
        CHECK(result_of(rs, 1)->status == Result::Status::failed);
        CHECK_FALSE(c.find(0, 0));
        REQUIRE(f.warnings.size() == 1);
        CHECK(f.warnings[0].code == "host_load_failed");
        CHECK(f.warnings[0].message == "layer 0 expert 0: failed (reader submit: range past the file end)");
    }

    TEST_CASE("host_cache: fill: Failure: a demand submit of a fill load the Reader refuses fails the load") {
        DoneLog log;
        {
            Fixture f;
            HostCache& c = f.c();
            const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
            c.start_fill(loads, log.fn());
            f.reads.wait_submitted(1);  // lanes 1: (0, 1) is not claimed yet
            const HostSlot b = must(c.find(0, 1));
            f.reads.refuse(1);
            c.demand(b);
            const std::vector<Result> rs = c.commit();
            REQUIRE(result_of(rs, 2) != nullptr);
            CHECK(result_of(rs, 2)->status == Result::Status::failed);
            CHECK(c.state(b) == State::free);
            REQUIRE(f.warnings.size() == 1);
            CHECK(f.warnings[0].code == "host_load_failed");
            CHECK(f.warnings[0].message == "layer 0 expert 1: failed (reader submit: range past the file end)");
            f.reads.complete(f.reads.last());
            c.wait_fill();
            CHECK(f.reads.submitted().size() == 1);
            CHECK(log.last().experts == 1);
            CHECK(log.last().failed == 1);
        }  // the destructor returns: no read is left counted in flight
    }

    TEST_CASE("host_cache: fill: Populate: after done every page of the region is resident, bytes kept") {
        DoneLog log;
        Fixture f({6, 4, 4}, {1, 1, 1});  // unlocked, so only the reserve is faulted in at construction
        HostCache& c = f.c();
        f.reads.set_lanes(4);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 1, 0}, {3, 0, 1}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(3);
        const HostSlot a = must(c.find(0, 0)), b = must(c.find(1, 0)), d = must(c.find(0, 1));
        std::byte* const base = region_base(a, f.b);
        const std::uint64_t bytes = region_bytes(f.b);
        const std::size_t pages = bytes / 4096;
        std::vector<unsigned char> vec(pages);
        REQUIRE(mincore(base, bytes, vec.data()) == 0);
        CHECK(std::count_if(vec.begin(), vec.end(), [](unsigned char v) {
                  return (v & 1) != 0;
              }) < static_cast<std::ptrdiff_t>(pages));
        const auto sub = f.reads.submitted();
        f.reads.complete(sub[0].ticket);
        // A read that wrote part of its slot before it failed: populate leaves the bytes.
        std::memset(b.data, 0x5a, 8192);
        f.reads.complete(sub[1].ticket, Status::failed);
        f.reads.complete(sub[2].ticket, Status::cancelled);
        c.wait_fill();
        REQUIRE(mincore(base, bytes, vec.data()) == 0);
        CHECK(std::count_if(vec.begin(), vec.end(), [](unsigned char v) {
                  return (v & 1) != 0;
              }) == static_cast<std::ptrdiff_t>(pages));
        CHECK(b.data[0] == std::byte{0x5a});
        CHECK(b.data[8191] == std::byte{0x5a});
        CHECK(a.data[0] == pattern(f.recs[0].offset));
        CHECK(d.data[0] == std::byte{0});
    }

    TEST_CASE("host_cache: fill: Report and wait: done once, its counts and bytes, wait_fill after it returned") {
        DoneLog log;
        log.linger = std::chrono::milliseconds(20);
        Fixture f;
        HostCache& c = f.c();
        CHECK_THROWS_AS(c.wait_fill(), std::logic_error);
        f.reads.set_lanes(2);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}, {3, 1, 0}, {4, 1, 1}, {5, 2, 0}};
        c.start_fill(loads, log.fn());
        f.reads.wait_submitted(2);
        const HostSlot demanded = must(c.find(2, 0));
        c.demand(demanded);  // not yet submitted by the fill: submitted here
        std::vector<HostSlot> slots;
        slots.reserve(loads.size());
        for (const Prefetch& p : loads) {
            slots.push_back(must(c.find(p.layer, p.expert)));
        }
        std::uint64_t want = 0;
        std::thread t([&] {
            std::set<Ticket> seen;
            int k = 0;
            while (seen.size() < loads.size()) {
                for (const auto& s : f.reads.submitted()) {
                    if (seen.insert(s.ticket).second) {
                        const bool fail = s.dst.data() == slots[1].data;
                        const std::uint64_t n = 1000 + 7 * k++;
                        want += fail ? 0 : n;
                        f.reads.complete(s.ticket, fail ? Status::failed : Status::done, n);
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        });
        c.wait_fill();
        CHECK(log.returned.load());
        t.join();
        CHECK(log.count() == 1);
        const HostCacheLoadReport r = log.last();
        CHECK(r.experts == 4);
        CHECK(r.failed == 1);
        CHECK(r.experts + r.failed == loads.size());
        CHECK(r.bytes == want);
        CHECK(r.ms > 0.0);
        for (std::size_t i = 0; i < slots.size(); ++i) {
            CAPTURE(i);
            CHECK(c.state(slots[i]) == (i == 1 ? State::free : State::resident));
        }
        CHECK(into(f.reads, demanded.data).at(0).priority == reader::Priority::demand);
        const std::vector<Result> rs = c.commit();
        CHECK(rs.size() == loads.size());
        for (const Prefetch& p : loads) {
            REQUIRE(result_of(rs, p.id) != nullptr);
            CHECK(result_of(rs, p.id)->status == (p.id == 2 ? Result::Status::failed : Result::Status::done));
        }
        CHECK(c.commit().empty());
        c.wait_fill();  // a second wait returns at once
        CHECK(log.count() == 1);
    }

    TEST_CASE("host_cache: fill: Destructor: mid-fill it cancels the reads, runs done once, submits no more") {
        DoneLog log;
        Fixture f({10, 4, 4}, {1, 1, 1});
        f.reads.set_lanes(4);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}, {5, 0, 4}, {6, 0, 5}};
        f.c().start_fill(loads, log.fn());
        f.reads.wait_submitted(4);  // the fill waits for a lane, not inside a submit
        const auto sub = f.reads.submitted();
        std::atomic<std::size_t> started{0};
        const auto start = std::chrono::steady_clock::now();
        std::thread t([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            for (const auto& s : sub) {
                ++started;
                f.reads.complete(s.ticket, Status::cancelled);
            }
        });
        f.cache.reset();
        const auto end = std::chrono::steady_clock::now();
        // Checked before the join: the destructor returned only once every read in flight had completed.
        CHECK(started.load() == 4);
        CHECK(f.reads.open() == 0);
        t.join();
        CHECK(end - start >= std::chrono::milliseconds(20));
        CHECK(f.reads.submitted().size() == 4);
        CHECK(f.reads.cancelled().size() == 4);
        CHECK(log.count() == 1);
        CHECK(log.last().experts == 0);
        CHECK(log.last().failed == loads.size());
    }

    TEST_CASE("host_cache: fill: Pinning: the fill thread runs on fill_cpus, or unpinned with one warning") {
        cpu_set_t own;
        REQUIRE(sched_getaffinity(0, sizeof own, &own) == 0);
        int cpu = -1;
        for (int k = 0; k < CPU_SETSIZE && cpu < 0; ++k) {
            if (CPU_ISSET(k, &own)) {
                cpu = k;
            }
        }
        REQUIRE(cpu >= 0);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
        {
            DoneLog log;
            Fixture f({6, 4, 4}, {1, 1, 1}, false, kLayers, kExperts, {cpu});
            f.reads.start_completer(1);
            f.c().start_fill(loads, log.fn());
            f.c().wait_fill();
            CHECK(f.warnings.empty());
            const auto sub = f.reads.submitted();
            REQUIRE(sub.size() == 2);
            for (const auto& s : sub) {
                CHECK(s.cpus == std::vector<int>{cpu});
            }
        }
        const int offline = unconfigured_cpu();
        REQUIRE(offline >= 0);
        {
            DoneLog log;
            Fixture f({6, 4, 4}, {1, 1, 1}, false, kLayers, kExperts, {offline});
            f.reads.start_completer(2);
            f.c().start_fill(loads, log.fn());
            f.c().wait_fill();
            REQUIRE(f.warnings.size() == 1);
            CHECK(f.warnings[0].code == "fill_cpus_ignored");
            CHECK(log.last().experts == 2);
        }
    }

    TEST_CASE(
        "host_cache: fill: Pinning: a throwing fill_cpus_ignored warning propagates from start_fill, the fill "
        "still runs") {
        struct WarnThrown : std::runtime_error {
            using std::runtime_error::runtime_error;
        };
        const int offline = unconfigured_cpu();
        REQUIRE(offline >= 0);
        const std::vector<Prefetch> loads = {{1, 0, 0}, {2, 0, 1}};
        DoneLog log;
        auto f = std::make_unique<Fixture>(
            std::vector<std::uint32_t>{6, 4, 4},
            std::vector<std::uint32_t>{1, 1, 1},
            false,
            kLayers,
            kExperts,
            std::vector<int>{offline});
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.lock = false;
        cfg.fill_cpus = {offline};
        cfg.warn = [](std::string_view code, std::string_view) {
            if (code == "fill_cpus_ignored") {
                throw WarnThrown("fill_cpus_ignored");
            }
        };
        f->cache = std::make_unique<HostCache>(f->b, f->recs, f->reads, cfg);
        f->reads.start_completer(2);
        CHECK_THROWS_AS(f->c().start_fill(loads, log.fn()), WarnThrown);

        // Bounded: before the fix wait_fill blocks forever.
        std::promise<void> filled;
        std::future<void> waited = filled.get_future();
        std::thread waiter([&f, &filled] {
            f->c().wait_fill();
            filled.set_value();
        });
        if (waited.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
            // NOLINTNEXTLINE(bugprone-unused-return-value): leaked on purpose, its destructor would race wait_fill
            static_cast<void>(f.release());
            waiter.detach();
            FAIL("wait_fill did not return within 10 s after start_fill threw");
        }
        waiter.join();
        CHECK(log.count() == 1);
        CHECK(log.last().experts == 2);
        const std::vector<Result> rs = f->c().commit();
        for (const std::uint32_t id : {1u, 2u}) {
            REQUIRE(result_of(rs, id) != nullptr);
            CHECK(result_of(rs, id)->status == Result::Status::done);
        }
        CHECK_THROWS_AS(f->c().start_fill(loads, log.fn()), std::logic_error);
    }
}
