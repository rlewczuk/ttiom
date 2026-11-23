// SPDX-License-Identifier: Apache-2.0

// ExpertCacheConfig::upload (005-SSD-STREAMING/HOST-TIER/REPLICAS/SHARED-LINK § Upload signal): true before a job's
// first write call, one false once it ends (after ready for a done job, for every other end, and in the destructor
// for a job still in flight), nothing for a job that never wrote.

#include <doctest/doctest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;
using ttiom::cache::HostCopy;

namespace {

// The upload callback's calls, each with the writer's write and ready counts at that moment.
struct Uploads {
    struct Seen {
        bool on;
        std::size_t writes, readies;
    };
    FakeWriter& writer;
    std::mutex mu{};
    std::vector<Seen> seen{};

    ExpertCacheConfig config(ExpertCacheConfig c = host_config()) {
        c.upload = [this](bool on) {
            const Seen s{on, writer.calls(Call::write).size(), writer.calls(Call::ready).size()};
            const std::lock_guard lock(mu);
            seen.push_back(s);
        };
        return c;
    }
    std::vector<Seen> log() {
        const std::lock_guard lock(mu);
        return seen;
    }
};

// One true, then one false.
void check_pair(const std::vector<Uploads::Seen>& log) {
    REQUIRE(log.size() == 2);
    CHECK(log[0].on);
    CHECK_FALSE(log[1].on);
}

// The expert's Coded Pack region, read whole from the fixture file.
std::vector<std::byte> region_bytes(int layer, int expert) {
    const FileRange region = coded_pack().expert(layer, expert).bytes;
    std::vector<std::byte> bytes(region.size);
    std::ifstream f(fixture(kCodedPackFile), std::ios::binary);
    f.seekg(static_cast<std::streamoff>(region.offset));
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(f.good());
    return bytes;
}

// Blocks the write calls numbered `at` (from 1) until go(); entered() waits until one is blocked.
struct WriteHold {
    std::mutex mu;
    std::condition_variable cv;
    int at, calls = 0;
    bool in = false, released = false;

    WriteHold(FakeWriter& writer, int call) : at(call) {
        writer.before_write = [this](int, int) {
            std::unique_lock lock(mu);
            if (++calls != at) {
                return;
            }
            in = true;
            cv.notify_all();
            cv.wait_for(lock, kHoldLimit, [&] { return released; });
        };
    }
    bool entered() {
        std::unique_lock lock(mu);
        return cv.wait_for(lock, 15s, [&] { return in; });
    }
    void go() {
        {
            const std::lock_guard lock(mu);
            released = true;
        }
        cv.notify_all();
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("upload: a done Promotion, read or from a copy, sends true before its first write, false after ready") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), uploads.config(), writer, reader);
        const auto copy = region_bytes(0, 2);
        SUBCASE("read") { cache.apply(promote({promotion(1, 0, 2)})); }
        SUBCASE("copy") { cache.apply(promote({promotion(1, 0, 2)}), std::vector<HostCopy>{{1, copy}}); }
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        const auto log = uploads.log();
        check_pair(log);
        CHECK(log[0].writes == 0);
        CHECK(log[1].writes == writer.calls(Call::write).size());
        CHECK(log[1].writes > 1);
        CHECK(log[0].readies == 0);
        CHECK(log[1].readies == 1);
    }

    TEST_CASE("upload: an initial load sends the same pair") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        ExpertCache cache(coded_pack(), make_placement({1, 0, 0, 0}, {{0, 3}}), uploads.config(), writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        const auto log = uploads.log();
        check_pair(log);
        CHECK(log[0].writes == 0);
        CHECK(log[1].readies == 1);
    }

    TEST_CASE(
        "upload: a failed, a cancelled in flight and an E_ready Promotion that wrote each send true, then false") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        std::optional<WriteHold> hold;
        Status want = Status::failed;
        int calls = 0;
        SUBCASE("second write call throws") {
            writer.before_write = [&calls](int, int) {
                if (++calls == 2) {
                    throw std::runtime_error("injected write error");
                }
            };
        }
        SUBCASE("cancelled after a write") {
            hold.emplace(writer, 1);
            want = Status::cancelled;
        }
        SUBCASE("ready throws") {
            writer.before_ready = [](std::uint32_t) { throw std::runtime_error("injected ready error"); };
        }
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), uploads.config(), writer, reader);
        cache.apply(promote({promotion(1, 0, 2)}));
        if (hold) {
            REQUIRE(hold->entered());
            cache.apply({{}, {}, {}, {1}});
            hold->go();
        }
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == want);
        CHECK(writer.calls(Call::ready).empty());
        check_pair(uploads.log());
    }

    TEST_CASE("upload: a Promotion failed on its first read, or cancelled while queued, sends nothing") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), uploads.config(), writer, reader);
        SUBCASE("failed read") {
            reader.fault(Fault::error, 0, 2);
            cache.apply(promote({promotion(1, 0, 2)}));
            const auto results = commit_until(cache, 1);
            REQUIRE(results.size() == 1);
            CHECK(results[0].status == Status::failed);
            CHECK(uploads.log().empty());
        }
        SUBCASE("cancelled while queued") {
            reader.hold_submits();  // CACHE's thread waits in 1's first submit: 2 stays queued
            cache.apply(promote({promotion(1, 0, 2)}));
            REQUIRE(reader.wait_held_submit());
            cache.apply(promote({promotion(2, 1, 2)}));
            cache.apply({{}, {}, {}, {2}});
            reader.release_submits();
            const auto results = commit_until(cache, 2);
            REQUIRE(results.size() == 2);
            CHECK(find(results, 1)->status == Status::done);
            CHECK(find(results, 2)->status == Status::cancelled);
            check_pair(uploads.log());  // 1's only
        }
    }

    TEST_CASE("upload: Promotions in the ring together keep the count at or above 0, ending at 0") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        ExpertCache cache(coded_pack(), make_placement({3, 3, 3, 3}), uploads.config(), writer, reader);
        const auto copy = region_bytes(1, 4);
        reader.hold_submits();  // all queued before CACHE's thread takes the second
        cache.apply(promote({promotion(1, 0, 2)}));
        REQUIRE(reader.wait_held_submit());
        cache.apply(
            promote({promotion(2, 0, 3), promotion(3, 1, 4), promotion(4, 1, 5)}), std::vector<HostCopy>{{3, copy}});
        reader.release_submits();
        const auto results = commit_until(cache, 4);
        REQUIRE(results.size() == 4);
        int count = 0, trues = 0;
        for (const auto& s : uploads.log()) {
            count += s.on ? 1 : -1;
            trues += s.on ? 1 : 0;
            CHECK(count >= 0);
        }
        CHECK(count == 0);
        CHECK(trues == 4);
    }

    TEST_CASE("upload: the destructor sends the false of a Promotion in flight after its first write") {
        FakeWriter writer;
        FakeReader reader;
        Uploads uploads{writer};
        WriteHold hold(writer, 2);
        std::optional<ExpertCache> cache;
        cache.emplace(coded_pack(), make_placement({2, 2, 2, 2}), uploads.config(), writer, reader);
        cache->apply(promote({promotion(1, 0, 2)}));
        REQUIRE(hold.entered());
        std::thread destroy([&] { cache.reset(); });
        // The destructor stops the gate while the write is held; the write after it is refused, so no finish
        // runs (allow it time to get there; if it has not, the job ends normally and the pair still holds).
        std::this_thread::sleep_for(100ms);
        hold.go();
        destroy.join();
        check_pair(uploads.log());
        INFO("ready calls (0: the destructor's path): ", writer.calls(Call::ready).size());
    }

    TEST_CASE("upload: an empty callback changes nothing") {
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), host_config(), writer, reader);
        cache.apply(promote({promotion(1, 0, 2)}));
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
    }
}
