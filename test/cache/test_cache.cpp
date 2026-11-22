// SPDX-License-Identifier: Apache-2.0

// The Expert Cache through its host constructor: a FakeWriter instead of the device, and
// the synthetic Coded Pack's file read through a real Reader or served by a FakeReader
// (002-ENGINE/CACHE spec § Slots and residency, § Promotion pipeline;
// 005-SSD-STREAMING/HOST-TIER/PROMOTION-READS spec § Pipeline).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "cache_test.hpp"
#include "placement_test.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;

namespace {

struct Warnings {
    std::vector<std::pair<std::string, std::string>> seen;
    ExpertCacheConfig config(ExpertCacheConfig c = host_config()) {
        c.warn = [this](std::string_view code, std::string_view message) { seen.emplace_back(code, message); };
        return c;
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("an expert becomes Hot only at the commit after its Promotion finished") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), host_config(), writer, real);
        cache.apply(promote({promotion(7, 1, 3)}));
        REQUIRE(writer.wait_ready(7));
        CHECK(cache.slot(1, 3) == -1);
        CHECK(cache.residency(1)[3] == -1);
        const auto results = commit_until(cache, 1);  // ready() comes just before the Result
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 7);
        CHECK(results[0].status == Status::done);
        CHECK(results[0].bytes == expert_payload(1, 3));
        CHECK(cache.slot(1, 3) == 0);
        CHECK(cache.residency(1)[3] == 0);
        CHECK(writer.calls(Call::made_hot).size() == 1);
    }

    TEST_CASE("the i-th initial load of a layer lands in slot i") {
        FakeWriter writer;
        const auto placement =
            make_placement({4, 3, 1, 0}, {{1, 20}, {0, 5}, {1, 2}, {0, 31}, {2, 7}, {0, 1}, {1, 11}});
        RealReader real;
        ExpertCache cache(coded_pack(), placement, host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        CHECK(cache.slot(0, 5) == 0);
        CHECK(cache.slot(0, 31) == 1);
        CHECK(cache.slot(0, 1) == 2);
        CHECK(cache.slot(1, 20) == 0);
        CHECK(cache.slot(1, 2) == 1);
        CHECK(cache.slot(1, 11) == 2);
        CHECK(cache.slot(2, 7) == 0);
        CHECK(writer.slot_bytes(0, 2, 1) == coded_bytes(0, 31, 2));
        CHECK(writer.slot_bytes(1, 0, 2) == coded_bytes(1, 11, 0));
        CHECK(cache.commit().size() == 7);
    }

    TEST_CASE("a Promotion with replaces takes the spare, and the outgoing expert's slot becomes the spare") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({3, 0, 0, 0}, {{0, 5}, {0, 6}}), host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        REQUIRE(cache.commit().size() == 2);
        CHECK(cache.slot(0, 5) == 0);
        CHECK(cache.slot(0, 6) == 1);

        cache.apply(promote({promotion(10, 0, 7, 5)}));
        REQUIRE(writer.wait_ready(10));
        CHECK(cache.slot(0, 5) == 0);  // replaces stays Hot until the commit
        REQUIRE(commit_until(cache, 1).size() == 1);
        CHECK(cache.slot(0, 7) == 2);
        CHECK(cache.slot(0, 5) == -1);
        const auto freed = writer.calls(Call::freed);
        REQUIRE(freed.size() == 1);
        CHECK(freed[0].slot == 0);

        cache.apply(promote({promotion(11, 0, 8, 6)}));
        REQUIRE(commit_until(cache, 1).size() == 1);
        CHECK(cache.slot(0, 8) == 0);
        CHECK(cache.slot(0, 6) == -1);
        CHECK(cache.stats().evictions == 2);
    }

    TEST_CASE("rejected decisions give cancelled Results at the next commit, without a warning") {
        Warnings warnings;
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({2, 1, 0, 0}, {{0, 5}}), warnings.config(), writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        REQUIRE(cache.commit().size() == 1);
        reader.hold();
        cache.apply(promote({
            promotion(20, 2, 1),     // layer 2 has no slots
            promotion(21, 0, 5),     // already Hot
            promotion(22, 0, 9, 3),  // replaces is not Hot
            promotion(23, 1, 4),     // takes layer 1's only slot
            promotion(24, 1, 4),     // already Promoting
            promotion(25, 1, 6),     // no free slot
        }));
        auto results = cache.commit();
        CHECK(results.size() == 5);
        for (std::uint32_t id : {20u, 21u, 22u, 24u, 25u}) {
            const Result* r = find(results, id);
            REQUIRE(r != nullptr);
            CHECK(r->status == Status::cancelled);
        }
        CHECK(find(results, 23) == nullptr);
        reader.release();
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);

        cache.freeze();
        cache.apply(promote({promotion(26, 0, 9, 5)}));
        results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::cancelled);
        CHECK(warnings.seen.empty());
        CHECK(cache.stats().rejected == 6);
        CHECK(cache.stats().cancelled == 0);
    }

    TEST_CASE("cancel: a queued Promotion is dropped, one in flight stops, a finished one is done") {
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({3, 2, 0, 0}), host_config(), writer, reader);

        SUBCASE("finished") {
            cache.apply(promote({promotion(1, 0, 4)}));
            REQUIRE(writer.wait_ready(1));
            cache.apply({{}, {}, {}, {1}});
            const auto results = commit_until(cache, 1);  // ready() comes just before the Result
            REQUIRE(results.size() == 1);
            CHECK(results[0].status == Status::done);
            CHECK(cache.slot(0, 4) == 0);
        }
        SUBCASE("queued and in flight") {
            reader.hold();
            // The interleaving that hung: CACHE's thread takes 1 before 2 and 3 are queued. Without the submit
            // hold it then waited in 1's held read with 2 and 3 queued behind it, and only 3 parts were submitted.
            // Held in 1's first submit, it finds 2 queued when it tops up the ring after 1's parts.
            reader.hold_submits();
            cache.apply(promote({promotion(1, 0, 4)}));
            REQUIRE(reader.wait_held_submit());
            cache.apply(promote({promotion(2, 0, 5), promotion(3, 1, 6)}));
            reader.release_submits();
            // 1's 3 parts and 2's first fill the 4 staging buffers; 3 stays queued.
            REQUIRE(reader.wait_submits(4));
            cache.apply({{}, {}, {}, {3, 1}});
            auto results = cache.commit();
            REQUIRE(results.size() == 1);
            CHECK(results[0].id == 3);
            CHECK(results[0].status == Status::cancelled);
            reader.release();
            results = commit_until(cache, 2);
            REQUIRE(results.size() == 2);
            CHECK(find(results, 1)->status == Status::cancelled);
            CHECK(find(results, 2)->status == Status::done);
            CHECK(cache.slot(0, 4) == -1);
            CHECK(cache.slot(0, 5) == 1);
            const auto ready = writer.calls(Call::ready);
            REQUIRE(ready.size() == 1);
            CHECK(ready[0].id == 2);
            // The slots of 1 and 3 are free again: two more Promotions take them.
            cache.apply(promote({promotion(4, 0, 6), promotion(5, 1, 7)}));
            REQUIRE(commit_until(cache, 2).size() == 2);
            CHECK(cache.slot(0, 6) == 0);
            CHECK(cache.slot(1, 7) == 0);
            CHECK(cache.stats().cancelled == 2);
        }
    }

    TEST_CASE("a cancel of an unknown or already reported id is ignored") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({2, 0, 0, 0}), host_config(), writer, real);
        cache.apply(promote({promotion(1, 0, 4)}));
        REQUIRE(commit_until(cache, 1).size() == 1);
        cache.apply({{}, {}, {}, {1, 99}});
        CHECK(cache.commit().empty());
        CHECK(cache.slot(0, 4) == 0);
    }

    TEST_CASE("a standalone Eviction applies at the next commit; one of a Cold expert is ignored") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({2, 0, 0, 0}, {{0, 3}}), host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        cache.commit();
        cache.apply({{}, {Eviction{0, 3}, Eviction{0, 4}}, {}, {}});
        CHECK(cache.slot(0, 3) == 0);
        CHECK(cache.commit().empty());
        CHECK(cache.slot(0, 3) == -1);
        CHECK(writer.calls(Call::freed).size() == 1);
        CHECK(cache.stats().evictions == 1);
    }

    TEST_CASE("freeze cancels everything queued or in flight, and no slot changes afterwards") {
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({3, 3, 0, 0}, {{0, 1}}), host_config(), writer, reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        cache.commit();
        reader.hold();
        cache.apply(promote({promotion(10, 0, 2), promotion(11, 1, 3)}));
        REQUIRE(reader.wait_submits(1));
        cache.freeze();
        reader.release();
        const auto before = std::vector<int>(cache.residency(0).begin(), cache.residency(0).end());
        std::vector<Result> results;
        for (int i = 0; i < 50 && results.size() < 2; ++i) {
            cache.apply({{promotion(100 + i, 1, 5)}, {Eviction{0, 1}}, {}, {}});
            for (const Result& r : cache.commit()) {
                if (r.id < 100) {
                    results.push_back(r);
                } else {
                    CHECK(r.status == Status::cancelled);
                }
            }
            std::this_thread::sleep_for(2ms);
        }
        REQUIRE(results.size() == 2);
        for (const Result& r : results) {
            CHECK(r.status == Status::cancelled);
        }
        CHECK(std::vector<int>(cache.residency(0).begin(), cache.residency(0).end()) == before);
        CHECK(cache.slot(0, 1) == 0);
        CHECK(cache.slot(1, 3) == -1);
        CHECK(cache.slot(1, 5) == -1);
    }

    TEST_CASE("a failed Promotion leaves the expert Cold with one warning, and the next one in its layer succeeds") {
        Warnings warnings;
        FakeWriter writer;
        RealReader real;
        FakeReader fake;  // the short read: the real Reader never returns one (plan decision 3)
        ttiom::cache::ExpertReader* reader = &static_cast<ttiom::cache::ExpertReader&>(real);
        auto config = warnings.config();
        std::string cause;
        SUBCASE("read error") {
            real.hook.fault(Fault::error, 2, 8);
            cause = "read error in ";
        }
        SUBCASE("short read") {
            fake.fault(Fault::short_read, 2, 8);
            reader = &fake;
            cause = "short read";
        }
        SUBCASE("checksum mismatch") {
            config.verify_checksums = true;
            real.hook.fault(Fault::flip, 2, 8);
            cause = "checksum mismatch";
        }
        SUBCASE("write error") {
            writer.before_write = [](int layer, int) {
                if (layer == 2) {
                    throw std::runtime_error("injected write error");
                }
            };
            cause = "injected write error";
        }
        ExpertCache cache(coded_pack(), make_placement({0, 0, 1, 0}), config, writer, *reader);
        cache.apply(promote({promotion(1, 2, 8)}));
        auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(2, 8) == -1);
        REQUIRE(warnings.seen.size() == 1);
        CHECK(warnings.seen[0].first == "promotion_failed");
        CHECK(warnings.seen[0].second.find("layer 2 expert 8") != std::string::npos);
        CHECK(warnings.seen[0].second.find(cause) != std::string::npos);
        CHECK(cache.stats().failed == 1);

        real.hook.clear_fault();
        fake.clear_fault();
        writer.before_write = nullptr;
        cache.apply(promote({promotion(2, 2, 9)}));  // the layer's only slot is free again
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        CHECK(cache.slot(2, 9) == 0);
        for (int m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(2, m, 0) == coded_bytes(2, 9, m));
        }
        CHECK(warnings.seen.size() == 1);
    }

    TEST_CASE("a Result carries its bytes and its queue, read and upload times") {
        FakeWriter writer;
        writer.write_sleep = 1ms;
        FakeReader reader;
        reader.delay = 3ms;
        ExpertCache cache(coded_pack(), make_placement({0, 3, 0, 0}), host_config(), writer, reader);
        reader.hold();
        // Held in 1's first submit until all 3 are queued (else the thread can wait in 1's held read first).
        reader.hold_submits();
        // 1's 3 parts and 2's first fill the 4 staging buffers: 3 waits for a free one.
        cache.apply(promote({promotion(1, 1, 0), promotion(2, 1, 1), promotion(3, 1, 2)}));
        REQUIRE(reader.wait_held_submit());
        reader.release_submits();
        REQUIRE(reader.wait_submits(4));
        std::this_thread::sleep_for(20ms);
        reader.release();
        const auto results = commit_until(cache, 3);
        REQUIRE(results.size() == 3);
        const Result* second = find(results, 2);
        REQUIRE(second != nullptr);
        CHECK(second->status == Status::done);
        CHECK(second->bytes == expert_payload(1, 1));
        // One part per matrix: 3 reads per Promotion.
        CHECK(second->read_ms >= 3 * 3.0f);
        CHECK(second->upload_ms >= 1.0f * static_cast<float>(writer.calls(Call::write).size()) / 3 / 2);
        CHECK(second->queue_ms < 20.0f);             // its first part was submitted at once
        CHECK(find(results, 3)->queue_ms >= 20.0f);  // it waited for a buffer
        const ExpertCacheStats stats = cache.stats();
        CHECK(stats.done == 3);
        CHECK(stats.bytes == expert_payload(1, 0) + expert_payload(1, 1) + expert_payload(1, 2));
        CHECK(stats.read_ms >= 9 * 3.0);
        CHECK(stats.total_ms >= stats.read_ms);
    }

    TEST_CASE("each Promotion fences its slot before its first write, and is ready after its last") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({2, 0, 0, 0}, {{0, 1}}), host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        cache.commit();
        cache.apply(promote({promotion(5, 0, 2, 1)}));
        REQUIRE(commit_until(cache, 1).size() == 1);
        cache.apply(promote({promotion(6, 0, 3, 2)}));  // into slot 0, freed by the commit of 5
        REQUIRE(commit_until(cache, 1).size() == 1);
        const auto calls = writer.calls();
        std::vector<Call> slot0;
        for (const Call& c : calls) {
            if (c.kind == Call::freed || ((c.kind == Call::wait_free || c.kind == Call::write) && c.slot == 0) ||
                c.kind == Call::ready || c.kind == Call::made_hot) {
                slot0.push_back(c);
            }
        }
        // load 1: fence, writes, ready, made_hot; 5: ready, freed(0), made_hot; 6: fence(0), writes, ready, made_hot.
        auto after = std::find_if(slot0.begin(), slot0.end(), [](const Call& c) { return c.kind == Call::freed; });
        REQUIRE(after != slot0.end());
        CHECK(after->slot == 0);
        ++after;
        REQUIRE(after != slot0.end());
        CHECK(after->kind == Call::made_hot);
        CHECK(after->id == 5);
        ++after;
        REQUIRE(after != slot0.end());
        CHECK(after->kind == Call::wait_free);
        CHECK(after->slot == 0);
        const Call& ready = *std::find_if(after, slot0.end(), [](const Call& c) { return c.kind == Call::ready; });
        CHECK(ready.id == 6);
        for (auto it = after; it != slot0.end() && it->kind != Call::ready; ++it) {
            CHECK((it->kind == Call::wait_free || it->kind == Call::write));
        }
    }

    TEST_CASE("start_initial_load returns at once and done runs once, with counts that match stats()") {
        FakeWriter writer;
        FakeReader reader;
        reader.delay = 2ms;
        reader.fault(Fault::error, 1, 4);
        std::mutex mu;
        std::vector<InitialLoadReport> reports;
        std::vector<std::thread::id> threads;
        ExpertCache cache(
            coded_pack(),
            make_placement({2, 2, 0, 0}, {{0, 1}, {1, 4}, {0, 2}, {1, 5}}),
            host_config(),
            writer,
            reader);
        const auto start = Clock::now();
        cache.start_initial_load([&](const InitialLoadReport& r) {
            std::this_thread::sleep_for(20ms);  // wait_initial_load() waits for done to return
            std::lock_guard lock(mu);
            reports.push_back(r);
            threads.push_back(std::this_thread::get_id());
        });
        CHECK(Clock::now() - start < 10ms);
        cache.wait_initial_load();
        std::lock_guard lock(mu);
        REQUIRE(reports.size() == 1);
        CHECK(threads[0] != std::this_thread::get_id());
        CHECK(reports[0].experts == 3);
        CHECK(reports[0].failed == 1);
        CHECK(reports[0].ms > 0);
        CHECK(cache.commit().size() == 4);
        CHECK(cache.stats().done == reports[0].experts);
        CHECK(cache.stats().failed + cache.stats().cancelled == reports[0].failed);
        CHECK(cache.slot(1, 4) == -1);
        CHECK(cache.slot(1, 5) == 1);
    }

    TEST_CASE("with no loads, done runs at once with 0 experts") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({0, 0, 0, 0}), host_config(), writer, real);
        int calls = 0;
        cache.start_initial_load([&](const InitialLoadReport& r) {
            ++calls;
            CHECK(r.experts == 0);
            CHECK(r.failed == 0);
        });
        CHECK(calls == 1);
        cache.wait_initial_load();
        CHECK(cache.commit().empty());
        for (int e = 0; e < kExperts; ++e) {
            CHECK(cache.slot(0, e) == -1);
        }
        cache.apply(promote({promotion(1, 0, 0)}));
        const auto results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::cancelled);
    }

    TEST_CASE("the destructor cancels and joins Promotions in flight, even with writes paused") {
        FakeWriter writer;
        FakeReader reader;
        reader.delay = 10ms;
        {
            ExpertCache cache(coded_pack(), make_placement({3, 3, 3, 3}), host_config(), writer, reader);
            cache.apply(promote({promotion(1, 0, 0), promotion(2, 1, 0), promotion(3, 2, 0), promotion(4, 3, 0)}));
            REQUIRE(writer.wait_ready(1));    // ready, never committed
            REQUIRE(reader.wait_submits(4));  // 1 read its 3 parts; 2 is in flight
            cache.pause_writes();
        }
        // The lanes joined before the writer finished: every call ended before finish(), the last one.
        const auto calls = writer.calls();
        REQUIRE(!calls.empty());
        CHECK(calls.back().kind == Call::finish);
        for (std::size_t i = 0; i + 1 < calls.size(); ++i) {
            CHECK(calls[i].kind != Call::finish);
            CHECK(calls[i].end <= calls.back().start);
        }
        CHECK(writer.calls(Call::made_hot).empty());
        const auto dropped = writer.calls(Call::dropped);
        CHECK(std::any_of(dropped.begin(), dropped.end(), [](const Call& c) { return c.id == 1; }));
    }

    TEST_CASE("a Promotion finished but not committed at freeze() is cancelled and never becomes Hot") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({2, 0, 0, 0}, {{0, 3}}), host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        REQUIRE(cache.commit().size() == 1);
        cache.apply(promote({promotion(7, 0, 4, 3)}));
        REQUIRE(writer.wait_ready(7));
        const std::vector<int> before(cache.residency(0).begin(), cache.residency(0).end());
        cache.freeze();
        const auto results = commit_until(cache, 1);  // ready() comes just before the Result
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 7);
        CHECK(results[0].status == Status::cancelled);
        CHECK(cache.slot(0, 4) == -1);
        CHECK(cache.slot(0, 3) == 0);  // replaces stays Hot
        CHECK(std::vector<int>(cache.residency(0).begin(), cache.residency(0).end()) == before);
        const auto dropped = writer.calls(Call::dropped);
        REQUIRE(dropped.size() == 1);
        CHECK(dropped[0].id == 7);
        CHECK(writer.calls(Call::made_hot).size() == 1);  // the load's only
        CHECK(writer.calls(Call::freed).empty());
    }

    TEST_CASE("an initial load cancelled or frozen before start_initial_load is never read") {
        FakeWriter writer;
        FakeReader reader;
        const auto placement = make_placement({2, 0, 0, 0}, {{0, 3}, {0, 4}});
        std::vector<InitialLoadReport> reports;
        ExpertCache cache(coded_pack(), placement, host_config(), writer, reader);
        SUBCASE("cancel") {
            cache.apply({{}, {}, {}, {2}});
            auto results = cache.commit();
            REQUIRE(results.size() == 1);
            CHECK(results[0].id == 2);
            CHECK(results[0].status == Status::cancelled);
            cache.start_initial_load([&](const InitialLoadReport& r) { reports.push_back(r); });
            cache.wait_initial_load();
            REQUIRE(reports.size() == 1);
            CHECK(reports[0].experts == 1);
            CHECK(reports[0].failed == 1);
            results = cache.commit();
            REQUIRE(results.size() == 1);
            CHECK(results[0].id == 1);
            CHECK(cache.slot(0, 3) == 0);
            CHECK(cache.slot(0, 4) == -1);
            CHECK(writer.slot_bytes(0, 0, 1).empty());
        }
        SUBCASE("freeze") {
            cache.freeze();
            CHECK(cache.commit().size() == 2);
            cache.start_initial_load([&](const InitialLoadReport& r) { reports.push_back(r); });
            REQUIRE(reports.size() == 1);
            CHECK(reports[0].experts == 0);
            CHECK(reports[0].failed == 2);
            CHECK(reader.events().empty());
        }
    }

    // DEVICE's close() when the input ends before the initial load does (002-ENGINE/ENGINE/DEVICE R1-1): it
    // reports before the stack and MoE close, and the destructor then does not run done again.
    TEST_CASE("freeze() with initial loads still queued, then wait_initial_load(): done runs exactly once") {
        FakeWriter writer;
        FakeReader reader;
        std::mutex mu;
        std::vector<InitialLoadReport> reports;
        {
            ExpertCache cache(
                coded_pack(),
                make_placement({3, 3, 0, 0}, {{0, 1}, {0, 2}, {0, 3}, {1, 4}, {1, 5}, {1, 6}}),
                host_config(),
                writer,
                reader);
            reader.hold();
            cache.start_initial_load([&](const InitialLoadReport& r) {
                std::lock_guard lock(mu);
                reports.push_back(r);
            });
            REQUIRE(reader.wait_submits(1));  // the first load is in flight, the others queued
            cache.freeze();
            reader.release();
            cache.wait_initial_load();
            std::lock_guard lock(mu);
            REQUIRE(reports.size() == 1);
            CHECK(reports[0].experts + reports[0].failed == 6);
            CHECK(reports[0].failed >= 5);
        }
        CHECK(reports.size() == 1);  // and not again from the destructor
    }

    TEST_CASE(
        "the destructor with initial loads queued and in flight runs done once, the cancelled loads counted "
        "as failed") {
        FakeWriter writer;
        FakeReader reader;
        reader.delay = 10ms;  // 3 parts per load: the loads cannot all end before the scope closes
        std::mutex mu;
        std::vector<InitialLoadReport> reports;
        std::vector<std::thread::id> threads;
        {
            ExpertCache cache(
                coded_pack(),
                make_placement({3, 3, 0, 0}, {{0, 1}, {0, 2}, {0, 3}, {1, 4}, {1, 5}, {1, 6}}),
                host_config(),
                writer,
                reader);
            cache.start_initial_load([&](const InitialLoadReport& r) {
                std::lock_guard lock(mu);
                reports.push_back(r);
                threads.push_back(std::this_thread::get_id());
            });
            REQUIRE(reader.wait_submits(1));  // the first load is in flight, the others queued
        }
        REQUIRE(reports.size() == 1);
        CHECK(reports[0].experts + reports[0].failed == 6);
        CHECK(reports[0].failed >= 4);
        CHECK(threads[0] == std::this_thread::get_id());  // in the destructor
    }

    TEST_CASE("apply() refuses Decisions with a bad range or a repeated id before it changes anything") {
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({2, 2, 0, 0}), host_config(), writer, reader);
        reader.hold();
        CHECK_THROWS_AS(cache.apply(promote({promotion(1, 0, 1), promotion(2, kLayers, 0)})), std::invalid_argument);
        CHECK_THROWS_AS(cache.apply({{promotion(1, 0, 1)}, {Eviction{0, kExperts}}, {}, {}}), std::invalid_argument);
        CHECK_THROWS_AS(cache.apply(promote({promotion(1, 0, 1), promotion(1, 1, 1)})), std::invalid_argument);
        CHECK(cache.commit().empty());
        cache.apply(promote({promotion(1, 0, 1)}));
        CHECK_THROWS_AS(cache.apply(promote({promotion(1, 1, 2)})), std::invalid_argument);  // 1 is in flight
        reader.release();
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        CHECK(cache.slot(0, 1) == 0);  // the refused Decisions took no slot
        CHECK(cache.slot(1, 2) == -1);
        cache.apply(promote({promotion(3, 0, 2)}));
        REQUIRE(commit_until(cache, 1).size() == 1);
        CHECK(cache.slot(0, 2) == 1);
    }

    TEST_CASE("CACHE's thread that cannot be pinned to reader.cpus gives one reader_cpus_ignored warning") {
        Warnings warnings;
        FakeWriter writer;
        auto config = warnings.config();
        config.cpus = {100'000};  // past CPU_SETSIZE: no allowed CPU
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({1, 0, 0, 0}), config, writer, real);
        cache.apply(promote({promotion(1, 0, 0)}));
        REQUIRE(writer.wait_ready(1));                // the thread has started
        const auto results = commit_until(cache, 1);  // ready() comes just before the Result
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        cache.commit();
        REQUIRE(warnings.seen.size() == 1);
        CHECK(warnings.seen[0].first == "reader_cpus_ignored");
        CHECK(warnings.seen[0].second.find("100000") != std::string::npos);
    }

    TEST_CASE("wait_initial_load refuses to wait while writes are paused") {
        FakeWriter writer;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({1, 0, 0, 0}, {{0, 0}}), host_config(), writer, real);
        CHECK_THROWS_AS(cache.wait_initial_load(), std::logic_error);
        cache.start_initial_load();
        cache.pause_writes();
        CHECK_THROWS_AS(cache.wait_initial_load(), std::logic_error);
        cache.resume_writes();
        cache.wait_initial_load();
        CHECK(cache.slot(0, 0) == 0);
    }

    TEST_CASE("no writer call starts while the write gate is closed, and pause_writes waits for the call in progress") {
        FakeWriter writer;
        writer.write_sleep = 5ms;
        RealReader real;
        ExpertCache cache(coded_pack(), make_placement({8, 8, 8, 8}), host_config(), writer, real);
        std::vector<Promotion> promotions;
        promotions.reserve(16);
        for (int i = 0; i < 16; ++i) {
            promotions.push_back(promotion(1 + i, i % 4, i / 4));
        }
        cache.apply(promote(promotions));
        struct Window {
            Clock::time_point called, closed, opened;
        };
        std::vector<Window> windows;
        for (int i = 0; i < 20; ++i) {
            std::this_thread::sleep_for(7ms);
            Window w;
            w.called = Clock::now();
            cache.pause_writes();
            w.closed = Clock::now();
            std::this_thread::sleep_for(10ms);
            w.opened = Clock::now();
            cache.resume_writes();
            windows.push_back(w);
        }
        const auto calls = writer.calls();
        int waited = 0;
        for (const Window& w : windows) {
            for (const Call& c : calls) {
                if (c.kind == Call::freed || c.kind == Call::made_hot || c.kind == Call::dropped) {
                    continue;  // the step thread's
                }
                CHECK_FALSE((c.start >= w.closed && c.start < w.opened));
                if (c.start < w.closed) {
                    CHECK(c.end <= w.closed);
                }
                if (c.start < w.called && c.end > w.called) {
                    ++waited;
                }
            }
        }
        MESSAGE(waited << " calls were in progress at the 20 closes");
        CHECK(waited > 0);
    }

    TEST_CASE("slot_bytes is the sum of the Coded Pack's three matrix sizes in every layer") {
        const auto bytes = ExpertCache::slot_bytes(coded_pack());
        REQUIRE(bytes.size() == kLayers);
        for (int l = 0; l < kLayers; ++l) {
            std::uint64_t want = 0;
            for (int m = 0; m < 3; ++m) {
                want += coded_record(l, 0, m)["size"].get<std::uint64_t>();
            }
            CHECK(bytes[l] == want);
        }
    }

    TEST_CASE("at the model's slot bytes StrataPolicy gives 824 slots, 44 in layer 0 and 20 in layers 1-39") {
        // docs/architecture.md § 5.2: 3 matrices of 5,760 pages of 1,088 B; § 4.2: the Expert Cache's bytes.
        const std::uint64_t slot = 3ull * 5760 * 1088;
        const std::uint64_t cache_bytes = 15'495'353'344ull;
        REQUIRE(slot == 18'800'640ull);
        const placement::CardBudget budgets{
            cache_bytes, std::vector<std::uint64_t>(ttiom::test::placement::kDims.layers, slot)};
        ttiom::test::placement::ProfileFile file;
        file.counts.assign(
            std::size_t{ttiom::test::placement::kDims.layers} * ttiom::test::placement::kDims.experts, 1);
        const auto path = ttiom::test::placement::scratch_dir() / "coded-slots.profile";
        ttiom::test::placement::write_file(path, file.bytes());
        const auto profile = placement::UsageProfile::load(
            {.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
        const placement::CardPlacement p =
            placement::StrataPolicy()
                .initial(ttiom::test::placement::one_card(budgets.cache_bytes, budgets.slot_bytes), profile)
                .cards.at(0);
        REQUIRE(p.slots.size() == ttiom::test::placement::kDims.layers);
        std::uint64_t total = 0;
        for (std::size_t l = 0; l < p.slots.size(); ++l) {
            CAPTURE(l);
            CHECK(p.slots[l] == (l == 0 ? 44 : 20));
            total += p.slots[l];
        }
        CHECK(total == cache_bytes / slot);
        CHECK(total == 824);
    }

    TEST_CASE("each Hot slot holds the expert's Coded Pack pages, written in whole pages of at most write_kib") {
        FakeWriter writer;
        const auto placement = make_placement({4, 3, 2, 2}, {{1, 20}, {0, 5}, {1, 2}, {0, 31}, {0, 1}});
        RealReader real;
        ExpertCache cache(coded_pack(), placement, host_config(), writer, real);
        cache.start_initial_load();
        cache.wait_initial_load();
        CHECK(cache.commit().size() == 5);
        cache.apply(promote({promotion(10, 2, 9), promotion(11, 3, 30)}));
        const auto results = commit_until(cache, 2);
        REQUIRE(results.size() == 2);
        for (const Result& r : results) {
            CHECK(r.status == Status::done);
        }
        for (auto [layer, expert] :
             {std::pair{0, 5},
              std::pair{0, 31},
              std::pair{0, 1},
              std::pair{1, 20},
              std::pair{1, 2},
              std::pair{2, 9},
              std::pair{3, 30}}) {
            CAPTURE(layer);
            CAPTURE(expert);
            std::uint64_t payload = 0;
            for (int m = 0; m < 3; ++m) {
                CHECK(writer.slot_bytes(layer, m, cache.slot(layer, expert)) == coded_bytes(layer, expert, m));
                payload += coded_record(layer, expert, m)["size"].get<std::uint64_t>();
            }
            if (layer == 2) {
                CHECK(find(results, 10)->bytes == payload);
            }
        }
        const std::size_t page = CodedPack::page_bytes;
        const std::size_t most = (16u << 10) / page * page;  // write_kib rounded down to pages
        for (const Call& c : writer.calls(Call::write)) {
            CHECK(c.size <= most);
            CHECK(c.size % page == 0);
            CHECK(c.offset % page == 0);
        }

        // Reproducible Mode's freeze(): no slot changes afterwards.
        std::vector<std::vector<int>> frozen;
        frozen.reserve(static_cast<std::size_t>(kLayers));
        for (int l = 0; l < kLayers; ++l) {
            frozen.emplace_back(cache.residency(l).begin(), cache.residency(l).end());
        }
        cache.freeze();
        cache.apply(promote({promotion(12, 3, 4), promotion(13, 0, 9, 5)}));
        const auto rejected = cache.commit();
        REQUIRE(rejected.size() == 2);
        for (const Result& r : rejected) {
            CHECK(r.status == Status::cancelled);
        }
        for (int l = 0; l < kLayers; ++l) {
            CHECK(std::vector<int>(cache.residency(l).begin(), cache.residency(l).end()) == frozen[l]);
        }
    }
}
