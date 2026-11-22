// SPDX-License-Identifier: Apache-2.0

// Promotion parts through the reader (005-SSD-STREAMING/HOST-TIER/PROMOTION-READS spec § Interfaces, § Pipeline):
// the default ExpertReader over a real Reader, the part sizes and byte classes, CACHE's one thread, the ring of
// staging buffers, a cancel between parts and the checksum across parts. Expected values come from the fixtures'
// record.json (matrix offsets and sizes) and from the files' bytes.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>

#include "cache/pipeline.hpp"
#include "cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;
using Event = FakeReader::Event;

namespace {

// The process's thread ids, from /proc/self/task. A joined thread can still be listed for a moment: pthread_join
// returns when the kernel clears the thread's tid, before the task leaves its thread group.
std::set<pid_t> thread_ids() {
    std::set<pid_t> ids;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
        ids.insert(static_cast<pid_t>(std::stol(entry.path().filename().string())));
    }
    return ids;
}

// The thread ids now listed that `before` did not list; threads that only left are ignored.
std::set<pid_t> added_threads(const std::set<pid_t>& before) {
    std::set<pid_t> added;
    std::ranges::set_difference(thread_ids(), before, std::inserter(added, added.end()));
    return added;
}

struct MatrixRange {
    std::uint64_t offset, size;
};

MatrixRange matrix_range(int layer, int expert, int matrix, bool wide = false) {
    const auto& t = coded_record(layer, expert, matrix, wide ? wide_record() : record());
    return {t["offset"].get<std::uint64_t>(), t["size"].get<std::uint64_t>()};
}

std::uint64_t payload(int layer, int expert, bool wide) {
    std::uint64_t total = 0;
    for (int m = 0; m < 3; ++m) {
        total += matrix_range(layer, expert, m, wide).size;
    }
    return total;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("the default ExpertReader reads a part as Promotion bytes, throws a failed one, drops a queued cancel") {
        RealReader real(1);  // one read at a time: a held part keeps the next one queued
        ttiom::cache::ExpertReader& reader = real;
        const MatrixRange gate = matrix_range(0, 0, 0), up = matrix_range(0, 0, 1);
        io::AlignedBuffer a(gate.size), b(up.size);

        const auto first = reader.submit(gate.offset, a.span());
        const ttiom::cache::PartRead read = reader.wait(first);
        CHECK(read.bytes == gate.size);
        CHECK(read.read_ms >= 0);
        CHECK(std::vector<std::byte>(a.span().begin(), a.span().end()) == coded_bytes(0, 0, 0));
        CHECK(real.promotion_bytes() == gate.size);
        CHECK(real.other_bytes() == 0);

        real.hook.fault(Fault::error, FileRange{0, up.offset, up.size});
        CHECK_THROWS_AS(reader.wait(reader.submit(up.offset, b.span())), std::runtime_error);
        real.hook.clear_fault();

        real.hook.hold(gate.offset);
        const auto held = reader.submit(gate.offset, a.span());
        REQUIRE(real.hook.wait_parts(3));  // the held one started
        const auto queued = reader.submit(up.offset, b.span());
        reader.cancel(queued);
        real.hook.release(gate.offset);
        CHECK(reader.wait(held).bytes == gate.size);
        CHECK(reader.wait(queued).bytes == 0);
        CHECK(real.hook.parts().size() == 3);  // the cancelled part never started
        CHECK(real.promotion_bytes() == 2 * gate.size);
    }

    TEST_CASE("Promotion parts: Promotion bytes only, whole 69,632-byte units inside one matrix, at most part_bytes") {
        struct Shape {
            const char* name;
            bool wide;
            std::uint64_t part_bytes;
            std::vector<std::uint64_t> sizes;  // of one matrix's parts, in order
        };
        const std::uint64_t default_part = ExpertCacheConfig{}.part_bytes;
        const std::vector<Shape> shapes{
            {"fixture at 69,632", false, kUnit, {kUnit}},
            {"fixture at the default", false, default_part, {kUnit}},
            {"wide at 69,632", true, kUnit, {kUnit, kUnit, kUnit, kUnit}},
            {"wide at 208,896: a shorter tail", true, 3 * kUnit, {3 * kUnit, kUnit}},
            {"wide at 208,900: floored to units", true, 3 * kUnit + 4, {3 * kUnit, kUnit}},
            {"wide at the default: one part", true, default_part, {4 * kUnit}},
        };
        for (const Shape& shape : shapes) {
            CAPTURE(shape.name);
            const auto file = shape.wide ? wide_fixture(kCodedPackFile) : fixture(kCodedPackFile);
            RealReader real(0, file);
            FakeWriter writer;
            auto config = host_config();
            config.part_bytes = shape.part_bytes;
            const CodedPack& pack = shape.wide ? wide_coded_pack() : coded_pack();
            const std::vector<std::pair<int, int>> experts{{0, 1}, {1, 2}, {2, 3}};
            {
                ExpertCache cache(
                    pack, make_placement(std::vector<std::uint16_t>(pack.layers(), 2)), config, writer, real);
                std::vector<placement::Promotion> promotions;
                promotions.reserve(experts.size());
                for (std::size_t i = 0; i < experts.size(); ++i) {
                    promotions.push_back(
                        promotion(static_cast<std::uint32_t>(i + 1), experts[i].first, experts[i].second));
                }
                cache.apply(promote(promotions));
                const auto results = commit_until(cache, experts.size());
                REQUIRE(results.size() == experts.size());
                for (const Result& r : results) {
                    CHECK(r.status == Status::done);
                }
                for (auto [layer, expert] : experts) {
                    for (int m = 0; m < 3; ++m) {
                        CHECK(
                            writer.slot_bytes(layer, m, cache.slot(layer, expert)) ==
                            coded_bytes(layer, expert, m, shape.wide));
                    }
                }
            }
            std::uint64_t want = 0;
            std::vector<PartHook::Seen> expected;
            for (auto [layer, expert] : experts) {
                want += payload(layer, expert, shape.wide);
                for (int m = 0; m < 3; ++m) {
                    std::uint64_t at = matrix_range(layer, expert, m, shape.wide).offset;
                    for (const std::uint64_t size : shape.sizes) {
                        expected.push_back({at, size});
                        at += size;
                    }
                }
            }
            CHECK(real.promotion_bytes() == want);
            CHECK(real.other_bytes() == 0);
            auto seen = real.hook.parts();
            std::sort(seen.begin(), seen.end(), [](const auto& x, const auto& y) { return x.offset < y.offset; });
            std::sort(
                expected.begin(), expected.end(), [](const auto& x, const auto& y) { return x.offset < y.offset; });
            REQUIRE(seen.size() == expected.size());
            for (std::size_t i = 0; i < seen.size(); ++i) {
                CAPTURE(i);
                CHECK(seen[i].offset == expected[i].offset);
                CHECK(seen[i].size == expected[i].size);
                CHECK(seen[i].size % kUnit == 0);
                CHECK(seen[i].size <= 4'177'920);
            }
        }
    }

    TEST_CASE("ExpertCache::staging_bytes, the memory ledger's Promotion staging, is what the pipeline allocates") {
        struct Shape {
            std::uint64_t part_bytes, want;
        };
        const std::vector<Shape> shapes{
            {ExpertCacheConfig{}.part_bytes, std::uint64_t{4} * 4'177'920},  // the default: 60 units per part
            {kUnit, 4 * kUnit},
            {3 * kUnit + 4, 4 * (3 * kUnit)},  // floored to units
            {kUnit - 1, 4 * kUnit},            // at least one unit
        };
        for (const Shape& shape : shapes) {
            CAPTURE(shape.part_bytes);
            FakeWriter writer;
            FakeReader reader;
            auto config = host_config();
            config.part_bytes = shape.part_bytes;
            const cache::detail::Pipeline pipeline(config, writer, reader);
            CHECK(ExpertCache::staging_bytes(config) == shape.want);
            CHECK(pipeline.allocated_staging_bytes() == ExpertCache::staging_bytes(config));
        }
    }

    TEST_CASE("CACHE adds exactly one thread to the process, whatever the number of Promotions queued") {
        RealReader real;  // its pools start first
        FakeWriter writer;
        real.hook.hold(matrix_range(0, 0, 0).offset);
        const std::set<pid_t> before = thread_ids();
        {
            ExpertCache cache(coded_pack(), make_placement({8, 8, 8, 8}), host_config(), writer, real);
            const std::set<pid_t> cache_thread = added_threads(before);
            CHECK(cache_thread.size() == 1);
            std::vector<placement::Promotion> promotions;
            promotions.reserve(8);
            for (int i = 0; i < 8; ++i) {
                promotions.push_back(promotion(1 + i, i % 4, i / 4));
            }
            cache.apply(promote(promotions));
            REQUIRE(real.hook.wait_parts(1));  // 1 holds its first part; the others are queued or submitted
            CHECK(added_threads(before) == cache_thread);
            real.hook.release_all();
            CHECK(commit_until(cache, 8).size() == 8);
            CHECK(added_threads(before) == cache_thread);
        }
        // The joined thread leaves /proc/self/task a moment after its join; one still there after 5 s was not joined.
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        std::set<pid_t> left = added_threads(before);
        while (!left.empty() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
            left = added_threads(before);
        }
        CAPTURE(left.size());
        CHECK(left.empty());
    }

    TEST_CASE("the next part is submitted before a part's writes, at most 4 ahead, across Promotions") {
        FakeWriter writer;
        FakeReader reader;
        reader.hold();
        ExpertCache cache(coded_pack(), make_placement({0, 0, 2, 2}), host_config(), writer, reader);
        // Held in 1's first submit until both are queued (else the thread can wait in 1's held read first).
        reader.hold_submits();
        cache.apply(promote({promotion(1, 2, 3), promotion(2, 3, 4)}));  // 3 parts each, one per matrix
        REQUIRE(reader.wait_held_submit());
        reader.release_submits();
        REQUIRE(reader.wait_submits(4));
        CHECK(reader.events(Event::submit).size() == 4);  // the ring is full; nothing has arrived
        reader.release();
        const auto results = commit_until(cache, 2);
        REQUIRE(results.size() == 2);
        for (const Result& r : results) {
            CHECK(r.status == Status::done);
        }

        const auto submits = reader.events(Event::submit);
        REQUIRE(submits.size() == 6);
        // Part k: Promotion 1 (layer 2) for k < 3, then Promotion 2 (layer 3); matrix k % 3.
        const auto writes = writer.calls(Call::write);
        const auto first_write = [&](std::size_t k) {
            Clock::time_point first = Clock::time_point::max();
            for (const Call& c : writes) {
                if (c.layer == (k < 3 ? 2 : 3) && c.matrix == static_cast<int>(k % 3)) {
                    first = std::min(first, c.start);
                }
            }
            return first;
        };
        for (std::size_t k = 0; k < 3; ++k) {
            CHECK(submits[k].offset == matrix_range(2, 3, static_cast<int>(k)).offset);
            CHECK(submits[3 + k].offset == matrix_range(3, 4, static_cast<int>(k)).offset);
        }
        for (std::size_t k = 0; k + 1 < submits.size(); ++k) {
            CAPTURE(k);
            CHECK(submits[k + 1].at < first_write(k));
        }
        Clock::time_point last_write_1{};
        for (const Call& c : writes) {
            if (c.layer == 2) {
                last_write_1 = std::max(last_write_1, c.start);
            }
        }
        CHECK(submits[3].at < last_write_1);  // Promotion 2's first part
        int outstanding = 0, most = 0;
        for (const Event& e : reader.events()) {
            outstanding += e.kind == Event::submit ? 1 : e.kind == Event::wait ? -1 : 0;
            most = std::max(most, outstanding);
        }
        CHECK(most == 4);
        CHECK(outstanding == 0);
    }

    TEST_CASE("a Promotion cancelled after its first part reads none of its unstarted parts and frees its slot") {
        FakeWriter writer;
        RealReader real(1);  // one read at a time: part 2 started and held, part 3 queued behind it
        const MatrixRange up = matrix_range(1, 2, 1), down = matrix_range(1, 2, 2);
        real.hook.hold(up.offset);
        std::mutex mu;
        std::condition_variable cv;
        bool writing = false, cancelled = false;
        writer.before_write = [&](int, int) {
            std::unique_lock lock(mu);
            writing = true;
            cv.notify_all();
            if (!cv.wait_for(lock, kHoldLimit, [&] { return cancelled; })) {
                throw std::runtime_error("before_write: held for over 30 s");
            }
        };
        ExpertCache cache(coded_pack(), make_placement({0, 2, 0, 0}), host_config(), writer, real);
        cache.apply(promote({promotion(1, 1, 2)}));
        {
            std::unique_lock lock(mu);
            REQUIRE(cv.wait_for(lock, 15s, [&] { return writing; }));  // part 1's first write
        }
        REQUIRE(real.hook.wait_parts(2));
        cache.apply({{}, {}, {}, {1}});
        {
            std::lock_guard lock(mu);
            cancelled = true;
        }
        cv.notify_all();
        REQUIRE(real.expert->wait_cancels(2));  // parts 2 and 3, at the boundary after part 1
        real.hook.release(up.offset);
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::cancelled);
        CHECK(real.promotion_bytes() == matrix_range(1, 2, 0).size + up.size);
        for (const auto& part : real.hook.parts()) {
            CHECK(part.offset != down.offset);
        }
        CHECK(writer.calls(Call::ready).empty());
        cache.apply(promote({promotion(2, 1, 5)}));  // the slot is free again
        const auto next = commit_until(cache, 1);
        REQUIRE(next.size() == 1);
        CHECK(next[0].status == Status::done);
        CHECK(cache.slot(1, 5) == 0);
    }

    TEST_CASE("cache.verify_checksums hashes each matrix across its parts") {
        std::vector<std::pair<std::string, std::string>> warnings;
        auto config = host_config();  // 69,632-byte parts: 4 per wide matrix
        config.verify_checksums = true;
        config.warn = [&](std::string_view code, std::string_view message) { warnings.emplace_back(code, message); };
        RealReader real(0, wide_fixture(kCodedPackFile));
        FakeWriter writer;
        ExpertCache cache(wide_coded_pack(), make_placement({2, 2, 2}), config, writer, real);
        cache.apply(promote({promotion(1, 0, 1), promotion(2, 1, 2)}));
        auto results = commit_until(cache, 2);
        REQUIRE(results.size() == 2);
        for (const Result& r : results) {
            CHECK(r.status == Status::done);
        }
        CHECK(writer.slot_bytes(1, 2, cache.slot(1, 2)) == coded_bytes(1, 2, 2, true));
        CHECK(real.hook.parts().size() == 2 * 3 * 4);
        CHECK(warnings.empty());

        const MatrixRange up = matrix_range(2, 3, 1, true);
        real.hook.fault(Fault::flip, FileRange{0, up.offset + 2 * kUnit, kUnit});  // the matrix's third part
        cache.apply(promote({promotion(3, 2, 3)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::failed);
        CHECK(cache.slot(2, 3) == -1);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].first == "promotion_failed");
        CHECK(warnings[0].second.find("checksum mismatch in") != std::string::npos);
        // The bad matrix's parts were not written past the ones before its last.
        CHECK(writer.slot_bytes(2, 1, 0).size() <= 3 * kUnit);
    }
}
