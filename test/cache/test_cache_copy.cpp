// SPDX-License-Identifier: Apache-2.0

// Promotions from a Host copy (005-SSD-STREAMING/HOST-TIER/PROMOTE-FROM-RAM spec § Interfaces, § Upload from a
// copy): apply's checks of the copies, the upload that writes the copy's bytes on a read Promotion's call grid with
// no reader call, its fences, cancel queued and in flight, and verify_checksums over a copy. The copies are the
// experts' Coded Pack regions read whole from the fixture file (record.json's matrices have padding between them).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;
using ttiom::cache::HostCopy;

namespace {

// The expert's Coded Pack region (gate's start to down's payload end), read whole from the file.
std::vector<std::byte> region_bytes(const CodedPack& pack, int layer, int expert, bool wide) {
    const FileRange region = pack.expert(layer, expert).bytes;
    std::vector<std::byte> bytes(region.size);
    std::ifstream f(wide ? wide_fixture(kCodedPackFile) : fixture(kCodedPackFile), std::ios::binary);
    f.seekg(static_cast<std::streamoff>(region.offset));
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(f.good());
    return bytes;
}

std::uint64_t payload_of(const CodedPack& pack, int layer, int expert) {
    std::uint64_t total = 0;
    for (const CodedMatrix& m : pack.expert(layer, expert).matrices) {
        total += m.bytes.size;
    }
    return total;
}

// The wide fixture with 3-unit parts (each matrix: a 3-unit and a 1-unit part) and write calls of 20 pages, which
// divide no part: every part ends in a shorter call.
ExpertCacheConfig wide_config() {
    auto config = host_config();
    config.part_bytes = 3 * kUnit;
    config.write_bytes = 20 * CodedPack::page_bytes + 100;
    return config;
}

using Grid = std::vector<std::tuple<int, std::uint64_t, std::size_t>>;  // (matrix, offset, size) per write call

Grid grid(const std::vector<Call>& writes, int layer, int slot) {
    Grid g;
    for (const Call& c : writes) {
        if (c.layer == layer && c.slot == slot) {
            g.emplace_back(c.matrix, c.offset, c.size);
        }
    }
    return g;
}

std::size_t index_of(const std::vector<Call>& calls, auto&& pred, bool last = false) {
    std::size_t found = calls.size();
    for (std::size_t i = 0; i < calls.size(); ++i) {
        if (pred(calls[i])) {
            found = i;
            if (!last) {
                break;
            }
        }
    }
    return found;
}

// Blocks the first write call to (layer, slot) until go(); entered() waits until that call is blocked.
struct WriteHold {
    std::mutex mu;
    std::condition_variable cv;
    int layer, slot;
    bool in = false, released = false;

    WriteHold(FakeWriter& writer, int l, int s) : layer(l), slot(s) {
        writer.before_write = [this](int wl, int ws) {
            if (wl != layer || ws != slot) {
                return;
            }
            std::unique_lock lock(mu);
            if (in) {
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
            std::lock_guard lock(mu);
            released = true;
        }
        cv.notify_all();
    }
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("apply refuses a copy of no Promotion, a repeated copy and a copy of the wrong size, changing nothing") {
        FakeWriter writer;
        FakeReader reader;
        ExpertCache cache(coded_pack(), make_placement({2, 2, 2, 2}), host_config(), writer, reader);
        const auto copy = region_bytes(coded_pack(), 0, 1, false);
        const std::span<const std::byte> bytes(copy);
        const Decisions d = promote({promotion(1, 0, 1)});

        struct Refusal {
            const char* name;
            std::vector<HostCopy> copies;
        };
        const std::vector<Refusal> refusals{
            {"no such Promotion", {{2, bytes}}},
            {"given twice", {{1, bytes}, {1, bytes}}},
            {"one byte short", {{1, bytes.first(bytes.size() - 1)}}},
            {"one byte over", {{1, std::span<const std::byte>(copy.data(), copy.size() + 1)}}},
        };
        for (const Refusal& r : refusals) {
            CAPTURE(r.name);
            CHECK_THROWS_AS(cache.apply(d, r.copies), std::invalid_argument);
            CHECK(cache.slot(0, 1) == -1);
            CHECK(cache.commit().empty());  // nothing queued, nothing rejected
        }
        CHECK(writer.calls(Call::write).empty());
        CHECK(reader.events().empty());

        // The same Promotion is accepted afterwards: its id was not taken.
        cache.apply(d, std::vector<HostCopy>{{1, bytes}});
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        CHECK(cache.slot(0, 1) >= 0);
    }

    TEST_CASE("a Promotion from a copy writes its bytes on a read Promotion's call grid, with no read") {
        const CodedPack& pack = wide_coded_pack();
        FakeWriter writer;
        FakeReader reader(wide_fixture(kCodedPackFile));
        ExpertCache cache(pack, make_placement({3, 3, 3}), wide_config(), writer, reader);
        const auto copy = region_bytes(pack, 0, 2, true);

        cache.apply(promote({promotion(1, 0, 2)}), std::vector<HostCopy>{{1, copy}});
        auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        CHECK(results[0].read_ms == 0);
        CHECK(results[0].bytes == payload_of(pack, 0, 2));
        CHECK(reader.events(FakeReader::Event::submit).empty());
        const int copy_slot = cache.slot(0, 2);
        REQUIRE(copy_slot >= 0);
        for (int m = 0; m < 3; ++m) {
            CHECK(writer.slot_bytes(0, m, copy_slot) == coded_bytes(0, 2, m, true));
        }
        auto stats = cache.stats();
        CHECK(stats.from_host == 1);
        CHECK(stats.done == 1);
        CHECK(stats.bytes == payload_of(pack, 0, 2));
        CHECK(stats.read_ms == 0);

        // The same layer's read Promotion: the same calls (matrix, offset, size), in the same order.
        cache.apply(promote({promotion(2, 0, 1)}));
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        CHECK(reader.events(FakeReader::Event::submit).size() == 6);  // 2 parts per matrix
        const int read_slot = cache.slot(0, 1);
        const auto writes = writer.calls(Call::write);
        const Grid from_copy = grid(writes, 0, copy_slot);
        CHECK(from_copy.size() == 3 * (10 + 4));  // in 20-page calls, a 192-page part takes 10, a 64-page one 4
        CHECK(from_copy == grid(writes, 0, read_slot));
        CHECK(cache.stats().from_host == 1);

        // The fences: wait_free before the copy's first write, ready after its last.
        const auto calls = writer.calls();
        const auto is_copy_write = [&](const Call& c) {
            return c.kind == Call::write && c.layer == 0 && c.slot == copy_slot;
        };
        const std::size_t fence = index_of(
            calls, [&](const Call& c) { return c.kind == Call::wait_free && c.layer == 0 && c.slot == copy_slot; });
        const std::size_t ready = index_of(calls, [](const Call& c) { return c.kind == Call::ready && c.id == 1; });
        REQUIRE(fence < calls.size());
        REQUIRE(ready < calls.size());
        CHECK(fence < index_of(calls, is_copy_write));
        CHECK(index_of(calls, is_copy_write, true) < ready);
    }

    TEST_CASE("read and copy Promotions queued back to back all finish, in order") {
        const CodedPack& pack = wide_coded_pack();
        FakeWriter writer;
        FakeReader reader(wide_fixture(kCodedPackFile));
        ExpertCache cache(pack, make_placement({4, 4, 4}), wide_config(), writer, reader);
        const auto c2 = region_bytes(pack, 0, 2, true), c3 = region_bytes(pack, 1, 3, true);
        cache.apply(
            promote({promotion(1, 0, 1), promotion(2, 0, 2), promotion(3, 1, 0), promotion(4, 1, 3)}),
            std::vector<HostCopy>{{2, c2}, {4, c3}});
        const auto results = commit_until(cache, 4);
        REQUIRE(results.size() == 4);
        for (std::size_t i = 0; i < results.size(); ++i) {
            CHECK(results[i].id == i + 1);
            CHECK(results[i].status == Status::done);
        }
        for (auto [layer, expert] : {std::pair{0, 1}, {0, 2}, {1, 0}, {1, 3}}) {
            for (int m = 0; m < 3; ++m) {
                CHECK(writer.slot_bytes(layer, m, cache.slot(layer, expert)) == coded_bytes(layer, expert, m, true));
            }
        }
        CHECK(cache.stats().from_host == 2);
        CHECK(reader.events(FakeReader::Event::submit).size() == 12);
    }

    TEST_CASE("a cancelled copy Promotion in flight stops at its next write call") {
        const CodedPack& pack = wide_coded_pack();
        FakeWriter writer;
        FakeReader reader(wide_fixture(kCodedPackFile));
        ExpertCache cache(pack, make_placement({1, 1, 1}), wide_config(), writer, reader);  // one slot, no spare
        WriteHold hold(writer, 0, 0);
        const auto copy = region_bytes(pack, 0, 2, true);
        cache.apply(promote({promotion(1, 0, 2)}), std::vector<HostCopy>{{1, copy}});
        REQUIRE(hold.entered());
        cache.apply(Decisions{{}, {}, {}, {1}});
        hold.go();
        const auto results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::cancelled);
        CHECK(writer.calls(Call::write).size() == 1);  // the held call; none after it
        CHECK(writer.calls(Call::ready).empty());
        CHECK(cache.slot(0, 2) == -1);
        CHECK(cache.stats().from_host == 0);

        // The slot is free again. The copy's bytes must outlive its upload, so they stay named until the Result.
        const auto next_copy = region_bytes(pack, 0, 3, true);
        cache.apply(promote({promotion(2, 0, 3)}), std::vector<HostCopy>{{2, next_copy}});
        const auto next = commit_until(cache, 1);
        REQUIRE(next.size() == 1);
        CHECK(next[0].status == Status::done);
        CHECK(cache.slot(0, 3) == 0);
    }

    TEST_CASE("a cancelled copy Promotion still queued makes no write") {
        const CodedPack& pack = wide_coded_pack();
        FakeWriter writer;
        FakeReader reader(wide_fixture(kCodedPackFile));
        ExpertCache cache(pack, make_placement({3, 3, 3}), wide_config(), writer, reader);
        reader.hold();
        const auto copy = region_bytes(pack, 0, 2, true);
        // The read Promotion's 6 parts outnumber the 4 buffers: CACHE's thread stays on it while the reads are held.
        cache.apply(promote({promotion(1, 0, 1), promotion(2, 0, 2)}), std::vector<HostCopy>{{2, copy}});
        REQUIRE(reader.wait_submits(4));
        cache.apply(Decisions{{}, {}, {}, {2}});
        auto results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].id == 2);
        CHECK(results[0].status == Status::cancelled);
        reader.release();
        results = commit_until(cache, 1);
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::done);
        const int read_slot = cache.slot(0, 1);
        for (const Call& c : writer.calls(Call::write)) {
            CHECK(c.slot == read_slot);
        }
        CHECK(cache.stats().from_host == 0);
    }

    TEST_CASE("verify_checksums fails a copy with a flipped byte and passes an intact one") {
        const CodedPack& pack = wide_coded_pack();
        FakeWriter writer;
        FakeReader reader(wide_fixture(kCodedPackFile));
        auto config = wide_config();
        config.verify_checksums = true;
        std::vector<std::string> warnings;
        config.warn = [&](std::string_view code, std::string_view message) {
            warnings.push_back(std::string(code) + ": " + std::string(message));
        };
        ExpertCache cache(pack, make_placement({3, 3, 3}), config, writer, reader);
        auto flipped = region_bytes(pack, 0, 2, true);
        // A byte of up's second part: the mismatch shows only at the matrix's end.
        const FileRange& up = pack.expert(0, 2).matrices[1].bytes;
        flipped[up.offset - pack.expert(0, 2).bytes.offset + 3 * kUnit + 5] ^= std::byte{0x01};
        const auto intact = region_bytes(pack, 0, 3, true);
        cache.apply(
            promote({promotion(1, 0, 2), promotion(2, 0, 3)}), std::vector<HostCopy>{{1, flipped}, {2, intact}});
        const auto results = commit_until(cache, 2);
        REQUIRE(results.size() == 2);
        CHECK(find(results, 1)->status == Status::failed);
        CHECK(find(results, 2)->status == Status::done);
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].starts_with("promotion_failed: layer 0 expert 2: checksum mismatch in "));
        CHECK(cache.slot(0, 2) == -1);
        CHECK(cache.stats().from_host == 1);
        CHECK(reader.events(FakeReader::Event::submit).empty());
    }
}
