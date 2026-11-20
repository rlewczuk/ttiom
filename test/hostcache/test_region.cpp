// SPDX-License-Identifier: Apache-2.0

// The Host Cache's region, its lock and populate, construction checks and the metadata bytes
// (005-SSD-STREAMING/HOST-TIER/HOST-CACHE acceptance.md: Region, Lock failure, Metadata).

#include <doctest/doctest.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "host_cache_test.hpp"

using namespace ttiom;
using namespace ttiom::test::hostcache;

namespace {

struct Mapping {
    std::uintptr_t start = 0, end = 0;
    std::string vm_flags;
};

// The /proc/self/smaps entry that covers [lo, hi), with its VmFlags; start 0: none.
Mapping covering(std::uintptr_t lo, std::uintptr_t hi) {
    std::ifstream smaps("/proc/self/smaps");
    Mapping m, found;
    std::string line;
    while (std::getline(smaps, line)) {
        std::uintptr_t a = 0, b = 0;
        char dash = 0;
        std::istringstream in(line);
        if (line.rfind("VmFlags:", 0) == 0) {
            if (m.start <= lo && hi <= m.end && m.start != 0) {
                found = m;
                found.vm_flags = line.substr(8) + " ";
            }
        } else if (in >> std::hex >> a >> dash >> b && dash == '-' && line.find(':') > line.find(' ')) {
            m = {a, b, {}};
        }
    }
    return found;
}

bool maps_covers(std::uintptr_t lo, std::uintptr_t hi) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        std::uintptr_t a = 0, b = 0;
        char dash = 0;
        std::istringstream in(line);
        if (in >> std::hex >> a >> dash >> b && a <= lo && hi <= b) {
            return true;
        }
    }
    return false;
}

bool has_flag(const std::string& flags, const std::string& f) { return flags.find(" " + f + " ") != std::string::npos; }

// Every slot's handle, class by class, by leasing an expert of each class into each slot.
std::vector<HostSlot> every_slot(Fixture& f) {
    std::vector<HostSlot> out;
    for (int layer = 0; layer < kLayers; ++layer) {
        for (std::uint32_t i = 0; i < f.b.classes[layer].slots; ++i) {
            auto s = f.c().lease(layer, static_cast<int>(i));
            REQUIRE(s);
            out.push_back(*s);
        }
    }
    return out;
}

bool cap_ipc_lock() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("CapEff:", 0) == 0) {
            return (std::stoull(line.substr(7), nullptr, 16) >> 14 & 1) != 0;
        }
    }
    return false;
}

struct MemlockLimit {  // lowers the soft limit, restores it at the end of the case
    rlimit saved{};
    explicit MemlockLimit(rlim_t soft) {
        REQUIRE(getrlimit(RLIMIT_MEMLOCK, &saved) == 0);
        rlimit low = saved;
        low.rlim_cur = soft;
        REQUIRE(setrlimit(RLIMIT_MEMLOCK, &low) == 0);
    }
    ~MemlockLimit() { setrlimit(RLIMIT_MEMLOCK, &saved); }
};

void region_checks(bool lock) {
    Fixture f({6, 4, 4}, {2, 1, 3}, lock);
    const std::vector<HostSlot> slots = every_slot(f);
    REQUIRE(slots.size() == 14);
    std::byte* base = slots[0].data;
    std::uint64_t at = 0;
    std::size_t k = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::uint32_t i = 0; i < f.b.classes[c].slots; ++i, ++k) {
            CAPTURE(c);
            CAPTURE(i);
            CHECK(slots[k].cls == c);
            CHECK(slots[k].index == i);
            CHECK(slots[k].data == base + at + i * f.b.classes[c].slot_bytes);
            CHECK(reinterpret_cast<std::uintptr_t>(slots[k].data) % 4096 == 0);
        }
        at += f.b.classes[c].slot_bytes * f.b.classes[c].slots;
    }
    const auto lo = reinterpret_cast<std::uintptr_t>(base);
    CHECK(maps_covers(lo, lo + at));

    std::vector<unsigned char> vec(at / 4096);
    REQUIRE(mincore(base, at, vec.data()) == 0);
    std::uint64_t page = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        const std::uint64_t per_slot = f.b.classes[c].slot_bytes / 4096;
        for (std::uint32_t i = 0; i < f.b.classes[c].slots; ++i) {
            for (std::uint64_t p = 0; p < per_slot; ++p, ++page) {
                CAPTURE(page);
                CHECK((vec[page] & 1) == (i < f.b.classes[c].reserve_floor ? 1 : 0));
            }
        }
    }
    const Mapping m = covering(lo, lo + at);
    REQUIRE(m.start != 0);
    CAPTURE(m.vm_flags);
    CHECK(has_flag(m.vm_flags, "lo") == lock);
    CHECK(has_flag(m.vm_flags, "lf") == lock);
}

}  // namespace

TEST_SUITE("host_cache") {
    TEST_CASE("host_cache: region: slots by class, one mapping, the reserve faulted in, locked on fault") {
        SUBCASE("lock true") { region_checks(true); }
        SUBCASE("lock false") { region_checks(false); }
    }

    TEST_CASE("host_cache: lock failure: below RLIMIT_MEMLOCK the constructor names the bytes and the limit") {
        if (cap_ipc_lock()) {
            MESSAGE("skipped: CAP_IPC_LOCK ignores RLIMIT_MEMLOCK");
            return;
        }
        const MemlockLimit low(64 * 1024);  // the region is 104 KiB
        try {
            Fixture f({6, 4, 4}, {1, 1, 1}, true);
            FAIL("no exception");
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.rfind("host_cache:", 0) == 0);
            CHECK(what.find("106496 B") != std::string::npos);
            CHECK(what.find("65536 B") != std::string::npos);
        }
    }

    TEST_CASE("host_cache: lock failure: each invalid budget or record throws std::invalid_argument") {
        FakeReads reads;
        HostCacheConfig cfg;
        cfg.layers = kLayers;
        cfg.experts = kExperts;
        cfg.lock = false;
        auto throws = [&](placement::HostBudget b, std::vector<FileRange> r) {
            CHECK_THROWS_AS(HostCache(b, r, reads, cfg), std::invalid_argument);
        };
        const placement::HostBudget good = budget({2, 2, 2}, {1, 1, 1});
        const std::vector<FileRange> recs = records(good);
        CHECK_NOTHROW(HostCache(good, recs, reads, cfg));
        {
            placement::HostBudget b = good;
            b.classes.clear();
            b.record_class.assign(b.record_class.size(), 0);
            throws(b, recs);
        }
        {
            std::vector<FileRange> r = recs;
            r.pop_back();
            throws(good, r);
        }
        {
            placement::HostBudget b = good;
            b.record_class.pop_back();
            throws(b, recs);
        }
        {
            placement::HostBudget b = good;
            b.classes[2].slot_bytes = 3 * 4096 + 512;
            throws(b, recs);
        }
        {
            placement::HostBudget b = good;
            std::swap(b.classes[0], b.classes[1]);
            throws(b, recs);
        }
        {
            std::vector<FileRange> r = recs;
            r[5].size = 4097;  // class 0's slot is 4 KiB
            throws(good, r);
        }
        {
            std::vector<FileRange> r = recs;
            r[5].offset += 512;
            throws(good, r);
        }
        {
            std::vector<FileRange> r = recs;
            r[5].size = 0;  // the Reader refuses an empty read
            throws(good, r);
        }
        {
            std::vector<FileRange> r = recs;
            for (FileRange& f : r) {
                f.file = 2;  // no reader::Pack
            }
            throws(good, r);
        }
        {
            placement::HostBudget b = good;
            b.record_class[3] = 3;
            throws(b, recs);
        }
        {
            placement::HostBudget b = good;
            b.classes[1].reserve_floor = 3;
            throws(b, recs);
        }
    }

    TEST_CASE("host_cache: metadata: the IQ2_XS default fits § 10.8's 983,040 B") {
        const std::uint64_t bytes = HostCache::metadata_bytes(40, 384, 15'377);
        MESSAGE("metadata at 40 × 384 and 15,377 slots: " << bytes << " B");
        CHECK(bytes <= 983'040);
        CHECK(HostCache::metadata_bytes(1, 1, 0) > 0);
        CHECK(HostCache::metadata_bytes(0, 0, 1) > 0);
    }
}
