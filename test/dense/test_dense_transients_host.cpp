// SPDX-License-Identifier: Apache-2.0

// The transients check's overlap rule (docs/architecture.md § 4.3 item 5) on synthetic allocation records: a
// capture's range per buffer type, its end, and which later buffers lie in it; and AllocationLog::install's rule that
// it is given the device it is bound to.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "transients.hpp"

using tt::tt_metal::BufferType;
using ttiom::test::dense::AllocationRecord;
using ttiom::test::dense::buffers_in_transients;
using ttiom::test::dense::check_bound_device;

namespace {

constexpr std::uint32_t kTrace = 7;

struct Records {
    std::vector<AllocationRecord> v;
    AllocationRecord& add(
        std::uint64_t address,
        std::uint64_t size,
        std::optional<std::uint32_t> trace = std::nullopt,
        BufferType type = BufferType::DRAM) {
        const std::size_t n = v.size();
        v.push_back(
            {.uid = 100 + n,
             .address = address,
             .size_per_bank = size,
             .type = type,
             .trace = trace,
             .after_open = false,
             .alive = true,
             .seq = n});
        return v.back();
    }
    // A capture's transients: [0x1000, 0x1800) and [0x2000, 0x3000), both freed; the range is [0x1000, 0x3000).
    void capture() {
        add(0x1000, 0x800, kTrace).alive = false;
        add(0x2000, 0x1000, kTrace).alive = false;
    }
};

}  // namespace

TEST_CASE("A buffer inside a capture's range, allocated after it and alive, is reported once") {
    Records r;
    r.capture();
    r.add(0x1800, 0x100);  // in the gap between the transients, still inside the range
    const auto got = buffers_in_transients(r.v);
    REQUIRE(got.size() == 1);
    CHECK(got[0].buffer.uid == r.v[2].uid);
    CHECK(got[0].trace == kTrace);
}

TEST_CASE("A buffer overlapping the range's first or last byte is reported") {
    Records r;
    r.capture();
    r.add(0x0f00, 0x101);  // ends at 0x1001
    r.add(0x2fff, 0x100);  // starts at the range's last byte
    CHECK(buffers_in_transients(r.v).size() == 2);
}

TEST_CASE("A buffer allocated before the capture is not reported") {
    Records r;
    r.add(0x1800, 0x100);
    r.capture();
    CHECK(buffers_in_transients(r.v).empty());
}

TEST_CASE("A freed buffer is not reported") {
    Records r;
    r.capture();
    r.add(0x1800, 0x100).alive = false;
    CHECK(buffers_in_transients(r.v).empty());
}

TEST_CASE("A buffer of the other type at the same addresses is not reported") {
    Records r;
    r.capture();
    r.add(0x1800, 0x100, std::nullopt, BufferType::L1);
    CHECK(buffers_in_transients(r.v).empty());
}

TEST_CASE("A buffer just past max address + size per bank, or ending at the min address, is not reported") {
    Records r;
    r.capture();
    r.add(0x3000, 0x100);
    r.add(0x0f00, 0x100);  // ends at 0x1000
    CHECK(buffers_in_transients(r.v).empty());
}

TEST_CASE("TRACE and L1_SMALL buffers make no range") {
    Records r;
    r.add(0x1000, 0x2000, kTrace, BufferType::TRACE);
    r.add(0x1000, 0x2000, kTrace, BufferType::L1_SMALL);
    r.add(0x1800, 0x100, std::nullopt, BufferType::TRACE);
    r.add(0x1800, 0x100, std::nullopt, BufferType::L1_SMALL);
    CHECK(buffers_in_transients(r.v).empty());
}

TEST_CASE("A capture with no records has no range; each capture has its own range and end") {
    Records r;
    r.add(0x1800, 0x100);                   // before every capture
    r.capture();                            // trace 7: [0x1000, 0x3000)
    r.add(0x8000, 0x100, 9).alive = false;  // trace 9: [0x8000, 0x8100)
    r.add(0x8000, 0x80);                    // after both: only in trace 9's range
    const auto got = buffers_in_transients(r.v);
    REQUIRE(got.size() == 1);
    CHECK(got[0].trace == 9);
    CHECK(got[0].buffer.address == 0x8000);
}

TEST_CASE("install's device check: the bound device passes, another one throws std::logic_error naming both") {
    const int bound = 0, other = 0;
    CHECK_NOTHROW(check_bound_device(&bound, &bound));
    CHECK_THROWS_AS(check_bound_device(&bound, &other), std::logic_error);
    try {
        check_bound_device(&bound, &other);
    } catch (const std::logic_error& e) {
        const std::string what = e.what();
        CHECK(what.find(std::format("{}", static_cast<const void*>(&bound))) != std::string::npos);
        CHECK(what.find(std::format("{}", static_cast<const void*>(&other))) != std::string::npos);
    }
}
