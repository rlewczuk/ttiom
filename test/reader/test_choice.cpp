// SPDX-License-Identifier: Apache-2.0

// reader::detail::choose and expected_s, the choice of copy (005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES acceptance
// "Choice"). Pure: no file.

#include <doctest/doctest.h>

#include <cstdint>
#include <vector>

#include "reader/choice.hpp"

using ttiom::reader::Priority;
using ttiom::reader::detail::Candidate;
using ttiom::reader::detail::choose;
using ttiom::reader::detail::expected_s;

namespace {

constexpr std::uint64_t MiB = std::uint64_t{1024} * 1024;

Candidate holder(std::uint64_t demand, std::uint64_t promotion, std::uint64_t prefetch, double rate) {
    return {.holds = true, .avoid = false, .queued = {demand, 0, promotion, prefetch}, .rate_bps = rate};
}

int expected(const std::vector<Candidate>& c, Priority p, std::uint64_t bytes) {
    std::uint64_t rr = 0;
    return choose(c, false, p, bytes, rr);
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("choice: expected_s sums the queued bytes at or above the priority plus the read, over the rate") {
        const Candidate c = holder(1 * MiB, 2 * MiB, 4 * MiB, 1e6);
        CHECK(expected_s(c, Priority::demand, MiB, 7) == doctest::Approx(2.0 * MiB / 1e6));
        CHECK(expected_s(c, Priority::promotion, MiB, 7) == doctest::Approx(4.0 * MiB / 1e6));
        CHECK(expected_s(c, Priority::prefetch, MiB, 7) == doctest::Approx(8.0 * MiB / 1e6));
        Candidate unrated = c;
        unrated.rate_bps = 0;
        CHECK(expected_s(unrated, Priority::demand, MiB, 4) == doctest::Approx(2.0 * MiB / 4));  // the fallback
    }

    TEST_CASE("choice: expected picks the lowest expected time; a tie goes to the lower index") {
        CHECK(expected({holder(0, 0, 0, 1e9), holder(0, 0, 0, 2e9)}, Priority::demand, MiB) == 1);
        CHECK(expected({holder(0, 0, 0, 1e9), holder(0, 0, 0, 1e9)}, Priority::demand, MiB) == 0);
        CHECK(expected({holder(3 * MiB, 0, 0, 2e9), holder(MiB, 0, 0, 1e9)}, Priority::demand, MiB) == 0);  // 4/2 = 2/1
        CHECK(expected({holder(5 * MiB, 0, 0, 2e9), holder(MiB, 0, 0, 1e9)}, Priority::demand, MiB) == 1);
        // A drive that does not hold the pack is never chosen; none holding gives -1.
        Candidate none = holder(0, 0, 0, 9e9);
        none.holds = false;
        CHECK(expected({none, holder(64 * MiB, 0, 0, 1e9)}, Priority::demand, MiB) == 1);
        CHECK(expected({none}, Priority::demand, MiB) == -1);
        CHECK(expected({}, Priority::demand, MiB) == -1);
    }

    TEST_CASE("choice: prefetch bytes queued on a drive do not count against a demand read") {
        const std::vector<Candidate> c = {holder(0, 0, 256 * MiB, 1e9), holder(MiB, 0, 0, 1e9)};
        CHECK(expected(c, Priority::demand, MiB) == 0);
        CHECK(expected(c, Priority::prefetch, MiB) == 1);
        // Promotion bytes count against a Promotion read, not demand.
        const std::vector<Candidate> p = {holder(0, 8 * MiB, 0, 1e9), holder(MiB, 0, 0, 1e9)};
        CHECK(expected(p, Priority::demand, MiB) == 0);
        CHECK(expected(p, Priority::promotion, MiB) == 1);
    }

    TEST_CASE("choice: an unrated drive takes the mean rate of the rated ones; none rated: queued bytes alone") {
        // Rated 1e9 and 3e9: the unrated drive counts at 2e9.
        const std::vector<Candidate> c = {
            holder(3 * MiB, 0, 0, 1e9), holder(5 * MiB, 0, 0, 3e9), holder(4 * MiB, 0, 0, 0)};
        CHECK(expected_s(c[2], Priority::demand, MiB, 2e9) == doctest::Approx(5.0 * MiB / 2e9));
        CHECK(expected(c, Priority::demand, MiB) == 1);  // 6/3 = 2 < 5/2 = 2.5 < 4/1 = 4 (MiB/GB/s)
        const std::vector<Candidate> slower = {
            holder(2 * MiB, 0, 0, 1e9), holder(9 * MiB, 0, 0, 3e9), holder(4 * MiB, 0, 0, 0)};
        CHECK(expected(slower, Priority::demand, MiB) == 2);  // 3/1 = 3, 10/3 = 3.33, 5/2 = 2.5
        const std::vector<Candidate> unrated = {
            holder(3 * MiB, 0, 0, 0), holder(2 * MiB, 0, 0, 0), holder(2 * MiB, 0, 0, 0)};
        CHECK(expected(unrated, Priority::demand, MiB) == 1);
    }

    TEST_CASE("choice: round robin cycles a pack's holders; each pack's counter is its own") {
        Candidate none = holder(0, 0, 0, 1e9);
        none.holds = false;
        const std::vector<Candidate> coded = {
            holder(0, 0, 0, 1e9), none, holder(99 * MiB, 0, 0, 1e9), holder(0, 0, 0, 1e9)};
        const std::vector<Candidate> host = {none, holder(0, 0, 0, 1e9), none, holder(0, 0, 0, 1e9)};
        std::uint64_t rr_coded = 0, rr_host = 0;
        std::vector<int> got_coded, got_host;
        for (int i = 0; i < 4; ++i) {
            got_coded.push_back(choose(coded, true, Priority::prefetch, MiB, rr_coded));
            if (i % 2 == 0) {
                got_host.push_back(choose(host, true, Priority::demand, MiB, rr_host));
            }
        }
        CHECK(got_coded == std::vector<int>{0, 2, 3, 0});  // queued bytes do not matter
        CHECK(got_host == std::vector<int>{1, 3});
    }

    TEST_CASE("choice: an avoided drive is skipped only while a holder that is not avoided remains") {
        Candidate fast = holder(0, 0, 0, 9e9);
        fast.avoid = true;
        const std::vector<Candidate> c = {fast, holder(8 * MiB, 0, 0, 1e9)};
        CHECK(expected(c, Priority::demand, MiB) == 1);
        std::uint64_t rr = 0;
        CHECK(choose(c, true, Priority::demand, MiB, rr) == 1);
        CHECK(choose(c, true, Priority::demand, MiB, rr) == 1);
        Candidate other = holder(8 * MiB, 0, 0, 1e9);
        other.avoid = true;
        const std::vector<Candidate> all_avoided = {fast, other};
        CHECK(expected(all_avoided, Priority::demand, MiB) == 0);
        rr = 0;
        CHECK(choose(all_avoided, true, Priority::demand, MiB, rr) == 0);
        CHECK(choose(all_avoided, true, Priority::demand, MiB, rr) == 1);
        // A non-holder that is not avoided does not count.
        Candidate lone_free = holder(0, 0, 0, 9e9);
        lone_free.holds = false;
        CHECK(expected({fast, lone_free}, Priority::demand, MiB) == 0);
    }
}
