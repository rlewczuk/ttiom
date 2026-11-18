// SPDX-License-Identifier: Apache-2.0

// apply() and commit() on the step thread while Promotions are in flight: neither blocks on
// I/O. The 1 ms p99 bound holds for a release build without sanitizers or a slow wrapper;
// elsewhere the p99 is only printed.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>

#include "cache_test.hpp"

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TTIOM_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TTIOM_SANITIZED 1
#endif

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;

namespace {

double p99(std::vector<double> us) {
    const auto at = us.begin() + static_cast<std::ptrdiff_t>(us.size() * 99 / 100);
    std::nth_element(us.begin(), at, us.end());
    return *at;
}

}  // namespace

TEST_SUITE("perf") {
    TEST_CASE("apply() and commit() take at most 1 ms at p99 while 8 Promotions are in flight on a slow reader") {
        FakeWriter writer;
        FaultyReader reader;
        reader.delay = 200ms;  // per chunk, 3 chunks per Promotion
        auto config = host_config();
        config.io_threads = 8;
        ExpertCache cache(coded_pack(), make_placement({4, 4, 4, 4}), config, writer, &reader);
        std::vector<Promotion> in_flight;
        in_flight.reserve(8);
        for (int i = 0; i < 8; ++i) {
            in_flight.push_back(promotion(1 + i, i % 4, i / 4));
        }
        cache.apply(promote(in_flight));
        REQUIRE(reader.wait_reads(8));

        // Each apply() queues a Promotion behind the 8 and cancels the one queued before it.
        std::vector<double> apply_us, commit_us;
        std::uint32_t id = 100;
        for (int i = 0; i < 10'000; ++i, ++id) {
            Decisions d = promote({promotion(id, i % 4, 10 + (i / 4) % 20)});
            if (i > 0) {
                d.cancel.push_back(id - 1);
            }
            auto start = Clock::now();
            cache.apply(d);
            apply_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
            start = Clock::now();
            const auto results = cache.commit();
            commit_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
            REQUIRE(results.size() == (i > 0 ? 1u : 0u));
        }
        CHECK(writer.calls(Call::ready).empty());  // the 8 were in flight throughout
        const double apply_p99 = p99(apply_us), commit_p99 = p99(commit_us);
        MESSAGE("p99: apply " << apply_p99 << " us, commit " << commit_p99 << " us");
#if defined(NDEBUG) && !defined(TTIOM_SANITIZED)
        if (TTIOM_TEST_TIMEOUT_FACTOR == 1) {
            CHECK(apply_p99 <= 1000.0);
            CHECK(commit_p99 <= 1000.0);
        }
#endif
    }
}
