// SPDX-License-Identifier: Apache-2.0

// apply() and commit() on the step thread while Promotions are in flight and queued: neither
// blocks on I/O. The 1 ms p99 bound holds for a release build without sanitizers or a slow wrapper;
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
    TEST_CASE(
        "apply() and commit() take at most 1 ms at p99 with a Promotion in flight and 8 queued on a slow reader") {
        FakeWriter writer;
        FakeReader reader;
        reader.delay = 500ms;  // per part, 3 parts per Promotion
        ExpertCache cache(coded_pack(), make_placement({5, 5, 5, 5}), host_config(), writer, reader);
        std::vector<Promotion> waiting;
        waiting.reserve(9);
        for (int i = 0; i < 9; ++i) {
            waiting.push_back(promotion(1 + i, i % 4, i / 4));
        }
        cache.apply(promote(waiting));
        REQUIRE(reader.wait_submits(4));  // 1's 3 parts and 2's first fill the ring; 3 to 9 are queued

        // Each apply() queues a Promotion behind the others and cancels the one queued before it.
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
        CHECK(writer.calls(Call::ready).empty());  // 1 was in flight throughout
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
