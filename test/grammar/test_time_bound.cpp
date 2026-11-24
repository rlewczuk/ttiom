// SPDX-License-Identifier: Apache-2.0

// test/support/time_bound.hpp's clock, which the blow-up bounds of host_grammar and host_chat read.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <thread>

#include "time_bound.hpp"

TEST_CASE("thread CPU time counts this thread's work, not its waits") {
    const ttiom::test::CpuTimer waiting;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    MESSAGE("CPU time over a 100 ms sleep: " << waiting.ms() << " ms");
    CHECK(waiting.ms() < 20.0);
    // Work advances it, so a bound on it can fail.
    const ttiom::test::CpuTimer work;
    volatile std::uint64_t x = 1;
    while (work.ms() < 20.0) {
        for (int i = 0; i < 10'000; ++i) {
            x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        }
    }
    CHECK(work.ms() >= 20.0);
}
