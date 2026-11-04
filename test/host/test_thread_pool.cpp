// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "host_test.hpp"
#include "ttiom/host/thread_pool.hpp"

using ttiom::host::parse_cpu_list;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using ttiom::test::host::allowed_cpus;
using ttiom::test::host::first_cpus;

TEST_SUITE("pool") {
    TEST_CASE("parse_cpu_list reads Linux cpulists") {
        CHECK(parse_cpu_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11});
        CHECK(parse_cpu_list("1-15,17") == std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17});
        CHECK(parse_cpu_list(" 5\n") == std::vector<int>{5});
        CHECK(parse_cpu_list("").empty());
        for (const char* bad : {"1,,2", "a", "3-1", "1-", "-1", "1-2-3", "2,", "0-2147483647", "2-150000000", "1024"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(parse_cpu_list(bad), std::invalid_argument);
        }
    }

    TEST_CASE("construction refuses an empty, duplicate or disallowed CPU") {
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{}), std::invalid_argument);
        const int cpu = allowed_cpus().front();
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{cpu, cpu}}), std::invalid_argument);
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{-1}}), std::invalid_argument);
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{CPU_SETSIZE}}), std::invalid_argument);
        // A CPU outside the affinity: the first one not in it.
        const auto allowed = allowed_cpus();
        int outside = 0;
        while (std::set<int>(allowed.begin(), allowed.end()).contains(outside)) {
            ++outside;
        }
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{{allowed.front(), outside}}), std::invalid_argument);
    }

    TEST_CASE("workers run pinned to their CPUs") {
        const auto cpus = first_cpus(16);
        ThreadPool pool(ThreadPoolOptions{cpus});
        REQUIRE(pool.size() == static_cast<int>(cpus.size()));
        for (int w = 0; w < pool.size(); ++w) {
            CHECK(pool.cpu_of(w) == cpus[static_cast<std::size_t>(w)]);
        }
        std::vector<std::atomic<int>> wrong(cpus.size());
        std::vector<std::atomic<int>> seen(cpus.size());
        for (int round = 0; round < 20; ++round) {
            pool.run(1000, [&](std::size_t, int worker) {
                const auto w = static_cast<std::size_t>(worker);
                seen[w].fetch_add(1);
                if (sched_getcpu() != pool.cpu_of(worker)) {
                    wrong[w].fetch_add(1);
                }
            });
        }
        int total = 0;
        for (std::size_t w = 0; w < cpus.size(); ++w) {
            CAPTURE(w);
            CHECK(wrong[w].load() == 0);
            total += seen[w].load();
        }
        CHECK(total == 20 * 1000);
    }

    TEST_CASE("every task runs exactly once, also with jitter and after the workers block") {
        const auto cpus = first_cpus(5);
        for (const int jitter : {0, 50}) {
            CAPTURE(jitter);
            ThreadPool pool(ThreadPoolOptions{cpus, 100, jitter});
            for (const std::size_t n : {std::size_t{1}, std::size_t{3}, std::size_t{7}, std::size_t{257}}) {
                CAPTURE(n);
                std::vector<std::atomic<int>> calls(n);
                pool.run(n, [&](std::size_t task, int) { calls[task].fetch_add(1); });
                for (std::size_t t = 0; t < n; ++t) {
                    CHECK(calls[t].load() == 1);
                }
                // Past spin_us, the workers block; the next run must wake them.
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }

    TEST_CASE("run with 0 tasks returns at once") {
        ThreadPool pool(ThreadPoolOptions{first_cpus(2)});
        int calls = 0;
        const auto start = std::chrono::steady_clock::now();
        pool.run(0, [&](std::size_t, int) { ++calls; });
        CHECK(calls == 0);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(10));
    }
}
