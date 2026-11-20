// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <span>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "alloc_hook.hpp"
#include "host_test.hpp"
#include "ttiom/host/thread_pool.hpp"

using ttiom::host::parse_cpu_list;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using Phase = ttiom::host::ThreadPool::Phase;
using ttiom::test::host::allowed_cpus;

namespace {

// The last n CPUs of the affinity (fewer if it has fewer). Pinned pools here use the high CPUs: the low ones are where
// tt-metal's device threads and other pinned jobs sit, and a pinned worker kept off its CPU holds the whole job.
std::vector<int> last_cpus(std::size_t n) {
    auto cpus = allowed_cpus();
    if (cpus.size() > n) {
        cpus.erase(cpus.begin(), cpus.end() - static_cast<std::ptrdiff_t>(n));
    }
    return cpus;
}

}  // namespace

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
        const auto cpus = last_cpus(4);
        ThreadPool pool(ThreadPoolOptions{cpus});
        REQUIRE(pool.size() == static_cast<int>(cpus.size()));
        for (int w = 0; w < pool.size(); ++w) {
            CHECK(pool.cpu_of(w) == cpus[static_cast<std::size_t>(w)]);
        }
        std::vector<std::atomic<int>> wrong(cpus.size());
        std::vector<std::atomic<int>> seen(cpus.size());
        for (int round = 0; round < 20; ++round) {
            pool.run(64, [&](std::size_t, int worker) {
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
        CHECK(total == 20 * 64);
    }

    TEST_CASE("unpinned workers share the given CPUs' mask and run every task once") {
        // Fewer CPUs than the affinity, so a mask inherited from this thread would differ.
        const auto cpus = last_cpus(3);
        ThreadPool pool(ThreadPoolOptions{.cpus = cpus, .unpinned = 5});
        REQUIRE(pool.size() == 5);
        for (int w = 0; w < pool.size(); ++w) {
            CHECK(pool.cpu_of(w) == -1);
        }
        std::vector<std::atomic<int>> wrong(5);
        std::vector<std::atomic<int>> calls(1000);
        pool.run(calls.size(), [&](std::size_t task, int worker) {
            calls[task].fetch_add(1);
            cpu_set_t mask;
            CPU_ZERO(&mask);
            pthread_getaffinity_np(pthread_self(), sizeof mask, &mask);
            bool same = CPU_COUNT(&mask) == static_cast<int>(cpus.size());
            for (const int cpu : cpus) {
                same = same && CPU_ISSET(cpu, &mask);
            }
            if (!same) {
                wrong[static_cast<std::size_t>(worker)].fetch_add(1);
            }
        });
        for (std::size_t t = 0; t < calls.size(); ++t) {
            CHECK(calls[t].load() == 1);
        }
        for (const auto& w : wrong) {
            CHECK(w.load() == 0);
        }
        CHECK_THROWS_AS(ThreadPool(ThreadPoolOptions{.cpus = cpus, .unpinned = -1}), std::invalid_argument);
    }

    TEST_CASE("every task runs exactly once, also with jitter and after the workers block") {
        const auto cpus = last_cpus(5);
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
        ThreadPool pool(ThreadPoolOptions{last_cpus(2)});
        int calls = 0;
        const auto start = std::chrono::steady_clock::now();
        pool.run(0, [&](std::size_t, int) { ++calls; });
        CHECK(calls == 0);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds(10));
    }

    TEST_CASE("start/wait: every task of 1-4 phases once, phase by phase, also with jitter and asleep workers") {
        const auto cpus = last_cpus(5);
        for (const int jitter : {0, 30}) {
            CAPTURE(jitter);
            ThreadPool pool(ThreadPoolOptions{cpus, 100, jitter});
            for (std::size_t n_phases = 1; n_phases <= ThreadPool::kMaxPhases; ++n_phases) {
                CAPTURE(n_phases);
                const std::array<std::size_t, 4> sizes{7, 1, 0, 33};
                std::array<std::vector<std::atomic<int>>, 4> calls;
                std::atomic<int> started{0};
                std::array<std::atomic<int>, 4> ended{};
                std::atomic<int> early{0};
                std::array<std::function<void(std::size_t, int)>, 4> fns;
                std::array<Phase, 4> phases{};
                for (std::size_t p = 0; p < n_phases; ++p) {
                    calls[p] = std::vector<std::atomic<int>>(sizes[p]);
                    fns[p] = [&, p](std::size_t task, int) {
                        // Every task of the phases before has ended.
                        for (std::size_t q = 0; q < p; ++q) {
                            if (ended[q].load() != static_cast<int>(sizes[q])) {
                                early.fetch_add(1);
                            }
                        }
                        started.fetch_add(1);
                        calls[p][task].fetch_add(1);
                        ended[p].fetch_add(1);
                    };
                    phases[p] = Phase::of(sizes[p], fns[p]);
                }
                pool.start(std::span(phases).first(n_phases));
                CHECK(pool.busy());
                pool.wait();
                CHECK_FALSE(pool.busy());
                CHECK(early.load() == 0);
                for (std::size_t p = 0; p < n_phases; ++p) {
                    for (std::size_t t = 0; t < sizes[p]; ++t) {
                        CHECK(calls[p][t].load() == 1);
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(300));  // past spin_us: the workers block
            }
        }
    }

    TEST_CASE("wait returns only after the last task has ended") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(3)});
        for (int round = 0; round < 3; ++round) {
            std::atomic<bool> last_ended{false};
            auto slow = [&](std::size_t task, int) {
                if (task == 4) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    last_ended.store(true);
                }
            };
            const Phase phase = Phase::of(5, slow);
            pool.start(std::span(&phase, 1));
            pool.wait();
            CHECK(last_ended.load());
            const auto t = pool.last_job();
            CHECK(t.start <= t.first_task);
            CHECK(t.done - t.first_task >= std::chrono::milliseconds(20));
        }
    }

    TEST_CASE("immediate reuse: 10,000 jobs back to back, with jitter, then after the workers block") {
        for (const int jitter : {0, 2}) {
            CAPTURE(jitter);
            const int jobs = jitter == 0 ? 10'000 : 1'000;  // a jittered task sleeps ≥ 50 µs
            ThreadPool pool(ThreadPoolOptions{last_cpus(4), 50, jitter});
            std::vector<std::atomic<int>> calls(3);
            auto fn = [&](std::size_t task, int) { calls[task].fetch_add(1); };
            auto two = [&](std::size_t, int) { calls[2].fetch_add(1); };
            for (int i = 0; i < jobs; ++i) {
                const std::array<Phase, 2> phases{Phase::of(2, fn), Phase::of(1, two)};
                pool.start(phases);
                pool.wait();
                if (i % 2500 == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            }
            for (auto& c : calls) {
                CHECK(c.load() == jobs);
            }
        }
    }

    TEST_CASE("start while a job is in flight throws; too many phases or tasks throw; 0 tasks start nothing") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(2)});
        std::atomic<bool> release{false};
        auto block = [&](std::size_t, int) {
            while (!release.load()) {
                std::this_thread::yield();
            }
        };
        const Phase phase = Phase::of(1, block);
        pool.start(std::span(&phase, 1));
        CHECK_THROWS_AS(pool.start(std::span(&phase, 1)), std::logic_error);
        release.store(true);
        pool.wait();
        const std::array<Phase, ThreadPool::kMaxPhases + 1> many{};
        CHECK_THROWS_AS(pool.start(many), std::invalid_argument);
        CHECK_FALSE(pool.busy());
        // 2^32 - 1 is the claim word's closed index: no phase and no job may count that many tasks.
        const std::array<Phase, 1> huge{Phase{0xFFFF'FFFFU, nullptr, nullptr}};
        CHECK_THROWS_AS(pool.start(huge), std::invalid_argument);
        const std::array<Phase, 2> halves{Phase{0x8000'0000U, nullptr, nullptr}, Phase{0x7FFF'FFFFU, nullptr, nullptr}};
        CHECK_THROWS_AS(pool.start(halves), std::invalid_argument);
        CHECK_FALSE(pool.busy());
        const std::array<Phase, 2> empty{};
        pool.start(empty);
        CHECK_FALSE(pool.busy());
        pool.wait();
    }

    TEST_CASE("start and wait never allocate") {
        ThreadPool pool(ThreadPoolOptions{last_cpus(4)});
        std::atomic<int> calls{0};
        auto fn = [&](std::size_t, int) { calls.fetch_add(1); };
        const std::array<Phase, 3> phases{Phase::of(10, fn), Phase::of(3, fn), Phase::of(20, fn)};
        pool.start(phases);  // warm
        pool.wait();
        ttiom::test::host::start_counting_allocations();
        for (int i = 0; i < 100; ++i) {
            pool.start(phases);
            pool.wait();
        }
        CHECK(ttiom::test::host::stop_counting_allocations() == 0);
        CHECK(calls.load() == 101 * 33);
    }

    TEST_CASE("the destructor waits for a job in flight") {
        std::atomic<int> ended{0};
        auto slow = [&](std::size_t, int) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ended.fetch_add(1);
        };
        {
            ThreadPool pool(ThreadPoolOptions{last_cpus(2)});
            const Phase phase = Phase::of(4, slow);
            pool.start(std::span(&phase, 1));
        }
        CHECK(ended.load() == 4);
    }
}
