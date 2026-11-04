// SPDX-License-Identifier: Apache-2.0

#include "ttiom/host/thread_pool.hpp"

#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ttiom::host {

namespace {

std::uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000U + static_cast<std::uint64_t>(ts.tv_nsec);
}

void sleep_us(std::uint64_t us) {
    timespec ts{static_cast<time_t>(us / 1'000'000U), static_cast<long>((us % 1'000'000U) * 1000U)};
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &ts, &ts) == EINTR) {
    }
}

}  // namespace

// A run publishes its job by bumping generation (release). Every worker then claims
// tasks from next until they run out and checks out through pending; the caller
// returns only when all workers have checked out, so no worker still reads the job
// when the next run overwrites it.
struct ThreadPool::State {  // NOLINT(clang-analyzer-optin.performance.Padding): atomics on own cache lines
    struct alignas(64) Worker {
        State* state = nullptr;
        int index = 0;
        int cpu = 0;
        std::uint64_t rng = 0;  // xorshift64 state for the test jitter
        pthread_t thread{};
    };

    int spin_us = 0;
    int jitter_us = 0;
    std::vector<Worker> workers;

    alignas(64) std::atomic<std::uint64_t> generation{0};
    alignas(64) std::atomic<std::size_t> next{0};
    alignas(64) std::atomic<int> pending{0};

    // The job; written by the caller before the generation bump, read by workers after it.
    alignas(64) std::size_t n_tasks = 0;
    TaskFn fn = nullptr;
    void* ctx = nullptr;
    bool stop = false;

    static void* entry(void* arg) {
        auto* worker = static_cast<Worker*>(arg);
        worker->state->work(*worker);
        return nullptr;
    }

    std::uint64_t wait_for_change(std::uint64_t seen) const {
        const std::uint64_t deadline = now_ns() + static_cast<std::uint64_t>(spin_us) * 1000U;
        for (;;) {
            const std::uint64_t g = generation.load(std::memory_order_acquire);
            if (g != seen) {
                return g;
            }
            if (now_ns() >= deadline) {
                break;
            }
            __builtin_ia32_pause();
        }
        for (;;) {
            generation.wait(seen, std::memory_order_acquire);
            const std::uint64_t g = generation.load(std::memory_order_acquire);
            if (g != seen) {
                return g;
            }
        }
    }

    void work(Worker& self) {
        std::uint64_t seen = 0;
        for (;;) {
            seen = wait_for_change(seen);
            if (stop) {
                return;
            }
            for (;;) {
                const std::size_t task = next.fetch_add(1, std::memory_order_relaxed);
                if (task >= n_tasks) {
                    break;
                }
                if (jitter_us > 0) {
                    self.rng ^= self.rng << 13;
                    self.rng ^= self.rng >> 7;
                    self.rng ^= self.rng << 17;
                    sleep_us(self.rng % (static_cast<std::uint64_t>(jitter_us) + 1));
                }
                fn(ctx, task, self.index);
            }
            pending.fetch_sub(1, std::memory_order_release);
        }
    }

    void stop_and_join(std::size_t started) {
        stop = true;
        generation.fetch_add(1, std::memory_order_release);
        generation.notify_all();
        for (std::size_t i = 0; i < started; ++i) {
            pthread_join(workers[i].thread, nullptr);
        }
    }
};

ThreadPool::ThreadPool(ThreadPoolOptions options) : state_(std::make_unique<State>()) {
    if (options.cpus.empty()) {
        throw std::invalid_argument("ThreadPool: the CPU list is empty");
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) {
        throw std::system_error(errno, std::generic_category(), "ThreadPool: sched_getaffinity");
    }
    std::vector<int> sorted = options.cpus;
    std::sort(sorted.begin(), sorted.end());
    if (const auto dup = std::adjacent_find(sorted.begin(), sorted.end()); dup != sorted.end()) {
        throw std::invalid_argument("ThreadPool: CPU " + std::to_string(*dup) + " is listed twice");
    }
    for (const int cpu : options.cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed)) {
            throw std::invalid_argument(
                "ThreadPool: CPU " + std::to_string(cpu) + " is outside the process's CPU affinity");
        }
    }

    State& s = *state_;
    s.spin_us = std::max(0, options.spin_us);
    s.jitter_us = std::max(0, options.test_jitter_us);
    s.workers.resize(options.cpus.size());
    for (std::size_t i = 0; i < options.cpus.size(); ++i) {
        auto& w = s.workers[i];
        w.state = &s;
        w.index = static_cast<int>(i);
        w.cpu = options.cpus[i];
        w.rng = 0x9E3779B97F4A7C15ULL * (i + 1);
    }

    for (std::size_t i = 0; i < s.workers.size(); ++i) {
        auto& w = s.workers[i];
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(w.cpu, &one);
        int err = pthread_attr_setaffinity_np(&attr, sizeof one, &one);
        if (err == 0) {
            err = pthread_create(&w.thread, &attr, &State::entry, &w);
        }
        pthread_attr_destroy(&attr);
        if (err != 0) {
            s.stop_and_join(i);
            throw std::system_error(
                err, std::generic_category(), "ThreadPool: cannot start the worker on CPU " + std::to_string(w.cpu));
        }
    }
}

ThreadPool::~ThreadPool() { state_->stop_and_join(state_->workers.size()); }

int ThreadPool::size() const { return static_cast<int>(state_->workers.size()); }

int ThreadPool::cpu_of(int worker) const {
    if (worker < 0 || worker >= size()) {
        throw std::out_of_range("ThreadPool::cpu_of: no worker " + std::to_string(worker));
    }
    return state_->workers[static_cast<std::size_t>(worker)].cpu;
}

void ThreadPool::run_tasks(std::size_t n_tasks, TaskFn fn, void* ctx) {
    if (n_tasks == 0) {
        return;
    }
    State& s = *state_;
    s.n_tasks = n_tasks;
    s.fn = fn;
    s.ctx = ctx;
    s.next.store(0, std::memory_order_relaxed);
    s.pending.store(size(), std::memory_order_relaxed);
    s.generation.fetch_add(1, std::memory_order_release);
    s.generation.notify_all();
    while (s.pending.load(std::memory_order_acquire) != 0) {
        __builtin_ia32_pause();
    }
}

std::vector<int> parse_cpu_list(std::string_view list) {
    const auto is_space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    while (!list.empty() && is_space(list.front())) {
        list.remove_prefix(1);
    }
    while (!list.empty() && is_space(list.back())) {
        list.remove_suffix(1);
    }
    std::vector<int> cpus;
    if (list.empty()) {
        return cpus;
    }
    const auto bad = [&](std::string_view why) {
        return std::invalid_argument("parse_cpu_list: \"" + std::string(list) + "\": " + std::string(why));
    };
    const auto number = [&](std::string_view text) {
        int value = 0;
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (text.empty() || ec != std::errc{} || end != text.data() + text.size() || value < 0) {
            throw bad("\"" + std::string(text) + "\" is not a CPU number");
        }
        if (value >= CPU_SETSIZE) {
            throw bad("CPU " + std::string(text) + " is not below CPU_SETSIZE");
        }
        return value;
    };
    std::size_t start = 0;
    for (;;) {
        const std::size_t comma = list.find(',', start);
        const std::string_view item = list.substr(start, comma == std::string_view::npos ? list.npos : comma - start);
        const std::size_t dash = item.find('-');
        if (dash == std::string_view::npos) {
            cpus.push_back(number(item));
        } else {
            const int first = number(item.substr(0, dash));
            const int last = number(item.substr(dash + 1));
            if (last < first) {
                throw bad("the range \"" + std::string(item) + "\" is descending");
            }
            for (int cpu = first; cpu <= last; ++cpu) {
                cpus.push_back(cpu);
            }
        }
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return cpus;
}

}  // namespace ttiom::host
