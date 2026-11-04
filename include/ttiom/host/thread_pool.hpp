// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ttiom::host {

struct ThreadPoolOptions {
    std::vector<int> cpus;   // one worker per entry, pinned with pthread_setaffinity_np
    int spin_us = 2000;      // after a run, workers spin this long, then block
    int test_jitter_us = 0;  // tests only: random sleep of 0..N µs before each task
};

// The Cold Expert pool (docs/architecture.md § 2): one pinned worker per CPU.
class ThreadPool {
public:
    // Throws std::invalid_argument on an empty, duplicate or disallowed CPU (one
    // outside the process's affinity), std::system_error if a thread cannot start.
    explicit ThreadPool(ThreadPoolOptions options);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const;
    int cpu_of(int worker) const;

    // Calls fn(task, worker) for each task in [0, n_tasks) and returns when all are done.
    // The caller thread does not compute. Any worker may claim a task, in any order.
    // One caller at a time. Never allocates. fn must not throw (std::terminate).
    template <class F>
    void run(std::size_t n_tasks, F&& fn) {
        using Fn = std::remove_reference_t<F>;
        run_tasks(
            n_tasks,
            [](void* ctx, std::size_t task, int worker) { (*static_cast<Fn*>(ctx))(task, worker); },
            const_cast<void*>(static_cast<const void*>(&fn)));
    }

private:
    using TaskFn = void (*)(void* ctx, std::size_t task, int worker);
    void run_tasks(std::size_t n_tasks, TaskFn fn, void* ctx);

    struct State;
    std::unique_ptr<State> state_;
};

// Linux cpulist syntax, e.g. "1-15,17", in the order given; surrounding whitespace is
// ignored. Throws std::invalid_argument on a malformed list.
std::vector<int> parse_cpu_list(std::string_view list);

}  // namespace ttiom::host
