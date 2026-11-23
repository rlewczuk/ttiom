// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ttiom::host {

struct ThreadPoolOptions {
    std::vector<int> cpus;   // one worker per entry, pinned with pthread_setaffinity_np
    int spin_us = 2000;      // after a run, workers spin this long, then block
    int test_jitter_us = 0;  // tests only: random sleep of 0..N µs before each task
    int unpinned = 0;        // > 0: that many workers instead, each with all of cpus as its mask (the OS places them)
};

// When a job ran (steady_clock): its start call, its first task's claim, its last task's end, and the end of its last
// unit that depends on no arriving record (a HostKernel's job with landed marks; else equal to done); and in a
// HostKernel's job the time every claim loop found nothing to claim with units left (the sweep's all-idle time;
// else 0).
struct JobTimes {
    std::chrono::steady_clock::time_point start, first_task, done, resident_done;
    std::chrono::nanoseconds starved{0};
};

// The Cold Expert pool (docs/architecture.md § 2): one pinned worker per CPU (unpinned: hostexp_bench's comparison). A
// job is up to kMaxPhases phases of tasks: a phase's tasks start only after every task of the phases before it has
// ended. One caller, one job in flight; start and wait never allocate. Task functions must not throw (std::terminate).
class ThreadPool {
public:
    using TaskFn = void (*)(void* ctx, std::size_t task, int worker);
    struct Phase {
        std::size_t n_tasks = 0;
        TaskFn fn = nullptr;
        void* ctx = nullptr;

        // fn(task, worker) per task; fn must outlive the job.
        template <class F>
        static Phase of(std::size_t n_tasks, F& fn) {
            return {
                n_tasks,
                [](void* c, std::size_t task, int worker) { (*static_cast<F*>(c))(task, worker); },
                const_cast<void*>(static_cast<const void*>(&fn))};
        }
    };
    static constexpr std::size_t kMaxPhases = 4;

    // Throws std::invalid_argument on an empty, duplicate or disallowed CPU (one
    // outside the process's affinity) or a negative unpinned, std::system_error if a thread cannot start.
    explicit ThreadPool(ThreadPoolOptions options);
    ~ThreadPool();  // waits for a job in flight
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const;
    int cpu_of(int worker) const;  // -1 for an unpinned worker

    // Publishes the job and returns at once. Any worker may claim a task, in any order within its phase. spin_us
    // ≥ 0: after this job the workers spin that long instead of the pool's spin_us (a decode step's jobs come
    // every few ms; a worker woken from its futex runs the next job slower, docs/PERF.md § Overlap gap).
    // std::logic_error while a job is in flight, std::invalid_argument on more than kMaxPhases phases or on 2³² − 1
    // or more tasks in a phase or in all.
    void start(std::span<const Phase> phases, int spin_us = -1);
    // Returns once the job's last task has ended (at once without a job in flight).
    void wait();
    bool busy() const;
    JobTimes last_job() const;  // of the last job waited for; all equal for a job of 0 tasks

    // start + wait of one phase; the caller does not compute.
    template <class F>
    void run(std::size_t n_tasks, F&& fn) {
        const Phase phase = Phase::of(n_tasks, fn);
        start(std::span(&phase, 1));
        wait();
    }

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Linux cpulist syntax, e.g. "1-15,17", in the order given; surrounding whitespace is
// ignored. Throws std::invalid_argument on a malformed list.
std::vector<int> parse_cpu_list(std::string_view list);

}  // namespace ttiom::host
