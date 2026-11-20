// SPDX-License-Identifier: Apache-2.0

#include "ttiom/host/thread_pool.hpp"

#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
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

// A job's tasks are numbered across its phases. One word, claim, holds (job, next task): a worker claims a task by
// a CAS that also proves the job is still the one it read the phases of. start() first closes the old job's claim
// (index kClosed), then writes the phases, then opens the new one; the phase fields are atomics (release stores,
// acquire loads), so a worker that read a new job's fields sees the closed claim and its CAS fails. A task of phase
// p is claimed only once done ≥ the phase's first index: done then counts exactly the earlier phases' tasks. The
// worker that ends the last task stamps the end time and sets finished to the job; wait() watches finished, not
// the workers, so a worker that wakes late delays nothing. The workers sleep on wake (a futex) after spin_us.
struct ThreadPool::State {  // NOLINT(clang-analyzer-optin.performance.Padding): atomics on own cache lines
    struct alignas(64) Worker {
        State* state = nullptr;
        int index = 0;
        int cpu = 0;            // -1: unpinned
        std::uint64_t rng = 0;  // xorshift64 state for the test jitter
        pthread_t thread{};
    };
    struct PhaseSlot {
        std::atomic<std::uint32_t> begin{0}, end{0};  // global task indices [begin, end)
        std::atomic<TaskFn> fn{nullptr};
        std::atomic<void*> ctx{nullptr};
    };
    static constexpr std::uint32_t kClosed = 0xFFFFFFFFU;
    static std::uint64_t word(std::uint32_t job, std::uint32_t index) { return (std::uint64_t{job} << 32) | index; }

    int spin_us = 0;
    int jitter_us = 0;
    std::vector<Worker> workers;

    alignas(64) std::atomic<std::uint32_t> wake{0};  // bumped per job; the workers' futex
    alignas(64) std::atomic<std::uint64_t> claim{word(0, kClosed)};
    alignas(64) std::atomic<std::uint32_t> done{0};
    alignas(64) std::atomic<std::uint32_t> finished{0};  // the last job whose last task ended
    std::atomic<std::uint32_t> n_phases{0}, total{0};
    std::array<PhaseSlot, kMaxPhases> phases;
    std::atomic<bool> stop{false};
    std::atomic<int> job_spin_us{-1};  // the last job's spin; -1: spin_us

    // The caller's; first_task and done are written by the workers before finished's release.
    std::uint32_t job = 0;
    bool in_flight = false;
    std::atomic<std::int64_t> first_task_ns{0};
    std::int64_t done_ns = 0;
    JobTimes times;

    static std::int64_t now_ticks() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
    static std::chrono::steady_clock::time_point at(std::int64_t ticks) {
        return std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(ticks));
    }

    static void* entry(void* arg) {
        auto* worker = static_cast<Worker*>(arg);
        worker->state->work(*worker);
        return nullptr;
    }

    std::uint32_t wait_for_change(std::uint32_t seen) const {
        const int job_spin = job_spin_us.load(std::memory_order_relaxed);
        const std::uint64_t deadline =
            now_ns() + static_cast<std::uint64_t>(job_spin >= 0 ? job_spin : spin_us) * 1000U;
        for (;;) {
            const std::uint32_t g = wake.load(std::memory_order_acquire);
            if (g != seen) {
                return g;
            }
            if (now_ns() >= deadline) {
                break;
            }
            __builtin_ia32_pause();
        }
        for (;;) {
            wake.wait(seen, std::memory_order_acquire);
            const std::uint32_t g = wake.load(std::memory_order_acquire);
            if (g != seen) {
                return g;
            }
        }
    }

    // Claims and runs the current job's tasks until none is left. Returns when the claim index reaches its end, is
    // closed, or the job changes.
    void drain(int worker, std::uint64_t& rng) {
        std::uint64_t c = claim.load(std::memory_order_acquire);
        const std::uint32_t j = static_cast<std::uint32_t>(c >> 32);
        for (;;) {
            if (static_cast<std::uint32_t>(c >> 32) != j) {
                return;
            }
            const std::uint32_t i = static_cast<std::uint32_t>(c);
            const std::uint32_t n = total.load(std::memory_order_acquire);
            if (i >= n) {
                return;
            }
            const std::uint32_t np = n_phases.load(std::memory_order_acquire);
            std::uint32_t p = 0;
            while (p + 1 < np && i >= phases[p].end.load(std::memory_order_acquire)) {
                ++p;
            }
            const PhaseSlot& ph = phases[p];
            const std::uint32_t begin = ph.begin.load(std::memory_order_acquire);
            const TaskFn fn = ph.fn.load(std::memory_order_acquire);
            void* const ctx = ph.ctx.load(std::memory_order_acquire);
            if (done.load(std::memory_order_acquire) < begin) {  // the phase before is still running
                __builtin_ia32_pause();
                c = claim.load(std::memory_order_acquire);
                continue;
            }
            if (!claim.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                continue;  // c holds the current word
            }
            if (i == 0) {
                first_task_ns.store(now_ticks(), std::memory_order_relaxed);
            }
            if (jitter_us > 0) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                sleep_us(rng % (static_cast<std::uint64_t>(jitter_us) + 1));
            }
            fn(ctx, i - begin, worker);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                done_ns = now_ticks();
                finished.store(j, std::memory_order_release);
                return;
            }
            c = claim.load(std::memory_order_acquire);
        }
    }

    void work(Worker& self) {
        std::uint32_t seen = 0;
        for (;;) {
            seen = wait_for_change(seen);
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            drain(self.index, self.rng);
        }
    }

    void stop_and_join(std::size_t started) {
        stop.store(true, std::memory_order_release);
        wake.fetch_add(1, std::memory_order_release);
        wake.notify_all();
        for (std::size_t i = 0; i < started; ++i) {
            pthread_join(workers[i].thread, nullptr);
        }
    }
};

ThreadPool::ThreadPool(ThreadPoolOptions options) : state_(std::make_unique<State>()) {
    if (options.cpus.empty()) {
        throw std::invalid_argument("ThreadPool: the CPU list is empty");
    }
    if (options.unpinned < 0) {
        throw std::invalid_argument("ThreadPool: unpinned is negative");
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
    const bool pinned = options.unpinned == 0;
    s.workers.resize(pinned ? options.cpus.size() : static_cast<std::size_t>(options.unpinned));
    for (std::size_t i = 0; i < s.workers.size(); ++i) {
        auto& w = s.workers[i];
        w.state = &s;
        w.index = static_cast<int>(i);
        w.cpu = pinned ? options.cpus[i] : -1;
        w.rng = 0x9E3779B97F4A7C15ULL * (i + 1);
    }

    // An unpinned worker's mask is set too, not inherited: the creating thread may be pinned.
    cpu_set_t shared;
    CPU_ZERO(&shared);
    for (const int cpu : options.cpus) {
        CPU_SET(cpu, &shared);
    }
    for (std::size_t i = 0; i < s.workers.size(); ++i) {
        auto& w = s.workers[i];
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        cpu_set_t mask = shared;
        if (pinned) {
            CPU_ZERO(&mask);
            CPU_SET(w.cpu, &mask);
        }
        int err = pthread_attr_setaffinity_np(&attr, sizeof mask, &mask);
        if (err == 0) {
            err = pthread_create(&w.thread, &attr, &State::entry, &w);
        }
        pthread_attr_destroy(&attr);
        if (err != 0) {
            s.stop_and_join(i);
            throw std::system_error(
                err, std::generic_category(), "ThreadPool: cannot start worker " + std::to_string(i));
        }
    }
}

ThreadPool::~ThreadPool() {
    wait();
    state_->stop_and_join(state_->workers.size());
}

int ThreadPool::size() const { return static_cast<int>(state_->workers.size()); }

int ThreadPool::cpu_of(int worker) const {
    if (worker < 0 || worker >= size()) {
        throw std::out_of_range("ThreadPool::cpu_of: no worker " + std::to_string(worker));
    }
    return state_->workers[static_cast<std::size_t>(worker)].cpu;
}

void ThreadPool::start(std::span<const Phase> phases, int spin_us) {
    State& s = *state_;
    if (s.in_flight) {
        throw std::logic_error("ThreadPool::start: a job is in flight");
    }
    if (phases.size() > kMaxPhases) {
        throw std::invalid_argument("ThreadPool::start: more than " + std::to_string(kMaxPhases) + " phases");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::uint32_t total = 0;
    for (const Phase& p : phases) {
        if (p.n_tasks >= State::kClosed - total) {
            throw std::invalid_argument("ThreadPool::start: 2^32 - 1 or more tasks");
        }
        total += static_cast<std::uint32_t>(p.n_tasks);
    }
    if (total == 0) {
        s.times = {t0, t0, t0, t0};
        return;
    }
    const std::uint32_t job = ++s.job;
    s.claim.store(State::word(job, State::kClosed), std::memory_order_seq_cst);
    std::uint32_t begin = 0;
    for (std::size_t i = 0; i < phases.size(); ++i) {
        State::PhaseSlot& slot = s.phases[i];
        slot.begin.store(begin, std::memory_order_release);
        begin += static_cast<std::uint32_t>(phases[i].n_tasks);
        slot.end.store(begin, std::memory_order_release);
        slot.fn.store(phases[i].fn, std::memory_order_release);
        slot.ctx.store(phases[i].ctx, std::memory_order_release);
    }
    s.n_phases.store(static_cast<std::uint32_t>(phases.size()), std::memory_order_release);
    s.total.store(total, std::memory_order_release);
    s.done.store(0, std::memory_order_release);
    s.times.start = t0;
    s.in_flight = true;
    s.job_spin_us.store(spin_us < 0 ? -1 : spin_us, std::memory_order_relaxed);
    s.claim.store(State::word(job, 0), std::memory_order_release);
    s.wake.fetch_add(1, std::memory_order_release);
    s.wake.notify_all();
}

void ThreadPool::wait() {
    State& s = *state_;
    if (!s.in_flight) {
        return;
    }
    while (s.finished.load(std::memory_order_acquire) != s.job) {
        __builtin_ia32_pause();
    }
    s.in_flight = false;
    s.times.first_task = State::at(s.first_task_ns.load(std::memory_order_relaxed));
    s.times.done = State::at(s.done_ns);
    s.times.resident_done = s.times.done;
}

bool ThreadPool::busy() const { return state_->in_flight; }

JobTimes ThreadPool::last_job() const { return state_->times; }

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
