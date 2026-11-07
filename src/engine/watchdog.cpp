// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/watchdog.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <utility>

#include "dense/cpu_mask.hpp"

namespace ttiom::engine {

namespace {

using Clock = std::chrono::steady_clock;

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

// Ends the step however the call leaves.
class Step {
public:
    Step(Watchdog& w, const char* call) : w_(w) { w_.begin(call); }
    ~Step() { w_.end(); }
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;

private:
    Watchdog& w_;
};

}  // namespace

Watchdog::Watchdog(std::chrono::milliseconds timeout, OnTimeout on_timeout, std::vector<int> cpus) :
    timeout_(timeout),
    period_(std::clamp(timeout / 10, std::chrono::milliseconds(1), std::chrono::milliseconds(100))),
    on_timeout_(std::move(on_timeout)),
    thread_([this, c = std::move(cpus)]() mutable { loop(std::move(c)); }) {}

Watchdog::~Watchdog() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    cv_.notify_all();
    thread_.join();
}

void Watchdog::begin(const char* call) noexcept {
    call_.store(call);
    since_ns_.store(now_ns());
}

void Watchdog::mark() noexcept { since_ns_.store(now_ns()); }

void Watchdog::end() noexcept { since_ns_.store(0); }

void Watchdog::loop(std::vector<int> cpus) {
    // Best effort, as the stdin reader's (REQUESTS decision 9): a narrower cpuset may reject the list.
    if (!cpus.empty() && std::all_of(cpus.begin(), cpus.end(), [](int c) { return c >= 0 && c < CPU_SETSIZE; })) {
        const cpu_set_t set = dense::detail::cpu_set_from(cpus, true);
        (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    }
    const std::int64_t timeout_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(timeout_).count();
    std::unique_lock lock(mutex_);
    while (!cv_.wait_for(lock, period_, [this] { return stopping_; })) {
        const std::int64_t since = since_ns_.load();
        if (since == 0) {
            continue;
        }
        const std::int64_t idle = now_ns() - since;
        if (idle >= timeout_ns) {
            const char* call = call_.load();
            lock.unlock();
            on_timeout_(call != nullptr ? call : "?", idle / 1'000'000);
            return;
        }
    }
}

void TimedBackend::reset() {
    const Step step(watchdog_, "reset");
    inner_.reset();
}

bool TimedBackend::prefill(std::span<const std::int32_t> ids, const Progress& progress) {
    const Step step(watchdog_, "prefill");
    return inner_.prefill(ids, [&] {
        watchdog_.mark();
        return !progress || progress();
    });
}

void TimedBackend::window(std::span<const std::int32_t> ids, std::span<float> logits) {
    const Step step(watchdog_, "window");
    inner_.window(ids, logits);
}

std::int32_t TimedBackend::sample(const Sampling& s, std::uint64_t step_index) {
    const Step step(watchdog_, "sample");
    return inner_.sample(s, step_index);
}

}  // namespace ttiom::engine
