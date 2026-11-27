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

void Watchdog::end() noexcept { since_ns_.store(0); }

void Watchdog::progress() noexcept {
    if (since_ns_.load() != 0) {  // only the timed thread stores since_ns_, so no begin or end runs in between
        since_ns_.store(now_ns());
    }
}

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
        // Re-loaded after now_ns(): if this thread stalled between the first load and now_ns(), the step may have
        // ended (and the next begun) meanwhile; only the timed thread stores since_ns_, so an unchanged value
        // means the same step or mark was still open at now.
        if (idle >= timeout_ns && since_ns_.load() == since) {
            const char* call = call_.load();
            lock.unlock();
            on_timeout_(call != nullptr ? call : "?", idle / 1'000'000);
            return;
        }
    }
}

void TimedBackend::reset(std::int32_t session) {
    const Step step(watchdog_, "reset");
    inner_.reset(session);
}

void TimedBackend::prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) {
    const Step step(watchdog_, "prefill");
    inner_.prefill(session, ids, full_from);
}

void TimedBackend::end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) {
    const Step step(watchdog_, "end_prompt");
    inner_.end_prompt(session, completed, prompt_tokens);
}

void TimedBackend::window(std::span<const Part> parts) {
    const Step step(watchdog_, "window");
    inner_.window(parts);
}

void TimedBackend::sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) {
    const Step step(watchdog_, "sample");
    inner_.sample(rows, out);
}

void TimedBackend::read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    const Step step(watchdog_, "read_rows");
    inner_.read_rows(session, first, end, out);
}

void TimedBackend::write_rows(
    std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    const Step step(watchdog_, "write_rows");
    inner_.write_rows(session, first, end, in);
}

void TimedBackend::read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) {
    const Step step(watchdog_, "read_point");
    inner_.read_point(session, R, out);
}

void TimedBackend::restore(
    std::int32_t session, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) {
    const Step step(watchdog_, "restore");
    inner_.restore(session, R, tail, point);
}

}  // namespace ttiom::engine
