// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "ttiom/engine/backend.hpp"

// The step watchdog (002-ENGINE/ENGINE/PROCESS spec § Watchdog): TimedBackend marks each step's start, its
// Progress calls and its end; the Watchdog's thread fires once when a step goes `timeout` without a mark.
namespace ttiom::engine {

class Watchdog {
public:
    // call: the backend method of the step; ms: the time since its start or last mark.
    using OnTimeout = std::function<void(std::string_view call, std::int64_t ms)>;

    // Starts the thread, which first sets its mask to `cpus` (best effort; empty: unchanged). It checks every
    // min(100 ms, timeout / 10) and calls on_timeout at most once, from its thread, then stops checking.
    Watchdog(std::chrono::milliseconds timeout, OnTimeout on_timeout, std::vector<int> cpus = {});
    ~Watchdog();  // joins the thread; waits for an on_timeout in progress
    Watchdog(const Watchdog&) = delete;
    Watchdog& operator=(const Watchdog&) = delete;

    // From the timed thread. `call` must outlive the step (a string literal).
    void begin(const char* call) noexcept;
    void mark() noexcept;
    void end() noexcept;

private:
    void loop(std::vector<int> cpus);

    std::chrono::milliseconds timeout_, period_;
    OnTimeout on_timeout_;
    std::atomic<const char*> call_{nullptr};
    std::atomic<std::int64_t> since_ns_{0};  // steady_clock ns of the step's start or last mark; 0: no step
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;  // guarded by mutex_
    std::thread thread_;
};

// A Backend that forwards to another and times reset, prefill (with a mark at each Progress call), window and
// sample with the Watchdog; info, codec, load_initial_experts, counters, save_profile, breakdown and take_segments
// are not timed.
class TimedBackend final : public Backend {
public:
    TimedBackend(Backend& inner, Watchdog& watchdog) : inner_(inner), watchdog_(watchdog) {}

    ModelInfo info() const override { return inner_.info(); }
    const Codec& codec() const override { return inner_.codec(); }
    void load_initial_experts(bool wait) override { inner_.load_initial_experts(wait); }
    void reset() override;
    bool prefill(std::span<const std::int32_t> ids, const Progress&) override;
    void window(std::span<const std::int32_t> ids, std::span<float> logits) override;
    std::int32_t sample(const Sampling&, std::uint64_t step) override;
    Counters counters() const override { return inner_.counters(); }
    bool save_profile() override { return inner_.save_profile(); }
    perf::Totals breakdown() const override { return inner_.breakdown(); }
    std::vector<perf::SegmentTimes> take_segments() override { return inner_.take_segments(); }

private:
    Backend& inner_;
    Watchdog& watchdog_;
};

}  // namespace ttiom::engine
