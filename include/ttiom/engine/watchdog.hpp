// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <string_view>
#include <thread>
#include <vector>

#include "ttiom/engine/backend.hpp"

// The step watchdog (002-ENGINE/ENGINE/PROCESS spec § Watchdog): TimedBackend marks each backend call's start and
// end, and the backend may mark progress inside a call (a Host Cache fill join landing, STEP-WATCHDOG-FILL-JOINS);
// the Watchdog's thread fires once when a call goes `timeout` without a mark.
namespace ttiom::engine {

class Watchdog {
public:
    // call: the backend method timed; ms: the time since its start or its last progress mark.
    using OnTimeout = std::function<void(std::string_view call, std::int64_t ms)>;

    // Starts the thread, named watchdog, and sets its mask to `cpus` before returning (best effort; empty: the
    // creator's). It checks every min(100 ms, timeout / 10) and calls on_timeout at most once, from its thread, then
    // stops checking.
    Watchdog(std::chrono::milliseconds timeout, OnTimeout on_timeout, std::vector<int> cpus = {});
    ~Watchdog();  // joins the thread; waits for an on_timeout in progress
    Watchdog(const Watchdog&) = delete;
    Watchdog& operator=(const Watchdog&) = delete;

    // From the timed thread. `call` must outlive the step (a string literal).
    void begin(const char* call) noexcept;
    void end() noexcept;
    // From the timed thread, inside a call: restarts the call's clock. Outside a call it does nothing.
    void progress() noexcept;

private:
    void loop();

    std::chrono::milliseconds timeout_, period_;
    OnTimeout on_timeout_;
    std::atomic<const char*> call_{nullptr};
    std::atomic<std::int64_t> since_ns_{0};  // steady_clock ns of the call's start or last mark; 0: no call
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;  // guarded by mutex_
    std::thread thread_;
};

// A Backend that forwards to another and times reset, prefill (one chunk), end_prompt, window, sample and the KV
// copies read_rows, write_rows, read_point and restore with the Watchdog, each under its own name; info, codec,
// load_initial_experts, position, counters, session_picks, save_profile, breakdown, take_segments, reader, kv_layout
// and point_reach are not timed. v1's prefill wrapper times each chunk on its own.
class TimedBackend final : public Backend {
public:
    TimedBackend(Backend& inner, Watchdog& watchdog) : inner_(inner), watchdog_(watchdog) {}

    ModelInfo info() const override { return inner_.info(); }
    const Codec& codec() const override { return inner_.codec(); }
    void load_initial_experts(bool wait) override { inner_.load_initial_experts(wait); }
    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;
    void reset(std::int32_t session) override;
    std::int64_t position(std::int32_t session) const override { return inner_.position(session); }
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override;
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override;
    void window(std::span<const Part> parts) override;
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override;
    Counters counters() const override { return inner_.counters(); }
    Picks session_picks(std::int32_t session) const override { return inner_.session_picks(session); }
    bool save_profile() override { return inner_.save_profile(); }
    perf::Totals breakdown() const override { return inner_.breakdown(); }
    std::vector<perf::SegmentTimes> take_segments() override { return inner_.take_segments(); }
    reader::Reader* reader() override { return inner_.reader(); }
    KvLayout kv_layout() const override { return inner_.kv_layout(); }
    std::int64_t point_reach(std::int32_t session) const override { return inner_.point_reach(session); }
    void read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) override;
    void write_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override;
    void read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) override;
    void restore(
        std::int32_t session,
        std::int64_t R,
        std::span<const std::int32_t> tail,
        std::span<const std::byte> point) override;

private:
    Backend& inner_;
    Watchdog& watchdog_;
};

}  // namespace ttiom::engine
