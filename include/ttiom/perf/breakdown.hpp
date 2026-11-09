// SPDX-License-Identifier: Apache-2.0

// The engine's per-component host timers (docs/PERF.md § Breakdown): exclusive steady_clock scopes on the Step
// Thread summed per component, the steps' transfer and replay counts, and under perf.sync_segments each step's
// per-segment device times. Step Thread only. Modules take a Breakdown*; null means no timing and no counting.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::perf {

enum class Part : std::uint8_t {
    device_a,
    device_b,
    device_h,
    dispatch,
    cold,
    promotion,
    engram,
    sync,
    routing,
    sampling
};
inline constexpr std::size_t kParts = 10;
// The `final` event's field names, by Part; other_ms (the remainder) is the engine's.
inline constexpr std::array<std::string_view, kParts> kPartNames{
    "device_a_ms",
    "device_b_ms",
    "device_h_ms",
    "dispatch_ms",
    "cold_ms",
    "promotion_ms",
    "engram_ms",
    "sync_ms",
    "routing_ms",
    "sampling_ms"};

// The classes of host → device writes (docs/architecture.md § 3.7), counted beside the total for the perf_writes diag.
enum class Write : std::uint8_t { p, l2, l3, e0, e };
inline constexpr std::size_t kWrites = 5;
inline constexpr std::array<std::string_view, kWrites> kWriteNames{"p", "l2", "l3", "e0", "e"};

// Totals since construction; the engine takes deltas around each phase.
struct Totals {
    std::array<double, kParts> ms{};  // by Part
    std::uint64_t steps = 0;          // LayerStack::run calls (prefill chunks, decode and score windows)
    std::uint64_t writes = 0;         // host → device writes
    std::array<std::uint64_t, kWrites> class_writes{};  // the same, by Write
    std::uint64_t readbacks = 0;                        // blocking device → host reads
    std::uint64_t replays = 0;                          // trace replays

    double& operator[](Part p) { return ms[static_cast<std::size_t>(p)]; }
    double operator[](Part p) const { return ms[static_cast<std::size_t>(p)]; }
    double sum_ms() const {
        double s = 0;
        for (const double v : ms) {
            s += v;
        }
        return s;
    }
};

inline Totals operator-(const Totals& a, const Totals& b) {
    Totals d;
    for (std::size_t i = 0; i < kParts; ++i) {
        d.ms[i] = a.ms[i] - b.ms[i];
    }
    d.steps = a.steps - b.steps;
    d.writes = a.writes - b.writes;
    for (std::size_t i = 0; i < kWrites; ++i) {
        d.class_writes[i] = a.class_writes[i] - b.class_writes[i];
    }
    d.readbacks = a.readbacks - b.readbacks;
    d.replays = a.replays - b.replays;
    return d;
}

inline constexpr int kLayers = 40;

// One step's device ms per segment (enqueue start to the end of its Finish), perf.sync_segments only. A_L holds
// layer L−1's combine at its head; H the last combine and the head.
struct SegmentTimes {
    std::array<double, kLayers> a_ms{}, b_ms{};
    double h_ms = 0;
};

class Breakdown {
public:
    using Clock = std::chrono::steady_clock;
    using Now = Clock::time_point (*)();
    struct Options {
        bool timed = true;           // perf.breakdown; false: scopes and add() charge nothing, counts still count
        bool sync_segments = false;  // perf.sync_segments
        Now now = &Clock::now;       // a test's fake clock
    };

    Breakdown() : Breakdown(Options{}) {}
    explicit Breakdown(Options options) : options_(options) {}
    Breakdown(const Breakdown&) = delete;
    Breakdown& operator=(const Breakdown&) = delete;

    bool timed() const { return options_.timed; }
    bool sync_segments() const { return options_.sync_segments; }
    Clock::time_point now() const { return options_.now(); }
    const Totals& totals() const { return totals_; }

    // A step starts: steps + 1, and under sync_segments a new SegmentTimes for it.
    void step() {
        ++totals_.steps;
        if (options_.sync_segments) {
            segments_.emplace_back();
        }
    }
    void writes(Write w, std::uint64_t n) {
        totals_.writes += n;
        totals_.class_writes[static_cast<std::size_t>(w)] += n;
    }
    void readback() { ++totals_.readbacks; }
    void replay() { ++totals_.replays; }
    // An interval timed outside a scope (the engine's score rows): charged as is when timed.
    void add(Part p, double ms) {
        if (options_.timed) {
            totals_[p] += ms;
        }
    }
    // The current step's; sync_segments only, after step().
    SegmentTimes& segments() {
        if (segments_.empty()) {
            throw std::logic_error("Breakdown::segments: no step under sync_segments");
        }
        return segments_.back();
    }
    std::vector<SegmentTimes> take_segments() { return std::exchange(segments_, {}); }

    // Charges its interval to `part`, pausing the enclosing scope's part: no interval counts twice. Time outside
    // every scope is charged to nothing (the engine's other_ms).
    class Scope {
    public:
        Scope(Breakdown* b, Part part) : b_(b != nullptr && b->timed() ? b : nullptr) {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                outer_ = b_->current_;
                b_->current_ = static_cast<int>(part);
            }
        }
        ~Scope() {
            if (b_ != nullptr) {
                b_->charge(b_->now());
                b_->current_ = outer_;
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        Breakdown* b_;
        int outer_ = -1;
    };

private:
    void charge(Clock::time_point t) {
        if (current_ >= 0) {
            totals_.ms[static_cast<std::size_t>(current_)] +=
                std::chrono::duration<double, std::milli>(t - since_).count();
        }
        since_ = t;
    }

    Options options_;
    Totals totals_;
    int current_ = -1;  // the Part being charged; -1: none
    Clock::time_point since_{};
    std::vector<SegmentTimes> segments_;
};

using Scope = Breakdown::Scope;

// The counts for a module's Breakdown*, which may be null.
inline void count_writes(Breakdown* b, Write w, std::uint64_t n) {
    if (b != nullptr) {
        b->writes(w, n);
    }
}
inline void count_readback(Breakdown* b) {
    if (b != nullptr) {
        b->readback();
    }
}
inline void count_replay(Breakdown* b) {
    if (b != nullptr) {
        b->replay();
    }
}

}  // namespace ttiom::perf
