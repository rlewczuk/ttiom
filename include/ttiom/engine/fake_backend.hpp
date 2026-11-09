// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engine {

struct FakeWindow {
    std::int64_t start;
    std::size_t length;
    bool all_logits;
};

struct FakePrefill {  // a cancelled prefill: completed false, the chunks it ran
    std::int64_t start;
    std::size_t tokens, chunks;
    bool completed;
};

struct FakeRecord {
    std::vector<FakeWindow> windows;
    std::vector<FakePrefill> prefills;
    std::uint64_t ticks = 0, steps = 0, resets = 0, save_calls = 0, saves = 0;
    std::vector<bool> initial_loads;  // each load_initial_experts call's `wait`
};

// The device-free model of the engine's host tests (002-ENGINE/ENGINE/SEAM spec § FakeBackend), configured by
// the fake.* keys. Each prefill chunk and each window is one step, numbered over the backend's lifetime.
// Its breakdown (perf.*): the fake.step_ms sleep is device_a_ms, the row computation dispatch_ms, sample()
// sampling_ms; per step 1 write, per sample 1 readback, no replays. Under perf.sync_segments each step's record
// splits the sleep evenly over its 81 segments.
class FakeBackend final : public Backend {
public:
    FakeBackend(const Config&, Notices&);
    ~FakeBackend() override;  // joins the load_initial_experts(false) threads; does not release a hang
    FakeBackend(const FakeBackend&) = delete;
    FakeBackend& operator=(const FakeBackend&) = delete;

    ModelInfo info() const override;
    const Codec& codec() const override { return codec_; }
    void load_initial_experts(bool wait) override;
    void reset() override;
    bool prefill(std::span<const std::int32_t> ids, const Progress&) override;
    void window(std::span<const std::int32_t> ids, std::span<float> logits) override;
    std::int32_t sample(const Sampling&, std::uint64_t step) override;
    Counters counters() const override;
    bool save_profile() override;
    perf::Totals breakdown() const override { return breakdown_.totals(); }
    std::vector<perf::SegmentTimes> take_segments() override { return breakdown_.take_segments(); }

    FakeRecord record() const;  // a copy, from any thread
    void release_hang();        // ends a fake.hang_at_step block, and every later one; from any thread

    static constexpr std::int32_t vocab = 259;
    // The row at position p fed token x, after g samples since the last reset: byte ids
    // (h >> 40) · 2^-24 · 16 − 8, h = splitmix64 chained over (salt, p, x, id); ids 0 and 2 −30; id 1 +30 when
    // eos_after >= 0 and g >= eos_after, else −30; `tie` rounds every value to an integer. row.size() == vocab.
    static void logits(
        std::uint64_t salt,
        std::int64_t eos_after,
        bool tie,
        std::int64_t p,
        std::int32_t x,
        std::uint64_t g,
        std::span<float> row);

private:
    void begin_step();
    void check_feed(std::span<const std::int32_t> ids) const;
    void row(std::int64_t p, std::int32_t x, std::span<float> out) const;
    void count_rows(std::size_t rows);
    void tick();

    Notices& notices_;
    ByteCodec codec_;
    std::uint64_t salt_;
    std::int64_t eos_after_;
    bool tie_;
    std::int64_t step_ms_, hang_at_, throw_at_, warn_at_;
    std::size_t chunk_;
    std::int64_t max_context_;
    bool profile_writes_;

    // Step Thread state.
    std::int64_t position_ = 0;
    std::uint64_t generated_ = 0;  // samples since reset
    std::uint64_t next_step_ = 0;
    bool has_row_ = false;
    std::vector<float> last_row_;
    perf::Breakdown breakdown_;

    mutable std::mutex mutex_;  // guards the members below
    std::condition_variable hang_cv_;
    bool hang_released_ = false;
    FakeRecord record_;
    Counters counters_{};
    std::vector<std::thread> loaders_;
};

}  // namespace ttiom::engine
