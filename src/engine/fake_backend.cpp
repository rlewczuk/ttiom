// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/fake_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "dense/sampling.hpp"
#include "ttiom/engine/config.hpp"

namespace ttiom::engine {

namespace {

// The first output of the standard splitmix64 generator seeded with x (as src/dense/sampling.cpp's).
std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per row fed and per tick (spec § FakeBackend, Counters).
constexpr std::uint64_t routed_per_row = 240;
constexpr std::uint64_t hot_per_row = 120;
constexpr std::size_t max_window = 16;

}  // namespace

FakeBackend::FakeBackend(const Config& config, Notices& notices) :
    notices_(notices),
    salt_(static_cast<std::uint64_t>(config.get_int("fake.salt"))),
    eos_after_(config.get_int("fake.eos_after")),
    tie_(config.get_bool("fake.tie_logits")),
    step_ms_(config.get_int("fake.step_ms")),
    hang_at_(config.get_int("fake.hang_at_step")),
    throw_at_(config.get_int("fake.throw_at_step")),
    warn_at_(config.get_int("fake.warn_at_step")),
    chunk_(static_cast<std::size_t>(config.get_int("prefill.chunk_tokens"))),
    max_context_(config.get_int("context_length")),
    profile_writes_(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
    last_row_(vocab),
    breakdown_(perf::Breakdown::Options{
        .timed = config.get_bool("perf.breakdown"),
        .sync_segments = config.get_bool("perf.sync_segments"),
        .layer_events = config.get_bool("perf.layer_events")}) {}

FakeBackend::~FakeBackend() {
    std::vector<std::thread> loaders;
    {
        const std::lock_guard lock(mutex_);
        loaders.swap(loaders_);
    }
    for (auto& t : loaders) {
        t.join();
    }
}

void FakeBackend::logits(
    std::uint64_t salt,
    std::int64_t eos_after,
    bool tie,
    std::int64_t p,
    std::int32_t x,
    std::uint64_t g,
    std::span<float> row) {
    if (row.size() != static_cast<std::size_t>(vocab)) {
        throw std::invalid_argument(
            "FakeBackend::logits: the row has " + std::to_string(row.size()) + " values, not " + std::to_string(vocab));
    }
    const std::uint64_t base =
        splitmix64(splitmix64(splitmix64(salt) ^ static_cast<std::uint64_t>(p)) ^ static_cast<std::uint64_t>(x));
    for (std::int32_t id = 3; id < vocab; ++id) {
        const std::uint64_t h = splitmix64(base ^ static_cast<std::uint64_t>(id));
        // 24 bits times 2^-20 minus 8: exact in fp32.
        const float v = static_cast<float>(static_cast<double>(h >> 40) * 0x1p-24 * 16 - 8);
        row[static_cast<std::size_t>(id)] = tie ? std::round(v) : v;
    }
    row[0] = -30.0f;
    row[1] = eos_after >= 0 && g >= static_cast<std::uint64_t>(eos_after) ? 30.0f : -30.0f;
    row[2] = -30.0f;
}

ModelInfo FakeBackend::info() const {
    return {.vocab = vocab, .bos = 0, .eos = 1, .max_context = max_context_, .kv_mib = 0, .cache_slots = 0};
}

void FakeBackend::load_initial_experts(bool wait) {
    {
        const std::lock_guard lock(mutex_);
        record_.initial_loads.push_back(wait);
        if (!wait) {
            loaders_.emplace_back([this] { notices_.cache_loaded(0, 0, 0); });
            return;
        }
    }
    notices_.cache_loaded(0, 0, 0);
}

void FakeBackend::reset() {
    position_ = 0;
    generated_ = 0;
    has_row_ = false;
    const std::lock_guard lock(mutex_);
    ++record_.resets;
}

void FakeBackend::check_feed(std::span<const std::int32_t> ids) const {
    if (ids.empty()) {
        throw std::invalid_argument("FakeBackend: no ids to feed");
    }
    if (position_ + static_cast<std::int64_t>(ids.size()) > max_context_) {
        throw std::invalid_argument(
            "FakeBackend: feeding " + std::to_string(ids.size()) + " ids at position " + std::to_string(position_) +
            " passes context_length " + std::to_string(max_context_));
    }
}

// Decision 4: the step number is taken when the step starts, so each *_at_step fires once.
void FakeBackend::begin_step() {
    const auto n = static_cast<std::int64_t>(next_step_++);
    if (n == hang_at_) {
        std::unique_lock lock(mutex_);
        hang_cv_.wait(lock, [this] { return hang_released_; });
    }
    if (n == throw_at_) {
        throw DeviceError("fake.throw_at_step " + std::to_string(n));
    }
    if (n == warn_at_) {
        {
            const std::lock_guard lock(mutex_);
            ++counters_.promotion_failures;
        }
        notices_.warning("promotion_failed", "fake.warn_at_step " + std::to_string(n));
    }
    {
        const std::lock_guard lock(mutex_);
        ++record_.steps;
    }
    breakdown_.step();
    breakdown_.writes(perf::Write::p, 1);
    if (step_ms_ > 0) {
        const auto t0 = breakdown_.now();
        {
            const perf::Scope s(&breakdown_, perf::Part::device_a);
            std::this_thread::sleep_for(std::chrono::milliseconds(step_ms_));
        }
        if (breakdown_.sync_segments()) {
            const double each =
                std::chrono::duration<double, std::milli>(breakdown_.now() - t0).count() / (2 * perf::kLayers + 1);
            perf::SegmentTimes& seg = breakdown_.segments();
            seg.a_ms.fill(each);
            seg.b_ms.fill(each);
            seg.h_ms = each;
        }
    }
    if (breakdown_.layer_events()) {
        // Event e of layer L at e + L / 100 ms: increasing in the order of perf::Event, one value per layer.
        for (std::size_t l = 0; l < perf::kLayers; ++l) {
            for (std::size_t e = 0; e < perf::kEvents; ++e) {
                breakdown_.segments().events[l][e] = static_cast<float>(e) + (static_cast<float>(l) / 100.0F);
            }
        }
    }
}

void FakeBackend::row(std::int64_t p, std::int32_t x, std::span<float> out) const {
    logits(salt_, eos_after_, tie_, p, x, generated_, out);
}

void FakeBackend::count_rows(std::size_t rows) {
    const std::lock_guard lock(mutex_);
    counters_.routed_picks += routed_per_row * rows;
    counters_.hot_picks += hot_per_row * rows;
}

void FakeBackend::tick() {
    const std::lock_guard lock(mutex_);
    ++record_.ticks;
    ++counters_.promotions;
    ++counters_.evictions;
}

bool FakeBackend::prefill(std::span<const std::int32_t> ids, const Progress& progress) {
    check_feed(ids);
    const std::int64_t start = position_;
    std::size_t chunks = 0;
    bool completed = true;
    for (std::size_t at = 0; at < ids.size(); at += chunk_) {
        begin_step();
        const std::size_t n = std::min(chunk_, ids.size() - at);
        position_ += static_cast<std::int64_t>(n);
        count_rows(n);
        ++chunks;
        // Only the last fed row is ever read (by sample): the inner rows are not computed.
        {
            const perf::Scope s(&breakdown_, perf::Part::dispatch);
            row(position_ - 1, ids[at + n - 1], last_row_);
        }
        has_row_ = true;
        if (progress && !progress()) {
            completed = false;
            break;
        }
    }
    if (completed) {
        tick();
    }
    const std::lock_guard lock(mutex_);
    record_.prefills.push_back({.start = start, .tokens = ids.size(), .chunks = chunks, .completed = completed});
    return completed;
}

void FakeBackend::window(std::span<const std::int32_t> ids, std::span<float> logits) {
    if (ids.size() > max_window) {
        throw std::invalid_argument("FakeBackend::window: " + std::to_string(ids.size()) + " ids, more than 16");
    }
    check_feed(ids);
    const std::size_t v = static_cast<std::size_t>(vocab);
    if (!logits.empty() && logits.size() != ids.size() * v) {
        throw std::invalid_argument(
            "FakeBackend::window: " + std::to_string(logits.size()) + " logits for " + std::to_string(ids.size()) +
            " ids");
    }
    begin_step();
    const std::int64_t start = position_;
    const perf::Scope dispatch(&breakdown_, perf::Part::dispatch);
    if (logits.empty()) {
        row(start + static_cast<std::int64_t>(ids.size()) - 1, ids.back(), last_row_);
    } else {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            row(start + static_cast<std::int64_t>(i), ids[i], logits.subspan(i * v, v));
        }
        const auto last = logits.subspan((ids.size() - 1) * v, v);
        last_row_.assign(last.begin(), last.end());
    }
    has_row_ = true;
    position_ += static_cast<std::int64_t>(ids.size());
    count_rows(ids.size());
    tick();
    const std::lock_guard lock(mutex_);
    record_.windows.push_back({.start = start, .length = ids.size(), .all_logits = !logits.empty()});
}

std::int32_t FakeBackend::sample(const Sampling& s, std::uint64_t step) {
    if (!has_row_) {
        throw std::logic_error("FakeBackend::sample: no row fed since the last reset");
    }
    const perf::Scope sampling(&breakdown_, perf::Part::sampling);
    breakdown_.readback();
    const dense::Sampling d{.temperature = s.temperature, .top_p = s.top_p, .top_k = s.top_k, .seed = s.seed};
    const std::int32_t id = dense::sample_logits(last_row_, d, static_cast<std::int64_t>(step));
    ++generated_;
    return id;
}

Counters FakeBackend::counters() const {
    const std::lock_guard lock(mutex_);
    return counters_;
}

bool FakeBackend::save_profile() {
    const std::lock_guard lock(mutex_);
    ++record_.save_calls;
    if (profile_writes_) {
        ++record_.saves;
    }
    return true;
}

FakeRecord FakeBackend::record() const {
    const std::lock_guard lock(mutex_);
    return record_;
}

void FakeBackend::release_hang() {
    {
        const std::lock_guard lock(mutex_);
        hang_released_ = true;
    }
    hang_cv_.notify_all();
}

std::unique_ptr<Backend> make_fake_backend(const Config& config, Notices& notices) {
    return std::make_unique<FakeBackend>(config, notices);
}

}  // namespace ttiom::engine
