// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "ttiom/perf/breakdown.hpp"

// The seam between the request loop and the model (002-ENGINE/ENGINE spec § Seam). REQUESTS drives a Backend,
// DEVICE implements it on the accelerator, FakeBackend (fake_backend.hpp) without one.
namespace ttiom::engine {

class Config;
class Codec;

struct ModelInfo {
    std::int32_t vocab, bos, eos;
    std::int64_t max_context;
    double kv_mib;
    std::uint32_t cache_slots;
};

struct Sampling {
    float temperature = 1.0f, top_p = 1.0f;
    std::int32_t top_k = 0;
    std::uint64_t seed = 0;
};

struct Counters {  // totals since construction
    std::uint64_t routed_picks, hot_picks, promotions, promotion_failures, evictions;
};

// Called at every chunk or window boundary; false cancels.
using Progress = std::function<bool()>;

struct Notices {  // the engine implements it; thread-safe; backends call it from any thread
    virtual ~Notices() = default;
    virtual void warning(std::string_view code, std::string_view message) = 0;
    virtual void cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) = 0;
    virtual void diag(const nlohmann::json& fields) = 0;  // a `diag` event with these fields, at any log.level
};

class DeviceError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Called from the Step Thread only. Any method may throw (DeviceError or other).
class Backend {
public:
    virtual ~Backend() = default;
    virtual ModelInfo info() const = 0;
    virtual const Codec& codec() const = 0;
    // Once; Notices::cache_loaded exactly once, before returning if `wait`.
    virtual void load_initial_experts(bool wait) = 0;
    virtual void reset() = 0;  // KV and position to 0
    // prefill and window feed at the current position and advance it: ids non-empty and
    // position + size <= max_context, else std::invalid_argument.
    // Chunks of prefill.chunk_tokens, Progress after each; false at once when it returns false, else one prompt
    // tick and true. FakeBackend makes no prompt tick on a cancel; DeviceBackend ends the prompt either way, so the
    // cancelled rows never count towards the next request's tick (DEVICE plan decision 2).
    virtual bool prefill(std::span<const std::int32_t> ids, const Progress&) = 0;
    // 1-16 ids, one tick at its end. `logits` empty (only the last row is kept, for sample) or exactly
    // ids.size() × vocab fp32, row-major.
    virtual void window(std::span<const std::int32_t> ids, std::span<float> logits) = 0;
    // From the last fed row; `step` is the completion index (0 first). Temperature 0: argmax, ties to the lower id.
    virtual std::int32_t sample(const Sampling&, std::uint64_t step) = 0;
    virtual Counters counters() const = 0;
    virtual bool save_profile() = 0;  // UsageProfile::save()'s result; also flushes the trace
    // Totals since construction (as counters()); the engine takes deltas around each phase. perf.breakdown false:
    // every ms 0, the counts still counted.
    virtual perf::Totals breakdown() const { return {}; }
    // The per-step segment records since the last call; perf.sync_segments only, else none.
    virtual std::vector<perf::SegmentTimes> take_segments() { return {}; }
};

std::unique_ptr<Backend> make_fake_backend(const Config&, Notices&);
std::unique_ptr<Backend> make_device_backend(const Config&, Notices&);  // throws on a startup failure

}  // namespace ttiom::engine
