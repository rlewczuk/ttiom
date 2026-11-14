// SPDX-License-Identifier: Apache-2.0

// The Placement Policy: a pure decision component that the Expert Cache carries
// out (002-ENGINE/POLICY/spec.md § Policy contract). Not thread-safe: called on
// the step thread only.

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ttiom::placement {

inline constexpr std::uint16_t kLayers = 40;    // Backbone layers
inline constexpr std::uint16_t kExperts = 384;  // Routed Experts per layer
inline constexpr std::uint16_t kPicks = 6;      // picks per token, k

struct Config;
class UsageProfile;

using Expert = std::int16_t;                                 // 0..n_exp-1; -1 = none
enum class Phase : std::uint8_t { prefill, decode, score };  // StrataPolicy treats score as decode

// The scalars are row 0's. The per-row spans are set together (T entries each) or all empty; empty means every
// row has `session` and `phase` and sits at pos + i (a uniform step, docs/architecture.md § 8.2.6).
struct LayerStep {          // MOE -> observe(): one per step and layer, after routing
    std::uint32_t session;  // request sequence number
    Phase phase;
    std::uint64_t pos;     // position of the step's first token
    std::uint32_t tokens;  // T: 1 per decode step, <= 16 per score window, chunk length in prefill
    std::uint16_t layer;
    std::span<const Expert> experts;            // T x k picks, in router order
    std::span<const float> weights;             // T x k gate weights as applied
    std::span<const std::uint8_t> on_device;    // T x k: 1 = ran from the Expert Cache, 0 = ran on the CPU
    std::span<const std::uint32_t> sessions{};  // per row: request sequence numbers
    std::span<const std::uint64_t> positions{};
    std::span<const Phase> phases{};
};

struct LayerTiming {  // MOE's measured layer times, recorded by TraceRecorder
    float cpu_ms;
    float device_ms;
    float layer_ms;
};

struct Budgets {  // per layer; fixed per run in v1
    std::uint64_t cache_bytes;
    std::vector<std::uint64_t> slot_bytes;
};

struct Promotion {  // replaces: evicted when applied; -1: none
    std::uint32_t id;
    std::uint16_t layer;
    Expert expert;
    Expert replaces;
    bool operator==(const Promotion&) const = default;
};
struct Eviction {
    std::uint16_t layer;
    Expert expert;
    bool operator==(const Eviction&) const = default;
};
struct Prefetch {
    std::uint16_t layer;
    Expert expert;
    bool operator==(const Prefetch&) const = default;
};
struct Hint {
    std::uint16_t layer;
    Expert expert;
    float confidence;
    std::uint8_t origin;
    std::uint64_t use_pos;
};

struct Result {  // a finished Promotion with its measured transfer costs
    std::uint32_t id;
    enum class Status : std::uint8_t { done, failed, cancelled } status;
    std::uint64_t bytes;
    float queue_ms, read_ms, upload_ms;
};

struct Tick {
    Phase phase;
    std::uint32_t tokens;
    std::span<const Result> results;
    std::span<const Hint> hints;
};

struct Decisions {
    std::vector<Promotion> promote;
    std::vector<Eviction> evict;
    std::vector<Prefetch> prefetch;
    std::vector<std::uint32_t> cancel;
};

struct Placement {
    std::vector<std::uint16_t> slots;  // per layer, the spare included
    std::vector<std::uint8_t> spare;   // 1: one slot of the layer is kept free for swaps
    std::vector<Promotion> loads;      // the initial Hot Experts, replaces = -1, in load order
};

// Contract violations throw: an unknown or repeated Result id, or tick()/observe()
// before initial(), std::logic_error; a layer or expert out of range, or budgets
// whose layer count differs from the profile's, std::invalid_argument.
class Policy {
public:
    virtual ~Policy() = default;
    virtual std::string_view name() const = 0;
    // Resets all state; Promotion ids restart at 1.
    virtual Placement initial(const Budgets&, const UsageProfile&) = 0;
    virtual void observe(const LayerStep&) = 0;
    virtual Decisions tick(const Tick&) = 0;
};

// The policy that `placement.policy` names.
std::unique_ptr<Policy> make_policy(const Config&);

}  // namespace ttiom::placement
