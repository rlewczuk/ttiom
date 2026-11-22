// SPDX-License-Identifier: Apache-2.0

// The Placement Policy: a pure decision component that the Expert Cache carries
// out (002-ENGINE/POLICY/spec.md § Policy contract). Not thread-safe: called on
// the step thread only.

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ttiom::placement {

struct Config;
class UsageProfile;

// Prefetch ids (the fill's and the prefetches') count up from here; Promotion ids from 1 stay below it, so an id
// tells its cache, and Promotion ids do not depend on the Host budget.
inline constexpr std::uint32_t kFirstPrefetchId = 0x8000'0001;

using Expert = std::int16_t;                                        // 0..n_exp-1; -1 = none
enum class Phase : std::uint8_t { prefill, decode, score };         // StrataPolicy treats score as decode
enum class Tier : std::uint8_t { device, host, offline, skipped };  // where a pick's expert ran from (§ 10.1)

struct ExpertRef {
    std::uint16_t layer;
    Expert expert;
    bool operator==(const ExpertRef&) const = default;
};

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
    std::span<const Tier> tiers{};  // T x k; empty: device where on_device is 1, else host
};

struct LayerTiming {  // MOE's measured layer times, recorded by TraceRecorder
    float cpu_ms;
    float device_ms;
    float layer_ms;
};

struct CardBudget {  // one Expert Cache; its card index is its position in Budgets::cards
    std::uint64_t cache_bytes;
    std::vector<std::uint64_t> slot_bytes;  // per layer
};

struct HostClass {                // one Host Cache size class (docs/architecture.md § 10.3)
    std::uint64_t slot_bytes;     // its records' bytes rounded up to 4 KiB
    std::uint32_t slots;          // the reserve included
    std::uint32_t reserve_floor;  // reader lanes + CPU workers (§ 10.4)
};
struct HostBudget {
    bool copies_feed_promotions = false;     // HostForm::slots_hold_coded_form(): a Host copy uploads as it is
    std::uint64_t bytes = 0;                 // the ledger's Host Cache entry (§ 10.8)
    std::vector<HostClass> classes;          // ascending slot_bytes; empty: every Host Variant resident (v1)
    std::vector<std::uint8_t> record_class;  // per (layer, expert), layer-major: an index into classes
};
struct Drive {                 // one drive pool of the reader (§ 10.4)
    double rate_bps;           // the calibrated rate at startup
    std::uint16_t depth;       // the pool's queue depth
    std::uint32_t card_links;  // bit c: shares card c's PCIe link
};
struct Budgets {
    // The Coded Pack's expert.layers and .count, and its picks per token (k, config.inference's n_activated_experts).
    std::uint16_t layers = 0, experts = 0, picks = 0;
    std::vector<CardBudget> cards;  // one in v1
    HostBudget host{};
    std::vector<Drive> drives{};
};

struct Promotion {  // replaces: evicted when applied; -1: none
    std::uint32_t id;
    std::uint16_t layer;
    Expert expert;
    Expert replaces;
    std::uint8_t card = 0;  // index into Budgets::cards
    bool operator==(const Promotion&) const = default;
};
struct Eviction {
    std::uint16_t layer;
    Expert expert;
    std::uint8_t card = 0;
    bool operator==(const Eviction&) const = default;
};
struct Prefetch {      // a Host Cache load into a free slot of the record's class
    std::uint32_t id;  // from the Promotions' id space; answered by a Result with upload_ms 0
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

struct IoSnapshot {                            // the reader at the tick (reader::Reader::snapshot)
    std::array<std::uint64_t, 3> queued{};     // unstarted bytes: demand, Promotion, prefetch (the fill's included)
    std::span<const double> drive_rate_bps{};  // measured, per Budgets::drives entry
};

struct Tick {
    Phase phase;
    std::uint32_t tokens;
    std::span<const Result> results;  // finished Promotions and Host Cache loads
    std::span<const Hint> hints;
    std::span<const ExpertRef> transients{};  // the Host Cache's transient slots at the tick, in reuse order
    IoSnapshot io{};
};

struct Decisions {
    std::vector<Promotion> promote{};
    std::vector<Eviction> evict{};
    std::vector<Prefetch> prefetch{};     // executed by the Host Cache
    std::vector<std::uint32_t> cancel{};  // Promotion or Prefetch ids
    std::vector<ExpertRef> admit{};       // transient -> resident
    std::vector<ExpertRef> host_evict{};  // resident -> free
    std::vector<ExpertRef> release{};     // transient -> free, lingering until its slot is reused
    std::vector<ExpertRef> tail_set{};    // experts that become tail duplicates (docs/architecture.md § 10.3, Flags)
    std::vector<ExpertRef> tail_clear{};  // experts that stop being tail duplicates
};

struct CardPlacement {                 // one Expert Cache's
    std::vector<std::uint16_t> slots;  // per layer, the spare included
    std::vector<std::uint8_t> spare;   // 1: one slot of the layer is kept free for swaps
    std::vector<Promotion> loads;      // the initial Hot Experts, replaces = -1, in load order
};
struct Placement {
    std::vector<CardPlacement> cards;  // in Budgets::cards' order
    std::vector<Prefetch> host_loads;  // the Host Cache fill, in the Policy's rank (MOE sorts bands by file offset)
};

// Contract violations throw: an unknown or repeated Result id, or tick()/observe()
// before initial(), std::logic_error; a layer or expert out of range, a step whose
// picks are not tokens · picks, budgets with other than one card, or a profile whose
// layers or experts differ from the budgets', std::invalid_argument.
class Policy {
public:
    virtual ~Policy() = default;
    virtual std::string_view name() const = 0;
    // Resets all state; Promotion ids restart at 1.
    virtual Placement initial(const Budgets&, const UsageProfile&) = 0;
    virtual void observe(const LayerStep&) = 0;
    virtual Decisions tick(const Tick&) = 0;
    // Per (layer, expert), layer-major, valid until the next tick() or initial(): the Host Cache's wave reuse order.
    // Empty: the Policy has no heat of its own, and the Host Cache keeps the scaled Usage Profile.
    virtual std::span<const float> heat() const { return {}; }
};

// The policy that `placement.policy` names.
std::unique_ptr<Policy> make_policy(const Config&);

// The scaled Usage Profile: per (layer, expert), layer-major, counts · heat_scale / the layer's sum as float, 0 for
// a layer with no counts: bit for bit StrataPolicy's initial heat at that scale.
std::vector<float> profile_heat(const UsageProfile&, double heat_scale = 512.0);
// Indices layer · experts + expert, hottest first, ties to the lower index (the lower (layer, expert)).
std::vector<std::uint32_t> host_rank(std::span<const float> heat);
// The Host Cache fill of static and strata (and MOE's forced placement): per class, the first slots − reserve_floor
// (layer, expert) of host_rank(heat) that `skip` does not mark (skip: empty, or 1 per (layer, expert) to leave out),
// in rank order, with ids first_id, first_id + 1, …. Empty when budget.classes is. std::invalid_argument when heat,
// skip (if given) and budget.record_class differ in length, experts is 0, or a record's class is out of range.
std::vector<Prefetch> host_loads(
    const HostBudget& budget,
    std::span<const float> heat,
    std::span<const std::uint8_t> skip,
    std::uint16_t experts,
    std::uint32_t first_id = kFirstPrefetchId);
// The Host Cache's class capacities (docs/architecture.md § 10.2): one class per distinct slot_bytes, ascending; each
// class's count of the longest prefix of host_rank(profile_heat(profile)) whose slot bytes fit host_bytes −
// Σ_classes reserve_floor · slot_bytes, plus reserve_floor; bytes = host_bytes. slot_bytes: per (layer, expert),
// layer-major. std::invalid_argument when host_bytes is below Σ the floors, slot_bytes.size() is not the profile's
// layers · experts, or a slot size is 0 or not a multiple of 4096.
HostBudget host_classes(
    std::uint64_t host_bytes,
    std::span<const std::uint64_t> slot_bytes,
    std::uint32_t reserve_floor,
    const UsageProfile&);

}  // namespace ttiom::placement
