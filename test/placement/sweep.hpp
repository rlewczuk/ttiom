// SPDX-License-Identifier: Apache-2.0

// The Placement sweep's replay (docs/PERF.md § Placement sweep): a routing trace's
// picks through make_policy() with an emulated Expert Cache. Routing does not depend
// on residency, so the picks replay exactly; only on_device is recomputed.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"

namespace ttiom::placement {
class UsageProfile;
}

namespace ttiom::placement::sweep {

struct TraceStep {  // one step: its layer records in trace order
    Phase phase;
    std::uint32_t tokens;
    double begin_ms;  // trace clock, estimated (load_trace)
    std::vector<StepRecord> layers;
};

struct Segment {  // the steps since the previous tick, then the tick (none after the last steps)
    std::vector<TraceStep> steps;
    std::optional<TickRecord> tick;
    std::vector<Result> host_results;  // the tick's Host Cache Results, in trace order
    std::vector<Result> all_results;   // with Host Results: the tick's Results of both caches in trace order
};

struct Trace {
    TraceHeader header;
    std::vector<Segment> segments;
};

// The whole trace in memory. A step begins at the previous tick's t_ns; the steps of
// a segment of several (a prompt's chunks) are placed back from its tick by their
// summed layer_ms, never before the previous tick. Throws std::runtime_error on a
// truncated trace. A tick keeps only the Expert Cache's Results (ids below kFirstPrefetchId); its segment keeps the
// Host Cache's apart.
Trace load_trace(const std::filesystem::path&);

// The emulated Expert Cache: one FIFO queue on the trace clock. A Promotion decided at
// a tick enters at that tick's time; it finishes at max(enter + latency_ms, the previous
// finish + its slot bytes in MiB x ms_per_mib), is committed (resident, its Result done)
// at the first step that begins at or after its finish, and its Result goes to the tick
// that follows that step. The initial loads enter at loads_start_ms, in load order.
struct IoModel {
    double loads_start_ms = 0;
    double latency_ms = 0;
    double ms_per_mib = 0;
};

// The emulated reader's drives and link (io.* keys; docs/PERF.md § Placement sweep): each drive one server, a read
// or part taking latency_ms + bytes / rate_bps.
struct DriveModel {
    double rate_bps;
    double latency_ms;
};
// The fit to the /v/data1 660p's queue-depth-1 rows (docs/PERF.md § Placement sweep, Drive fit).
inline constexpr const char* kDefaultDrives = "1.47:1.73";
struct ReaderModel {
    std::vector<DriveModel> drives;
    double link_bps = 6.5e9;                         // io.link_gbps: the Promotions' upload FIFO
    bool free_swaps = false;                         // io.free_swaps: Promotions read and upload nothing
    bool fill = false;                               // io.fill: the startup fill through the reader from t = 0
    std::uint64_t part_bytes = 4'194'304;            // prefetch and fill parts
    std::uint64_t promotion_part_bytes = 4'177'920;  // 60 staging units (docs/architecture.md § 10.4)
};
enum class ByteClass : std::uint8_t { demand, promotion, prefetch, fill };

struct ReadEnd {  // one read of the emulated reader (reader_emu.hpp)
    std::uint32_t ticket, tag;
    ByteClass cls;
    double submit_ms, start_ms, end_ms;  // start: its first part's; the end when none started
    std::uint64_t bytes;                 // of its completed parts
    std::uint32_t drives;                // bit d: a part ran on drive d
    bool cancelled;
};

// "RATE_GBPS:LATENCY_MS" per drive, joined by '+', each > 0; std::invalid_argument naming io.drives otherwise.
std::vector<DriveModel> parse_drives(const std::string&);

// Decode cpu_ms per (step, layer) as a + b x the layer's Cold picks, least squares over the
// trace's decode and score records with timings.
struct ColdFit {
    double a = 0, b = 0;
    std::uint64_t n = 0;
};

// recorded: residency and Results from the trace: the Results of tick R are committed
// before the first step after tick R - 1 (the oracle's rule). Valid only while the replay
// decides the trace's Promotions; it stops at the first tick that decides otherwise.
enum class CacheModel : std::uint8_t { recorded, emulated };

// With Budgets.host.classes (host.bytes), the Host Cache and MOE's route are emulated too (host_emu.hpp): emulated,
// every pick's tier and each tick's transients and Host Results come from the emulation; the Host Cache starts filled
// with the Policy's host_loads, all landed at the first step's begin (io.fill 0), their Results at tick 1. Recorded
// (a 2.1 trace), the Policy gets the trace's tiers, transients and Results, and the emulation runs alongside from
// the trace's Host Results and the replay's Decisions, its tiers and transients counted against the trace's. Without
// Host classes, or recorded on a 2.0 trace, the Host side is not emulated: every pick off the device is host, as
// before.
struct Options {
    CacheModel model = CacheModel::emulated;
    IoModel io{};
    double heat_scale = 512.0;  // the Host Cache's first heat copy: profile_heat at it (the Config overload: its own)
    bool keep_promotions = false;  // fill Metrics::decided
    bool keep_detail = false;      // fill Metrics::layer_tiers, tick_log, layer_felt and read_log
    // The time model (emulated mode with Host classes only; ignored otherwise): the emulated reader, Promotions
    // through it and the link, the startup fill (io.fill), felt wait on the replay clock and the chunk-step wait.
    // Absent: Host loads land at the next step's begin and Promotions follow `io`, as without it.
    std::optional<ReaderModel> reader{};
    ColdFit cold{};  // the felt wait's a and b
    // Not empty: the run is written there as a 2.1 trace (TraceRecorder): each layer step as the Policy observed it,
    // with the source record's timing, and each tick as the Policy got it, with its Decisions, at the source tick's
    // t_ns and session. Recorded mode replays it with the same Decisions only while every commit falls at a
    // segment's first step, as its rule assumes: emulated with `io` all zero and no `reader`.
    std::filesystem::path record{};
};

struct TickLog {  // what one tick gave the Policy and what it decided
    std::vector<ExpertRef> transients;
    Decisions decisions;
    // With Host classes, per class after the tick's apply: HostEmu::free_slots and lingering_slots.
    std::vector<std::uint32_t> free{}, lingering{};
};

struct Metrics {
    std::vector<std::uint16_t> slots;  // the Placement's, the spare included
    std::uint64_t picks = 0, hot = 0;  // routed picks, those that ran from the Expert Cache
    std::uint64_t decode_picks = 0, decode_hot = 0;
    std::uint64_t tokens = 0, decode_tokens = 0, decode_steps = 0;
    std::uint64_t promotions = 0, decode_promotions = 0;  // swaps decided (initial loads not counted)
    std::uint64_t evictions = 0, decode_evictions = 0;    // done swaps that replaced a Hot Expert
    std::vector<std::uint64_t> layer_decode_picks, layer_decode_hot;
    std::uint64_t compared = 0, mismatches = 0;  // picks whose trace on_device differs from the replay's
    std::uint64_t decode_compared = 0, decode_mismatches = 0;
    std::uint32_t ticks = 0;
    std::uint32_t diverged_tick = 0;                               // recorded: the first tick that differs; 0: none
    std::vector<std::pair<std::uint32_t, Promotion>> decided;      // (tick, Promotion), with keep_promotions
    std::vector<std::pair<std::uint32_t, std::uint32_t>> results;  // (tick, id) of swaps' Results, likewise

    // The Host side, with Host classes only (host = true). Tiers: the emulation's (emulated) or the trace's (recorded).
    bool host = false, coded_form = false;  // coded_form: Host slots hold the Coded Form (MXFP4)
    std::array<std::uint64_t, 4> tier_picks{}, decode_tier_picks{};     // by Tier; decode: decode and score rows
    std::uint64_t decode_layer_steps = 0, decode_offline_distinct = 0;  // layer steps of ticking steps
    std::uint64_t admissions = 0, host_evictions = 0;
    double decode_weight = 0, decode_device_weight = 0, decode_skipped_weight = 0;  // gate weight of decode rows
    std::uint64_t tier_compared = 0, tier_mismatches = 0;              // picks against a trace's tiers (bit 3)
    std::uint64_t transients_compared = 0, transients_mismatches = 0;  // ticks with a Host tick record, recorded
    std::vector<std::vector<Tier>> layer_tiers;                        // keep_detail: per layer record, trace order
    std::vector<TickLog> tick_log;                                     // keep_detail: per tick

    // The time model, with Options::reader (timed = true). Felt wait per step class (TraceStep.phase: prompt steps of
    // <= 32 rows, decode, score), its tokens; chunk steps (> 32 rows) apart. Replay clock = trace clock + felt wait.
    bool timed = false;
    std::array<double, 3> felt_ms{};             // by Phase
    std::array<std::uint64_t, 3> felt_tokens{};  // by Phase, steps of <= 32 rows
    double chunk_wait_ms = 0;
    std::uint64_t chunks = 0;
    std::array<std::uint64_t, 4> ssd_bytes{};  // by ByteClass, the reads' completed parts
    std::uint64_t wasted_prefetch_bytes = 0;   // Host-evicted or cancelled before any pick
    std::vector<double> layer_felt;            // keep_detail: per layer record, trace order (chunk steps: 0)
    std::vector<ReadEnd> read_log;             // keep_detail: every ended read, in the order the replay saw them
    double felt_per_token(Phase p) const {
        const auto i = static_cast<std::size_t>(p);
        return felt_tokens[i] > 0 ? felt_ms[i] / static_cast<double>(felt_tokens[i]) : 0.0;
    }
    double chunk_wait_per_chunk() const { return chunks > 0 ? chunk_wait_ms / static_cast<double>(chunks) : 0.0; }
    double ssd_per_token(ByteClass c) const {
        return tokens > 0 ? static_cast<double>(ssd_bytes[static_cast<std::size_t>(c)]) / static_cast<double>(tokens)
                          : 0.0;
    }
    double wasted_per_token() const {
        return tokens > 0 ? static_cast<double>(wasted_prefetch_bytes) / static_cast<double>(tokens) : 0.0;
    }
    // Lossless gate-mass share over decode and score rows: IQ2_XS the device picks' share of the gate weight, MXFP4
    // 1 - the skipped picks' share.
    double gate_mass_share() const {
        if (decode_weight <= 0) {
            return 0.0;
        }
        return coded_form ? 1.0 - decode_skipped_weight / decode_weight : decode_device_weight / decode_weight;
    }
    double hot_share() const { return picks > 0 ? static_cast<double>(hot) / static_cast<double>(picks) : 0.0; }
    double decode_hot_share() const {
        return decode_picks > 0 ? static_cast<double>(decode_hot) / static_cast<double>(decode_picks) : 0.0;
    }
};

// Throws std::invalid_argument when the trace's layers, experts or picks per token differ from the budgets'.
Metrics replay(const Trace&, const UsageProfile&, const Budgets&, const Config& placement, const Options& = {});
// The same through a given Policy (initial() is called on it). The Host Cache's first heat copy is MOE's:
// profile_heat at Options::heat_scale.
Metrics replay(const Trace&, const UsageProfile&, const Budgets&, Policy&, const Options& = {});

// One card's budgets at the trace's dimensions: the header's layers and experts, the first step record's picks.
Budgets budgets_of(const Trace&, std::uint64_t cache_bytes, std::vector<std::uint64_t> slot_bytes);

// docs/architecture.md § 5.1: the slot bytes per layer, 3 × 5,760 pages × 1,088 B.
std::vector<std::uint64_t> table_5_1();

// A sweep row's settings by key, each a JSON scalar (number, string or boolean): every key parse_config takes, by
// its dotted name (placement.policy, placement.profile.read_only, ...), placement.strata's without the prefix, and
// prefill.chunk_tokens, cache.reserve_mib, host.bytes, host.form, host.reserve_floor, io.drives, io.link_gbps,
// io.free_swaps and io.fill. A key it lacks has the engine's default (host.bytes: none, every Host Variant resident).
using Settings = std::map<std::string, nlohmann::json>;

// A row's reader from its io.* keys, the defaults for those it lacks.
ReaderModel reader_of(const Settings&);

// "K=V" as ttiom-eval's --set takes it, a strata key with or without "placement.strata.". V: a number when it
// parses as one in full, true or false, else a string. Throws std::invalid_argument naming the key on an unknown key
// or a value its key refuses (parse_config's checks for the placement keys).
std::pair<std::string, nlohmann::json> parse_setting(const std::string&);

// The rows of a sweep: base first, then the grid's Cartesian product (a JSON object of a
// list per key, null for none), each row base with the grid's values over it. Throws
// std::invalid_argument naming the key on an unknown key, a list that is not of scalars or a value it refuses.
std::vector<Settings> grid_rows(const Settings& base, const nlohmann::json& grid);

// A row's Placement config: the engine's defaults with the row's placement keys, checked
// by parse_config (std::invalid_argument when out of range).
Config config_of(const Settings&);

// initial()'s slot counts for a cache_bytes, with Strata's constants (slot counts do not
// depend on them).
std::vector<std::uint16_t> slot_counts(
    std::uint64_t cache_bytes, const std::vector<std::uint64_t>& slot_bytes, const UsageProfile&);

// The smallest cache_bytes whose slot counts sum to total; throws std::invalid_argument
// when no budget gives that sum.
std::uint64_t cache_bytes_for_total(
    std::uint32_t total, const std::vector<std::uint64_t>& slot_bytes, const UsageProfile&);

// MOE's sizing loop (docs/architecture.md § 4.3 item 4): initial() on the budget less the
// scan outputs (scan_bytes_per_slot per slot) of the previous pass's largest layer, until the
// largest layer stops growing. Returns the final pass's cache_bytes.
std::uint64_t settle(
    std::uint64_t budget,
    std::uint64_t scan_bytes_per_slot,
    const std::vector<std::uint64_t>& slot_bytes,
    const UsageProfile&);

ColdFit fit_cold(const Trace&);

// A --trace argument: "CATEGORY:PATH" when the text before the first ':' is not empty and has no '/'; else PATH, its
// category the file's stem.
struct TraceArg {
    std::string category;
    std::filesystem::path path;
};
TraceArg parse_trace_arg(const std::string&);

// Several replays as one: every count, sum and per-layer vector added field-wise (so a pooled per-token value is a
// ratio of pooled sums); slots and the flags from the first, diverged_tick the largest; the per-tick and per-record
// details (decided, results, layer_tiers, tick_log, layer_felt, read_log) left empty. One replay: itself.
// std::invalid_argument when empty.
Metrics pool(std::span<const Metrics>);

// A sweep's output rows per configuration from the traces' categories (in --trace order): "all" over every trace
// first, then, with two traces or more, each category in first-given order over its traces.
struct Category {
    std::string name;
    std::vector<std::size_t> traces;
};
std::vector<Category> categories(std::span<const std::string> names);

}  // namespace ttiom::placement::sweep
