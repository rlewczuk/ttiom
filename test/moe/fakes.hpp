// SPDX-License-Identifier: Apache-2.0

// Fakes of MoeStep's seams (src/moe/seams.hpp) and a recording Policy, all writing one ordered event log into a
// World the test owns, plus a driver that calls the hook phases in LayerStack::run's order.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "../hostcache/host_cache_test.hpp"
#include "moe/adapters.hpp"
#include "moe/seams.hpp"
#include "moe/testing.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::test::moe {

namespace placement = ::ttiom::placement;  // not ttiom::test::placement

inline constexpr int kDecodeRows = 32;
inline constexpr int kChunk = 64;
inline constexpr int kLayers = 40;
inline constexpr int kK = 6;
inline constexpr std::size_t kDim = 5120;
inline constexpr std::uint64_t kScanPerSlot = 1000;  // the fake scan_bytes per slot
inline constexpr std::uint64_t kTablePerSlot = 300;  // the fake table_bytes per slot (one prefill table set)
inline constexpr int kPickWrites = 2;                // the writes the fake write_picks reports
inline constexpr std::uint64_t kSlotBytes = 100;     // the fake budgets' slot bytes, every layer

struct WritePicks {
    int layer, R;
    std::vector<HotPick> picks;
    int set = 0;
};
struct Enqueue {
    int layer, set, sum_R, sum_chunk;
};
struct ColdRun {
    int layer, n_rows;
    std::vector<host::ColdPick> picks;
    int spin_us;
    std::vector<std::pair<int, int>> waves;  // the WaveReads' (after, expert)
    bool downs_first = false;                // the WaveReads'
};
struct ColdWrite {
    int R, first_row, rows;
    bool zero;
};
struct ObservedStep {  // a LayerStep's copy
    std::uint32_t session;
    placement::Phase phase;
    std::uint64_t pos;
    std::uint32_t tokens;
    std::uint16_t layer;
    std::vector<placement::Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;
    std::vector<std::uint32_t> sessions;  // the per-row spans, empty for a uniform step
    std::vector<std::uint64_t> positions;
    std::vector<placement::Phase> phases;
    std::vector<placement::Tier> tiers;
};
struct ObservedTick {
    placement::Phase phase;
    std::uint32_t tokens;
    std::vector<std::uint32_t> result_ids;
    std::vector<placement::ExpertRef> transients{};
    std::array<std::uint64_t, 3> queued{};
    std::vector<double> drive_rate_bps{};
};

// What the fakes do and what they saw.
struct World {
    std::vector<std::string> log;  // "make_hot", "budgets", "initial", "write_picks 3", "commit", ...
    void add(std::string event) {  // any thread: the job's wave reads log from pool workers
        const std::lock_guard lock(log_m);
        log.push_back(std::move(event));
    }
    std::size_t count(const std::string& event) const;
    mutable std::mutex log_m;

    // Configuration.
    std::function<int(int layer, int expert)> slot = [](int, int) { return -1; };
    std::uint64_t cache_bytes = 1'000'000;
    int wait_device_ms = 0;
    int cold_run_ms = 0;            // FakeCold's wait sleeps this long
    int throw_write_picks_at = -1;  // FakeHot's write_picks throws at this layer
    int throw_observe_at = -1;      // RecordingPolicy's observe throws at this layer
    bool throw_apply = false;       // FakeCache's apply throws std::invalid_argument, after it logged "apply"
    int throw_cold_start_at = -1;   // FakeCold's start throws std::invalid_argument at this layer, before y is written
    std::function<std::chrono::steady_clock::time_point()> now = [] { return std::chrono::steady_clock::now(); };
    std::uint32_t next_result_id = 1;  // each commit() returns one Result with the next id
    bool commit_results = true;
    std::vector<std::uint32_t> failed_results;                         // ids whose Result is failed, not done
    std::map<std::uint32_t, placement::Result::Status> result_status;  // ids whose Result has this status
    // tick() returns decide(n) at its n-th call (from 1) when set, else one Promotion of id n; either way with the
    // tick's transients released when the Decisions name none of them in admit or release.
    std::function<placement::Decisions(std::size_t n)> decide{};
    std::vector<placement::Prefetch> policy_host_loads{};  // RecordingPolicy's initial() returns them
    std::vector<float> policy_heat{};                      // RecordingPolicy's heat()
    // The fake backend's drives() and io(): io_rates is what io().drive_rate_bps views.
    std::vector<placement::Drive> drives{};
    std::array<std::uint64_t, 3> io_queued{};
    std::vector<double> io_rates{};
    // FakeHost's commit() returns the front entry (then drops it), else nothing.
    std::deque<std::vector<placement::Result>> host_commit_results{};
    std::vector<placement::ExpertRef> host_transients{};  // FakeHost's transients()
    // The fake Host Cache: each expert's slot state (nullopt: no slot), its read's failed bit, its record offset.
    std::function<std::optional<HostCache::State>(int layer, int expert)> host_state = [](int, int) {
        return std::optional<HostCache::State>(HostCache::State::resident);
    };
    std::function<bool(int layer, int expert)> host_failed = [](int, int) { return false; };
    // FakeHost's landed marks, one per record (40 × 384), all set: a test may clear one and set it later, from any
    // thread.
    std::unique_ptr<std::atomic<bool>[]> landed_marks = all_landed();
    std::atomic<bool>& host_landed(int layer, int expert) {
        return landed_marks[(static_cast<std::size_t>(layer) * 384) + static_cast<std::size_t>(expert)];
    }
    static std::unique_ptr<std::atomic<bool>[]> all_landed();
    std::function<std::uint64_t(int layer, int expert)> host_offset = [](int layer, int expert) {
        return (std::uint64_t{static_cast<std::uint32_t>(layer)} * 384) + static_cast<std::uint32_t>(expert);
    };
    std::uint64_t host_size = 1;                                // FakeHost's size() of every record
    std::optional<HostCacheLoadReport> fill_done_at_start{};    // start_fill calls done with it at once
    std::optional<HostCacheLoadReport> fill_done_at_destroy{};  // FakeHost's destructor calls done with it
    // LoggingHost's start_fill starts these loads instead of MoeStep's (which it still records in host_fill).
    std::optional<std::vector<placement::Prefetch>> host_fill_loads{};
    // FakeCold's wait: on_cold_wait(layer) runs first (complete reads, advance a clock), then done = now() and
    // resident_done = resident_done(times), by default done.
    std::function<void(int layer)> on_cold_wait{};
    std::function<std::chrono::steady_clock::time_point(const host::JobTimes&)> resident_done{};
    // FakeCold's wait with waves walks the picked experts in ascending id: an expert whose landed mark is not set
    // gets on_arrival(layer, expert) first (HostRig's: complete_demands()), then its mark must be set; it logs
    // "down_done L E", then clears the mark of the wave whose after is E and submits it.
    std::function<void(int layer, int expert)> on_arrival{};
    // FakeCold runs the waves on a thread of its own from start, as the pool does while MoeStep's wait_cold polls:
    // the walk above, except that an expert whose mark is not set is waited for (not on_arrival'd), up to 5 s, then
    // wait() throws std::logic_error "…its landed mark is never set". The reads must land from another thread.
    bool cold_async_waves = false;
    // FakeCold's walk holds each wave's submit until it next finds a mark not set, or ends, and then submits the held
    // ones in descending expert id: a layer's wave reads reach MOE out of their ascending order, as two pool
    // workers' submits can.
    bool cold_waves_held = false;
    // LoggingHost's landed() returns a mark that is always set (a test's rescue of a hung poll).
    std::atomic<bool> force_landed{false};
    // LoggingHost's wave_read throws std::runtime_error for these, before the Host Cache sees it (a refused read).
    std::function<bool(int layer, int expert)> refuse_wave_read{};
    // FakeHost's lease (logs "lease L E") and demand_result.
    std::function<std::optional<HostSlot>(int layer, int expert)> host_lease = [](int, int) {
        return std::optional<HostSlot>{};
    };
    std::function<std::optional<reader::ReadResult>(const HostSlot&)> host_demand_result = [](const HostSlot&) {
        return std::optional<reader::ReadResult>{};
    };

    // Records.
    std::vector<std::uint16_t> scan_slots;
    int scan_sets = 0;      // allocate_scan's prefill table sets
    int hot_sums = 0;       // make_device_work's chunk_sets
    int cold_max_rows = 0;  // make_cold's
    std::optional<placement::CardPlacement> cache_placement;
    std::vector<WritePicks> write_picks;
    // FakeDeviceWork's Hot sums by address, as (R, chunk); FakeHot's enqueues with the Hot sum each wrote ((-1, -1):
    // another tensor).
    std::map<const ttnn::Tensor*, std::pair<int, int>> hot_sum_of;
    std::vector<Enqueue> enqueues;
    std::vector<ColdRun> cold_runs;
    std::vector<ColdWrite> cold_writes;
    std::map<int, std::vector<float>> staging;  // per R: the Cold staging's host mirror
    std::vector<placement::Decisions> applied;
    std::vector<std::vector<cache::HostCopy>> applied_copies;  // FakeCache's apply, beside applied
    std::vector<placement::Decisions> host_applied;            // LoggingHost's apply
    std::optional<placement::HostBudget> host_budget;          // make_host's
    std::vector<float> heat;                                   // set_heat's
    std::vector<placement::Prefetch> host_fill;                // start_fill's
    std::vector<std::vector<std::pair<HostSlot, placement::ExpertRef>>> end_waves_last;  // LoggingHost's end_waves
    std::vector<std::vector<HostSlot>> end_stream_slots;                                 // LoggingHost's end_stream
    // LoggingHost's stream_slot and stream_head throw std::logic_error when a class would have more stream slots
    // out than this (0: unchecked; HostRig sets its MoeOptions::stream_slots).
    int max_stream_slots = 0;
};

// FakeHost's slot of (layer, expert): data at layer · 384 + expert into one buffer, cls 0. FakeHost logs
// "pin L E" and "unpin L E"; its flags() are the pinned bit, and a second pin or an unpin of an unpinned slot is a
// std::logic_error, as in HostCache.
HostSlot fake_slot(int layer, int expert);

std::unique_ptr<ttiom::moe::Backend> make_backend(World&);

// classes[c] = {slots, floor}; record i's class = class_of(i) over 40 × 384 records; class c's slots (c + 1) · 4 KiB.
placement::HostBudget hand_budget(
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& classes,
    const std::function<std::uint8_t(std::uint32_t)>& class_of);

struct HostRig;
// The fakes, but make_host gives a LoggingHost: the real HostCache over the rig's DemandReads over its HostReads,
// logging "touch L E", "lease L E", "stream <cls>", "end_stream <n>", "demand L E", "wave_read L E", "end_waves <n>",
// host_check, host_apply to the
// World; make_reader gives a reader that logs "reader_submit L E" and submits into the rig's HostReads (not demand);
// make_cold gives the rig's cold factory's, if set.
std::unique_ptr<ttiom::moe::Backend> make_backend(World&, HostRig&);

// initial() returns `placements` in turn (the last one again once they run out) and logs "initial <cache_bytes>";
// observe() and tick() are recorded; tick() returns one Promotion per call.
class RecordingPolicy final : public placement::Policy {
public:
    std::span<const float> heat() const override { return world_.policy_heat; }
    RecordingPolicy(World& world, std::vector<placement::CardPlacement> placements) :
        world_(world), placements_(std::move(placements)) {}
    std::string_view name() const override { return "recording"; }
    placement::Placement initial(const placement::Budgets&, const placement::UsageProfile&) override;
    void observe(const placement::LayerStep&) override;
    placement::Decisions tick(const placement::Tick&) override;

    std::vector<ObservedStep> observed;
    std::vector<ObservedTick> ticks;

private:
    World& world_;
    std::vector<placement::CardPlacement> placements_;
    std::size_t next_ = 0;
};

// A Placement with `slots` per layer (40 layers unless given), no loads.
placement::CardPlacement placement_of(std::vector<std::uint16_t> slots);
placement::CardPlacement uniform(std::uint16_t slots, std::size_t layers = kLayers);

// A Usage Profile over a test-written shipped file of zeros, counting in memory (read_only).
placement::UsageProfile load_profile();
// <temp>/ttiom-moe-<pid>/, removed at exit.
const std::filesystem::path& scratch_dir();

// Expert of pick j of row r at a layer and position: distinct within a row.
using Picks = std::function<int(int layer, std::int64_t pos, int j)>;
int default_pick(int layer, std::int64_t pos, int j);
float pick_weight(int j);
// The fake Cold FFN's y value of a row: Σ weight × (expert + 1) over the row's Cold picks.
float cold_value(const std::vector<std::pair<int, float>>& picks);

// One row of a step with per-row fields (docs/architecture.md § 8.2.4).
struct Row {
    std::int32_t session;
    std::int64_t pos;
    dense::Mode mode;
};

// Calls begin, then per layer route, hot, cold, combine, then end, as LayerStack::run does (combine of layer L
// runs at the head of the next segment, after cold of L). `after_route` and `after_cold` run after
// each route and cold returns.
struct Driver {
    ttiom::MoeStep& step;
    World* world = nullptr;  // logs "begin>" and "<begin" around begin()
    Picks picks = default_pick;
    int layers = kLayers;  // run and run_rows route layers 0 .. layers − 1 only (a layer-skip chunk's)
    std::function<void(int layer)> after_route{};
    std::function<void(int layer)> after_cold{};
    std::function<void(int layer, int chunk)> after_cold_sum{};          // sweep() only
    std::function<float(int row, std::size_t col)> x{};                  // x of every layer; unset: 1.0
    std::function<float(int layer, std::int64_t pos, int j)> weights{};  // unset: pick_weight(j)
    // MoeInput's alternates: alternates_n per row, alternate a's (expert, weight); none while alternates_n is 0.
    int alternates_n = 0;
    std::function<std::pair<int, float>(int layer, std::int64_t pos, int a)> alternate{};
    void run(dense::Mode mode, std::int64_t start_pos, int rows);
    // A step with Step's per-row fields set from `rows`; row r's picks are picks(layer, rows[r].pos, j).
    void run_rows(const std::vector<Row>& rows);
    // A Prefill Sweep of `rows` prompt rows of Session 0 from start_pos in chunks of R = kChunk (the last one
    // shorter), as LayerStack::run's sweep calls the phases (docs/architecture.md § 1.5): per layer, for each chunk
    // cold_sum of the layer before, combine (segment A's head), its picks and route; then each chunk's hot; then one
    // cold with the last chunk's input. After layer 39 the last chunk's cold_sum and combine, then end. Each chunk's
    // picks, weights and x go through one buffer each, overwritten by the next chunk's, as DENSE's readback does.
    void sweep(std::int64_t start_pos, int rows);
    // The device phases of every segment at R rows, as LayerStack's open runs them before and during its captures
    // (docs/architecture.md § 6.3): per layer combine of the one before, then hot; combine of 39 last. No host phase.
    void open_segments(int R);
};

// A MoeStep over the fakes and a real HostCache (lock off, 40 × 384 records of hostcache::records) whose budget has
// two classes, even experts in class 0 and odd ones in class 1, each {slots, floor}. No fill unless
// world.host_fill_loads is set before prepare; FakeReads lanes 64; no commit Results; world.on_arrival completes the
// open demand reads. The destructor settles the open reads while the step goes, as hostcache::Fixture does.
struct HostRig {
    struct Setup {  // any budget and records (40 × 384), over any HostReads (null: the rig's FakeReads)
        placement::HostBudget budget;
        std::vector<FileRange> records;
        HostReads* reads = nullptr;
        std::function<std::unique_ptr<ttiom::moe::ColdSeam>(int max_rows)> cold{};  // unset: FakeCold
        MoeOptions options{};
    };

    World world;
    hostcache::FakeReads reads;  // outlives the step
    HostReads& inner;            // reads, or the Setup's
    ttiom::moe::DemandReads demand{inner};
    placement::HostBudget budget;
    std::vector<FileRange> records;
    std::function<std::unique_ptr<ttiom::moe::ColdSeam>(int max_rows)> cold;
    placement::UsageProfile profile = load_profile();
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;
    HostCache* cache = nullptr;  // LoggingHost's, once prepared

    explicit HostRig(
        std::pair<std::uint32_t, std::uint32_t> even = {12, 2},
        std::pair<std::uint32_t, std::uint32_t> odd = {12, 2},
        MoeOptions options = {});
    explicit HostRig(Setup);
    HostRig(const HostRig&) = delete;
    HostRig& operator=(const HostRig&) = delete;
    ~HostRig();

    void prepare(int sweep_tokens = 0);  // 0: kChunk, no Prefill Sweeps
    Driver driver();
    // Completes every open read but the fill's, in submit order; returns how many.
    std::size_t complete_demands(
        reader::ReadResult::Status status = reader::ReadResult::Status::done,
        double queue_ms = 0.5,
        double read_ms = 1.5);
    // Completes fill reads as they are submitted, until n were: done; those keep(range) holds for stay open
    // (loading). Without keep, n must be all the fill's loads: it returns once the fill has ended (wait_fill), so
    // every load is resident at the next begin. With keep, a completed load is resident at the next begin only if a
    // later load was submitted after it (e.g. the kept ones are last): commit defers a fill completion until its
    // submit has returned.
    void land_fill(std::size_t n, const std::function<bool(const FileRange&)>& keep = {});
    std::size_t submits(reader::ByteClass) const;
    std::string named(std::uint64_t offset) const;  // "L E" of the first record at offset
};

}  // namespace ttiom::test::moe
