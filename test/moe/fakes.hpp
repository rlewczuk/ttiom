// SPDX-License-Identifier: Apache-2.0

// Fakes of MoeStep's seams (src/moe/seams.hpp) and a recording Policy, all writing one ordered event log into a
// World the test owns, plus a driver that calls the hook phases in LayerStack::run's order.

#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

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
inline constexpr int kPickWrites = 2;                // the writes the fake write_picks reports
inline constexpr std::uint64_t kSlotBytes = 100;     // the fake budgets' slot bytes, every layer

struct WritePicks {
    int layer, R;
    std::vector<HotPick> picks;
};
struct ColdRun {
    int layer, n_rows;
    std::vector<host::ColdPick> picks;
    int spin_us;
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
};
struct ObservedTick {
    placement::Phase phase;
    std::uint32_t tokens;
    std::vector<std::uint32_t> result_ids;
};

// What the fakes do and what they saw.
struct World {
    std::vector<std::string> log;  // "make_hot", "budgets", "initial", "write_picks 3", "commit", ...
    void add(std::string event) { log.push_back(std::move(event)); }
    std::size_t count(const std::string& event) const;

    // Configuration.
    std::function<int(int layer, int expert)> slot = [](int, int) { return -1; };
    std::uint64_t cache_bytes = 1'000'000;
    int wait_device_ms = 0;
    int cold_run_ms = 0;            // FakeCold's wait sleeps this long
    int throw_write_picks_at = -1;  // FakeHot's write_picks throws at this layer
    int throw_observe_at = -1;      // RecordingPolicy's observe throws at this layer
    std::function<std::chrono::steady_clock::time_point()> now = [] { return std::chrono::steady_clock::now(); };
    std::uint32_t next_result_id = 1;  // each commit() returns one Result with the next id
    bool commit_results = true;
    std::vector<std::uint32_t> failed_results;  // ids whose Result is failed, not done
    // tick() returns decide(n) at its n-th call (from 1) when set, else one Promotion of id n.
    std::function<placement::Decisions(std::size_t n)> decide{};
    // The fake Host Cache: each expert's slot state (nullopt: no slot), its read's failed bit, its record offset.
    std::function<std::optional<HostCache::State>(int layer, int expert)> host_state = [](int, int) {
        return std::optional<HostCache::State>(HostCache::State::resident);
    };
    std::function<bool(int layer, int expert)> host_failed = [](int, int) { return false; };
    std::function<std::uint64_t(int layer, int expert)> host_offset = [](int layer, int expert) {
        return (std::uint64_t{static_cast<std::uint32_t>(layer)} * 384) + static_cast<std::uint32_t>(expert);
    };
    std::optional<HostCacheLoadReport> fill_done_at_start{};    // start_fill calls done with it at once
    std::optional<HostCacheLoadReport> fill_done_at_destroy{};  // FakeHost's destructor calls done with it

    // Records.
    std::vector<std::uint16_t> scan_slots;
    std::optional<placement::Placement> cache_placement;
    std::vector<WritePicks> write_picks;
    std::vector<ColdRun> cold_runs;
    std::vector<ColdWrite> cold_writes;
    std::map<int, std::vector<float>> staging;  // per R: the Cold staging's host mirror
    std::vector<placement::Decisions> applied;
    std::optional<placement::HostBudget> host_budget;  // make_host's
    std::vector<float> heat;                           // set_heat's
    std::vector<placement::Prefetch> host_fill;        // start_fill's
};

// FakeHost's slot of (layer, expert): data at layer · 384 + expert into one buffer, cls 0.
HostSlot fake_slot(int layer, int expert);

std::unique_ptr<ttiom::moe::Backend> make_backend(World&);

// initial() returns `placements` in turn (the last one again once they run out) and logs "initial <cache_bytes>";
// observe() and tick() are recorded; tick() returns one Promotion per call.
class RecordingPolicy final : public placement::Policy {
public:
    RecordingPolicy(World& world, std::vector<placement::Placement> placements) :
        world_(world), placements_(std::move(placements)) {}
    std::string_view name() const override { return "recording"; }
    placement::Placement initial(const placement::Budgets&, const placement::UsageProfile&) override;
    void observe(const placement::LayerStep&) override;
    placement::Decisions tick(const placement::Tick&) override;

    std::vector<ObservedStep> observed;
    std::vector<ObservedTick> ticks;

private:
    World& world_;
    std::vector<placement::Placement> placements_;
    std::size_t next_ = 0;
};

// A Placement with `slots` per layer (40 layers unless given), no loads.
placement::Placement placement_of(std::vector<std::uint16_t> slots);
placement::Placement uniform(std::uint16_t slots, std::size_t layers = kLayers);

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
    std::function<void(int layer)> after_route{};
    std::function<void(int layer)> after_cold{};
    void run(dense::Mode mode, std::int64_t start_pos, int rows);
    // A step with Step's per-row fields set from `rows`; row r's picks are picks(layer, rows[r].pos, j).
    void run_rows(const std::vector<Row>& rows);
    // The device phases of every segment at R rows, as LayerStack's open runs them before and during its captures
    // (docs/architecture.md § 6.3): per layer combine of the one before, then hot; combine of 39 last. No host phase.
    void open_segments(int R);
};

}  // namespace ttiom::test::moe
