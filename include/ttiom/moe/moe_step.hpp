// SPDX-License-Identifier: Apache-2.0

// DENSE's MoE hook (002-ENGINE/MOE): the Hot/Cold split of each layer's picks, the Hot Experts on the device, the
// Cold Experts on the CPU from their Host Cache slots, their combine, the Expert Cache's allocation, commits and swap
// ticks, and the Host Cache's fill and commits (docs/architecture.md §§ 1.5, 2, 3.4, 3.6, 4.3, 10.3).

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {

namespace moe::detail {
struct Access;  // src/moe/testing.hpp
}

// A Promotion's Result as MOE saw it (005-SSD-STREAMING/HOST-TIER/PROMOTE-FROM-RAM): ENGINE's debug diag.
struct PromotionReport {
    std::uint32_t id;
    std::uint16_t layer;
    placement::Expert expert;
    bool copy;       // a landed Host copy existed at its tick
    bool from_host;  // MOE passed that copy to the Expert Cache
    placement::Result::Status status;
    bool duplicate;  // the expert's Host slot's duplicate flag after this begin's set_hot calls; false without a slot
};

// The opt-in skip rule's keys (moe.skip.*, docs/engine.md; 005-SSD-STREAMING/OFFLINE-SKIP). off: no skip work.
enum class SkipCandidates : std::uint8_t { off, offline, cold };  // cold: every pick that is not Hot
struct SkipConfig {
    SkipCandidates candidates = SkipCandidates::off;
    std::vector<float> threshold{};  // per layer, overrides resolved; 0: off; a layer past its end: 0
    double mass_budget = 0.0;        // 0: off
    int min_keep = 2;
    bool renormalize = false;
    bool substitute = false;  // stand-ins from MoeInput::alternates
};

struct MoeOptions {
    bool reproducible = false;                         // StaticPolicy, a blocking initial load, then freeze()
    bool overlap = true;                               // false: cold waits for the device first and measures device_ms
    int decode_spin_us = 10'000;                       // host.decode_spin_us: the pool's spin after decode/score jobs
    bool host_fill = true;                             // moe.host_fill: false starts the Host Cache fill with no loads
    std::optional<placement::CardPlacement> forced{};  // instead of Policy::initial(); runs as Reproducible Mode
    perf::Breakdown* breakdown = nullptr;              // the host phases time and count into it; outlives the step
    // The Host Cache fill's end, once, on the fill thread; never once the step's destruction has begun.
    std::function<void(const HostCacheLoadReport&)> host_cache_loaded{};
    // On the Step Thread, while a layer's Cold wait waits on its demand reads, a chunk step's first stream reads, or
    // Host Cache fill reads it joined: once per poll in which more of them have landed (the step watchdog's
    // progress mark, STEP-WATCHDOG-FILL-JOINS); and in a chunk step (more rows than decode_rows), once at the end of
    // each layer's cold(), after its write_cold (STEP-WATCHDOG-GROWN-CHUNK). Never for a layer without such reads in
    // a step of at most decode_rows rows.
    std::function<void()> step_progress{};
    // On the Step Thread in begin(), after its set_hot calls: once per Result of a Promotion a tick applied (not the
    // initial loads').
    std::function<void(const PromotionReport&)> promotion_result{};
    SkipConfig skip{};
    // On the Step Thread in begin(), after HostCache::commit: the Host Cache's resident set (a debug diag; the
    // model test's view of "no displacement").
    std::function<void(const HostCache::Digest&)> host_residents{};
    // prefill.stream_slots, resolved (ENGINE): a chunk step's stream slots per Host Cache class, ≥ 2
    // (docs/architecture.md § 10.7). prepare() throws std::runtime_error when a class has fewer slots.
    int stream_slots = 2;
};

struct MoeCounters {  // counters(): since construction, ENGINE takes deltas; counters(session): since its reset
    std::uint64_t routed_picks = 0, hot_picks = 0;
    std::uint64_t host_picks = 0, offline_picks = 0;  // Cold picks found in the Host Cache, or read for the step
    // The skip rule's (OFFLINE-SKIP): router picks not computed, and stand-ins computed in their place. The tier
    // counters count only router picks that ran: hot + host + offline + skipped = routed.
    std::uint64_t skipped_picks = 0, substituted_picks = 0;
    // With a breakdown only: Σ per layer the Cold wait's stall (perf::Totals::stall_ms). A Session's share of a
    // layer's is in proportion to its rows' waiting Cold picks (Offline or joined), by rows when the layer has none.
    double stall_ms = 0;
};

// All members on the Step Thread.
class MoeStep final : public dense::MoeHook {
public:
    // All references outlive it. prepare() builds the Host Cache over the HostBudget's classes and starts its fill.
    MoeStep(
        const ModelDir&,
        const host::HostForm&,  // the Cold Experts' records and kernel
        host::ThreadPool&,
        const placement::Config&,
        placement::UsageProfile&,
        placement::TraceRecorder*,
        const ExpertCacheConfig&,
        reader::Reader&,  // the Expert Cache's Promotion reads and the Host Cache's reads
        const placement::HostBudget&,
        const HostCacheConfig&,
        MoeOptions);
    ~MoeStep() override;
    MoeStep(const MoeStep&) = delete;
    MoeStep& operator=(const MoeStep&) = delete;

    void prepare(const dense::Context&) override;
    void begin(const dense::Step&) override;
    void route(const dense::MoeInput&) override;
    void hot(const dense::MoeDeviceInput&) override;
    void cold(const dense::MoeInput&) override;
    // A Prefill Sweep's chunk of the layer's Cold sum into the L3 staging (docs/architecture.md § 10.7);
    // std::logic_error before that layer's cold().
    void cold_sum(const dense::MoeInput&) override;
    void combine(const dense::MoeDeviceInput&, ttnn::Tensor& out) override;
    void end(const dense::Step&) override;
    // Sessions are 0..31 (docs/architecture.md § 8.2); one outside throws std::out_of_range, as in begin().
    // The Session starts a new request: its next row takes the next request number; its prompt rows and
    // counters(session) are dropped, without a tick. A Session whose first row in a step is at position 0 is reset too.
    void reset(int session);
    // After a prompt's last prefill chunk (cancelled or not): one prefill tick of the Session's prompt rows.
    void end_prompt(int session);
    void load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done = {});
    ExpertCache& cache();  // after prepare(); std::logic_error before, and on the fakes
    MoeCounters counters() const;
    MoeCounters counters(int session) const;
    std::span<const placement::LayerTiming> last_step() const;  // per layer, of the last step that reached end()

private:
    struct Impl;
    explicit MoeStep(std::unique_ptr<Impl>);
    friend struct moe::detail::Access;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom
