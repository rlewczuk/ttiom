// SPDX-License-Identifier: Apache-2.0

// The Expert Cache (002-ENGINE/CACHE): the device slots of the Hot Experts, the residency
// map, and the Promotion pipeline that streams Device Variants from the Device Pack into
// the slots in the background. It carries out the Placement Policy's decisions and makes
// none of its own. Members are called from the step thread; only its I/O threads work in
// the background.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/slot_writer.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom {

namespace cache::detail {
struct ExpertTable;
}  // namespace cache::detail

// The form of the experts in the slots (docs/architecture.md § 5.2): Native Form, the Device
// Pack's Device Variants, or Coded Form, the Coded Pack's pages.
enum class ExpertForm : std::uint8_t { native, coded };

// The cache.* keys (ENGINE parses them). Sizes are in bytes, so that tests can go below
// the keys' MiB and KiB.
struct ExpertCacheConfig {
    std::optional<std::uint64_t> budget_mib;           // cache.budget_mib; nullopt: "auto"; 0: no slots
    std::uint64_t reserve_mib = 600;                   // cache.reserve_mib, kept free under "auto"
    std::size_t staging_bytes = std::size_t{1} << 20;  // cache.staging_mib × 2^20
    bool direct_io = true;                             // cache.direct_io
    std::uint32_t staging_buffers = 4;                 // cache.staging_buffers, per I/O lane
    std::uint32_t io_threads = 1;                      // cache.io_threads: lanes of one reader and one writer
    bool verify_checksums = false;                     // cache.verify_checksums
    std::size_t write_bytes = std::size_t{256} << 10;  // cache.write_kib × 1024: the most one write call carries
    std::vector<int> io_cpus{1};                       // cache.io_cpus; empty: the I/O threads are not pinned
    ExpertForm form = ExpertForm::native;              // cache.expert_form; moe::make_backend picks the pack by it
    // Called on the step thread, inside commit() or wait_initial_load(); ENGINE connects its Notices.
    // Codes: promotion_failed (layer, expert, cause), io_cpus_ignored (an I/O thread not pinned as asked).
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

struct InitialLoadReport {
    double ms;              // from start_initial_load() to the end of the last load
    std::uint32_t experts;  // loads done
    std::uint32_t failed;   // loads failed or cancelled
};

// Totals of the Results returned so far; they feed ENGINE's Counters.
struct ExpertCacheStats {
    std::uint64_t done = 0, failed = 0, cancelled = 0;
    std::uint64_t rejected = 0;   // cancelled Results of rejected decisions, not counted in cancelled
    std::uint64_t evictions = 0;  // experts that left the map (standalone Evictions and replaces)
    std::uint64_t bytes = 0;      // of the done Promotions
    double read_ms = 0, upload_ms = 0, total_ms = 0;  // sums over the done Promotions; total: apply to ready
};

struct SlotTensors {
    // DRAM interleaved. Native Form: [1, count, R, C], TILE, in formats. Coded Form: [1, count,
    // P, 272], UINT32, ROW_MAJOR, one 1,088-byte page per row. Default-constructed with count 0
    // or in a cache without a device: then no member may be called, not even is_allocated().
    ttnn::Tensor gate, up, down;
    std::optional<std::array<TensixFormat, 3>> formats;  // gate, up, down; Native Form only, else nullopt
    std::uint16_t count = 0;                             // the layer's slots, the spare included
    ExpertForm form = ExpertForm::native;
};

class ExpertCache {
public:
    // Slot bytes per layer (one expert's gate, up and down pages) and the cache bytes:
    // cache.budget_mib, or under "auto" the device's free DRAM minus cache.reserve_mib.
    // Called after every other device buffer is allocated.
    static placement::Budgets budgets(ttnn::MeshDevice&, const DevicePack&, const ExpertCacheConfig&);
    static placement::Budgets budgets(ttnn::MeshDevice&, const CodedPack&, const ExpertCacheConfig&);
    // The slot bytes alone, from the pack.
    static std::vector<std::uint64_t> slot_bytes(const DevicePack&);
    static std::vector<std::uint64_t> slot_bytes(const CodedPack&);

    // Allocates placement.slots[l] slots per layer and matrix, then starts the I/O threads;
    // writes go through CQ1. Throws std::runtime_error when a (layer, matrix) mixes formats
    // or shapes, or the slots do not fit. Keep the device and the pack alive while it lives.
    // A null reader reads the pack's file; another one (a benchmark's) outlives the cache.
    ExpertCache(
        ttnn::MeshDevice&,
        const DevicePack&,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::ExpertReader* reader = nullptr);
    // Without a device: the slots exist only in the residency map, and every device call
    // goes to writer. A null reader reads the pack's file. Both outlive the cache.
    ExpertCache(
        const DevicePack&,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::SlotWriter& writer,
        cache::ExpertReader* reader = nullptr);
    // The same in Coded Form: the slots hold the Coded Pack's pages (docs/architecture.md § 5.2,
    // § 5.3 From the Coded Pack), and slots() gives Coded Form SlotTensors.
    ExpertCache(
        ttnn::MeshDevice&,
        const CodedPack&,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::ExpertReader* reader = nullptr);
    ExpertCache(
        const CodedPack&,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::SlotWriter& writer,
        cache::ExpertReader* reader = nullptr);
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    // Cancels everything, joins the I/O threads, runs start_initial_load's done if it has not run
    // yet, then finishes CQ1 before the slots are freed.
    ~ExpertCache();

    // Queues Placement::loads in their order, but for loads cancelled (or frozen) before it, and
    // returns at once. done runs once, on an I/O thread (or on the step thread when the last
    // load is cancelled there, or at once with no loads, or in the destructor, which counts the
    // loads it cancels as failed and returns after done has), when every load has finished,
    // failed or been cancelled; it counts the loads cancelled before this call as failed. done
    // must not throw: it runs on an I/O thread or in a destructor.
    void start_initial_load(std::function<void(const InitialLoadReport&)> done = {});
    // Blocks until every load has finished and done has returned, then commits like commit():
    // the loads, and anything else finished or applied by then. Their Results come with the next
    // commit(). For Reproducible Mode, before the first request. Throws std::logic_error while
    // writes are paused (it would never return) or before start_initial_load().
    void wait_initial_load();

    // The write gate: closed, the I/O threads start no tt-metal call; pause_writes() returns
    // once every call in progress has returned. Open at construction.
    void pause_writes();
    void resume_writes();

    // Cancels everything queued or in flight; every later decision is rejected.
    void freeze();
    // Queues Promotions, Evictions and cancellations; prefetches are ignored. Never blocks on I/O.
    // Throws std::invalid_argument, before any change, for a layer or expert out of range or a
    // Promotion id that repeats or is still without a Result.
    void apply(const placement::Decisions&);
    // Between steps only: finished Promotions become Hot and evict their replaces, Evictions
    // apply. Returns every Result since the previous commit, rejections included.
    std::vector<placement::Result> commit();

    int slot(int layer, int expert) const;  // -1: Cold
    std::span<const int> residency(int layer) const;
    const SlotTensors& slots(int layer) const;
    ExpertCacheStats stats() const;

private:
    ExpertCache(
        ttnn::MeshDevice&,
        cache::detail::ExpertTable,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::ExpertReader* reader);
    ExpertCache(
        cache::detail::ExpertTable,
        const placement::Placement&,
        const ExpertCacheConfig&,
        cache::SlotWriter& writer,
        cache::ExpertReader* reader);
    static placement::Budgets budgets(
        ttnn::MeshDevice&, std::vector<std::uint64_t> slot_bytes, const ExpertCacheConfig&);

    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
