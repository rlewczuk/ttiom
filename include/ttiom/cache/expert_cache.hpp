// SPDX-License-Identifier: Apache-2.0

// The Expert Cache (002-ENGINE/CACHE): the device slots of the Hot Experts, the residency
// map, and the Promotion pipeline that streams Coded Form pages from the Coded Pack into
// the slots in the background. It carries out the Placement Policy's decisions and makes
// none of its own. Members are called from the step thread; only CACHE's thread works in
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
#include "ttiom/placement/policy.hpp"

namespace ttiom {

// The cache.* keys and CACHE's reader.* keys (ENGINE parses them). Sizes are in bytes, so
// that tests can go below the keys' KiB.
struct ExpertCacheConfig {
    std::optional<std::uint64_t> budget_mib;  // cache.budget_mib; nullopt: "auto"; 0: no slots
    std::uint64_t reserve_mib = 600;          // cache.reserve_mib, kept free under "auto"
    // reader.part_kib × 1024: a Promotion part, floored to whole 69,632-byte units (pages and
    // 4 KiB blocks); each of the 4 staging buffers holds one.
    std::uint64_t part_bytes = std::uint64_t{4} << 20;
    bool verify_checksums = false;                     // cache.verify_checksums
    std::size_t write_bytes = std::size_t{256} << 10;  // cache.write_kib × 1024: the most one write call carries
    std::vector<int> cpus{};                           // reader.cpus: CACHE's thread; empty: not pinned
    // Called on the step thread, inside commit() or wait_initial_load(); ENGINE connects its Notices.
    // Codes: promotion_failed (layer, expert, cause), reader_cpus_ignored (CACHE's thread not pinned as asked).
    std::function<void(std::string_view code, std::string_view message)> warn{};
    // Called on CACHE's I/O thread; must not block. true before a job's first write call (Promotions and initial
    // loads alike), then one false once it ends, after ready for a done job: ENGINE's reader shared-link signal.
    std::function<void(bool uploading)> upload{};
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
    std::uint64_t from_host = 0;  // done Promotions uploaded from a HostCopy (read_ms 0)
    double read_ms = 0, upload_ms = 0, total_ms = 0;  // sums over the done Promotions; total: apply to ready
};

struct SlotTensors {
    // DRAM interleaved, [1, count, P, 272], UINT32, ROW_MAJOR, one 1,088-byte page per row.
    // Default-constructed with count 0 or in a cache without a device: then no member may be
    // called, not even is_allocated().
    ttnn::Tensor gate, up, down;
    std::uint16_t count = 0;  // the layer's slots, the spare included
};

class ExpertCache {
public:
    // Slot bytes per layer (one expert's gate, up and down pages) and the cache bytes:
    // cache.budget_mib, or under "auto" the device's free DRAM minus cache.reserve_mib.
    // Called after every other device buffer is allocated.
    static placement::CardBudget budgets(ttnn::MeshDevice&, const CodedPack&, const ExpertCacheConfig&);
    // The slot bytes alone, from the pack.
    static std::vector<std::uint64_t> slot_bytes(const CodedPack&);
    // The host bytes of CACHE's Promotion staging: 4 buffers of one Promotion part, cache.part_bytes floored to
    // whole 69,632 B units (at least one). The memory ledger's Promotion staging entry (§ 10.8).
    static std::uint64_t staging_bytes(const ExpertCacheConfig&);

    // Allocates placement.slots[l] slots per layer and matrix for the Coded Pack's pages
    // (docs/architecture.md § 5.2, § 5.3 From the Coded Pack), then starts CACHE's thread;
    // writes go through CQ1. Throws std::runtime_error when the experts of a (layer, matrix)
    // differ in page count or size, or the slots do not fit. Keep the device, the pack and
    // the reader (of the pack's file 0) alive while it lives.
    ExpertCache(
        ttnn::MeshDevice&,
        const CodedPack&,
        const placement::CardPlacement&,
        const ExpertCacheConfig&,
        cache::ExpertReader& reader);
    // Without a device: the slots exist only in the residency map, and every device call
    // goes to writer. Both outlive the cache.
    ExpertCache(
        const CodedPack&,
        const placement::CardPlacement&,
        const ExpertCacheConfig&,
        cache::SlotWriter& writer,
        cache::ExpertReader& reader);
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    // Cancels everything, joins CACHE's thread, runs start_initial_load's done if it has not run
    // yet, then finishes CQ1 before the slots are freed.
    ~ExpertCache();

    // Queues Placement::loads in their order, but for loads cancelled (or frozen) before it, and
    // returns at once. done runs once, on CACHE's thread (or on the step thread when the last
    // load is cancelled there, or at once with no loads, or in the destructor, which counts the
    // loads it cancels as failed and returns after done has), when every load has finished,
    // failed or been cancelled; it counts the loads cancelled before this call as failed. done
    // must not throw: it runs on CACHE's thread or in a destructor.
    void start_initial_load(std::function<void(const InitialLoadReport&)> done = {});
    // Blocks until every load has finished and done has returned, then commits like commit():
    // the loads, and anything else finished or applied by then. Their Results come with the next
    // commit(). For Reproducible Mode, before the first request. Throws std::logic_error while
    // writes are paused (it would never return) or before start_initial_load().
    void wait_initial_load();

    // The write gate: closed, CACHE's thread starts no tt-metal call; pause_writes() returns
    // once every call in progress has returned. Open at construction.
    void pause_writes();
    void resume_writes();

    // Cancels everything queued or in flight; every later decision is rejected.
    void freeze();
    // Queues Promotions, Evictions and cancellations; prefetches are ignored. Never blocks on I/O.
    // A Promotion with a copy is written from its bytes, not read from the pack.
    // Throws std::invalid_argument, before any change, for a layer or expert out of range, a
    // Promotion id that repeats or is still without a Result, or a copy whose id is no Promotion of
    // these Decisions, repeats, or whose size is not the expert's Coded Pack region's.
    void apply(const placement::Decisions&, std::span<const cache::HostCopy> copies = {});
    // Between steps only: finished Promotions become Hot and evict their replaces, Evictions
    // apply. Returns every Result since the previous commit, rejections included.
    std::vector<placement::Result> commit();

    int slot(int layer, int expert) const;  // -1: Cold
    std::span<const int> residency(int layer) const;
    const SlotTensors& slots(int layer) const;
    ExpertCacheStats stats() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
