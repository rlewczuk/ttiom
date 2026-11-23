// SPDX-License-Identifier: Apache-2.0

// The Host Cache (docs/architecture.md § 10.3): one locked region of fixed slots in size classes, the map
// (layer, expert) -> slot, the slot states and flags, the reserve and its reuse order, demand reads and joins, and
// the Policy's Host Cache decisions at the tick, and the background fill (HOST-FILL). It carries out decisions and
// makes none of its own. Every member but landed(), the reads' completions and the fill thread runs on the Step
// Thread.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/io.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {

struct HostCacheConfig {
    std::uint16_t layers = 0, experts = 0;  // Budgets: records, record_class and the heat copy are layers × experts
    bool lock = true;                       // memory.lock_host_variants: mlock2 the region
    std::vector<int> fill_cpus{};           // the fill thread's CPUs (the caller passes reader.cpus); empty: unpinned
    // On the Step Thread, inside commit(), apply() or start_fill(); codes: host_load_failed ("layer L expert E:
    // failed|cancelled", or "…: failed (<the Reader's refusal>)" from apply, or from commit for a fill load),
    // fill_cpus_ignored (the fill thread could not be pinned to fill_cpus; it runs unpinned).
    std::function<void(std::string_view code, std::string_view message)> warn{};
};

struct HostCacheLoadReport {  // the fill's end, event host_cache_loaded
    double ms;                // from start_fill to the call of done
    std::uint32_t experts;    // assigned loads done
    std::uint32_t failed;     // assigned loads failed or cancelled
    std::uint64_t bytes;      // of the done ones, whoever submitted them
};

struct HostSlot {  // data = the class's base + index · slot_bytes
    std::uint8_t cls;
    std::uint32_t index;
    std::byte* data;
    bool operator==(const HostSlot&) const = default;
};

// The reads the Host Cache submits: reader::Reader's, or a test's fake that completes them by hand.
class HostReads {
public:
    virtual ~HostReads() = default;
    virtual reader::Ticket submit(reader::ReadRequest) = 0;
    virtual void raise(reader::Ticket, reader::Priority) = 0;
    virtual bool cancel(reader::Ticket) = 0;
    virtual int lanes(reader::Pack) const = 0;
};

class HostCache {
public:
    enum class State : std::uint8_t { free, loading, transient, resident };
    enum Flag : std::uint8_t { duplicate = 1, tail = 2, pinned = 4 };

    // records: each (layer, expert)'s range in the Host Form's pack, layer-major (HostForm::locate), copied. Maps
    // the region, locks it with cfg.lock and faults in the reserve slots ([0, reserve_floor) of each class).
    // std::invalid_argument: empty classes, lengths other than layers × experts, a slot_bytes not a positive 4 KiB
    // multiple, classes not ascending, a floor above its class, a record class out of range, a record the Reader
    // would refuse (its file no reader::Pack, its offset not a 4 KiB multiple, empty) or larger than its slot,
    // records of more than one file. std::runtime_error
    // ("host_cache: …", with the region's bytes and the RLIMIT_MEMLOCK soft limit) when mmap, mlock2 or the
    // populate fails.
    HostCache(
        const placement::HostBudget&, std::span<const FileRange> records, reader::Reader&, const HostCacheConfig&);
    // The same over any HostReads, which outlives the cache.
    HostCache(const placement::HostBudget&, std::span<const FileRange> records, HostReads&, const HostCacheConfig&);
    HostCache(const HostCache&) = delete;
    HostCache& operator=(const HostCache&) = delete;
    // Cancels the demand, prefetch and fill reads it submitted, waits until each one's done has run (and the fill's
    // done, if it has not run, with the unfinished loads counted failed), unmaps. The caller's wave reads must have
    // completed.
    ~HostCache();

    // Step Thread only. A layer or expert out of range is std::invalid_argument; so is a slot of no class.
    std::optional<HostSlot> find(int layer, int expert) const;  // resident, transient, lingering or loading
    State state(const HostSlot&) const;
    std::uint8_t flags(const HostSlot&) const;  // its expert's duplicate and tail bits, and its pinned bit
    bool failed(const HostSlot&) const;         // its last read ended failed or cancelled (after the layer's wait)
    // A lingering transient the split found: a transient of this step again, out of the lingering FIFO, bytes and
    // mark unchanged. std::logic_error for any other slot.
    void touch(const HostSlot&);
    // A reserve slot of the expert's class in reuse order: mapped, transient, its mark cleared, its read not yet
    // submitted; nullopt: none left. std::logic_error if find(layer, expert) returns a slot.
    std::optional<HostSlot> lease(int layer, int expert);
    // A chunk step's stream slot of class cls (docs/architecture.md § 10.7): the slot lease would take, its map entry
    // dropped, in state transient but unmapped and in no list, so nothing else leases, reuses or lists it; its mark
    // cleared, no read submitted (wave_read serves its reads). Counts as a lease for start_fill. nullopt: none left.
    // std::invalid_argument for a class out of range.
    std::optional<HostSlot> stream_slot(std::uint8_t cls);
    // A chunk step's chain head (§ 10.7's fallback when stream_slot gives none): a touched lingering transient, not
    // pinned, becomes a stream slot: its map entry dropped, out of the transient list, bytes and mark unchanged, so
    // its own expert is still computed from it and end_stream frees it. std::logic_error for any other slot.
    void stream_head(const HostSlot&);
    // After the layer's wait: each stream slot back to free, unmapped, at the back of its class's freed FIFO in the
    // span's order. Validated first: std::logic_error for a slot not taken by stream_slot or stream_head or named
    // twice.
    void end_stream(std::span<const HostSlot> slots);
    // A leased slot: submits its read at demand priority; a loading slot: raises its read (a join). Else
    // std::logic_error.
    void demand(const HostSlot&);
    // A later wave's read of (layer, expert) into the slot at demand priority, for the job to submit: clears the
    // slot's mark; the read's done sets it and the failed bit. No state change. std::invalid_argument for an
    // expert of another class than the slot's.
    reader::ReadRequest wave_read(const HostSlot&, int layer, int expert) const;
    // After every layer's wait, also with no waves: each slot's entry moves from its first-wave expert to its last
    // one (a transient), then every transient is computed (reusable by later leases, coldest first). Validated
    // before any remap: std::invalid_argument for an expert of another class, std::logic_error for a slot not
    // transient, a slot or expert named twice, an expert mapped to a slot not in last.
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>> last);
    void set_hot(int layer, int expert, bool hot);  // the duplicate flag
    struct Digest {
        std::uint32_t count = 0;  // resident slots
        std::uint64_t hash = 0;   // of every resident (layer, expert, class, index), in slot order; no bytes
        bool operator==(const Digest&) const = default;
    };
    Digest resident_digest() const;
    // Landed loads become resident, failed or cancelled ones free, each with its Result; a failed demand or wave
    // read's slot is unmapped and freed, with a warning and no Result. Returns these and the rejected prefetches
    // since the last commit.
    std::vector<placement::Result> commit();
    // Every transient slot's expert, coldest first by the heat copy, ties to the lower (layer, expert); valid
    // until the next non-const call.
    std::span<const placement::ExpertRef> transients() const;
    void check(const placement::Decisions&) const;  // § 10.2's contract; throws std::invalid_argument
    // check, then tail_set, tail_clear, admit, host_evict, release, then the prefetches, then the cancels. A release
    // of a transient whose read was never submitted (no demand, no wave) frees it unmapped, not lingering. A
    // prefetch whose submit the Reader refuses fails at once: slot free, host_load_failed, a failed Result at the
    // next commit; apply goes on.
    void apply(const placement::Decisions&);
    void set_heat(std::span<const float> heat);  // copied; empty: the copy stays as it is
    // An upload reads it outside the step; std::logic_error if pinned or never used (it holds no bytes).
    void pin(const HostSlot&);
    void unpin(const HostSlot&);  // std::logic_error if not pinned

    // Once, before any lease, at startup (docs/architecture.md § 10.3 § Fill): maps each load, in order, to the
    // first never-used slot of its class at or above its reserve floor, loading, and starts the fill thread, which
    // submits their reads in order (Priority::prefetch, ByteClass::fill, at most the pack's lanes in flight); returns
    // at once. A load without such a slot, of an expert already mapped or repeated gets a cancelled Result at the
    // next commit. done runs once, on the fill thread, after the slots no load filled are faulted in; it must not
    // throw. std::invalid_argument, nothing changed: a layer or expert out of range, an id that repeats or is a
    // pending load's. std::logic_error: a second call, or one after a lease. A throw from the fill_cpus_ignored
    // warning propagates with the fill started: wait_fill and the destructor work, a second call is a
    // std::logic_error.
    void start_fill(
        std::span<const placement::Prefetch> host_loads, std::function<void(const HostCacheLoadReport&)> done);
    // Blocks until the fill's done has returned, then commits like commit(); those Results come with the next
    // commit(). std::logic_error before start_fill.
    void wait_fill();

    // Any thread.
    const std::atomic<bool>& landed(const HostSlot&) const;  // set with release order by the read's completion

    // The bytes of the map, states, heat copy, FIFOs and reuse lists at their bounds (docs/architecture.md § 10.8).
    static std::uint64_t metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom
