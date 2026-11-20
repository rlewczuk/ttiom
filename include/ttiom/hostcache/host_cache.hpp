// SPDX-License-Identifier: Apache-2.0

// The Host Cache (docs/architecture.md § 10.3): one locked region of fixed slots in size classes, the map
// (layer, expert) -> slot, the slot states and flags, the reserve and its reuse order, demand reads and joins, and
// the Policy's Host Cache decisions at the tick. It carries out decisions and makes none of its own. Every member
// but landed() and the reads' completions runs on the Step Thread.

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
    // On the Step Thread, inside commit() or apply(); codes: host_load_failed ("layer L expert E: failed|cancelled",
    // or "…: failed (<the Reader's refusal>)" from apply).
    std::function<void(std::string_view code, std::string_view message)> warn{};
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
    // Cancels the demand and prefetch reads it submitted, waits until each one's done has run, unmaps. The caller's
    // wave reads must have completed.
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

    // Any thread.
    const std::atomic<bool>& landed(const HostSlot&) const;  // set with release order by the read's completion

    // The bytes of the map, states, heat copy, FIFOs and reuse lists at their bounds (docs/architecture.md § 10.8).
    static std::uint64_t metadata_bytes(std::uint32_t layers, std::uint32_t experts, std::uint32_t slots);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom
