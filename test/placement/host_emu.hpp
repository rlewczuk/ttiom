// SPDX-License-Identifier: Apache-2.0

// The sweep's emulated Host Cache and MOE route (docs/PERF.md § Placement sweep): src/hostcache/host_cache.cpp's
// slot states, reuse order and Decisions, and src/moe/moe_step.cpp's split, leases, waves, chain heads and stream
// slots, transcribed with strata_oracle.py's HostCacheEmu and MoeRoute as the map (same structure, so a recorded-mode
// mismatch points at one rule). No pins, no reader: a load lands when the replay commits it.

#pragma once

#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::placement::sweep {

enum class SlotState : std::uint8_t { free, loading, transient, resident };

class HostEmu {
public:
    // budget.classes must not be empty. heat: the initial heat copy (MOE's profile_heat at the config's heat_scale).
    HostEmu(const HostBudget& budget, std::uint16_t layers, std::uint16_t experts, std::span<const float> heat);

    std::size_t classes() const { return classes_.size(); }
    std::uint8_t class_of(std::uint16_t layer, Expert e) const { return cls_of_[index(layer, e)]; }
    std::uint8_t class_of_slot(std::uint32_t s) const { return class_of_slot_[s]; }
    SlotState state(std::uint32_t s) const { return state_[s]; }
    bool lingering(std::uint32_t s) const { return state_[s] == SlotState::free && expert_of_[s] >= 0; }
    std::span<const float> heat() const { return heat_; }

    // The slot holding (layer, e): resident, transient, lingering or loading; -1: none.
    std::int32_t find(std::uint16_t layer, Expert e) const;
    void touch(std::uint32_t s);                            // a lingering slot back to transient
    std::int32_t lease(std::uint16_t layer, Expert e);      // tiers 1-3 of its class; -1: none left
    std::int32_t stream_slot(std::size_t c);                // likewise, unmapped
    void stream_head(std::uint32_t s);                      // a touched transient becomes a stream slot
    void end_stream(std::span<const std::uint32_t> slots);  // to the back of the freed FIFO
    void demand(std::uint32_t s);                           // a leased slot's read, or a join of a loading one
    void wave_read(std::uint32_t s, std::uint16_t layer, Expert e) const;  // checks the class only
    // Each slot's entry moves to its last wave's expert, then every transient is computed (tier 3 for later layers).
    void end_waves(std::span<const std::pair<std::uint32_t, ExpertRef>> last);

    // Every transient slot's expert, coldest first by the heat copy, ties to the lower (layer, expert).
    std::vector<ExpertRef> transients() const;
    void set_heat(std::span<const float> heat);  // empty: the copy stays

    void check(const Decisions&) const;  // § 10.2's contract; std::invalid_argument
    void apply(const Decisions&);        // admit, host_evict, release, prefetch, cancel

    // Each load to the first never-used slot of its class at or above max(floor, never_used); one without a slot, or
    // of an expert already mapped, gets a cancelled Result at the next commit.
    void start_fill(std::span<const Prefetch> loads);
    // Emulated: every pending load lands (done, or cancelled when cancelled), then the take-backs, then the rejected.
    std::vector<Result> commit();
    // Recorded: the load of r.id ends with r's status; false when no pending or rejected load has that id.
    bool commit_recorded(const Result& r);

private:
    struct Class {
        std::uint64_t slot_bytes;
        std::uint32_t slots, floor, first;
        std::uint32_t never_used = 0, fill_lo = 0, fill_hi = 0;
        std::uint32_t free;
        std::int32_t freed_head = -1, freed_tail = -1, ling_head = -1, ling_tail = -1;
    };
    struct Load {
        std::uint32_t id, slot;
        bool live = true, joined = false;
    };
    enum List : std::uint8_t { none, freed, lingering_list };

    std::size_t index(std::uint16_t layer, Expert e) const;
    void set_state(std::uint32_t s, SlotState to);
    void map(std::uint32_t s, std::uint32_t ei);
    void unmap(std::uint32_t s);
    void clear_bits(std::uint32_t s);
    void push(std::uint32_t s, List l);
    void erase(std::uint32_t s);
    void add_transient(std::uint32_t s);
    void drop_transient(std::uint32_t s);
    bool colder(std::uint32_t a, std::uint32_t b) const;
    void take_free(std::uint32_t s);
    void free_to_freed(std::uint32_t s);
    std::int32_t reuse_free(std::size_t c) const;
    std::int32_t take_reusable(std::size_t c);
    void prefetch(const Prefetch&);
    void cancel(std::uint32_t id);
    void start_load(std::uint32_t s, std::uint32_t id);
    void finish(Load& l, Result::Status status, std::uint64_t bytes, std::vector<Result>* out);
    void compact();
    Result rejected_result(std::uint32_t id) const { return {id, Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f}; }

    std::uint16_t layers_, experts_;
    std::vector<std::uint8_t> cls_of_;  // per (layer, expert)
    std::vector<Class> classes_;
    std::vector<std::uint8_t> class_of_slot_;
    std::vector<SlotState> state_;
    std::vector<std::int32_t> expert_of_, slot_of_;  // slot -> layer-major expert index, and back; -1: none
    std::vector<std::uint8_t> computed_, needs_read_, landed_, done_outcome_, noread_, cancelled_;
    std::vector<std::int32_t> prev_, next_;  // the freed and lingering FIFOs, intrusive
    std::vector<List> in_list_;
    std::vector<std::uint32_t> transients_;  // slots in the transient list, unordered
    std::vector<std::int32_t> transient_at_;
    std::vector<Load> loads_;  // in the order the loads started
    std::unordered_map<std::uint32_t, std::size_t> load_at_;
    std::vector<std::int32_t> load_of_slot_;
    std::size_t dead_loads_ = 0;
    std::vector<Result> rejected_;
    std::unordered_set<std::uint32_t> rejected_ids_;
    std::vector<float> heat_;
    bool leased_any_ = false, fill_started_ = false;
};

// MOE's route of one layer step (moe_step.cpp split_layer, lease_and_read, plan_layer_waves, head_chains,
// take_stream): a step of more than decode_rows rows is a chunk step, through at most stream_slots stream slots per
// class, never displacing residents.
class MoeRoute {
public:
    MoeRoute(HostEmu& emu, std::uint32_t stream_slots, std::uint16_t experts, std::uint32_t decode_rows = 32);

    // picks: the layer's T x k experts; skip: empty, or 1 per pick that is left out (a recorded skipped pick);
    // device: per expert of the layer, 1 = in the Expert Cache. Sets each pick's tier.
    void layer(
        std::uint16_t layer,
        std::span<const Expert> picks,
        std::span<const std::uint8_t> skip,
        std::span<const std::uint8_t> device,
        std::uint32_t rows,
        std::vector<Tier>& tiers);
    std::uint32_t offline_distinct() const { return offline_distinct_; }  // of the last layer step

private:
    struct Split {
        Tier tier = Tier::offline;
        std::int32_t slot = -1;
        bool join = false, touched = false;
    };
    using Holder = std::pair<std::uint32_t, Expert>;  // (slot, expert)
    void lease_and_read(std::uint16_t layer, bool chunk);
    bool is_head(const Split& x, std::size_t c) const;
    bool has_head(std::size_t c) const;
    void head_chains(
        std::uint16_t layer,
        std::size_t c,
        std::vector<Holder>& first,
        std::vector<Expert>& crest,
        std::vector<std::uint32_t>& stream,
        bool chunk);

    HostEmu& emu_;
    std::uint32_t stream_n_, decode_rows_;
    std::uint16_t experts_;
    std::vector<Split> split_;
    std::vector<std::uint32_t> seen_;
    std::uint32_t stamp_ = 0;
    std::vector<Expert> distinct_;
    std::uint32_t offline_distinct_ = 0;
};

// MOE's fill order (src/moe/host_fill.cpp): bands of 256 loads, each sorted by the record's place in the Host Pack
// (layer-major).
std::vector<Prefetch> fill_order(std::span<const Prefetch> host_loads, std::uint16_t experts);

}  // namespace ttiom::placement::sweep
