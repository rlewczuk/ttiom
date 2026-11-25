// SPDX-License-Identifier: Apache-2.0

// StrataPolicy's Hot tier (strata_policy.cpp's port of Strata): the heat, observe, the Promotions' Results and the
// swap rule, shared by StrataPolicy and TieredPolicy, which differ in the order they serve the layers' swaps.

#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::placement::detail {

class HotTier {
public:
    struct Swap {
        std::uint16_t layer;
        Expert candidate;
        Expert victim;  // -1: an empty slot
        float gain;     // heat_c − (heat_v · margin + bonus), in float; > 0
    };
    struct InFlight {  // a swap without its Result
        std::uint32_t id;
        std::uint16_t layer;
        Expert candidate;
        Expert victim;
    };

    explicit HotTier(const StrataConfig& config) : config_(config) {}

    // Resets the tier: slot counts, initial loads (ids from 1) and the profile heat. `who` names the policy in errors.
    CardPlacement initial(const Budgets&, const UsageProfile&);
    void observe(const char* who, const LayerStep&);
    // A Promotion id's Result; returns its layer. std::logic_error naming `who` when the id is unknown or repeated.
    std::uint16_t apply(const char* who, const Result&);
    // Strata's decay: × decay once decay_tokens accumulate; true when it decayed.
    bool decay(std::uint32_t tokens);

    // The layer's swap, or none: the hottest Cold CPU hit of this tick that `accept(expert)` passes (the first on
    // ties), with a spare, no swap pending and no initial load outstanding, against the coldest Hot Expert (an empty
    // slot first, as heat 0), if heat_c > heat_v · margin + bonus. Clears the layer's hits either way.
    template <class Accept>
    std::optional<Swap> eligible(std::uint16_t layer, Accept&& accept);
    std::optional<Swap> eligible(std::uint16_t layer) {
        return eligible(layer, [](Expert) { return true; });
    }
    // Decides the swap: a Promotion with the next id.
    Promotion promote(const Swap&);
    bool inflight_full() const { return inflight_.size() >= config_.max_inflight; }

    bool hot(std::uint16_t layer, Expert e) const { return hot_[std::size_t{layer} * experts_ + e] != 0; }
    std::span<const float> heat() const { return heat_; }
    std::span<const std::uint8_t> hot() const { return hot_; }  // per (layer, expert), layer-major: 1 = Hot
    std::span<const float> heat(std::uint16_t layer) const {
        return std::span<const float>(heat_).subspan(std::size_t{layer} * experts_, experts_);
    }
    std::span<const InFlight> inflight() const { return inflight_; }
    std::uint16_t layers() const { return layers_; }
    std::uint16_t experts() const { return experts_; }

private:
    struct Pending {
        std::uint16_t layer;
        Expert expert;
        Expert replaces;
        bool load;  // an initial load, not a swap
    };
    void observe_rows(std::uint16_t layer, Phase, std::span<const Expert>, std::span<const std::uint8_t> on_device);

    StrataConfig config_;
    std::uint16_t layers_ = 0, experts_ = 0, picks_ = 0;  // the budgets'
    std::vector<float> heat_;                             // layer-major
    std::vector<std::uint8_t> hot_;  // layer-major: 1 = Hot Expert (its Promotion's Result was done)
    std::vector<std::uint8_t> spare_;
    std::vector<std::uint16_t> empty_;             // slots left empty by failed loads, per layer
    std::vector<std::uint16_t> loads_left_;        // initial loads without a Result, per layer
    std::vector<std::uint8_t> pending_;            // one swap in flight, per layer
    std::vector<std::vector<Expert>> candidates_;  // per layer, this tick's CPU picks in order
    std::vector<std::uint32_t> chunk_picks_;       // observe_rows' prefill scratch, per expert
    std::vector<std::uint8_t> chunk_on_cpu_;
    std::unordered_map<std::uint32_t, Pending> promotions_;
    std::vector<InFlight> inflight_;  // the swaps in decision order
    std::uint64_t counter_ = 0;       // tokens since the last decay
    std::uint32_t next_id_ = 1;
};

template <class Accept>
std::optional<HotTier::Swap> HotTier::eligible(std::uint16_t l, Accept&& accept) {  // Strata's L7086-7107
    std::vector<Expert>& hits = candidates_[l];
    if (hits.empty()) {
        return std::nullopt;
    }
    const float* heat = heat_.data() + std::size_t{l} * experts_;
    const std::uint8_t* hot = hot_.data() + std::size_t{l} * experts_;
    int best = -1;  // the hottest hit still Cold, the first on ties
    for (const Expert e : hits) {
        if (hot[e] == 0 && (best < 0 || heat[e] > heat[best]) && accept(e)) {
            best = e;
        }
    }
    hits.clear();
    if (best < 0 || spare_[l] == 0 || pending_[l] != 0 || loads_left_[l] > 0) {
        return std::nullopt;
    }
    float cold_heat = 0.0f;  // ttiom: an empty slot is a Hot Expert of heat 0, chosen first
    int cold = -1;
    if (empty_[l] == 0) {
        for (int e = 0; e < experts_; ++e) {  // the coldest Hot Expert, the lowest id on ties
            if (hot[e] != 0 && (cold < 0 || heat[e] < heat[cold])) {
                cold = e;
            }
        }
        if (cold < 0) {
            return std::nullopt;
        }
        cold_heat = heat[cold];
    }
    const float bar = cold_heat * config_.margin + config_.bonus;
    if (!(heat[best] > bar)) {  // L7097, in float
        return std::nullopt;
    }
    return Swap{l, static_cast<Expert>(best), static_cast<Expert>(cold), heat[best] - bar};
}

}  // namespace ttiom::placement::detail
