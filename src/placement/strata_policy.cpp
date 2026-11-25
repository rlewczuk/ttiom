// SPDX-License-Identifier: Apache-2.0
//
// A port of Strata's DeepSeek-V4.1 Expert Cache policy (MIT; THIRD_PARTY_NOTICES.md
// § Strata): https://github.com/Niko1221/Strata at commit
// 46c152a1310f77cd2f0ce2c7cd213962df14fe83, src/dsv41/ds4_model.cu:
// - the constants, L1108-1114;
// - the initial placement of place_experts: slots L4452-4483, fill L4501-4507,
//   spare L4508-4517, heat L4532-4538;
// - the Expert Cache part of cache_tick_swaps, L7000-7107;
// - the heat updates of the decode lane L7264-7281, the windows L10196-10204
//   and the chunked prompt L8176-8184.
// The ttiom additions (002-ENGINE/POLICY/spec.md § StrataPolicy): the load order,
// initial loads gating a layer's swaps, and empty slots as victims of heat 0.
// test/placement/strata_oracle.py transcribes the same lines.

#include "ttiom/placement/strata_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "hot_tier.hpp"
#include "initial_placement.hpp"
#include "ttiom/placement/tiered_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::placement {

namespace detail {

InitialPlacement place(const Budgets& all, const UsageProfile& profile, double heat_scale, bool keep_spare) {
    if (all.cards.size() != 1) {
        throw std::invalid_argument(
            "placement: budgets for " + std::to_string(all.cards.size()) + " cards, the policies run one");
    }
    const CardBudget& budgets = all.cards[0];
    const std::size_t layers = profile.layers();
    const int n_exp = profile.experts();
    if (all.layers != layers || all.experts != n_exp) {
        throw std::invalid_argument(
            "placement: budgets for " + std::to_string(all.layers) + " x " + std::to_string(all.experts) +
            " experts, the profile has " + std::to_string(layers) + " x " + std::to_string(n_exp));
    }
    if (budgets.slot_bytes.size() != layers) {
        throw std::invalid_argument(
            "placement: budgets for " + std::to_string(budgets.slot_bytes.size()) + " layers, the profile has " +
            std::to_string(layers));
    }
    // L4452-4483: an equal share of every layer's experts, then whole leftover slots, lowest layer first.
    const double budget = static_cast<double>(budgets.cache_bytes);
    double want = 0;
    for (const std::uint64_t b : budgets.slot_bytes) {
        want += static_cast<double>(b) * n_exp;
    }
    const double frac = want > 0 ? std::min(1.0, std::max(0.0, budget) / want) : 0.0;
    std::vector<int> slots(layers);
    for (std::size_t l = 0; l < layers; ++l) {
        const double unit = static_cast<double>(budgets.slot_bytes[l]);
        slots[l] = std::min(n_exp, static_cast<int>(std::floor(frac * n_exp)));
        while (slots[l] > 0 && unit * slots[l] > budget) {  // never more than fits
            --slots[l];
        }
    }
    double used = 0;
    for (std::size_t l = 0; l < layers; ++l) {
        used += static_cast<double>(budgets.slot_bytes[l]) * slots[l];
    }
    for (std::size_t l = 0; l < layers; ++l) {
        const double unit = static_cast<double>(budgets.slot_bytes[l]);
        while (slots[l] < n_exp && used + unit <= budget) {
            ++slots[l];
            used += unit;
        }
    }

    InitialPlacement out;
    out.heat.resize(layers * static_cast<std::size_t>(n_exp));
    struct Load {
        float heat;
        std::uint16_t layer;
        Expert expert;
    };
    std::vector<Load> loads;
    for (std::size_t l = 0; l < layers; ++l) {
        const std::span<const std::uint64_t> counts = profile.counts(static_cast<std::uint16_t>(l));
        double sum = 0;  // L4532-4538: the profile as the starting heat, scaled to heat_scale a layer
        for (const std::uint64_t c : counts) {
            sum += static_cast<double>(c);
        }
        const double scale = sum > 0 ? heat_scale / sum : 0.0;
        float* heat = out.heat.data() + l * static_cast<std::size_t>(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            heat[e] = static_cast<float>(static_cast<double>(counts[e]) * scale);
        }
        // L4501-4517: the most-counted experts first (stable: lower ids on ties); one slot kept spare
        // by a layer with experts on both sides.
        std::vector<int> order(static_cast<std::size_t>(n_exp));
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        const bool spare = keep_spare && slots[l] >= 2 && slots[l] < n_exp;
        out.placement.slots.push_back(static_cast<std::uint16_t>(slots[l]));
        out.placement.spare.push_back(spare ? 1 : 0);
        for (int i = 0; i < slots[l] - (spare ? 1 : 0); ++i) {
            loads.push_back({heat[order[i]], static_cast<std::uint16_t>(l), static_cast<Expert>(order[i])});
        }
    }
    // ttiom: Strata places at load time; here the hottest load first, ties by layer, then expert.
    std::sort(loads.begin(), loads.end(), [](const Load& a, const Load& b) {
        if (a.heat != b.heat) {
            return a.heat > b.heat;
        }
        return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
    });
    std::uint32_t id = 1;
    for (const Load& load : loads) {
        out.placement.loads.push_back({id++, load.layer, load.expert, -1});
    }
    return out;
}

void check_step(
    const char* who, const LayerStep& step, std::uint16_t layers, std::uint16_t experts, std::uint16_t picks) {
    if (step.layer >= layers) {
        throw std::invalid_argument(std::string(who) + ": layer " + std::to_string(step.layer) + " out of range");
    }
    if (step.experts.size() != std::size_t{step.tokens} * picks) {
        throw std::invalid_argument(
            std::string(who) + ": " + std::to_string(step.experts.size()) + " picks for " +
            std::to_string(step.tokens) + " tokens of " + std::to_string(picks));
    }
    for (const Expert e : step.experts) {
        if (e >= experts) {
            throw std::invalid_argument(std::string(who) + ": expert " + std::to_string(e) + " out of range");
        }
    }
}

}  // namespace detail

StrataPolicy::StrataPolicy(const StrataConfig& config) : tier_(std::make_unique<detail::HotTier>(config)) {}

StrataPolicy::~StrataPolicy() = default;

Placement StrataPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    Placement out{.cards = {tier_->initial(budgets, profile)}};
    // The rank over every expert, Hot ones included, so a demoted Hot Expert keeps its RAM copy.
    out.host_loads = host_loads(budgets.host, tier_->heat(), {}, budgets.experts);
    host_outstanding_.assign(out.host_loads.size(), 1);
    started_ = true;
    return out;
}

std::span<const float> StrataPolicy::heat() const { return tier_->heat(); }

void StrataPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: observe() before initial()");
    }
    tier_->observe("StrataPolicy", step);
}

Decisions StrataPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        if (r.id < kFirstPrefetchId) {
            (void)tier_->apply("StrataPolicy", r);
            continue;
        }
        // A Host Cache load: never admits, evicts or prefetches, so nothing follows.
        const std::uint64_t i = r.id - kFirstPrefetchId;
        if (i >= host_outstanding_.size() || host_outstanding_[i] == 0) {
            throw std::logic_error("StrataPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        host_outstanding_[i] = 0;
    }
    (void)tier_->decay(tick.tokens);
    Decisions out;
    out.release.assign(tick.transients.begin(), tick.transients.end());
    for (std::uint16_t l = 0; l < tier_->layers(); ++l) {  // L7086-7107: ascending layers, under max_inflight
        if (const auto swap = tier_->eligible(l); swap && !tier_->inflight_full()) {
            out.promote.push_back(tier_->promote(*swap));
        }
    }
    return out;
}

std::unique_ptr<Policy> make_policy(const Config& config) {
    if (config.policy == "tiered") {
        return std::make_unique<TieredPolicy>(config.strata, config.tiered);
    }
    if (config.policy == "static") {
        return std::make_unique<StaticPolicy>(config.strata);
    }
    if (config.policy == "strata") {
        return std::make_unique<StrataPolicy>(config.strata);
    }
    throw std::invalid_argument("placement: unknown policy " + config.policy);
}

}  // namespace ttiom::placement
