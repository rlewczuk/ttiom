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

#include "initial_placement.hpp"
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

StrataPolicy::StrataPolicy(const StrataConfig& config) : config_(config) {}

Placement StrataPolicy::initial(const Budgets& budgets, const UsageProfile& profile) {
    detail::InitialPlacement p = detail::place(budgets, profile, config_.heat_scale, true);
    layers_ = budgets.layers;
    experts_ = budgets.experts;
    picks_ = budgets.picks;
    heat_ = std::move(p.heat);
    hot_.assign(heat_.size(), 0);  // Cold until its load's Result
    spare_ = p.placement.spare;
    empty_.assign(layers_, 0);
    loads_left_.assign(layers_, 0);
    pending_.assign(layers_, 0);
    candidates_.assign(layers_, {});
    chunk_picks_.assign(experts_, 0);
    chunk_on_cpu_.assign(experts_, 0);
    promotions_.clear();
    for (const Promotion& load : p.placement.loads) {
        promotions_[load.id] = {load.layer, load.expert, -1, true};
        ++loads_left_[load.layer];
    }
    inflight_ = 0;
    counter_ = 0;
    next_id_ = static_cast<std::uint32_t>(p.placement.loads.size()) + 1;
    // The rank over every expert, Hot ones included, so a demoted Hot Expert keeps its RAM copy.
    Placement out{.cards = {std::move(p.placement)}, .host_loads = host_loads(budgets.host, heat_, {}, experts_)};
    host_outstanding_.assign(out.host_loads.size(), 1);
    started_ = true;
    return out;
}

void StrataPolicy::observe(const LayerStep& step) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: observe() before initial()");
    }
    detail::check_step("StrataPolicy", step, layers_, experts_, picks_);
    if (step.on_device.size() != step.experts.size()) {
        throw std::invalid_argument("StrataPolicy: on_device needs one flag per pick");
    }
    if (!step.tiers.empty() && step.tiers.size() != step.experts.size()) {
        throw std::invalid_argument("StrataPolicy: tiers needs one entry per pick, or none");
    }
    if (step.sessions.empty() && step.positions.empty() && step.phases.empty()) {
        observe_rows(step.layer, step.phase, step.experts, step.on_device);  // a uniform step: one run
        return;
    }
    const std::size_t rows = step.tokens;
    if (step.phases.size() != rows || step.sessions.size() != rows || step.positions.size() != rows ||
        (rows > 0 && step.experts.size() % rows != 0)) {
        throw std::invalid_argument("StrataPolicy: the per-row spans need one entry per token");
    }
    // docs/architecture.md § 8.2.6: decode and score rows one by one; a maximal run of prefill rows of one request
    // number is one chunk.
    const std::size_t k = rows == 0 ? 0 : step.experts.size() / rows;
    for (std::size_t a = 0; a < rows;) {
        std::size_t b = a + 1;
        if (step.phases[a] == Phase::prefill) {
            while (b < rows && step.phases[b] == Phase::prefill && step.sessions[b] == step.sessions[a]) {
                ++b;
            }
        }
        observe_rows(
            step.layer,
            step.phases[a],
            step.experts.subspan(a * k, (b - a) * k),
            step.on_device.subspan(a * k, (b - a) * k));
        a = b;
    }
}

void StrataPolicy::observe_rows(
    std::uint16_t layer, Phase phase, std::span<const Expert> experts, std::span<const std::uint8_t> on_device) {
    float* heat = heat_.data() + std::size_t{layer} * experts_;
    std::vector<Expert>& candidates = candidates_[layer];
    if (phase == Phase::prefill) {
        // L8176-8184: per expert with c > 0 picks in the chunk, in ascending id: heat += c; a
        // CPU hit once if any of its picks ran on the CPU.
        std::vector<std::uint32_t>& picks = chunk_picks_;
        std::vector<std::uint8_t>& on_cpu = chunk_on_cpu_;
        std::fill(picks.begin(), picks.end(), 0);
        std::fill(on_cpu.begin(), on_cpu.end(), 0);
        for (std::size_t i = 0; i < experts.size(); ++i) {
            const Expert e = experts[i];
            if (e >= 0) {
                ++picks[static_cast<std::size_t>(e)];
                on_cpu[static_cast<std::size_t>(e)] |= on_device[i] == 0 ? 1 : 0;
            }
        }
        for (std::size_t e = 0; e < experts_; ++e) {
            if (picks[e] > 0) {
                heat[e] += static_cast<float>(picks[e]);
                if (on_cpu[e] != 0) {
                    candidates.push_back(static_cast<Expert>(e));
                }
            }
        }
        return;
    }
    // Decode and score windows, L7264-7281 and L10196-10204: heat += 1 per pick in (token, rank)
    // order; a pick that ran on the CPU is a CPU hit.
    for (std::size_t i = 0; i < experts.size(); ++i) {
        const Expert e = experts[i];
        if (e < 0) {
            continue;
        }
        heat[e] += 1.0f;
        if (on_device[i] == 0) {
            candidates.push_back(e);
        }
    }
}

void StrataPolicy::apply(const Result& r) {
    if (r.id >= kFirstPrefetchId) {  // a Host Cache load: never admits, evicts or prefetches, so nothing follows
        const std::uint64_t i = r.id - kFirstPrefetchId;
        if (i >= host_outstanding_.size() || host_outstanding_[i] == 0) {
            throw std::logic_error("StrataPolicy: unknown or repeated Result id " + std::to_string(r.id));
        }
        host_outstanding_[i] = 0;
        return;
    }
    const auto it = promotions_.find(r.id);
    if (it == promotions_.end()) {
        throw std::logic_error("StrataPolicy: unknown or repeated Result id " + std::to_string(r.id));
    }
    const Pending p = it->second;
    promotions_.erase(it);
    const std::size_t row = std::size_t{p.layer} * experts_;
    const bool done = r.status == Result::Status::done;
    if (p.load) {  // ttiom: a failed or cancelled load leaves an empty slot
        --loads_left_[p.layer];
        if (done) {
            hot_[row + static_cast<std::size_t>(p.expert)] = 1;
        } else {
            ++empty_[p.layer];
        }
        return;
    }
    // L7023-7078: a done swap makes `in` Hot and `out` Cold (its slot is the new spare); a failed
    // or cancelled one moves nothing.
    pending_[p.layer] = 0;
    --inflight_;
    if (!done) {
        return;
    }
    hot_[row + static_cast<std::size_t>(p.expert)] = 1;
    if (p.replaces >= 0) {
        hot_[row + static_cast<std::size_t>(p.replaces)] = 0;
    } else {
        --empty_[p.layer];
    }
}

Decisions StrataPolicy::tick(const Tick& tick) {
    if (!started_) {
        throw std::logic_error("StrataPolicy: tick() before initial()");
    }
    for (const Result& r : tick.results) {
        apply(r);
    }
    counter_ += tick.tokens;  // L7079-7084: x decay once decay_tokens accumulate; a reset, not a subtraction
    if (counter_ >= config_.decay_tokens) {
        counter_ = 0;
        for (float& h : heat_) {
            h *= config_.decay;
        }
    }
    Decisions out;
    out.release.assign(tick.transients.begin(), tick.transients.end());
    for (std::uint16_t l = 0; l < layers_; ++l) {  // L7086-7107
        std::vector<Expert>& hits = candidates_[l];
        if (hits.empty()) {
            continue;
        }
        const float* heat = heat_.data() + std::size_t{l} * experts_;
        const std::uint8_t* hot = hot_.data() + std::size_t{l} * experts_;
        int best = -1;  // the hottest hit still Cold, the first on ties
        for (const Expert e : hits) {
            if (hot[e] == 0 && (best < 0 || heat[e] > heat[best])) {
                best = e;
            }
        }
        hits.clear();
        if (best < 0 || spare_[l] == 0 || pending_[l] != 0 || loads_left_[l] > 0 || inflight_ >= config_.max_inflight) {
            continue;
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
                continue;
            }
            cold_heat = heat[cold];
        }
        if (heat[best] > cold_heat * config_.margin + config_.bonus) {  // L7097, in float
            const Promotion p{next_id_++, l, static_cast<Expert>(best), static_cast<Expert>(cold)};
            promotions_[p.id] = {l, p.expert, p.replaces, false};
            pending_[l] = 1;
            ++inflight_;
            out.promote.push_back(p);
        }
    }
    return out;
}

std::unique_ptr<Policy> make_policy(const Config& config) {
    if (config.policy == "static") {
        return std::make_unique<StaticPolicy>(config.strata);
    }
    if (config.policy == "strata") {
        return std::make_unique<StrataPolicy>(config.strata);
    }
    throw std::invalid_argument("placement: unknown policy " + config.policy);
}

}  // namespace ttiom::placement
