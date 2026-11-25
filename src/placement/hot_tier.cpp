// SPDX-License-Identifier: Apache-2.0
//
// The Hot tier of strata_policy.cpp's port of Strata (its header names the source lines): the heat updates of the
// decode lane L7264-7281, the windows L10196-10204 and the chunked prompt L8176-8184; the Results and decay of
// cache_tick_swaps L7023-7084; its swap rule (hot_tier.hpp's eligible) L7086-7107.

#include "hot_tier.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "initial_placement.hpp"

namespace ttiom::placement::detail {

CardPlacement HotTier::initial(const Budgets& budgets, const UsageProfile& profile) {
    InitialPlacement p = place(budgets, profile, config_.heat_scale, true);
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
    inflight_.clear();
    counter_ = 0;
    next_id_ = static_cast<std::uint32_t>(p.placement.loads.size()) + 1;
    return std::move(p.placement);
}

void HotTier::observe(const char* who, const LayerStep& step) {
    const std::string w(who);
    check_step(who, step, layers_, experts_, picks_);
    if (step.on_device.size() != step.experts.size()) {
        throw std::invalid_argument(w + ": on_device needs one flag per pick");
    }
    if (!step.tiers.empty() && step.tiers.size() != step.experts.size()) {
        throw std::invalid_argument(w + ": tiers needs one entry per pick, or none");
    }
    if (step.sessions.empty() && step.positions.empty() && step.phases.empty()) {
        observe_rows(step.layer, step.phase, step.experts, step.on_device);  // a uniform step: one run
        return;
    }
    const std::size_t rows = step.tokens;
    if (step.phases.size() != rows || step.sessions.size() != rows || step.positions.size() != rows ||
        (rows > 0 && step.experts.size() % rows != 0)) {
        throw std::invalid_argument(w + ": the per-row spans need one entry per token");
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

void HotTier::observe_rows(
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

std::uint16_t HotTier::apply(const char* who, const Result& r) {
    const auto it = promotions_.find(r.id);
    if (it == promotions_.end()) {
        throw std::logic_error(std::string(who) + ": unknown or repeated Result id " + std::to_string(r.id));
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
        return p.layer;
    }
    // L7023-7078: a done swap makes `in` Hot and `out` Cold (its slot is the new spare); a failed
    // or cancelled one moves nothing.
    pending_[p.layer] = 0;
    inflight_.erase(std::find_if(inflight_.begin(), inflight_.end(), [&](const InFlight& f) { return f.id == r.id; }));
    if (!done) {
        return p.layer;
    }
    hot_[row + static_cast<std::size_t>(p.expert)] = 1;
    if (p.replaces >= 0) {
        hot_[row + static_cast<std::size_t>(p.replaces)] = 0;
    } else {
        --empty_[p.layer];
    }
    return p.layer;
}

bool HotTier::decay(std::uint32_t tokens) {
    counter_ += tokens;  // L7079-7084: x decay once decay_tokens accumulate; a reset, not a subtraction
    if (counter_ >= config_.decay_tokens) {
        counter_ = 0;
        for (float& h : heat_) {
            h *= config_.decay;
        }
        return true;
    }
    return false;
}

Promotion HotTier::promote(const Swap& s) {
    const Promotion p{next_id_++, s.layer, s.candidate, s.victim};
    promotions_[p.id] = {s.layer, s.candidate, s.victim, false};
    pending_[s.layer] = 1;
    inflight_.push_back({p.id, s.layer, s.candidate, s.victim});
    return p;
}

}  // namespace ttiom::placement::detail
