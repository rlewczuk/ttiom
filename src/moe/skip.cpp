// SPDX-License-Identifier: Apache-2.0

#include "moe/skip.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ttiom::moe {

namespace {

constexpr std::size_t kMaxPicks = 16;

bool in_class(SkipCandidates c, PickClass p) {
    switch (c) {
        case SkipCandidates::off: return false;
        case SkipCandidates::offline: return p == PickClass::offline;
        case SkipCandidates::cold: return p != PickClass::hot;
    }
    return false;
}

}  // namespace

SkipRule rule_of(const SkipConfig& c, int layer) {
    return {
        .candidates = c.candidates,
        .threshold =
            static_cast<std::size_t>(layer) < c.threshold.size() ? c.threshold[static_cast<std::size_t>(layer)] : 0.0f,
        .mass_budget = c.mass_budget,
        .min_keep = c.min_keep,
        .renormalize = c.renormalize,
        .substitute = c.substitute};
}

int skip_row(
    const SkipRule& rule,
    std::span<const float> weights,
    std::span<const PickClass> classes,
    std::span<const float> alternate_weights,
    std::span<const PickClass> alternate_classes,
    const SkipOut& out) {
    const std::size_t k = weights.size();
    if (k > kMaxPicks || classes.size() != k || out.skipped.size() != k || out.stand_in.size() != k ||
        out.weight.size() != k || alternate_weights.size() != alternate_classes.size()) {
        throw std::invalid_argument("skip_row: " + std::to_string(k) + " picks and mismatched sizes");
    }
    double sum = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
        out.skipped[j] = 0;
        out.stand_in[j] = -1;
        out.weight[j] = weights[j];
        sum += weights[j];
    }
    if (rule.candidates == SkipCandidates::off || sum <= 0.0) {
        return 0;
    }
    // Candidates in skip order: ascending mass, ties to the later router rank first (MoE-Infinity's order).
    std::array<double, kMaxPicks> mass{};
    std::array<std::size_t, kMaxPicks> order{};
    std::size_t n = 0;
    const std::size_t protected_ranks = rule.substitute ? 2 : 0;  // the true top-2 stay
    for (std::size_t j = 0; j < k; ++j) {
        mass[j] = static_cast<double>(weights[j]) / sum;
        if (j >= protected_ranks && in_class(rule.candidates, classes[j])) {
            order[n++] = j;
        }
    }
    std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), [&](std::size_t a, std::size_t b) {
        const double ma = mass[a], mb = mass[b];
        return ma < mb || (ma == mb && a > b);
    });
    // The threshold set, then the budget's additions in skip order while the set's mass stays within the budget.
    double skipped_mass = 0.0;
    std::array<std::size_t, kMaxPicks> set{};  // the skip set, in skip order
    std::size_t m = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (rule.threshold > 0.0 && mass[order[i]] < rule.threshold) {
            out.skipped[order[i]] = 1;
            skipped_mass += mass[order[i]];
        }
    }
    if (rule.mass_budget > 0.0) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = order[i];
            if (out.skipped[j] != 0) {
                continue;
            }
            if (skipped_mass + mass[j] > rule.mass_budget) {
                break;
            }
            out.skipped[j] = 1;
            skipped_mass += mass[j];
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (out.skipped[order[i]] != 0) {
            set[m++] = order[i];
        }
    }
    // min_keep: un-skip the highest mass first (the skip order's end) until the row keeps enough picks.
    const std::size_t keep = static_cast<std::size_t>(std::max(rule.min_keep, 0));
    while (m > 0 && k - m < keep) {
        out.skipped[set[--m]] = 0;
    }
    if (m == 0) {
        return 0;
    }
    // Stand-ins in router order: the highest-ranked alternate outside the candidate class, each used once.
    std::array<bool, kMaxPicks * 64> used{};
    for (std::size_t j = 0; j < k; ++j) {
        if (out.skipped[j] == 0) {
            continue;
        }
        out.weight[j] = 0.0f;
        if (!rule.substitute) {
            continue;
        }
        for (std::size_t a = 0; a < alternate_classes.size() && a < used.size(); ++a) {
            if (!used[a] && !in_class(rule.candidates, alternate_classes[a])) {
                used[a] = true;
                out.stand_in[j] = static_cast<std::int32_t>(a);
                out.weight[j] = alternate_weights[a];
                break;
            }
        }
    }
    if (rule.renormalize) {
        double computed = 0.0;
        for (std::size_t j = 0; j < k; ++j) {
            computed += out.weight[j];
        }
        if (computed > 0.0) {
            const double scale = sum / computed;
            for (std::size_t j = 0; j < k; ++j) {
                out.weight[j] = static_cast<float>(out.weight[j] * scale);
            }
        }
    }
    return static_cast<int>(m);
}

}  // namespace ttiom::moe
