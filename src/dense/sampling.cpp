// SPDX-License-Identifier: Apache-2.0

#include "dense/sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::dense {

namespace {

std::uint64_t splitmix64(std::uint64_t x) {
    std::uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Per thread, reused: a call allocates nothing once the vocabulary size was seen.
struct Scratch {
    std::vector<double> v;           // l, then exp(l - max), by id
    std::vector<std::int32_t> ids;   // the kept ids
    std::vector<std::int32_t> kept;  // the top_p prefix, sorted by id for its sum
};

}  // namespace

std::uint64_t sample_key(std::uint64_t seed, std::int64_t position) {
    return splitmix64(seed ^ splitmix64(static_cast<std::uint64_t>(position)));
}

void check_sampling(const Sampling& s) {
    if (!(s.temperature >= 0)) {
        throw std::invalid_argument("sampling: temperature " + std::to_string(s.temperature) + " is below 0");
    }
    if (s.top_k < 0) {
        throw std::invalid_argument("sampling: top_k " + std::to_string(s.top_k) + " is below 0");
    }
    if (!(s.top_p > 0 && s.top_p <= 1)) {
        throw std::invalid_argument("sampling: top_p " + std::to_string(s.top_p) + " is outside (0, 1]");
    }
}

std::int32_t sample_logits(std::span<const float> logits, const Sampling& s, std::int64_t position) {
    check_sampling(s);
    if (logits.empty()) {
        throw std::runtime_error("sampling: no logits");
    }
    const std::size_t n = logits.size();
    std::size_t best = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("sampling: logit " + std::to_string(i) + " is not finite");
        }
        best = logits[i] > logits[best] ? i : best;
    }
    if (s.temperature == 0) {
        return static_cast<std::int32_t>(best);
    }

    thread_local Scratch scratch;
    std::vector<double>& v = scratch.v;
    std::vector<std::int32_t>& ids = scratch.ids;
    v.resize(n);
    const double t = s.temperature;
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<double>(logits[i]) / t;
    }
    ids.resize(n);
    std::iota(ids.begin(), ids.end(), 0);
    // (v desc, id asc): l for the top_k cut, then p for the prefix and the draw.
    const auto first = [&v](std::int32_t a, std::int32_t b) {
        const double va = v[static_cast<std::size_t>(a)], vb = v[static_cast<std::size_t>(b)];
        return va > vb || (va == vb && a < b);
    };
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < n) {
        const auto k = static_cast<std::ptrdiff_t>(s.top_k);
        std::nth_element(ids.begin(), ids.begin() + (k - 1), ids.end(), first);
        ids.resize(static_cast<std::size_t>(k));
        std::sort(ids.begin(), ids.end());
    }
    double max = v[static_cast<std::size_t>(ids.front())];
    for (const std::int32_t i : ids) {
        max = std::max(max, v[static_cast<std::size_t>(i)]);
    }
    double sum = 0;  // in id order
    for (const std::int32_t i : ids) {
        double& e = v[static_cast<std::size_t>(i)];
        e = std::exp(e - max);
        sum += e;
    }

    // ids[0, sorted) in (p desc, id asc) order, extended on demand: a full sort costs several ms a call.
    std::size_t sorted = 0;
    const auto at = [&](std::size_t j) {
        if (j >= sorted) {
            std::size_t want = std::max<std::size_t>(256, 2 * sorted);
            while (want <= j) {
                want *= 2;
            }
            want = std::min(want, ids.size());
            std::partial_sort(
                ids.begin() + static_cast<std::ptrdiff_t>(sorted),
                ids.begin() + static_cast<std::ptrdiff_t>(want),
                ids.end(),
                first);
            sorted = want;
        }
        return ids[j];
    };

    std::size_t keep = ids.size();
    if (s.top_p < 1) {
        const double target = static_cast<double>(s.top_p) * sum;
        double cum = 0;
        keep = 0;
        while (keep < ids.size() && cum < target) {
            cum += v[static_cast<std::size_t>(at(keep++))];
        }
        std::vector<std::int32_t>& kept = scratch.kept;
        kept.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(keep));
        std::sort(kept.begin(), kept.end());
        sum = 0;
        for (const std::int32_t i : kept) {
            sum += v[static_cast<std::size_t>(i)];
        }
    }

    const double u = static_cast<double>(splitmix64(sample_key(s.seed, position)) >> 11) * 0x1p-53;
    const double target = u * sum;
    double cum = 0;
    for (std::size_t j = 0; j < keep; ++j) {
        const std::int32_t id = at(j);
        cum += v[static_cast<std::size_t>(id)];
        if (cum > target) {
            return id;
        }
    }
    return at(keep - 1);  // rounding left no id above the target
}

}  // namespace ttiom::dense
