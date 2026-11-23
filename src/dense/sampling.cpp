// SPDX-License-Identifier: Apache-2.0

#include "dense/sampling.hpp"

#include <algorithm>
#include <bit>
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

// The allowed ids of a mask over n ids, ascending, into `ids`.
void allowed_ids(std::span<const std::uint64_t> allowed, std::size_t n, std::vector<std::int32_t>& ids) {
    ids.clear();
    for (std::size_t w = 0; w < allowed.size(); ++w) {
        std::uint64_t bits = allowed[w];
        if (w == n / 64) {
            bits &= (std::uint64_t{1} << (n % 64)) - 1;  // past the logits (n % 64 is 0 only past the last word)
        }
        while (bits != 0) {
            ids.push_back(static_cast<std::int32_t>((w * 64) + static_cast<std::size_t>(std::countr_zero(bits))));
            bits &= bits - 1;
        }
    }
}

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

std::int32_t sample_logits(
    std::span<const float> logits, const Sampling& s, std::int64_t position, std::span<const std::uint64_t> allowed) {
    check_sampling(s);
    if (logits.empty()) {
        throw std::runtime_error("sampling: no logits");
    }
    const std::size_t n = logits.size();
    const bool masked = !allowed.empty();
    if (masked && allowed.size() != (n + 63) / 64) {
        throw std::invalid_argument(
            "sampling: a mask of " + std::to_string(allowed.size()) + " words for " + std::to_string(n) + " logits");
    }
    std::size_t best = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::runtime_error("sampling: logit " + std::to_string(i) + " is not finite");
        }
        best = logits[i] > logits[best] ? i : best;
    }

    thread_local Scratch scratch;
    std::vector<std::int32_t>& ids = scratch.ids;
    if (masked) {
        allowed_ids(allowed, n, ids);
        if (ids.empty()) {
            throw std::invalid_argument("sampling: the mask allows no id");
        }
    }
    if (s.temperature == 0) {
        if (!masked) {
            return static_cast<std::int32_t>(best);
        }
        std::int32_t masked_best = ids.front();
        for (const std::int32_t i : ids) {
            masked_best =
                logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(masked_best)] ? i : masked_best;
        }
        return masked_best;
    }

    std::vector<double>& v = scratch.v;
    v.resize(n);
    const double t = s.temperature;
    if (masked) {
        for (const std::int32_t i : ids) {
            v[static_cast<std::size_t>(i)] = static_cast<double>(logits[static_cast<std::size_t>(i)]) / t;
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = static_cast<double>(logits[i]) / t;
        }
        ids.resize(n);
        std::iota(ids.begin(), ids.end(), 0);
    }
    // (v desc, id asc): l for the top_k cut, then p for the prefix and the draw.
    const auto first = [&v](std::int32_t a, std::int32_t b) {
        const double va = v[static_cast<std::size_t>(a)], vb = v[static_cast<std::size_t>(b)];
        return va > vb || (va == vb && a < b);
    };
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < ids.size()) {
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

SampleReads plan_sample_reads(std::span<const RowSample> entries, int rows, int h_row, bool chunk) {
    SampleReads r;
    r.device_offset = chunk ? rows - 1 : 0;
    int id_min = rows, id_max = -1, logit_min = rows, logit_max = -1;
    for (const RowSample& e : entries) {
        if (e.row < 0 || e.row >= rows) {
            throw std::invalid_argument(
                "sample: row " + std::to_string(e.row) + " is outside the step's " + std::to_string(rows) + " rows");
        }
        if (chunk && e.row != rows - 1) {
            throw std::invalid_argument(
                "sample: row " + std::to_string(e.row) + " after a chunk; only its last row " +
                std::to_string(rows - 1) + " has logits");
        }
        check_sampling(e.sampling);
        if (e.sampling.temperature == 0 && e.allowed.empty()) {
            id_min = std::min(id_min, e.row);
            id_max = std::max(id_max, e.row);
            r.rows_argmax = r.rows_argmax || e.row != h_row;
        } else {
            logit_min = std::min(logit_min, e.row);
            logit_max = std::max(logit_max, e.row);
        }
    }
    if (id_max >= 0) {
        r.ids_from = r.rows_argmax ? SampleReads::From::argmax_rows : SampleReads::From::argmax_out;
        r.id_first = id_min;
        r.id_count = id_max - id_min + 1;
    }
    if (logit_max >= 0) {
        r.logit_first = logit_min;
        r.logit_count = logit_max - logit_min + 1;
    }
    return r;
}

void sample_rows(
    std::span<const RowSample> entries,
    std::span<const std::uint32_t> ids,
    int id_first,
    std::span<const float> logits,
    int logit_first,
    std::span<std::int32_t> out,
    std::size_t vocab) {
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const RowSample& e = entries[i];
        if (e.sampling.temperature == 0 && e.allowed.empty()) {
            out[i] = static_cast<std::int32_t>(ids[static_cast<std::size_t>(e.row - id_first)]);
        } else {
            out[i] = sample_logits(
                logits.subspan(static_cast<std::size_t>(e.row - logit_first) * vocab, vocab),
                e.sampling,
                e.position,
                e.allowed);
        }
    }
}

}  // namespace ttiom::dense
