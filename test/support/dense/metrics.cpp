// SPDX-License-Identifier: Apache-2.0

#include "metrics.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

namespace ttiom::test::dense {

namespace {

void check_sizes(std::size_t a, std::size_t b, const char* what) {
    if (a != b) {
        throw std::invalid_argument(
            std::string(what) + ": sizes differ: " + std::to_string(a) + " and " + std::to_string(b));
    }
}

// golden.py's _finite_diff: the entries finite in both, and whether the non-finite ones agree.
struct FiniteDiff {
    std::vector<double> a, golden;
    bool nonfinite_equal = true;
};

FiniteDiff finite_diff(std::span<const float> a, std::span<const float> golden, const char* what) {
    check_sizes(a.size(), golden.size(), what);
    FiniteDiff out;
    out.a.reserve(a.size());
    out.golden.reserve(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool fa = std::isfinite(a[i]), fg = std::isfinite(golden[i]);
        if (fa && fg) {
            out.a.push_back(a[i]);
            out.golden.push_back(golden[i]);
        } else if (fa != fg || !(a[i] == golden[i] || (std::isnan(a[i]) && std::isnan(golden[i])))) {
            out.nonfinite_equal = false;
        }
    }
    return out;
}

double rel_l2_of(const FiniteDiff& f) {
    double diff = 0, norm = 0;
    for (std::size_t i = 0; i < f.a.size(); ++i) {
        const double d = f.a[i] - f.golden[i];
        diff += d * d;
        norm += f.golden[i] * f.golden[i];
    }
    if (norm == 0) {
        return diff == 0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(diff) / std::sqrt(norm);
}

double max_abs_of(const FiniteDiff& f) {
    double m = 0;
    for (std::size_t i = 0; i < f.a.size(); ++i) {
        m = std::max(m, std::abs(f.a[i] - f.golden[i]));
    }
    return m;
}

double pcc_of(const FiniteDiff& f) {
    const auto n = static_cast<double>(f.a.size());
    double ma = 0, mg = 0;
    for (std::size_t i = 0; i < f.a.size(); ++i) {
        ma += f.a[i];
        mg += f.golden[i];
    }
    ma /= n;
    mg /= n;
    double sab = 0, saa = 0, sgg = 0;
    for (std::size_t i = 0; i < f.a.size(); ++i) {
        const double da = f.a[i] - ma, dg = f.golden[i] - mg;
        sab += da * dg;
        saa += da * da;
        sgg += dg * dg;
    }
    if (saa == 0 || sgg == 0) {
        return f.a == f.golden ? 1.0 : 0.0;
    }
    return sab / std::sqrt(saa * sgg);
}

// log_softmax of one row in double, as torch computes it: x - max - log(sum exp(x - max)).
std::vector<double> log_softmax(std::span<const float> row) {
    double m = -std::numeric_limits<double>::infinity();
    for (float x : row) {
        m = std::max(m, static_cast<double>(x));
    }
    double sum = 0;
    for (float x : row) {
        sum += std::exp(static_cast<double>(x) - m);
    }
    const double shift = m + std::log(sum);
    std::vector<double> out(row.size());
    for (std::size_t i = 0; i < row.size(); ++i) {
        out[i] = static_cast<double>(row[i]) - shift;
    }
    return out;
}

std::size_t row_count(std::size_t a, std::size_t golden, std::int64_t vocab, const char* what) {
    check_sizes(a, golden, what);
    if (vocab <= 0 || a % static_cast<std::size_t>(vocab) != 0) {
        throw std::invalid_argument(
            std::string(what) + ": " + std::to_string(a) + " logits are not rows of " + std::to_string(vocab));
    }
    return a / static_cast<std::size_t>(vocab);
}

void check_rows(std::int64_t a, std::int64_t b, std::int64_t c, const char* what) {
    if (a != b || a != c) {
        throw std::invalid_argument(
            std::string(what) + ": row counts differ: " + std::to_string(a) + ", " + std::to_string(b) + ", " +
            std::to_string(c));
    }
}

// Which of 0..n-1 a row of ids holds (ids < 0 dropped).
std::vector<bool> membership(std::span<const std::int64_t> ids, std::size_t n, const char* what) {
    std::vector<bool> out(n);
    for (std::int64_t id : ids) {
        if (id < 0) {
            continue;
        }
        if (static_cast<std::size_t>(id) >= n) {
            throw std::invalid_argument(
                std::string(what) + ": id " + std::to_string(id) + " is past the " + std::to_string(n) + " scores");
        }
        out[static_cast<std::size_t>(id)] = true;
    }
    return out;
}

// One row of golden.py's _ties and _set_rows, plus the counts topk_shared_fraction needs.
struct RowTies {
    bool unequal = false, untied = false;
    double gap = 0;  // relative
    std::int64_t k = 0, common = 0, golden_only_tied = 0, other_only_tied = 0;
};

RowTies row_ties(const std::vector<bool>& g, const std::vector<bool>& o, std::span<const float> scores, double tol) {
    RowTies r;
    std::int64_t other_k = 0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        r.k += g[i] ? 1 : 0;
        other_k += o[i] ? 1 : 0;
        r.common += g[i] && o[i] ? 1 : 0;
    }
    std::vector<float> sorted(scores.begin(), scores.end());
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    const double kth = sorted.empty() ? 0.0 : sorted[static_cast<std::size_t>(std::max<std::int64_t>(r.k - 1, 0))];
    double scale = 0;
    for (float s : scores) {
        if (std::isfinite(s)) {
            scale = std::max(scale, std::abs(static_cast<double>(s)));
        }
    }
    bool all_tied = true;
    double gap = 0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        if (g[i] == o[i]) {
            continue;
        }
        r.unequal = true;
        const double s = scores[i];
        const double dist = std::abs(s - kth);
        const bool tied = s == kth || dist <= tol * scale;
        all_tied = all_tied && tied;
        (g[i] ? r.golden_only_tied : r.other_only_tied) += tied ? 1 : 0;
        if (std::isfinite(dist)) {
            gap = std::max(gap, dist);
        }
    }
    r.untied = !(r.k == other_k && all_tied);
    r.gap = gap / std::max(scale, 1e-30);
    return r;
}

template <class F>
void for_each_row(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& scores,
    double tol,
    const char* what,
    F&& f) {
    check_rows(golden_idx.rows(), other_idx.rows(), scores.rows(), what);
    const auto n = static_cast<std::size_t>(scores.row_size());
    for (std::int64_t r = 0; r < scores.rows(); ++r) {
        f(r,
          row_ties(membership(golden_idx.row(r), n, what), membership(other_idx.row(r), n, what), scores.row(r), tol));
    }
}

// Valid ids of a row, sorted.
std::vector<std::int64_t> id_set(std::span<const std::int64_t> ids) {
    std::vector<std::int64_t> out;
    for (std::int64_t id : ids) {
        if (id >= 0) {
            out.push_back(id);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::int64_t floor_div(std::int64_t a, std::int64_t b) {
    return a / b - ((a % b != 0) && ((a < 0) != (b < 0)) ? 1 : 0);
}

}  // namespace

double rel_l2(std::span<const float> a, std::span<const float> golden) {
    return rel_l2_of(finite_diff(a, golden, "rel_l2"));
}

double max_abs(std::span<const float> a, std::span<const float> golden) {
    return max_abs_of(finite_diff(a, golden, "max_abs"));
}

double pcc(std::span<const float> a, std::span<const float> golden) { return pcc_of(finite_diff(a, golden, "pcc")); }

bool nonfinite_equal(std::span<const float> a, std::span<const float> golden) {
    return finite_diff(a, golden, "nonfinite_equal").nonfinite_equal;
}

Metrics compare(std::span<const float> a, std::span<const float> golden) {
    const FiniteDiff f = finite_diff(a, golden, "compare");
    return {rel_l2_of(f), max_abs_of(f), pcc_of(f), f.nonfinite_equal};
}

std::int64_t argmax(std::span<const float> row) {
    if (row.empty()) {
        throw std::invalid_argument("argmax: empty row");
    }
    return std::max_element(row.begin(), row.end()) - row.begin();
}

std::vector<double> kl_full_vocab(
    std::span<const float> golden_logits, std::span<const float> logits, std::int64_t vocab) {
    const std::size_t rows = row_count(golden_logits.size(), logits.size(), vocab, "kl_full_vocab");
    const auto v = static_cast<std::size_t>(vocab);
    std::vector<double> out(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        const auto lp = log_softmax(golden_logits.subspan(r * v, v));
        const auto lq = log_softmax(logits.subspan(r * v, v));
        double sum = 0;
        for (std::size_t i = 0; i < v; ++i) {
            sum += std::exp(lp[i]) * (lp[i] - lq[i]);
        }
        out[r] = sum;
    }
    return out;
}

double top1_agreement(std::span<const float> golden_logits, std::span<const float> logits, std::int64_t vocab) {
    const std::size_t rows = row_count(golden_logits.size(), logits.size(), vocab, "top1_agreement");
    const auto v = static_cast<std::size_t>(vocab);
    std::size_t same = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        same += argmax(golden_logits.subspan(r * v, v)) == argmax(logits.subspan(r * v, v)) ? 1 : 0;
    }
    return rows == 0 ? 0.0 : static_cast<double>(same) / static_cast<double>(rows);
}

SetStats SetRows::stats() const {
    SetStats s;
    s.rows = static_cast<std::int64_t>(unequal.size());
    for (std::size_t r = 0; r < unequal.size(); ++r) {
        s.unequal += unequal[r] ? 1 : 0;
        if (untied[r]) {
            ++s.untied;
            s.gap = std::max(s.gap, gap[r]);
        }
    }
    return s;
}

SetRows compare_topk_sets(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol) {
    SetRows out;
    for_each_row(golden_idx, other_idx, other_scores, tol, "compare_topk_sets", [&](std::int64_t, const RowTies& t) {
        out.unequal.push_back(t.unequal);
        out.untied.push_back(t.untied);
        out.gap.push_back(t.gap);
    });
    return out;
}

std::vector<bool> topk_sets_equal_modulo_ties(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol) {
    std::vector<bool> out = compare_topk_sets(golden_idx, other_idx, other_scores, tol).untied;
    out.flip();
    return out;
}

SetRows compare_attn_topk(
    const AttnTopk& golden, const AttnTopk& other, const HostTensor<float>& index_scores, double tol) {
    check_rows(golden.window.rows(), other.window.rows(), golden.compressed.rows(), "compare_attn_topk");
    SetRows out = compare_topk_sets(golden.compressed, other.compressed, index_scores, tol);
    for (std::int64_t r = 0; r < golden.window.rows(); ++r) {
        if (id_set(golden.window.row(r)) != id_set(other.window.row(r))) {
            const auto i = static_cast<std::size_t>(r);
            out.unequal[i] = true;
            out.untied[i] = true;
        }
    }
    return out;
}

SetRows compare_candidates(
    const HostTensor<std::int64_t>& golden_mask,
    const HostTensor<std::int64_t>& other_mask,
    const HostTensor<float>& index_scores,
    std::span<const std::int64_t> positions,
    int ratio,
    int block) {
    const std::int64_t rows = index_scores.rows();
    check_rows(golden_mask.rows(), other_mask.rows(), rows, "compare_candidates");
    check_rows(rows, rows, static_cast<std::int64_t>(positions.size()), "compare_candidates positions");
    if (ratio <= 0 || block <= 0 || golden_mask.row_size() != index_scores.row_size() ||
        other_mask.row_size() != index_scores.row_size()) {
        throw std::invalid_argument("compare_candidates: bad ratio, block or mask width");
    }
    const std::int64_t width = index_scores.row_size();
    const std::int64_t blocks = (width + block - 1) / block;
    HostTensor<std::int64_t> golden_b{{rows, blocks}, {}}, other_b{{rows, blocks}, {}};
    HostTensor<float> scores_b{{rows, blocks}, {}};
    for (std::int64_t r = 0; r < rows; ++r) {
        const auto g = golden_mask.row(r), o = other_mask.row(r);
        const auto s = index_scores.row(r);
        const std::int64_t last = floor_div(floor_div(positions[static_cast<std::size_t>(r)] + 1, ratio) - 1, block);
        for (std::int64_t b = 0; b < blocks; ++b) {
            bool in_g = false, in_o = false;
            float score = -std::numeric_limits<float>::infinity();
            for (std::int64_t i = b * block; i < std::min(width, (b + 1) * block); ++i) {
                const auto j = static_cast<std::size_t>(i);
                in_g = in_g || g[j] != 0;
                in_o = in_o || o[j] != 0;
                score = std::max(score, s[j]);
            }
            golden_b.data.push_back(in_g ? b : -1);
            other_b.data.push_back(in_o ? b : -1);
            scores_b.data.push_back(b == last ? std::numeric_limits<float>::infinity() : score);
        }
    }
    return compare_topk_sets(golden_b, other_b, scores_b, 0);
}

double topk_shared_fraction(
    const HostTensor<std::int64_t>& golden_idx,
    const HostTensor<std::int64_t>& other_idx,
    const HostTensor<float>& other_scores,
    double tol) {
    double sum = 0;
    std::int64_t counted = 0;
    for_each_row(golden_idx, other_idx, other_scores, tol, "topk_shared_fraction", [&](std::int64_t, const RowTies& t) {
        if (t.k > 0) {
            sum += static_cast<double>(t.common + std::min(t.golden_only_tied, t.other_only_tied)) /
                   static_cast<double>(t.k);
            ++counted;
        }
    });
    return counted == 0 ? 0.0 : sum / static_cast<double>(counted);
}

}  // namespace ttiom::test::dense
