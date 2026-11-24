// SPDX-License-Identifier: Apache-2.0

// HEAD's host sampling (HEAD spec § Sampling): sample_key against splitmix64 values computed independently, the
// exact rules on small logits, and chi-square tests of 10,000 draws per setting on golden logits (s2's prefill
// positions 199 and 100) against the distribution this file computes from the definition, with a full sort in double.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "dense/sampling.hpp"
#include "golden.hpp"

using ttiom::dense::plan_sample_reads;
using ttiom::dense::RowSample;
using ttiom::dense::sample_key;
using ttiom::dense::sample_logits;
using ttiom::dense::sample_rows;
using ttiom::dense::SampleReads;
using ttiom::dense::Sampling;
using namespace ttiom::test::dense;

namespace {

// Equal maxima at a and b (a < b), everything else lower.
std::vector<float> tie(std::size_t n, std::size_t a, std::size_t b) {
    std::vector<float> v(n, -1.0f);
    v[a] = 2.0f;
    v[b] = 2.0f;
    return v;
}

// The exact distribution of § Sampling, from the definition: a full sort by (l desc, id asc) for top_k, the
// normalized softmax, a full sort by (p desc, id asc) for top_p, renormalized. Probabilities by id.
// With `allowed` (one flag per id), only the allowed ids take part, as if the others were −∞.
std::vector<double> exact_distribution(
    std::span<const float> logits, const Sampling& s, const std::vector<bool>& allowed = {}) {
    const std::size_t n = logits.size();
    std::vector<double> l(n);
    for (std::size_t i = 0; i < n; ++i) {
        l[i] = static_cast<double>(logits[i]) / s.temperature;
    }
    std::vector<std::size_t> ids;
    for (std::size_t i = 0; i < n; ++i) {
        if (allowed.empty() || allowed[i]) {
            ids.push_back(i);
        }
    }
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < ids.size()) {
        ids.resize(static_cast<std::size_t>(s.top_k));
    }
    const double max = l[ids.front()];
    std::vector<double> p(n, 0.0);
    double sum = 0;
    for (const std::size_t i : ids) {
        p[i] = std::exp(l[i] - max);
        sum += p[i];
    }
    for (const std::size_t i : ids) {
        p[i] /= sum;
    }
    if (s.top_p < 1.0f) {
        std::sort(
            ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
        double cum = 0;
        std::size_t keep = 0;
        while (keep < ids.size() && cum < s.top_p) {
            cum += p[ids[keep++]];
        }
        std::vector<double> q(n, 0.0);
        for (std::size_t k = 0; k < keep; ++k) {
            q[ids[k]] = p[ids[k]] / cum;
        }
        return q;
    }
    return p;
}

// The regularized upper incomplete gamma Q(a, x) (Numerical Recipes' gammq): the series below a + 1, Lentz's
// continued fraction above. The chi-square p of a statistic x with df degrees of freedom is Q(df / 2, x / 2).
double gamma_q(double a, double x) {
    if (x <= 0) {
        return 1.0;
    }
    const double lead = (a * std::log(x)) - x - std::lgamma(a);
    if (x < a + 1) {
        double term = 1.0 / a, sum = term;
        for (int n = 1; n < 10'000 && std::abs(term) > std::abs(sum) * 1e-16; ++n) {
            term *= x / (a + n);
            sum += term;
        }
        return 1.0 - (sum * std::exp(lead));
    }
    constexpr double tiny = 1e-300;
    double b = x + 1 - a, c = 1 / tiny, d = 1 / b, h = d;
    for (int i = 1; i < 10'000; ++i) {
        const double an = -i * (i - a);
        b += 2;
        d = (an * d) + b;
        d = std::abs(d) < tiny ? tiny : d;
        c = b + (an / c);
        c = std::abs(c) < tiny ? tiny : c;
        d = 1 / d;
        const double delta = d * c;
        h *= delta;
        if (std::abs(delta - 1) < 1e-16) {
            break;
        }
    }
    return std::exp(lead) * h;
}

struct ChiSquare {
    double statistic;
    int df;
    double p;
};

// Bins of expected count >= 5 each, the rest merged into one (into the smallest bin if that one is still < 5).
ChiSquare chi_square(std::span<const std::int64_t> counts, std::span<const double> prob, std::int64_t draws) {
    std::vector<std::pair<double, double>> bins;  // (expected, observed)
    double rest_e = 0, rest_o = 0;
    for (std::size_t i = 0; i < prob.size(); ++i) {
        const double e = prob[i] * static_cast<double>(draws);
        if (e >= 5) {
            bins.emplace_back(e, static_cast<double>(counts[i]));
        } else {
            rest_e += e;
            rest_o += static_cast<double>(counts[i]);
        }
    }
    if (rest_e >= 5 || bins.empty()) {
        bins.emplace_back(rest_e, rest_o);
    } else {
        auto smallest = std::min_element(bins.begin(), bins.end());
        smallest->first += rest_e;
        smallest->second += rest_o;
    }
    double x = 0;
    for (const auto& [e, o] : bins) {
        x += (o - e) * (o - e) / e;
    }
    const int df = static_cast<int>(bins.size()) - 1;
    return {x, df, df == 0 ? 1.0 : gamma_q(df / 2.0, x / 2.0)};  // one bin: nothing to test
}

// out[i] = f(i) for i in [0, n), on min(16, hardware_concurrency) threads, each a slice.
template <class F>
std::vector<std::int32_t> parallel_ids(std::int64_t n, F f) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
    const auto threads = static_cast<std::int64_t>(std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
    std::vector<std::jthread> pool;
    pool.reserve(static_cast<std::size_t>(threads));
    for (std::int64_t t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (std::int64_t i = n * t / threads; i < n * (t + 1) / threads; ++i) {
                ids[static_cast<std::size_t>(i)] = f(i);
            }
        });
    }
    pool.clear();  // joins
    return ids;
}

// Counts by id of sample_logits at positions [0, draws), masked by `allowed` (empty: unconstrained).
std::vector<std::int64_t> draw_counts(
    std::span<const float> logits, const Sampling& s, std::int64_t draws, std::span<const std::uint64_t> allowed = {}) {
    const std::vector<std::int32_t> ids =
        parallel_ids(draws, [&](std::int64_t p) { return sample_logits(logits, s, p, allowed); });
    std::vector<std::int64_t> counts(logits.size(), 0);
    for (const std::int32_t id : ids) {
        ++counts.at(static_cast<std::size_t>(id));
    }
    return counts;
}

// The mask of SampleRow::allowed over n ids: bit i % 64 of word i / 64 for each listed id.
std::vector<std::uint64_t> mask_of(std::size_t n, std::span<const std::size_t> ids) {
    std::vector<std::uint64_t> m((n + 63) / 64, 0);
    for (const std::size_t i : ids) {
        m[i / 64] |= std::uint64_t{1} << (i % 64);
    }
    return m;
}

bool bit(std::span<const std::uint64_t> m, std::int32_t id) {
    const auto i = static_cast<std::size_t>(id);
    return ((m[i / 64] >> (i % 64)) & 1U) != 0;
}

std::vector<bool> flags(std::size_t n, std::span<const std::uint64_t> m) {
    std::vector<bool> f(n);
    for (std::size_t i = 0; i < n; ++i) {
        f[i] = bit(m, static_cast<std::int32_t>(i));
    }
    return f;
}

// Synthetic logits over the full vocabulary: normal, sd 3, seeded.
std::vector<float> synthetic_logits(std::uint32_t seed) {
    std::vector<float> v(kVocab);
    std::mt19937 gen(seed);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (float& x : v) {
        x = d(gen);
    }
    return v;
}

// Golden s2 logits at a prefill position.
const std::vector<float>& s2_logits(std::int64_t position) {
    static std::map<std::int64_t, std::vector<float>> rows;
    auto it = rows.find(position);
    if (it == rows.end()) {
        const Golden g = Golden::open("s2");
        it = rows.emplace(position, g.rows(kTop, "logits", position, 1).data).first;
    }
    return it->second;
}

const std::vector<float>& s2_last_logits() { return s2_logits(199); }

// The Acceptance's row, s2's last prefill position 199, is all but one-hot (p ≈ 1 − 2e-6 at T = 1), so its test has
// one bin and df 0. Position 100 (top p ≈ 0.45, 52 ids of expected count >= 5 at T = 1) is the one that tests the
// draw's distribution.
// With `allowed`, the draws are masked and the distribution is renormalized over the allowed ids.
void check_chi_square(
    const char* what,
    const Sampling& s,
    std::span<const std::int64_t> positions = std::array<std::int64_t, 2>{199, 100},
    std::span<const std::uint64_t> allowed = {}) {
    constexpr std::int64_t draws = 10'000;
    for (const std::int64_t position : positions) {
        CAPTURE(position);
        const std::vector<float>& logits = s2_logits(position);
        REQUIRE(logits.size() == std::size_t{kVocab});
        const std::vector<double> prob =
            exact_distribution(logits, s, allowed.empty() ? std::vector<bool>{} : flags(kVocab, allowed));
        const std::vector<std::int64_t> counts = draw_counts(logits, s, draws, allowed);
        for (std::size_t i = 0; i < prob.size(); ++i) {
            if (prob[i] == 0) {
                REQUIRE_MESSAGE(counts[i] == 0, what, ": id ", i, " drawn outside the support");
            }
        }
        const ChiSquare c = chi_square(counts, prob, draws);
        std::clog << "sampling chi-square, " << what << ", s2 logits at " << position << ": statistic " << c.statistic
                  << ", df " << c.df << ", p " << c.p << "\n";
        CHECK_MESSAGE(c.p >= 0.01, what, ": chi-square ", c.statistic, " df ", c.df, " p ", c.p);
        if (position == 100) {
            CHECK(c.df >= 2);  // top_p 0.9 at T 0.7 keeps 3 ids
        }
    }
}

// 32 rows of synthetic logits (normal, sd 3), seeded; rows 4 and 8 greedy-tied at (3, kVocab - 1) and
// (70,000, 70,001) above every other logit of their row.
std::vector<float> rows_logits() {
    std::vector<float> v(std::size_t{32} * kVocab);
    std::mt19937 gen(7);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (float& x : v) {
        x = d(gen);
    }
    for (const auto [row, a, b] : {std::array<std::size_t, 3>{4, 3, kVocab - 1}, {8, 70'000, 70'001}}) {
        v[row * kVocab + a] = 100.0f;
        v[row * kVocab + b] = 100.0f;
    }
    return v;
}

// The settings cycle of acceptance.md: greedy, T 1, (T 0.7, top_p 0.9, top_k 40), (T 0.8, top_p 0.95).
Sampling cycle_settings(int row) {
    const auto seed = std::uint64_t{1} + static_cast<std::uint64_t>(row);
    switch (row % 4) {
        case 0: return Sampling{.temperature = 0.0f, .seed = seed};
        case 1: return Sampling{.temperature = 1.0f, .seed = seed};
        case 2: return Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = seed};
        default: return Sampling{.temperature = 0.8f, .top_p = 0.95f, .seed = seed};
    }
}

// The head's host part on `logits` (32 rows at R = 32, H row 31): plan the reads, take the read spans from `logits`
// (the id span as the device argmax would give it: the lowest id among a row's maxima), sample.
std::vector<std::int32_t> sample_list(std::span<const float> logits, std::span<const RowSample> list) {
    const SampleReads r = plan_sample_reads(list, 32, 31, false);
    std::vector<std::uint32_t> ids;
    for (int row = r.id_first; row < r.id_first + r.id_count; ++row) {
        ids.push_back(
            static_cast<std::uint32_t>(argmax(logits.subspan(static_cast<std::size_t>(row) * kVocab, kVocab))));
    }
    const auto read = logits.subspan(
        static_cast<std::size_t>(r.logit_first) * kVocab, static_cast<std::size_t>(r.logit_count) * kVocab);
    std::vector<std::int32_t> out(list.size());
    sample_rows(list, ids, r.id_first, read, r.logit_first, out, kVocab);
    return out;
}

}  // namespace

TEST_SUITE("head sampling") {
    TEST_CASE("sample_key: splitmix64 of the seed and splitmix64 of the position") {
        // Values from a Python splitmix64 (head-plan-facts.md); splitmix64(0) = 0xE220A8397B1DCDAF is the published
        // first output for seed 0.
        CHECK(sample_key(0, 0) == 0xA706DD2F4D197E6FULL);
        CHECK(sample_key(1, 0) == 0x08B4FDA8C892B50EULL);
        CHECK(sample_key(1, 1) == 0xE9FD6049D65AF21EULL);
        CHECK(sample_key(1, 9999) == 0x1D2925BE067455EFULL);
        CHECK(sample_key(42, -1) == 0x3BBA41B6BB9F1EACULL);
    }

    TEST_CASE("sample_logits: the draw's u over 100 equal logits") {
        // Equal p: id = floor(u · 100), u = (splitmix64(sample_key) >> 11) · 2^-53 from the same Python values, all
        // far from a bin edge.
        const std::vector<float> flat(100, 0.5f);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 0}, 0) == 13);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 0) == 26);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 1) == 34);
        CHECK(sample_logits(flat, Sampling{.temperature = 1.0f, .seed = 1}, 9999) == 27);
        CHECK(sample_logits(flat, Sampling{.temperature = 2.0f, .seed = 42}, -1) == 45);
    }

    TEST_CASE("sample_logits: temperature 0 is the argmax, ties to the lower id") {
        const Sampling greedy{.temperature = 0.0f};
        CHECK(sample_logits(tie(kVocab, 3, kVocab - 1), greedy, 0) == 3);
        CHECK(sample_logits(tie(kVocab, 70'000, 70'001), greedy, 5) == 70'000);
    }

    TEST_CASE("sample_logits: the same logits, settings, seed and position repeat") {
        // Position 100's row (52 bins at T = 1, see check_chi_square), where the drawn id depends on u; the last
        // prefill row is all but one-hot and would repeat by construction. A call on other logits between the two
        // leaves the sampler's scratch in another state.
        const std::vector<float>& logits = s2_logits(100);
        const std::vector<float>& other = s2_last_logits();
        for (const Sampling& s :
             {Sampling{.temperature = 1.0f, .seed = 1},
              Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1}}) {
            CAPTURE(s.temperature);
            std::vector<std::int32_t> ids;
            for (std::int64_t p = 0; p < 16; ++p) {
                CAPTURE(p);
                const std::int32_t first = sample_logits(logits, s, p);
                (void)sample_logits(other, s, p + 1);
                CHECK(sample_logits(logits, s, p) == first);
                ids.push_back(first);
            }
            std::sort(ids.begin(), ids.end());
            CHECK(std::unique(ids.begin(), ids.end()) - ids.begin() > 1);  // the row is not one-hot under s
        }
        // A flat distribution makes the draw depend on u alone: different seeds differ somewhere.
        const std::vector<float> flat(1000, 0.0f);
        int differ = 0;
        for (std::int64_t p = 0; p < 16; ++p) {
            differ += sample_logits(flat, Sampling{.seed = 1}, p) != sample_logits(flat, Sampling{.seed = 2}, p);
        }
        CHECK(differ > 0);
    }

    TEST_CASE("sample_logits: top_k 1 and top_p 1e-9 return the argmax") {
        const std::vector<float>& logits = s2_last_logits();
        const auto argmax_id = static_cast<std::int32_t>(argmax(logits));
        for (std::int64_t p = 0; p < 64; ++p) {
            CAPTURE(p);
            CHECK(sample_logits(logits, Sampling{.top_k = 1, .seed = 1}, p) == argmax_id);
            CHECK(sample_logits(logits, Sampling{.top_p = 1e-9f, .seed = 1}, p) == argmax_id);
            CHECK(sample_logits(tie(kVocab, 70'000, 70'001), Sampling{.top_k = 1, .seed = 1}, p) == 70'000);
            CHECK(sample_logits(tie(kVocab, 3, kVocab - 1), Sampling{.top_p = 1e-9f, .seed = 1}, p) == 3);
        }
    }

    TEST_CASE("sample_logits: top_k 40 draws only the 40 ids first by (logit desc, id asc)") {
        // Many equal logits around the 40th place: the cut must take the lower ids among them.
        std::vector<float> logits(kVocab, 0.0f);
        for (std::size_t i = 0; i < 30; ++i) {
            logits[i * 4001] = 3.0f;  // 30 clear winners
        }
        for (std::size_t i = 0; i < 50; ++i) {
            logits[kVocab - 1 - (i * 997)] = 2.0f;  // 50 tied for the remaining 10 places
        }
        std::vector<std::size_t> ids(kVocab);
        std::iota(ids.begin(), ids.end(), std::size_t{0});
        std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
            return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
        });
        std::vector<bool> allowed(kVocab, false);
        for (std::size_t k = 0; k < 40; ++k) {
            allowed[ids[k]] = true;
        }
        const Sampling s{.temperature = 0.5f, .top_k = 40, .seed = 1};
        std::vector<bool> seen(kVocab, false);
        for (std::int64_t p = 0; p < 2000; ++p) {
            const std::int32_t id = sample_logits(logits, s, p);
            REQUIRE(allowed.at(static_cast<std::size_t>(id)));
            seen[static_cast<std::size_t>(id)] = true;
        }
        // The tied ones inside the cut are drawn too (p ≈ 0.4 % each, ≈ 8.6 draws expected of 2,000).
        CHECK(std::count(seen.begin(), seen.end(), true) == 40);
    }

    TEST_CASE("sample_logits: invalid settings and a non-finite logit throw") {
        const std::vector<float> logits(16, 0.0f);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.temperature = -0.1f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_k = -1}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_p = 0.0f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(sample_logits(logits, Sampling{.top_p = 1.5f}, 0), std::invalid_argument);
        CHECK_THROWS_AS(
            sample_logits(logits, Sampling{.top_p = std::numeric_limits<float>::quiet_NaN()}, 0),
            std::invalid_argument);
        CHECK_THROWS_AS(
            sample_logits(logits, Sampling{.temperature = std::numeric_limits<float>::quiet_NaN()}, 0),
            std::invalid_argument);
        CHECK_THROWS_AS(ttiom::dense::check_sampling(Sampling{.top_k = -1}), std::invalid_argument);
        std::vector<float> nan = logits;
        nan[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK_THROWS_AS(sample_logits(nan, Sampling{}, 0), std::runtime_error);
        CHECK_THROWS_AS(sample_logits(nan, Sampling{.temperature = 0.0f}, 0), std::runtime_error);
        std::vector<float> inf = logits;
        inf[3] = std::numeric_limits<float>::infinity();
        CHECK_THROWS_AS(sample_logits(inf, Sampling{}, 0), std::runtime_error);
    }

    TEST_CASE("chi-square: the upper incomplete gamma against the tables") {
        CHECK(gamma_q(0.5, 3.841 / 2) == doctest::Approx(0.05).epsilon(1e-3));
        CHECK(gamma_q(5.0, 18.307 / 2) == doctest::Approx(0.05).epsilon(1e-3));
        CHECK(gamma_q(50.0, 124.342 / 2) == doctest::Approx(0.05).epsilon(2e-3));  // df 100
    }

    // One s2 row a case, 10,000 full-vocabulary draws on 16 threads, exp-bound: 0.47-0.70 s at load 10 (io full avg60
    // 10-11), 2.3-3.6 s at load 57-70 (io 1-2); both rows in one case took up to 10.1 s at load 76
    // (005-SSD-STREAMING/HEAD-SAMPLING-CHI-SQUARE-TOP-P-10S-AT-LOAD-76).
    constexpr std::array<std::int64_t, 1> at199{199};
    constexpr std::array<std::int64_t, 1> at100{100};

    TEST_CASE("chi-square: temperature 0.7, s2 at 199") {
        check_chi_square("temperature 0.7", Sampling{.temperature = 0.7f, .seed = 1}, at199);
    }

    TEST_CASE("chi-square: temperature 0.7, s2 at 100") {
        check_chi_square("temperature 0.7", Sampling{.temperature = 0.7f, .seed = 1}, at100);
    }

    TEST_CASE("chi-square: top_k 40, s2 at 199") {
        check_chi_square("top_k 40", Sampling{.top_k = 40, .seed = 1}, at199);
    }

    TEST_CASE("chi-square: top_k 40, s2 at 100") {
        check_chi_square("top_k 40", Sampling{.top_k = 40, .seed = 1}, at100);
    }

    TEST_CASE("chi-square: top_p 0.9, s2 at 199") {
        check_chi_square("top_p 0.9", Sampling{.top_p = 0.9f, .seed = 1}, at199);
    }

    TEST_CASE("chi-square: top_p 0.9, s2 at 100") {
        check_chi_square("top_p 0.9", Sampling{.top_p = 0.9f, .seed = 1}, at100);
    }

    TEST_CASE("chi-square: temperature 0.7, top_k 40, top_p 0.9, s2 at 199") {
        check_chi_square("all three", Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1}, at199);
    }

    TEST_CASE("chi-square: temperature 0.7, top_k 40, top_p 0.9, s2 at 100") {
        check_chi_square("all three", Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1}, at100);
    }

    TEST_CASE("sample_logits mask: empty and all-ones masks give today's ids") {
        // 3 settings × 1,000 (seed, position) pairs × 2 full-vocabulary draws, on threads. The empty mask is the
        // parameter's default, so the unmasked call is it.
        const std::vector<float> logits = synthetic_logits(11);
        const std::vector<std::uint64_t> ones(kVocab / 64, ~std::uint64_t{0});
        REQUIRE(kVocab % 64 == 0);
        for (const Sampling& base :
             {Sampling{.temperature = 0.0f},
              Sampling{.temperature = 1.0f},
              Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40}}) {
            CAPTURE(base.temperature);
            const auto setting = [&](std::int64_t i) {
                Sampling s = base;
                s.seed = 1 + static_cast<std::uint64_t>(i);
                return s;
            };
            const std::vector<std::int32_t> all = parallel_ids(
                1'000, [&](std::int64_t i) { return sample_logits(logits, setting(i), (i * 37) - 5, ones); });
            const std::vector<std::int32_t> unmasked =
                parallel_ids(1'000, [&](std::int64_t i) { return sample_logits(logits, setting(i), (i * 37) - 5); });
            CHECK(all == unmasked);
        }
    }

    TEST_CASE("sample_logits mask: a masked id is never drawn") {
        const std::vector<float> logits = synthetic_logits(12);
        std::vector<std::size_t> half;
        std::mt19937 gen(3);
        for (std::size_t i = 0; i < kVocab; ++i) {
            if ((gen() & 1U) != 0) {
                half.push_back(i);
            }
        }
        std::vector<std::size_t> word(64);
        std::iota(word.begin(), word.end(), std::size_t{64} * 1'000);
        const std::vector<std::vector<std::size_t>> sets{{77'777}, {5, kVocab - 1}, word, half};
        for (const std::vector<std::size_t>& ids : sets) {
            CAPTURE(ids.size());
            const std::vector<std::uint64_t> m = mask_of(kVocab, ids);
            const std::vector<std::int32_t> got = parallel_ids(1'000, [&](std::int64_t p) {
                return sample_logits(logits, Sampling{.temperature = 1.0f, .seed = 9}, p, m);
            });
            for (const std::int32_t id : got) {
                REQUIRE(bit(m, id));
            }
        }
        // One allowed id is the only answer at every temperature.
        const std::vector<std::uint64_t> one = mask_of(kVocab, std::vector<std::size_t>{77'777});
        for (const Sampling& s :
             {Sampling{.temperature = 0.0f},
              Sampling{.temperature = 0.3f, .seed = 2},
              Sampling{.temperature = 1.0f, .seed = 3},
              Sampling{.temperature = 4.0f, .top_p = 0.5f, .top_k = 3, .seed = 4}}) {
            CAPTURE(s.temperature);
            for (std::int64_t p = 0; p < 16; ++p) {
                CHECK(sample_logits(logits, s, p, one) == 77'777);
            }
        }
    }

    TEST_CASE("sample_logits mask: temperature 0 is the masked argmax, ties to the lower id") {
        std::vector<float> logits(kVocab, -1.0f);
        logits[10] = 9.0f;      // masked, the highest
        logits[500] = 4.0f;     // allowed, tied
        logits[90'000] = 4.0f;  // allowed, tied
        logits[600] = 3.0f;     // allowed
        const std::vector<std::uint64_t> m = mask_of(kVocab, std::vector<std::size_t>{90'000, 600, 500, 7});
        CHECK(sample_logits(logits, Sampling{.temperature = 0.0f}, 0, m) == 500);
        CHECK(sample_logits(logits, Sampling{.temperature = 0.0f}, 0) == 10);
        // Against a brute-force masked argmax over synthetic logits and a random half mask.
        const std::vector<float> synth = synthetic_logits(13);
        std::vector<std::size_t> half;
        std::mt19937 gen(4);
        for (std::size_t i = 0; i < kVocab; ++i) {
            if ((gen() & 1U) != 0) {
                half.push_back(i);
            }
        }
        const std::vector<std::uint64_t> hm = mask_of(kVocab, half);
        std::size_t want = half.front();
        for (const std::size_t i : half) {
            want = synth[i] > synth[want] ? i : want;
        }
        CHECK(sample_logits(synth, Sampling{.temperature = 0.0f}, 0, hm) == static_cast<std::int32_t>(want));
    }

    TEST_CASE("sample_logits mask: top_k is cut over the allowed ids") {
        // 10 allowed ids; the top 3 by (logit desc, id asc) are 40 (5), 30 and 90'000 (4, tied with 95'000, which
        // loses on its id); masked ids around them are higher still.
        std::vector<float> logits(kVocab, 0.0f);
        const std::vector<std::size_t> ids{3, 30, 40, 41, 300, 3'000, 50'000, 90'000, 95'000, 120'000};
        for (const auto [id, l] : std::vector<std::pair<std::size_t, float>>{
                 {40, 5.0f}, {30, 4.0f}, {90'000, 4.0f}, {95'000, 4.0f}, {3, 3.0f}, {41, 3.5f}}) {
            logits[id] = l;
        }
        for (const std::size_t masked : {std::size_t{1}, std::size_t{31}, std::size_t{89'999}}) {
            logits[masked] = 8.0f;
        }
        const std::vector<std::uint64_t> m = mask_of(kVocab, ids);
        const std::vector<std::int32_t> got = parallel_ids(1'000, [&](std::int64_t p) {
            return sample_logits(logits, Sampling{.temperature = 1.0f, .top_k = 3, .seed = 5}, p, m);
        });
        std::map<std::int32_t, int> seen;
        for (const std::int32_t id : got) {
            ++seen[id];
        }
        CHECK(seen.size() == 3);
        CHECK(seen.contains(40));
        CHECK(seen.contains(30));
        CHECK(seen.contains(90'000));
    }

    // 10,000 draws over 43,094 allowed ids each, on threads.
    TEST_CASE("chi-square mask: every third id, renormalized over the allowed ids") {
        std::vector<std::size_t> thirds;
        for (std::size_t i = 0; i < kVocab; i += 3) {
            thirds.push_back(i);
        }
        const std::vector<std::uint64_t> m = mask_of(kVocab, thirds);
        check_chi_square("masked, temperature 1", Sampling{.seed = 1}, at100, m);
        // With top_p 0.9 the masked row keeps one id (df 0), so the cut is tested with top_k alone.
        check_chi_square(
            "masked, temperature 0.7, top_k 40", Sampling{.temperature = 0.7f, .top_k = 40, .seed = 1}, at100, m);
    }

    TEST_CASE("sample_logits mask: a mask of the wrong size or with no allowed id throws") {
        const std::vector<float> logits(100, 0.0f);  // 2 words; bits 100-127 lie past the logits
        for (const Sampling& s : {Sampling{.temperature = 0.0f}, Sampling{.seed = 1}}) {
            CAPTURE(s.temperature);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{1}), std::invalid_argument);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{1, 0, 0}), std::invalid_argument);
            CHECK_THROWS_AS(sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, 0}), std::invalid_argument);
            CHECK_THROWS_AS(
                sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, ~std::uint64_t{0} << 36}),
                std::invalid_argument);
            // Bits past the logits are ignored: id 99 is the only allowed one.
            CHECK(sample_logits(logits, s, 0, std::vector<std::uint64_t>{0, ~std::uint64_t{0} << 35}) == 99);
            std::vector<float> nan = logits;
            nan[7] = std::numeric_limits<float>::quiet_NaN();  // masked
            CHECK_THROWS_AS(sample_logits(nan, s, 0, std::vector<std::uint64_t>{1, 0}), std::runtime_error);
        }
    }

    TEST_CASE("sample_rows: each row's id equals that row sampled alone") {
        const std::vector<float> logits = rows_logits();
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            list.push_back(RowSample{.row = row, .sampling = cycle_settings(row), .position = 1'000 + row});
        }
        std::vector<std::int32_t> want;
        want.reserve(list.size());
        for (const RowSample& e : list) {
            want.push_back(sample_logits(
                std::span<const float>(logits).subspan(static_cast<std::size_t>(e.row) * kVocab, kVocab),
                e.sampling,
                e.position));
        }
        CHECK(want[4] == 3);
        CHECK(want[8] == 70'000);
        CHECK(sample_list(logits, list) == want);
        std::vector<RowSample> reversed(list.rbegin(), list.rend());
        std::vector<std::int32_t> got = sample_list(logits, reversed);
        std::reverse(got.begin(), got.end());
        CHECK(got == want);
        for (const RowSample& e : list) {
            CAPTURE(e.row);
            CHECK(
                sample_list(logits, std::span(&e, 1)) ==
                std::vector<std::int32_t>{want[static_cast<std::size_t>(e.row)]});
        }
    }

    TEST_CASE("plan_sample_reads: rows and bytes") {
        const Sampling greedy{.temperature = 0.0f};
        const Sampling drawn{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
        const auto one = [](int row, Sampling s) { return std::vector<RowSample>{{row, s, 7}}; };

        SampleReads r = plan_sample_reads(one(31, greedy), 32, 31, false);  // greedy on the H row: v1's T
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_out);
        CHECK(r.id_first == 31);
        CHECK(r.id_bytes() == 4);
        CHECK(r.logit_count == 0);

        r = plan_sample_reads(one(31, drawn), 32, 31, false);  // non-greedy alone: one logits row
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.id_bytes() == 0);
        CHECK(r.logit_first == 31);
        CHECK(r.logit_bytes(kVocab) == 517'120);

        r = plan_sample_reads(one(3, greedy), 32, 31, false);  // greedy elsewhere: the rows argmax
        CHECK(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_rows);
        CHECK(r.id_first == 3);
        CHECK(r.id_bytes() == 4);

        std::vector<RowSample> all;
        for (int row = 31; row >= 0; --row) {
            all.push_back({row, greedy, row});
        }
        r = plan_sample_reads(all, 32, 31, false);
        CHECK(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_rows);
        CHECK(r.id_first == 0);
        CHECK(r.id_count == 32);
        CHECK(r.id_bytes() == 128);
        CHECK(r.logit_count == 0);

        // Mixed: greedy on 2, 9 and the H row; drawn on 5, 20, 12 (and 20 again).
        const std::vector<RowSample> mixed{
            {9, greedy, 0},
            {5, drawn, 0},
            {31, greedy, 0},
            {20, drawn, 0},
            {2, greedy, 0},
            {12, drawn, 0},
            {20, drawn, 1}};
        r = plan_sample_reads(mixed, 32, 31, false);
        CHECK(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_rows);
        CHECK(r.id_first == 2);
        CHECK(r.id_count == 30);
        CHECK(r.logit_first == 5);
        CHECK(r.logit_count == 16);
        CHECK(r.device_offset == 0);

        r = plan_sample_reads({}, 32, 31, false);
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK(r.id_bytes() == 0);
        CHECK(r.logit_bytes(kVocab) == 0);

        // After a 200-row chunk, row 199 is the H row (device row 0 of the head's path).
        r = plan_sample_reads(one(199, greedy), 200, 199, true);
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_out);
        CHECK(r.id_first == 199);
        CHECK(r.id_bytes() == 4);
        r = plan_sample_reads(one(199, drawn), 200, 199, true);
        CHECK(r.logit_first == 199);
        CHECK(r.logit_bytes(kVocab) == 517'120);
        CHECK(r.logit_first - r.device_offset == 0);
    }

    TEST_CASE("plan_sample_reads: masked entries read logits") {
        const Sampling greedy{.temperature = 0.0f};
        const Sampling drawn{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
        const std::vector<std::uint64_t> all((kVocab + 63) / 64, ~std::uint64_t{0});
        const std::span<const std::uint64_t> m = all;

        // Constrained greedy on the H row: its logits row, no ids.
        SampleReads r = plan_sample_reads(std::vector<RowSample>{{31, greedy, 7, m}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.id_bytes() == 0);
        CHECK(r.logit_first == 31);
        CHECK(r.logit_count == 1);
        CHECK(r.logit_bytes(kVocab) == 517'120);

        // Constrained greedy on 5 beside unconstrained greedy on the H row: argmax_out for 31 only.
        r = plan_sample_reads(std::vector<RowSample>{{5, greedy, 7, m}, {31, greedy, 7}}, 32, 31, false);
        CHECK(r.ids_from == SampleReads::From::argmax_out);
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.id_first == 31);
        CHECK(r.id_count == 1);
        CHECK(r.logit_first == 5);
        CHECK(r.logit_count == 1);

        // Unconstrained greedy on 5 beside constrained greedy on the H row: the rows argmax for 5 only.
        r = plan_sample_reads(std::vector<RowSample>{{5, greedy, 7}, {31, greedy, 7, m}}, 32, 31, false);
        CHECK(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_rows);
        CHECK(r.id_first == 5);
        CHECK(r.id_count == 1);
        CHECK(r.logit_first == 31);
        CHECK(r.logit_count == 1);

        // Rows 2, 9, 20, 30: unconstrained greedy, constrained greedy, drawn, constrained drawn.
        r = plan_sample_reads(
            std::vector<RowSample>{{2, greedy, 0}, {9, greedy, 0, m}, {20, drawn, 0}, {30, drawn, 0, m}},
            32,
            31,
            false);
        CHECK(r.rows_argmax);
        CHECK(r.ids_from == SampleReads::From::argmax_rows);
        CHECK(r.id_first == 2);
        CHECK(r.id_count == 1);
        CHECK(r.logit_first == 9);
        CHECK(r.logit_count == 22);

        // After a 100-row chunk: constrained greedy on its last row reads that row's logits.
        r = plan_sample_reads(std::vector<RowSample>{{99, greedy, 0, m}}, 100, 99, true);
        CHECK(r.ids_from == SampleReads::From::none);
        CHECK_FALSE(r.rows_argmax);
        CHECK(r.logit_first == 99);
        CHECK(r.logit_count == 1);
        CHECK(r.device_offset == 99);
    }

    TEST_CASE("sample_rows: masked entries equal sample_logits with their mask") {
        const std::vector<float> logits = rows_logits();
        const auto row_of = [&logits](int row) {
            return std::span<const float>(logits).subspan(static_cast<std::size_t>(row) * kVocab, kVocab);
        };
        // Per row: every id but the row's unmasked argmax (constrained greedy and drawn alike).
        std::vector<std::vector<std::uint64_t>> masks(32);
        for (int row = 0; row < 32; ++row) {
            masks[static_cast<std::size_t>(row)].assign((kVocab + 63) / 64, ~std::uint64_t{0});
            const auto a = static_cast<std::size_t>(argmax(row_of(row)));
            masks[static_cast<std::size_t>(row)][a / 64] &= ~(std::uint64_t{1} << (a % 64));
        }
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            // By row % 4: unconstrained greedy, unconstrained drawn, constrained greedy, constrained drawn.
            const bool masked = row % 4 >= 2;
            const auto seed = std::uint64_t{1} + static_cast<std::uint64_t>(row);
            const Sampling s = row % 2 == 0 ? Sampling{.temperature = 0.0f, .seed = seed}
                                            : Sampling{.temperature = 0.8f, .top_p = 0.95f, .seed = seed};
            list.push_back(RowSample{
                .row = row,
                .sampling = s,
                .position = 1'000 + row,
                .allowed = masked ? std::span<const std::uint64_t>(masks[static_cast<std::size_t>(row)])
                                  : std::span<const std::uint64_t>{}});
        }
        std::vector<std::int32_t> want;
        want.reserve(list.size());
        for (const RowSample& e : list) {
            want.push_back(sample_logits(row_of(e.row), e.sampling, e.position, e.allowed));
        }
        for (const int row : {2, 6, 10}) {  // constrained greedy: the masked argmax, not the row's argmax
            CAPTURE(row);
            CHECK(want[static_cast<std::size_t>(row)] != argmax(row_of(row)));
        }
        CHECK(want[0] == argmax(row_of(0)));
        CHECK(want[4] == 3);  // unconstrained greedy tie to the lower id, as before
        CHECK(sample_list(logits, list) == want);
        for (const RowSample& e : list) {
            CAPTURE(e.row);
            CHECK(
                sample_list(logits, std::span(&e, 1)) ==
                std::vector<std::int32_t>{want[static_cast<std::size_t>(e.row)]});
        }
    }

    TEST_CASE("plan_sample_reads: invalid lists throw before any read") {
        const Sampling greedy{.temperature = 0.0f};
        const auto plan = [](const std::vector<RowSample>& list, int rows, bool chunk) {
            (void)plan_sample_reads(list, rows, rows - 1, chunk);
        };
        CHECK_THROWS_AS(plan({{0, greedy, 0}, {-1, greedy, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{32, greedy, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{5, greedy, 0}}, 5, false), std::invalid_argument);  // a 5-row step's rows are 0-4
        CHECK_THROWS_AS(plan({{198, greedy, 0}}, 200, true), std::invalid_argument);
        CHECK_THROWS_AS(plan({{0, greedy, 0}}, 200, true), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, Sampling{.temperature = -1.0f}, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, greedy, 0}, {4, Sampling{.top_p = 0.0f}, 0}}, 32, false), std::invalid_argument);
        CHECK_THROWS_AS(plan({{3, Sampling{.top_k = -1}, 0}}, 32, false), std::invalid_argument);
        CHECK_NOTHROW(plan({{0, greedy, 0}, {31, greedy, 0}}, 32, false));
        CHECK_NOTHROW(plan({{199, greedy, 0}}, 200, true));
    }
}
