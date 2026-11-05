// SPDX-License-Identifier: Apache-2.0

// HEAD's host sampling (HEAD spec § Sampling): sample_key against splitmix64 values computed independently, the
// exact rules on small logits, and chi-square tests of 10,000 draws per setting on golden logits (s2's prefill
// positions 199 and 100) against the distribution this file computes from the definition, with a full sort in double.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "dense/sampling.hpp"
#include "golden.hpp"

using ttiom::dense::sample_key;
using ttiom::dense::sample_logits;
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
std::vector<double> exact_distribution(std::span<const float> logits, const Sampling& s) {
    const std::size_t n = logits.size();
    std::vector<double> l(n);
    for (std::size_t i = 0; i < n; ++i) {
        l[i] = static_cast<double>(logits[i]) / s.temperature;
    }
    std::vector<std::size_t> ids(n);
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
    if (s.top_k > 0 && static_cast<std::size_t>(s.top_k) < n) {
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

// Counts by id of sample_logits at positions [0, draws), on min(16, hardware_concurrency) threads, each a slice.
std::vector<std::int64_t> draw_counts(std::span<const float> logits, const Sampling& s, std::int64_t draws) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(draws));
    const auto n = static_cast<std::int64_t>(std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
    {
        std::vector<std::jthread> pool;
        pool.reserve(static_cast<std::size_t>(n));
        for (std::int64_t t = 0; t < n; ++t) {
            pool.emplace_back([&, t] {
                for (std::int64_t p = draws * t / n; p < draws * (t + 1) / n; ++p) {
                    ids[static_cast<std::size_t>(p)] = sample_logits(logits, s, p);
                }
            });
        }
    }
    std::vector<std::int64_t> counts(logits.size(), 0);
    for (const std::int32_t id : ids) {
        ++counts.at(static_cast<std::size_t>(id));
    }
    return counts;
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
void check_chi_square(const char* what, const Sampling& s) {
    constexpr std::int64_t draws = 10'000;
    for (const std::int64_t position : {std::int64_t{199}, std::int64_t{100}}) {
        CAPTURE(position);
        const std::vector<float>& logits = s2_logits(position);
        REQUIRE(logits.size() == std::size_t{kVocab});
        const std::vector<double> prob = exact_distribution(logits, s);
        const std::vector<std::int64_t> counts = draw_counts(logits, s, draws);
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

    // 10,000 full-vocabulary draws each, on threads (one core: ~5-8 s a setting).
    TEST_CASE("chi-square: temperature 0.7") {
        check_chi_square("temperature 0.7", Sampling{.temperature = 0.7f, .seed = 1});
    }

    TEST_CASE("chi-square: top_k 40") { check_chi_square("top_k 40", Sampling{.top_k = 40, .seed = 1}); }

    TEST_CASE("chi-square: top_p 0.9") { check_chi_square("top_p 0.9", Sampling{.top_p = 0.9f, .seed = 1}); }

    TEST_CASE("chi-square: temperature 0.7, top_k 40, top_p 0.9") {
        check_chi_square("all three", Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1});
    }
}
