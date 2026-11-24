// SPDX-License-Identifier: Apache-2.0

// FFN's host top-k, route_rows, on synthetic staging rows (FFN spec § Router): the scores are the last 384 columns,
// biased = score + bias picks the top k by descending biased score with ties to the lower id, and the weights are
// the picks' unbiased scores over their fp32 sum in pick order, times route_scale. Expected picks are written by
// hand; expected weights come from this file's own fp32 loop.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "dense/routing.hpp"

using ttiom::dense::route_rows;
using ttiom::dense::RouterParams;

namespace {

constexpr int kDim = 5120;
constexpr int kExperts = 384;
constexpr int kWidth = kDim + kExperts;
constexpr RouterParams kParams{.k = 6, .route_scale = 1.5f};

// rows staging rows: x columns hold junk that would win if read as scores; scores 0 unless set.
struct Staging {
    explicit Staging(int rows) : rows(rows), data(static_cast<std::size_t>(rows) * kWidth, 0.0f) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < kDim; ++c) {
                data[(static_cast<std::size_t>(r) * kWidth) + c] = 1000.0f + static_cast<float>(c);
            }
        }
    }
    float& score(int r, int id) { return data[(static_cast<std::size_t>(r) * kWidth) + kDim + id]; }
    int rows;
    std::vector<float> data;
};

struct Routed {
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
};

Routed route(const Staging& s, const std::vector<float>& bias) {
    Routed out{
        std::vector<std::int32_t>(static_cast<std::size_t>(s.rows) * kParams.k, -1),
        std::vector<float>(static_cast<std::size_t>(s.rows) * kParams.k, -1.0f)};
    route_rows(s.data, s.rows, bias, kParams, out.picks, out.weights);
    return out;
}

std::vector<std::int32_t> row_of(const std::vector<std::int32_t>& v, int r) {
    return {
        v.begin() + (static_cast<std::ptrdiff_t>(r) * kParams.k),
        v.begin() + (static_cast<std::ptrdiff_t>(r + 1) * kParams.k)};
}

// The Spec's weights for the given picks: unbiased scores, their fp32 sum in pick order, w / (sum + 1e-20f) × 1.5f.
std::vector<float> expected_weights(Staging& s, int r, const std::vector<std::int32_t>& picks) {
    float sum = 0.0f;
    for (const std::int32_t id : picks) {
        sum += s.score(r, id);
    }
    std::vector<float> w;
    w.reserve(picks.size());
    for (const std::int32_t id : picks) {
        w.push_back(s.score(r, id) / (sum + 1e-20f) * 1.5f);
    }
    return w;
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

std::span<const float> weights_of(const Routed& r, int row) {
    return std::span(r.weights).subspan(static_cast<std::size_t>(row) * kParams.k, kParams.k);
}

}  // namespace

TEST_CASE("route_rows: equal biased scores pick the lower id") {
    Staging s(1);
    for (const int id : {300, 7, 200, 9, 100, 50, 383, 0}) {
        s.score(0, id) = 0.5f;
    }
    const Routed got = route(s, std::vector<float>(kExperts, 0.0f));
    CHECK(row_of(got.picks, 0) == std::vector<std::int32_t>{0, 7, 9, 50, 100, 200});
}

TEST_CASE("route_rows: picks come in descending biased score") {
    Staging s(2);
    // Row 0: scores rise with id among a few; row 1: the bias decides the order.
    const std::vector<std::pair<int, float>> row0{
        {5, 0.1f}, {17, 0.9f}, {3, 0.4f}, {250, 0.7f}, {99, 0.2f}, {1, 0.8f}, {64, 0.3f}};
    for (const auto& [id, v] : row0) {
        s.score(0, id) = v;
    }
    std::vector<float> bias(kExperts, 0.0f);
    for (int id = 0; id < 6; ++id) {
        s.score(1, id) = 0.25f;
        bias[static_cast<std::size_t>(id)] = 0.01f * static_cast<float>(id);  // id 5 highest
    }
    const Routed got = route(s, bias);
    CHECK(row_of(got.picks, 0) == std::vector<std::int32_t>{17, 1, 250, 3, 64, 99});
    CHECK(row_of(got.picks, 1) == std::vector<std::int32_t>{5, 4, 3, 2, 1, 0});
}

TEST_CASE("route_rows: the bias changes the picks but not the weights") {
    Staging s(1);
    for (int id = 0; id < kExperts; ++id) {
        s.score(0, id) = 0.001f * static_cast<float>(id % 50);
    }
    const std::vector<float> zero(kExperts, 0.0f);
    const Routed plain = route(s, zero);
    REQUIRE(row_of(plain.picks, 0) == std::vector<std::int32_t>{49, 99, 149, 199, 249, 299});

    // A large bias on six low-score ids: they are picked, weighted by their own unbiased scores.
    std::vector<float> bias = zero;
    const std::vector<std::int32_t> boosted{3, 10, 20, 2, 11, 30};
    for (std::size_t j = 0; j < boosted.size(); ++j) {
        bias[static_cast<std::size_t>(boosted[j])] = 10.0f - static_cast<float>(j);
    }
    const Routed biased = route(s, bias);
    CHECK(row_of(biased.picks, 0) == boosted);
    CHECK(bitwise_equal(weights_of(biased, 0), expected_weights(s, 0, boosted)));

    // A bias equal on every id keeps the picks, and the weights bit for bit.
    const Routed shifted = route(s, std::vector<float>(kExperts, 0.125f));
    CHECK(row_of(shifted.picks, 0) == row_of(plain.picks, 0));
    CHECK(bitwise_equal(weights_of(shifted, 0), weights_of(plain, 0)));
}

TEST_CASE("route_rows: all-zero scores give finite zero weights") {
    Staging s(1);
    const Routed got = route(s, std::vector<float>(kExperts, 0.0f));
    CHECK(row_of(got.picks, 0) == std::vector<std::int32_t>{0, 1, 2, 3, 4, 5});
    for (const float w : weights_of(got, 0)) {
        CHECK(std::isfinite(w));
        CHECK(w == 0.0f);
    }
}

TEST_CASE("route_rows: the weights are w / (sum + 1e-20f) x 1.5f in fp32, bitwise, row by row") {
    Staging s(3);
    std::vector<float> bias(kExperts);
    for (int id = 0; id < kExperts; ++id) {
        bias[static_cast<std::size_t>(id)] = 1e-3f * static_cast<float>((id * 7) % 13);
    }
    for (int r = 0; r < s.rows; ++r) {
        for (int id = 0; id < kExperts; ++id) {
            // Distinct values with uneven mantissas, so the sum's rounding order matters.
            s.score(r, id) = 0.1f + (0.37f * static_cast<float>(((id * 131) + (r * 17)) % 383)) / 383.0f +
                             1e-7f * static_cast<float>(id);
        }
    }
    const Routed got = route(s, bias);
    for (int r = 0; r < s.rows; ++r) {
        CAPTURE(r);
        const std::vector<std::int32_t> picks = row_of(got.picks, r);
        // Independent top-k: each pick has the largest biased score left, ties to the lower id.
        std::vector<bool> taken(kExperts, false);
        for (const std::int32_t id : picks) {
            float best = -INFINITY;
            int best_id = -1;
            for (int j = 0; j < kExperts; ++j) {
                const float b = s.score(r, j) + bias[static_cast<std::size_t>(j)];
                if (!taken[static_cast<std::size_t>(j)] && b > best) {
                    best = b;
                    best_id = j;
                }
            }
            CHECK(id == best_id);
            taken[static_cast<std::size_t>(best_id)] = true;
        }
        CHECK(bitwise_equal(weights_of(got, r), expected_weights(s, r, picks)));
    }
}

TEST_CASE("route_rows: sizes that do not fit throw std::invalid_argument") {
    Staging s(2);
    const std::vector<float> bias(kExperts, 0.0f);
    std::vector<std::int32_t> picks(12);
    std::vector<float> weights(12);
    CHECK_NOTHROW(route_rows(s.data, 2, bias, kParams, picks, weights));
    CHECK_THROWS_AS(route_rows(s.data, 3, bias, kParams, picks, weights), std::invalid_argument);
    CHECK_THROWS_AS(route_rows(s.data, 0, bias, kParams, picks, weights), std::invalid_argument);
    CHECK_THROWS_AS(
        route_rows(std::span(s.data).first(s.data.size() - 1), 2, bias, kParams, picks, weights),
        std::invalid_argument);
    CHECK_THROWS_AS(route_rows(s.data, 2, bias, kParams, std::span(picks).first(11), weights), std::invalid_argument);
    CHECK_THROWS_AS(route_rows(s.data, 2, bias, kParams, picks, std::span(weights).first(11)), std::invalid_argument);
    const std::vector<float> wide(kWidth + 1, 0.0f);
    CHECK_THROWS_AS(route_rows(s.data, 2, wide, kParams, picks, weights), std::invalid_argument);
    CHECK_THROWS_AS(route_rows(s.data, 2, std::span(bias).first(5), kParams, picks, weights), std::invalid_argument);
}

TEST_CASE("route_rows: alternates (M = 12) leave picks and weights bitwise as M = k; ranks 7-12 by a full sort") {
    // Scores and bias on a coarse grid, so many biased scores tie and the lower-id rule decides.
    std::mt19937 rng(20261122);
    std::uniform_int_distribution<int> grid(0, 7);
    const int rows = 32;
    Staging s(rows);
    std::vector<float> bias(kExperts);
    for (float& b : bias) {
        b = 0.25f * static_cast<float>(grid(rng) % 3);
    }
    for (int r = 0; r < rows; ++r) {
        for (int id = 0; id < kExperts; ++id) {
            s.score(r, id) = 0.125f * static_cast<float>(1 + grid(rng));
        }
    }
    const Routed plain = route(s, bias);
    constexpr int kAlt = 6;
    std::vector<std::int32_t> picks(plain.picks.size(), -1), alts(static_cast<std::size_t>(rows) * kAlt, -1);
    std::vector<float> weights(plain.weights.size(), -1.0f), alt_w(alts.size(), -1.0f);
    route_rows(s.data, rows, bias, kParams, picks, weights, alts, alt_w);
    CHECK(picks == plain.picks);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        CHECK(std::bit_cast<std::uint32_t>(weights[i]) == std::bit_cast<std::uint32_t>(plain.weights[i]));
    }
    for (int r = 0; r < rows; ++r) {
        CAPTURE(r);
        std::vector<int> order(kExperts);
        for (int id = 0; id < kExperts; ++id) {
            order[static_cast<std::size_t>(id)] = id;
        }
        const auto biased = [&](int id) { return s.score(r, id) + bias[static_cast<std::size_t>(id)]; };
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return biased(a) > biased(b) || (biased(a) == biased(b) && a < b);
        });
        float sum = 0.0f;
        for (int j = 0; j < kParams.k; ++j) {
            CHECK(picks[(static_cast<std::size_t>(r) * kParams.k) + j] == order[static_cast<std::size_t>(j)]);
            sum += s.score(r, order[static_cast<std::size_t>(j)]);
        }
        for (int j = 0; j < kAlt; ++j) {
            const int id = order[static_cast<std::size_t>(kParams.k) + static_cast<std::size_t>(j)];
            const std::size_t at = (static_cast<std::size_t>(r) * kAlt) + j;
            CHECK(alts[at] == id);
            const float want = s.score(r, id) / (sum + 1e-20f) * kParams.route_scale;
            CHECK(std::bit_cast<std::uint32_t>(alt_w[at]) == std::bit_cast<std::uint32_t>(want));
        }
    }
    // Alternates that do not fit: a ragged count, mismatched weights, M past the scores.
    std::vector<std::int32_t> ragged(static_cast<std::size_t>(rows) * kAlt + 1);
    std::vector<float> ragged_w(ragged.size());
    CHECK_THROWS_AS(route_rows(s.data, rows, bias, kParams, picks, weights, ragged, ragged_w), std::invalid_argument);
    CHECK_THROWS_AS(
        route_rows(s.data, rows, bias, kParams, picks, weights, alts, std::span(alt_w).first(1)),
        std::invalid_argument);
    std::vector<std::int32_t> all(static_cast<std::size_t>(rows) * (kExperts - kParams.k + 1));
    std::vector<float> all_w(all.size());
    CHECK_THROWS_AS(route_rows(s.data, rows, bias, kParams, picks, weights, all, all_w), std::invalid_argument);
}
