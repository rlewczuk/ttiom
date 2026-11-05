// SPDX-License-Identifier: Apache-2.0
//
// TESTKIT without golden data: REF's hand cases (python/tests/ref/test_golden.py),
// cases worked out by hand, and the committed fixture, whose values come from
// Python (python/tests/ref/dense_testkit_expected.py).

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "golden.hpp"
#include "metrics.hpp"
#include "ref_dump.hpp"
#include "ref_report.hpp"
#include "selection.hpp"

using namespace ttiom::test::dense;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

// doctest's Approx is relative to max(|a|, |b|) only with scale 0.
doctest::Approx relative(double value, double epsilon) { return doctest::Approx(value).epsilon(epsilon).scale(0); }

const ttiom::test::RefDump& fixture() {
    static const auto dump = ttiom::test::RefDump::open(TTIOM_DENSE_TESTKIT_EXPECTED);
    return dump;
}

// A float64 the fixture stores as int64 bits.
std::vector<double> expected(const std::string& name) {
    std::vector<double> out;
    for (std::int64_t bits : fixture().data<std::int64_t>(name)) {
        out.push_back(std::bit_cast<double>(bits));
    }
    return out;
}

// The formulas of dense_testkit_expected.py metric_inputs and kl_inputs, evaluated exactly in fp32.
void metric_inputs(std::vector<float>& a, std::vector<float>& golden) {
    for (std::int64_t i = 0; i < 4096; ++i) {
        const std::int64_t k = (i * 37 + 11) % 1024 - 512, m = (i * 13 + 5) % 61 - 30;
        a.push_back(static_cast<float>(2 * k + m) / 128.0f);
        golden.push_back(static_cast<float>(k) / 64.0f);
    }
}

constexpr std::int64_t kKlVocab = 129280;

// A [rows, width] host tensor from rows of equal width.
template <class T>
HostTensor<T> table(std::initializer_list<std::initializer_list<T>> rows) {
    HostTensor<T> t;
    t.shape = {static_cast<std::int64_t>(rows.size()), static_cast<std::int64_t>(rows.begin()->size())};
    for (const auto& r : rows) {
        REQUIRE(static_cast<std::int64_t>(r.size()) == t.shape[1]);
        t.data.insert(t.data.end(), r.begin(), r.end());
    }
    return t;
}

using Ids = std::initializer_list<std::initializer_list<std::int64_t>>;
using Scores = std::initializer_list<std::initializer_list<float>>;

std::vector<bool> ties(Ids g, Ids o, Scores scores, double tol = 0) {
    return topk_sets_equal_modulo_ties(table(g), table(o), table(scores), tol);
}

void kl_inputs(std::vector<float>& golden, std::vector<float>& other) {
    for (std::int64_t r = 0; r < 4; ++r) {
        for (std::int64_t i = 0; i < kKlVocab; ++i) {
            golden.push_back(static_cast<float>((i * (2 * r + 3) + 7 * r) % 1024 - 512) / 32.0f);
            other.push_back(static_cast<float>((i * (5 * r + 7) + 3) % 1024 - 512) / 32.0f);
        }
    }
}

}  // namespace

TEST_CASE("rel_l2, max_abs and nonfinite_equal give REF's hand cases") {
    const std::vector<float> a{3, 4, 1};
    const std::vector<float> b{0, 4, 1};  // |a - b| = (3, 0, 0), |b| = sqrt(17)
    CHECK(rel_l2(a, b) == relative(3 / std::sqrt(17.0), 1e-15));
    CHECK(max_abs(a, b) == 3.0);
    CHECK(max_abs(b, a) == 3.0);

    SUBCASE("entries not finite in both are skipped") {
        const std::vector<float> an{-kInf, 3, 4, 1};
        const std::vector<float> bn{-kInf, 0, 4, 1};
        CHECK(rel_l2(an, bn) == relative(3 / std::sqrt(17.0), 1e-15));
        CHECK(max_abs(an, bn) == 3.0);
    }
    SUBCASE("zero tensors give 0, a zero golden inf") {
        const std::vector<float> zeros(3, 0.0f), ones(3, 1.0f);
        CHECK(rel_l2(zeros, zeros) == 0.0);
        CHECK(rel_l2(ones, zeros) == std::numeric_limits<double>::infinity());
    }
    SUBCASE("nonfinite_equal compares the places and values of non-finite entries") {
        CHECK(nonfinite_equal(std::vector<float>{-kInf, 1, kNan}, std::vector<float>{-kInf, 2, kNan}));
        CHECK_FALSE(nonfinite_equal(std::vector<float>{-kInf, 1}, std::vector<float>{1, 1}));
        CHECK_FALSE(nonfinite_equal(std::vector<float>{-kInf}, std::vector<float>{kInf}));
    }
    SUBCASE("spans of different sizes throw") {
        const std::vector<float> two(2), three(3);
        CHECK_THROWS_AS(rel_l2(two, three), std::invalid_argument);
        CHECK_THROWS_AS(max_abs(two, three), std::invalid_argument);
        CHECK_THROWS_AS(pcc(two, three), std::invalid_argument);
        CHECK_THROWS_AS(nonfinite_equal(two, three), std::invalid_argument);
        CHECK_THROWS_AS(compare(two, three), std::invalid_argument);
    }
}

TEST_CASE("kl_full_vocab, top1_agreement and argmax give REF's hand cases") {
    // REF's 3x3 case; expected values from test_golden.py's _kl_by_hand (Python floats).
    const std::vector<float> g{1.0f, 2.0f, 3.0f, 0.5f, -1.0f, 2.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> o{1.5f, 2.0f, 2.0f, 0.5f, -1.0f, 2.0f, 3.0f, 0.0f, -3.0f};
    const auto got = kl_full_vocab(g, o, 3);
    REQUIRE(got.size() == 3);
    CHECK(got[0] == relative(0.17063979269228452, 1e-12));
    CHECK(got[1] == 0.0);
    CHECK(got[2] == relative(1.9523334748548886, 1e-12));
    CHECK(kl_full_vocab(g, g, 3) == std::vector<double>{0.0, 0.0, 0.0});
    CHECK_THROWS_AS(kl_full_vocab(g, o, 4), std::invalid_argument);

    const std::vector<float> ta{0, 1, 1, 0, 0, 2, 3, 1};
    const std::vector<float> tb{0, 5, 0, 1, 0, 2.5f, 1, 3};
    CHECK(top1_agreement(ta, tb, 2) == 0.5);

    CHECK(argmax(std::vector<float>{1, 3, 2, 3}) == 1);
    CHECK(argmax(std::vector<float>{-kInf, -kInf}) == 0);
}

TEST_CASE("pcc is 1 on equal tensors and -1 on negated ones") {
    const std::vector<float> a{1, -2, 3.5f, 0.25f, 7};
    std::vector<float> neg;
    neg.reserve(a.size());
    for (float x : a) {
        neg.push_back(-x);
    }
    CHECK(pcc(a, a) == relative(1.0, 1e-15));
    CHECK(pcc(neg, a) == relative(-1.0, 1e-15));
    const std::vector<float> flat{2, 2, 2};
    CHECK(pcc(flat, flat) == 1.0);
    CHECK(pcc(std::vector<float>{2, 2, 3}, flat) == 0.0);

    const Metrics m = compare(neg, a);
    CHECK(m.pcc == relative(-1.0, 1e-15));
    CHECK(m.max_abs == 14.0);
    CHECK(m.rel_l2 == relative(2.0, 1e-15));
    CHECK(m.nonfinite_equal);
}

TEST_CASE("rel_l2, max_abs and pcc equal REF's and numpy's values on the fixture's inputs") {
    std::vector<float> a, golden;
    metric_inputs(a, golden);
    CHECK(rel_l2(a, golden) == relative(expected("metric.rel_l2")[0], 1e-12));
    CHECK(max_abs(a, golden) == relative(expected("metric.max_abs")[0], 1e-12));
    CHECK(pcc(a, golden) == relative(expected("metric.pcc")[0], 1e-12));
}

TEST_CASE("kl_full_vocab equals REF's kl on the fixture's full-vocabulary logits") {
    std::vector<float> golden, other;
    kl_inputs(golden, other);
    const auto got = kl_full_vocab(golden, other, kKlVocab);
    const auto want = expected("metric.kl");
    REQUIRE(got.size() == want.size());
    for (std::size_t r = 0; r < got.size(); ++r) {
        CAPTURE(r);
        CHECK(got[r] == relative(want[r], 1e-12));
    }
}

TEST_CASE("topk_sets_equal_modulo_ties gives REF's five tie cases") {
    // any order
    CHECK(
        ties({{3, 1, 2}, {0, -1, -1}}, {{2, 3, 1}, {-1, 0, -1}}, {{0, 1, 2, 3}, {9, 1, 1, 1}}) ==
        std::vector<bool>{true, true});
    // a swap of tied indices only: index 1 and 2 tie at the 2nd largest score in row 0, index 3 does not in row 1
    CHECK(ties({{0, 1}, {0, 1}}, {{0, 2}, {0, 3}}, {{5, 2, 2, 1}, {5, 2, 1, 1}}) == std::vector<bool>{true, false});
    // different sizes are unequal even when tied
    CHECK(ties({{0, 1, -1}}, {{0, 1, 2}}, {{1, 1, 1}}) == std::vector<bool>{false});
    // near ties within tol of the row's largest |score| (10): within 0.1 of the 2nd largest, 2.0
    CHECK(
        ties({{0, 1}, {0, 1}}, {{0, 2}, {0, 3}}, {{10, 2, 1.95f, 1}, {10, 2, 1.95f, 1.85f}}) ==
        std::vector<bool>{false, false});
    CHECK(
        ties({{0, 1}, {0, 1}}, {{0, 2}, {0, 3}}, {{10, 2, 1.95f, 1}, {10, 2, 1.95f, 1.85f}}, 1e-2) ==
        std::vector<bool>{true, false});
    // ties at -inf
    CHECK(ties({{0, 2}}, {{0, 3}}, {{1, -kInf, -kInf, -kInf}}) == std::vector<bool>{true});
}

TEST_CASE("compare_topk_sets counts rows, unequal and untied rows and the relative gap") {
    // row 0 equal in another order, row 1 a tied swap, row 2 an untied swap: id 3 scores 1, the k-th (2nd) 2
    const SetRows got = compare_topk_sets(
        table<std::int64_t>({{0, 1}, {0, 1}, {0, 1}}),
        table<std::int64_t>({{1, 0}, {0, 2}, {0, 3}}),
        table<float>({{5, 2, 2, 1}, {5, 2, 2, 1}, {5, 2, 1, 1}}));
    CHECK(got.unequal == std::vector<bool>{false, true, true});
    CHECK(got.untied == std::vector<bool>{false, false, true});
    REQUIRE(got.gap.size() == 3);
    CHECK(got.gap[0] == 0.0);
    CHECK(got.gap[1] == 0.0);
    CHECK(got.gap[2] == relative(0.2, 1e-15));  // |1 - 2| / 5
    const SetStats stats = got.stats();
    CHECK(stats.rows == 3);
    CHECK(stats.unequal == 2);
    CHECK(stats.untied == 1);
    CHECK(stats.gap == relative(0.2, 1e-15));

    CHECK_THROWS(
        compare_topk_sets(table<std::int64_t>({{0, 4}}), table<std::int64_t>({{0, 1}}), table<float>({{1, 1, 1, 1}})));
    CHECK_THROWS_AS(
        compare_topk_sets(table<std::int64_t>({{0}, {1}}), table<std::int64_t>({{0}}), table<float>({{1, 1}})),
        std::invalid_argument);
}

TEST_CASE("compare_attn_topk needs equal window sets and takes compressed ties within the tolerance") {
    // row 0: equal windows, a compressed swap within kTieTol x 10 of the 2nd largest score
    // row 1: a differing window, equal compressed sets; row 2: both parts permuted
    const AttnTopk golden{
        table<std::int64_t>({{0, 1, 2}, {0, 1, 2}, {0, 1, 2}}), table<std::int64_t>({{0, 1}, {0, 1}, {0, 1}})};
    const AttnTopk other{
        table<std::int64_t>({{0, 1, 2}, {0, 1, 3}, {2, 0, 1}}), table<std::int64_t>({{0, 2}, {0, 1}, {1, 0}})};
    const auto scores = table<float>({{10, 2, 1.95f, 1}, {10, 2, 1.95f, 1}, {10, 2, 1.95f, 1}});
    const SetRows got = compare_attn_topk(golden, other, scores, kTieTol);
    CHECK(got.unequal == std::vector<bool>{true, true, false});
    CHECK(got.untied == std::vector<bool>{false, true, false});
    CHECK(compare_attn_topk(golden, other, scores, 0).untied == std::vector<bool>{true, true, false});
}

TEST_CASE("compare_candidates ranks blocks by their maxima with the newest block pinned") {
    // ratio 1, block 8, 30 compressed rows: 4 blocks, the last one of 6. Position 29: newest block 3.
    // Block maxima per row: row 0 (6, 6, 1, -10), row 1 (6, 4, 1, -10), row 2 (6, 5, 1, 5).
    auto scores_row = [](float b0, float b1, float b2, float b3) {
        std::vector<float> r(30, -20.0f);
        r[3] = b0;
        r[8] = b1;
        r[20] = b2;
        r[29] = b3;
        return r;
    };
    auto mask_row = [](std::initializer_list<int> blocks) {
        std::vector<std::int64_t> r(30, 0);
        for (int b : blocks) {
            r[b * 8 + 1] = 1;  // any entry of the block picks it
        }
        return r;
    };
    HostTensor<float> scores{{3, 30}, {}};
    HostTensor<std::int64_t> golden{{3, 30}, {}}, other{{3, 30}, {}};
    auto add = [](auto& t, const auto& r) { t.data.insert(t.data.end(), r.begin(), r.end()); };
    // rows 0 and 1: golden {3, 0}, other {3, 1}; row 0 ties blocks 0 and 1, row 1 does not; block 3 scores
    // lowest but is pinned. Row 2: golden {0, 1}, other {0, 3}: block 3 ties block 1 by score, but pinned it
    // ranks first, so the k-th is block 0's 6 and the row is untied.
    add(scores, scores_row(6, 6, 1, -10));
    add(scores, scores_row(6, 4, 1, -10));
    add(scores, scores_row(6, 5, 1, 5));
    add(golden, mask_row({3, 0}));
    add(golden, mask_row({3, 0}));
    add(golden, mask_row({0, 1}));
    add(other, mask_row({3, 1}));
    add(other, mask_row({3, 1}));
    add(other, mask_row({0, 3}));
    const std::vector<std::int64_t> positions{29, 29, 29};
    const SetRows got = compare_candidates(golden, other, scores, positions, 1, 8);
    CHECK(got.unequal == std::vector<bool>{true, true, true});
    CHECK(got.untied == std::vector<bool>{false, true, true});
    // unpinned (newest block 0 at position 7), row 2's swap of blocks 1 and 3 ties at 5
    const std::vector<std::int64_t> early{7, 7, 7};
    CHECK(compare_candidates(golden, other, scores, early, 1, 8).untied[2] == false);
}

TEST_CASE("topk_shared_fraction counts tied swaps as shared and averages over non-empty golden rows") {
    const auto scores2 = table<float>({{5, 2, 2, 1}});
    CHECK(topk_shared_fraction(table<std::int64_t>({{0, 1}}), table<std::int64_t>({{1, 0}}), scores2, 0) == 1.0);
    CHECK(topk_shared_fraction(table<std::int64_t>({{0, 1}}), table<std::int64_t>({{0, 2}}), scores2, 0) == 1.0);
    // k = 4: id 3 (score 6) is the k-th, id 5 (score 1) is not tied with it
    const auto scores4 = table<float>({{9, 8, 7, 6, 5, 1}});
    CHECK(
        topk_shared_fraction(table<std::int64_t>({{0, 1, 2, 3}}), table<std::int64_t>({{0, 1, 2, 5}}), scores4, 0) ==
        0.75);
    // mean of 1, 0.75 and 1; the empty golden row does not count
    const double mean = topk_shared_fraction(
        table<std::int64_t>({{0, 1, 2, 3}, {0, 1, 2, 3}, {-1, -1, -1, -1}, {0, 1, 2, -1}}),
        table<std::int64_t>({{3, 2, 1, 0}, {0, 1, 2, 5}, {0, 1, -1, -1}, {0, 1, 2, -1}}),
        table<float>({{9, 8, 7, 6, 5, 1}, {9, 8, 7, 6, 5, 1}, {9, 8, 7, 6, 5, 1}, {9, 8, 7, 6, 5, 1}}),
        0);
    CHECK(mean == relative(2.75 / 3, 1e-15));
}

TEST_CASE("hc_post sums the streams over i in fp32 and rounds to bf16, ties to even") {
    // R = 1, D = 2, hc 4; comb[i][j] != comb[j][i], so summing over j fails.
    // y[j] = post[j] x + sum_i comb[i][j] r_i: j = 0 takes r2, j = 1 r0, j = 2 r1, j = 3 r3.
    const float e = 1.0f / 256;  // 2^-8: half a bf16 step at 1
    const HostTensor<float> x{{1, 2}, {1, 1}};
    const HostTensor<float> residual{{1, 4, 2}, {e, 1, 1, e, 0.5f, 0.25f, 3 * e, 0}};
    const HostTensor<float> post{{1, 4}, {1, 1, 2, 1}};
    const HostTensor<float> comb{{1, 4, 4}, {0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1}};
    const HostTensor<float> y = hc_post(x, residual, post, comb);
    CHECK(y.shape == std::vector<std::int64_t>{1, 4, 2});
    // 1 + 2^-8 is halfway between 1 and 1 + 2^-7: to 1 (even); 2 + 2^-8 is below halfway at 2: to 2;
    // 1 + 3 x 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: to 1 + 2^-6 (even).
    CHECK(y.data == std::vector<float>{1.5f, 1.25f, 1, 2, 3, 2, 1.015625f, 1});
    CHECK_THROWS_AS(hc_post(x, residual, HostTensor<float>{{1, 3}, {1, 1, 2}}, comb), std::invalid_argument);
}

TEST_CASE("derive_routed_out adds the picks in ascending expert id from +0 in fp32") {
    // row 0: picks 7, 2, 5 -> 1e8 - 1e8 + 1 = 1 (pick order gives (1 + 1e8) - 1e8 = 0)
    // row 1: picks 5, 2, 7 -> (1e8 + 1) - 1e8 = 0 in fp32; column 1 holds -0 everywhere and sums to +0
    const HostTensor<float> each{{2, 3, 2}, {1, -0.0f, 1e8f, -0.0f, -1e8f, -0.0f, 1, -0.0f, 1e8f, -0.0f, -1e8f, -0.0f}};
    const HostTensor<std::int64_t> picks{{2, 3}, {7, 2, 5, 5, 2, 7}};
    const HostTensor<float> out = derive_routed_out(each, picks);
    CHECK(out.shape == std::vector<std::int64_t>{2, 2});
    CHECK(out.data == std::vector<float>{1, 0, 0, 0});
    CHECK_FALSE(std::signbit(out.data[1]));
    CHECK_FALSE(std::signbit(out.data[3]));
    CHECK_THROWS_AS(derive_routed_out(each, HostTensor<std::int64_t>{{2, 2}, {1, 2, 3, 4}}), std::invalid_argument);
}

namespace {

const char* shape_name(Shape s) {
    switch (s) {
        case Shape::Chunk: return "Chunk";
        case Shape::Rows32: return "Rows32";
        case Shape::Score16: return "Score16";
        case Shape::Decode: return "Decode";
    }
    return "?";
}

// "Chunk[0,1744) Rows32[1744,2032) cf 1744"
std::string describe(const Schedule& s) {
    std::ostringstream out;
    for (const Segment& g : s.segments) {
        out << shape_name(g.shape) << '[' << g.begin << ',' << g.end << ") ";
    }
    out << "cf " << s.compare_from;
    return out.str();
}

// "s2->s2 per-layer L0,1,2 routed: <schedule> | <schedule>"
std::string describe(const Run& r) {
    std::ostringstream out;
    out << r.set << "->" << r.ref_set << ' ' << name(r.mode) << " L";
    for (std::size_t i = 0; i < r.layers.size(); ++i) {
        out << (i ? "," : "") << r.layers[i];
    }
    out << (r.golden_routed ? " routed:" : " computed:");
    for (std::size_t i = 0; i < r.schedules.size(); ++i) {
        out << (i ? " | " : " ") << describe(r.schedules[i]);
    }
    return out.str();
}

std::vector<std::string> describe(const Selection& s) {
    std::vector<std::string> out{s.name + " " + s.label};
    for (const Run& r : s.runs) {
        out.push_back(describe(r));
    }
    return out;
}

std::string all_layers() {
    std::string out;
    for (int l = 0; l < 40; ++l) {
        out += (l ? "," : "") + std::to_string(l);
    }
    return out;
}

// Runs of steps as "Shape start+rows" with repeats folded: "Rows32 1744+32 x9".
std::vector<std::string> describe(const std::vector<PlannedStep>& steps) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < steps.size();) {
        std::size_t n = 1;
        while (i + n < steps.size() && steps[i + n].shape == steps[i].shape && steps[i + n].rows == steps[i].rows &&
               steps[i + n].start == steps[i].start + static_cast<std::int64_t>(n) * steps[i].rows) {
            ++n;
        }
        out.push_back(
            std::string(shape_name(steps[i].shape)) + " " + std::to_string(steps[i].start) + "+" +
            std::to_string(steps[i].rows) + (n > 1 ? " x" + std::to_string(n) : ""));
        i += n;
    }
    return out;
}

}  // namespace

TEST_CASE("the selections hold the spec's table") {
    const std::string fast = "L0,1,2,3,14,20,21,24,39";
    CHECK(
        describe(dense_fast()) ==
        std::vector<std::string>{
            "dense-fast device",
            "s2->s2 per-layer " + fast +
                " routed: Chunk[0,200) cf 0 | Rows32[0,196) Decode[196,204) cf 0 | Score16[0,204) cf 0",
            "c1->c1 per-layer " + fast +
                " routed: Chunk[0,2000) cf 0 | "
                "Chunk[0,1967) Rows32[1967,1999) Score16[1999,2015) Decode[2015,2032) cf 1967",
        });
    const std::string full = " routed: Chunk[0,{T}) Decode[{T},{D}) cf 0 | Rows32[0,{D}) cf 0 | Score16[0,{D}) cf 0";
    auto with = [](std::string s, const std::string& t, const std::string& d) {
        for (const auto& [key, value] : {std::pair{std::string("{T}"), t}, std::pair{std::string("{D}"), d}}) {
            for (auto at = s.find(key); at != std::string::npos; at = s.find(key)) {
                s.replace(at, key.size(), value);
            }
        }
        return s;
    };
    const std::string all = "L" + all_layers();
    CHECK(
        describe(dense_full()) == std::vector<std::string>{
                                      "dense-full model",
                                      "c1->c1 per-layer " + all + with(full, "2000", "2032"),
                                      "c1->c1 forced " + all + with(full, "2000", "2032"),
                                      "cs1->cs1 per-layer " + all + with(full, "3800", "3832"),
                                      "cs1->cs1 forced " + all + with(full, "3800", "3832"),
                                  });
    CHECK(
        describe(dense_long()) ==
        std::vector<std::string>{
            "dense-long model",
            "l1-inject->cs2 per-layer L2,3,8,14,20,21,24,39 routed: Chunk[0,17000) Decode[17000,17032) cf 15976",
            "l1-inject->cs2 forced " + all + " routed: Chunk[0,17000) Decode[17000,17032) cf 15976",
            "l1->cs2 forced " + all + " computed: Chunk[0,17000) Decode[17000,17004) cf 16936",
            "cs2->cs2 forced " + all + " computed: Chunk[0,15217) Decode[15217,15249) cf 14961",
        });
    CHECK(name(RefMode::PerLayer) == "per-layer");
    CHECK(name(RefMode::Forced) == "forced");
    CHECK(&selection("dense-fast") == &dense_fast());
    CHECK(&selection("dense-full") == &dense_full());
    CHECK(&selection("dense-long") == &dense_long());
    CHECK_THROWS(selection("dense-128k"));
}

TEST_CASE("Schedule::steps splits each segment into steps of its shape") {
    const Run& s2 = dense_fast().runs[0];
    const Run& c1 = dense_fast().runs[1];
    using V = std::vector<std::string>;
    CHECK(describe(s2.schedules[1].steps(2048)) == V{"Rows32 0+32 x6", "Rows32 192+4", "Decode 196+1 x8"});
    CHECK(describe(s2.schedules[2].steps(2048)) == V{"Score16 0+16 x12", "Score16 192+12"});
    CHECK(
        describe(c1.schedules[1].steps(2048)) ==
        V{"Chunk 0+1967", "Rows32 1967+32", "Score16 1999+16", "Decode 2015+1 x17"});
    CHECK(
        describe(dense_full().runs[2].schedules[0].steps(2048)) ==
        V{"Chunk 0+2048", "Chunk 2048+1752", "Decode 3800+1 x32"});
    const Schedule& l1 = dense_long().runs[0].schedules[0];
    CHECK(describe(l1.steps(2048)) == V{"Chunk 0+2048 x8", "Chunk 16384+616", "Decode 17000+1 x32"});
    CHECK(l1.compare_from == 15976);
    CHECK(describe(l1.steps()) == describe(l1.steps(2048)));
}

TEST_CASE("one layer of dense-fast runs 47 steps at 32 rows or fewer and 3 chunks") {
    std::map<std::string, std::pair<int, int>> per_set;  // set -> (steps at 32 rows or fewer, chunk steps)
    std::pair<int, int> total;
    for (const Run& r : dense_fast().runs) {
        for (const Schedule& sc : r.schedules) {
            for (const PlannedStep& st : sc.steps(2048)) {
                const bool chunk = st.shape == Shape::Chunk;
                for (auto* count : {&per_set[r.set], &total}) {
                    ++(chunk ? count->second : count->first);
                }
            }
        }
    }
    CHECK(per_set == std::map<std::string, std::pair<int, int>>{{"c1", {19, 2}}, {"s2", {28, 1}}});
    CHECK(total == std::pair{47, 3});
}

TEST_CASE("Schedule::shape_at gives the shape of the segment holding a position") {
    const Schedule& mixed = dense_fast().runs[1].schedules[1];
    CHECK(mixed.shape_at(0) == Shape::Chunk);
    CHECK(mixed.shape_at(1966) == Shape::Chunk);
    CHECK(mixed.shape_at(1967) == Shape::Rows32);
    CHECK(mixed.shape_at(1998) == Shape::Rows32);
    CHECK(mixed.shape_at(1999) == Shape::Score16);
    CHECK(mixed.shape_at(2014) == Shape::Score16);
    CHECK(mixed.shape_at(2015) == Shape::Decode);
    CHECK(mixed.shape_at(2031) == Shape::Decode);
    CHECK_THROWS_AS(mixed.shape_at(-1), std::out_of_range);
    CHECK_THROWS_AS(mixed.shape_at(2032), std::out_of_range);
    const Schedule empty{{}, 0};
    CHECK_THROWS_AS(empty.shape_at(0), std::out_of_range);
}

TEST_CASE("report_line prints the device's metrics beside REF's, or REF's absence") {
    const Metrics device{1.5e-3, 0.25, 0.9998766, true};
    CHECK(
        report_line("L14 out", device, RefPoint{5.6e-3, 32, 0.04}) ==
        "L14 out: rel_l2 1.500e-03 max_abs 2.500e-01 pcc 0.999877 | REF rel_l2 5.600e-03 max_abs 3.200e+01");
    CHECK(
        report_line("L14 out", device, std::nullopt) ==
        "L14 out: rel_l2 1.500e-03 max_abs 2.500e-01 pcc 0.999877 | REF \u2014");
}
