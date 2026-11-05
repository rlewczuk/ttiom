// SPDX-License-Identifier: Apache-2.0
//
// TESTKIT on the real golden sets ($TTIOM_DATA_DIR/refdata). Expected values come
// from the committed fixture (python/tests/ref/dense_testkit_expected.py) and from
// equalities inside the data, never from the C++ under test.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden.hpp"
#include "ref_dump.hpp"
#include "ref_report.hpp"
#include "selection.hpp"

using namespace ttiom::test::dense;
using ttiom::test::RefDump;

namespace {

const RefDump& fixture() {
    static const auto dump = RefDump::open(TTIOM_DENSE_TESTKIT_EXPECTED);
    return dump;
}

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

const Golden& c1() {
    static const Golden g = Golden::open("c1");
    return g;
}

const Golden& l1_inject() {
    static const Golden g = Golden::open("l1-inject");
    return g;
}

// The value of an optional REF's report must hold; a test failure otherwise.
template <class T>
T present(const std::optional<T>& value) {
    if (!value) {
        throw std::runtime_error("REF's report holds no such value");
    }
    return *value;
}

std::vector<std::uint32_t> bits(const std::vector<float>& v) {
    std::vector<std::uint32_t> out;
    out.reserve(v.size());
    for (float x : v) {
        out.push_back(std::bit_cast<std::uint32_t>(x));
    }
    return out;
}

// A fixture point's fp32 bit patterns: BF16 widened, F32 as stored.
std::vector<std::uint32_t> fixture_bits(const std::string& name) {
    std::vector<std::uint32_t> out;
    if (fixture().dtype(name) == "BF16") {
        for (std::uint16_t b : fixture().data<std::uint16_t>(name)) {
            out.push_back(std::uint32_t{b} << 16);
        }
    } else {
        for (float x : fixture().data<float>(name)) {
            out.push_back(std::bit_cast<std::uint32_t>(x));
        }
    }
    return out;
}

template <class T>
std::vector<std::int64_t> fixture_ids(const std::string& name) {
    const auto d = fixture().data<T>(name);
    return {d.begin(), d.end()};
}

}  // namespace

TEST_CASE("the readers return the fixture's golden slices bitwise") {
    CHECK(bits(s2().rows(2, "out", 198, 2).data) == fixture_bits("golden.s2.L2.out"));
    CHECK(bits(s2().rows(20, "indexer.score", 203, 1).data) == fixture_bits("golden.s2.L20.indexer.score"));
    CHECK(c1().index_rows(20, "attn.topk", 1998, 2).data == fixture_ids<std::int32_t>("golden.c1.L20.attn.topk"));
    CHECK(c1().index_rows(20, "router.picks", 1998, 2).data == fixture_ids<std::int64_t>("golden.c1.L20.router.picks"));
    CHECK(bits(c1().rows(39, "ffn.x", 2031, 1).data) == fixture_bits("golden.c1.L39.ffn.x"));
    const HostTensor<float> kv_state = to_float(s2().prefill(14), "cache.kv_state");
    CHECK(kv_state.shape == std::vector<std::int64_t>{2, 512});
    CHECK(bits(kv_state.data) == fixture_bits("golden.s2.L14.cache.kv_state"));
    const HostTensor<float> out = l1_inject().rows(0, "out", 15976, 1);
    CHECK(out.shape == std::vector<std::int64_t>{1, 4, 5120});
    CHECK(bits(out.data) == fixture_bits("golden.l1-inject.L0.out"));
    CHECK(bits(l1_inject().rows(0, "routed.out", 16999, 1).data) == fixture_bits("golden.l1-inject.L0.routed.out"));
}

TEST_CASE("holds follows each point's first row, and decode files hold no cache point") {
    CHECK(l1_inject().holds(0, "out", 15976, 1024));
    CHECK_FALSE(l1_inject().holds(0, "out", 15975, 1));
    try {
        l1_inject().rows(0, "out", 15975, 2);
        FAIL("no exception");
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        CHECK(what.find("l1-inject") != std::string::npos);
        CHECK(what.find("L0") != std::string::npos);
        CHECK(what.find("out") != std::string::npos);
        CHECK(what.find("15975") != std::string::npos);
    }
    CHECK(l1_inject().holds(0, "routed.out", 0, 1));
    CHECK(l1_inject().holds(0, "routed.out", 0, l1_inject().end()));
    CHECK_FALSE(s2().holds(0, "out", 0, s2().end() + 1));
    CHECK_FALSE(s2().holds(0, "no.such.point", 0, 1));
    CHECK_FALSE(s2().holds(14, "cache.kv_state", 0, 1));  // not positional
    CHECK_THROWS_AS(s2().rows(14, "cache.kv_state", 0, 1), std::runtime_error);
    for (int step = 0; step < s2().n_decode(); ++step) {
        for (int layer = 0; layer < kLayers; ++layer) {
            for (const std::string& name : s2().decode(step, layer).names()) {
                CAPTURE(step);
                CAPTURE(layer);
                CHECK(name.rfind("cache.", 0) == std::string::npos);
            }
        }
    }
    CHECK_THROWS_AS(s2().decode(s2().n_decode(), 0), std::runtime_error);
    CHECK_THROWS_AS(Golden::open("no-such-set"), std::runtime_error);
}

TEST_CASE("tokens are the golden ids of the prefill and of each decode step") {
    for (const Golden* g : {&s2(), &c1()}) {
        CAPTURE(g->set());
        const auto& tokens = g->tokens();
        REQUIRE(static_cast<std::int64_t>(tokens.size()) == g->end());
        const HostTensor<std::int64_t> ids = to_index(g->prefill(kTop), "ids");
        REQUIRE(ids.rows() == g->n_tokens());
        CHECK(std::vector<std::int64_t>(tokens.begin(), tokens.begin() + g->n_tokens()) == ids.data);
        for (int k = 0; k < g->n_decode(); ++k) {
            CHECK(to_index(g->decode(k, kTop), "ids").data == std::vector<std::int64_t>{tokens[g->n_tokens() + k]});
        }
    }
    CHECK(s2().tokens().size() == 204);
    CHECK(c1().tokens().size() == 2032);
}

// ~0.1 s quiet (0.3 s cold; load ~3), ~10 s at load ~30: cold reads of its ~140 MB from /v/data1 while
// other jobs use that disk; no faster version keeps its coverage (002-ENGINE/DENSE-TESTKIT-GOLDEN-SLOW-UNDER-LOAD).
TEST_CASE("argmax of the golden logits is the golden argmax") {
    auto check = [](const Golden& g, std::int64_t first, std::int64_t last) {
        for (std::int64_t p = first; p <= last; ++p) {
            CAPTURE(p);
            const HostTensor<float> logits = g.rows(kTop, "logits", p, 1);
            CHECK(argmax(logits.row(0)) == g.index_rows(kTop, "argmax", p, 1).data.at(0));
        }
    };
    check(s2(), 0, 203);
    check(l1_inject(), 16936, 17003);
}

TEST_CASE("the model constants agree with s2's files") {
    const std::set<int> kv(kKvSources.begin(), kKvSources.end()), index(kIndexSources.begin(), kIndexSources.end());
    for (int layer = 0; layer < kLayers; ++layer) {
        CAPTURE(layer);
        const RefDump& f = s2().prefill(layer);
        const auto names = f.names();
        auto has = [&](const std::string& n) { return std::find(names.begin(), names.end(), n) != names.end(); };
        CHECK(has("attn.compress_kv") == kv.contains(layer));
        if (kv.contains(layer)) {
            CHECK(f.shape("attn.compress_kv")[0] == s2().n_tokens() / kCompressRatio[static_cast<std::size_t>(layer)]);
        }
        CHECK(has("indexer.q") == index.contains(layer));
        CHECK(has("indexer.score") == (layer == kCandidateSource));
    }
    CHECK(s2().prefill(kTop).shape("logits")[1] == kVocab);
    CHECK(s2().prefill(0).shape("routed.each") == std::vector<std::int64_t>{200, kPicks, kDim});
    CHECK(s2().prefill(0).shape("in") == std::vector<std::int64_t>{200, kHc, kDim});
}

TEST_CASE("the selections' set sizes agree with the manifests") {
    for (const Selection* s : {&dense_fast(), &dense_full(), &dense_long()}) {
        for (const Run& run : s->runs) {
            CAPTURE(run.set);
            const auto path = refdata_dir() / "model" / "real" / run.set / "manifest.json";
            std::ifstream in(path);
            REQUIRE(in.good());
            const auto manifest = nlohmann::json::parse(in);
            const std::int64_t t = manifest.at("prompt").at("n_tokens").get<std::int64_t>();
            const std::int64_t d = t + manifest.at("prompt").at("n_decode").get<std::int64_t>();
            for (const Schedule& sched : run.schedules) {
                const Segment& first = sched.segments.front();
                const Segment& last = sched.segments.back();
                CHECK(first.begin == 0);
                CHECK((last.end == d || (sched.segments.size() == 1 && first.shape == Shape::Chunk && last.end == t)));
                if (first.shape == Shape::Chunk && sched.segments.size() == 2 && last.shape == Shape::Decode &&
                    first.end == last.begin && sched.compare_from > 0 && !run.golden_routed) {
                    CHECK(first.end == t);
                    CHECK(sched.compare_from == t - manifest.at("last_n").get<std::int64_t>());
                }
            }
        }
    }
}

namespace {

std::set<std::int64_t> valid(std::span<const std::int64_t> row) {
    std::set<std::int64_t> out;
    for (std::int64_t v : row) {
        if (v >= 0) {
            out.insert(v);
        }
    }
    return out;
}

std::set<std::int64_t> range_set(std::int64_t lo, std::int64_t hi) {  // [lo, hi]
    std::set<std::int64_t> out;
    for (std::int64_t v = std::max<std::int64_t>(lo, 0); v <= hi; ++v) {
        out.insert(v);
    }
    return out;
}

// fp32 to bf16, round to nearest even (no NaN in these sums), as fp32.
float bf16(float f) {
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);
    b += 0x7fffu + ((b >> 16) & 1u);
    return std::bit_cast<float>(b & 0xffff0000u);
}

}  // namespace

TEST_CASE("attn_topk gives absolute window positions and compressed rows") {
    const AttnTopk l2 = s2().attn_topk(2, 0, 204);
    const AttnTopk l20 = s2().attn_topk(20, 0, 204);
    REQUIRE(l2.window.shape == std::vector<std::int64_t>{204, 128});
    for (std::int64_t p = 0; p < 204; ++p) {
        CAPTURE(p);
        CHECK(valid(l2.window.row(p)) == range_set(p - 127, p));
        CHECK(valid(l2.compressed.row(p)) == range_set(0, (p + 1) / 2 - 1));
        CHECK(valid(l20.window.row(p)) == range_set(p - 127, p));
        CHECK(valid(l20.compressed.row(p)) == range_set(0, p));
    }
    for (std::int64_t p : {1999, 2031}) {
        CAPTURE(p);
        const AttnTopk t = c1().attn_topk(20, p, 1);
        CHECK(valid(t.window.row(0)) == range_set(p - 127, p));
        const auto c = valid(t.compressed.row(0));
        CHECK(c.size() == 512);
        CHECK(*c.rbegin() <= p);
        CHECK(*c.begin() >= 0);
    }
}

TEST_CASE("compressed stitches the prefill's cache rows and the decode steps' new rows") {
    const HostTensor<float> kv = s2().compressed(2, "cache.compress_kv", 0, 102);
    REQUIRE(kv.shape == std::vector<std::int64_t>{102, 512});
    const HostTensor<float> cache = to_float(s2().prefill(2), "cache.compress_kv");
    REQUIRE(cache.rows() == 100);
    CHECK(bits(std::vector<float>(kv.data.begin(), kv.data.begin() + std::ptrdiff_t{100} * 512)) == bits(cache.data));
    CHECK(bits({kv.row(100).begin(), kv.row(100).end()}) == bits(to_float(s2().decode(1, 2), "attn.compress_kv").data));
    CHECK(bits({kv.row(101).begin(), kv.row(101).end()}) == bits(to_float(s2().decode(3, 2), "attn.compress_kv").data));
    CHECK_THROWS_AS(s2().compressed(2, "cache.compress_kv", 102, 1), std::runtime_error);

    const HostTensor<float> k = s2().compressed(20, "cache.index_k", 200, 4);
    REQUIRE(k.shape == std::vector<std::int64_t>{4, 128});
    for (int step = 0; step < 4; ++step) {
        CAPTURE(step);
        CHECK(
            bits({k.row(step).begin(), k.row(step).end()}) == bits(to_float(s2().decode(step, 20), "indexer.k").data));
    }
}

TEST_CASE("routed_out plus shared.out rounds to the golden ffn.out") {
    auto check = [](const Golden& g, int layer, std::int64_t first, std::int64_t count) {
        CAPTURE(layer);
        CAPTURE(first);
        const HostTensor<float> routed = g.routed_out(layer, first, count);
        const HostTensor<float> shared = g.rows(layer, "shared.out", first, count);
        REQUIRE(routed.data.size() == shared.data.size());
        std::vector<float> sum(routed.data.size());
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] = bf16(routed.data[i] + shared.data[i]);
        }
        CHECK(bits(sum) == bits(g.rows(layer, "ffn.out", first, count).data));
    };
    for (int layer : {0, 2, 20, 39}) {
        check(s2(), layer, 0, 200);
    }
    for (std::int64_t p = 200; p < 204; ++p) {
        check(s2(), 20, p, 1);
    }
    for (int layer : {0, 20}) {
        CAPTURE(layer);
        const RefDump& f = l1_inject().decode(0, layer);
        const HostTensor<float> derived = derive_routed_out(to_float(f, "routed.each"), to_index(f, "router.picks"));
        CHECK(bits(derived.data) == bits(to_float(f, "routed.out").data));
    }
    CHECK(bits(s2().routed_out(0, 0, 2).data) == fixture_bits("derived.routed_out"));
}

// ~0.2 s quiet (0.4 s cold; load ~3), ~10 s at load ~30: cold reads of its ~150 MB from /v/data1 while
// other jobs use that disk; no faster version keeps its coverage (002-ENGINE/DENSE-TESTKIT-GOLDEN-SLOW-UNDER-LOAD).
TEST_CASE("post_attn_streams through the FFN's hc_post reproduces the golden out") {
    auto check = [](const Golden& g, int layer, std::int64_t first, std::int64_t count) {
        CAPTURE(layer);
        const HostTensor<float> streams = g.post_attn_streams(layer, first, count);
        const HostTensor<float> out = hc_post(
            g.rows(layer, "ffn.out", first, count),
            streams,
            g.rows(layer, "ffn.mix.post", first, count),
            g.rows(layer, "ffn.mix.comb", first, count));
        CHECK(bits(out.data) == bits(g.rows(layer, "out", first, count).data));
    };
    for (int layer : {0, 1, 2, 14, 20, 39}) {
        check(s2(), layer, 0, 204);
    }
    check(c1(), 20, 0, 300);
    CHECK(bits(s2().post_attn_streams(1, 201, 1).data) == fixture_bits("derived.hc_post"));
}

TEST_CASE("RefReport gives REF's numbers of docs/REFDATA.md's noise floor") {
    const RefReport forced_c1 = present(RefReport::open("c1", "forced"));
    const RefLogits prefill = present(forced_c1.logits(false));
    CHECK(prefill.positions == 2000);
    CHECK(prefill.mean_kl == doctest::Approx(4.19e-3).epsilon(5e-3).scale(0));
    CHECK(prefill.top1 == doctest::Approx(0.988).epsilon(5e-3).scale(0));
    CHECK(prefill.max_kl >= prefill.mean_kl);
    const RefLogits decode = present(forced_c1.logits(true));
    CHECK(decode.positions == 32);
    CHECK(decode.mean_kl == doctest::Approx(8.37e-5).epsilon(5e-3).scale(0));

    const SetStats sets = present(forced_c1.sets("attn.topk", 2));
    CHECK(sets.rows == 2032);
    CHECK(sets.unequal == 1001);
    CHECK(sets.untied == 633);
    CHECK_FALSE(forced_c1.sets("attn.topk", 41).has_value());

    const RefReport forced_cs2 = present(RefReport::open("cs2", "forced"));
    CHECK(present(forced_cs2.logits(false)).positions == 256);

    const RefReport per_layer_cs1 = present(RefReport::open("cs1", "per-layer"));
    const auto l14 = per_layer_cs1.point(std::nullopt, 14, "out");
    CHECK(present(l14).rel_l2 == doctest::Approx(5.60e-3).epsilon(5e-3).scale(0));
    CHECK_FALSE(per_layer_cs1.point(std::nullopt, 14, "router.picks").has_value());  // an index point
    CHECK_FALSE(per_layer_cs1.point(0, 14, "out").has_value());                      // no decode

    const RefPoint worst = present(forced_c1.decode_max(14, "out"));
    for (int step = 0; step < 32; ++step) {
        CHECK(present(forced_c1.point(step, 14, "out")).rel_l2 <= worst.rel_l2);
    }

    CHECK_FALSE(RefReport::open("c1", "per-layer").has_value());
    const RefReport per_layer_s2 = present(RefReport::open("s2", "per-layer"));
    CHECK_FALSE(per_layer_s2.logits(true).has_value());
    CHECK(per_layer_s2.logits(false).has_value());

    const std::string line = report_line("cs1 L14 out", Metrics{1e-3, 1, 0.99, true}, l14);
    CHECK(line.rfind("cs1 L14 out: rel_l2 1.000e-03 max_abs 1.000e+00 pcc 0.990000 | REF rel_l2 5.60", 0) == 0);
}
