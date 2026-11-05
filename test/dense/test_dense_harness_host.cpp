// SPDX-License-Identifier: Apache-2.0

// HARNESS's host logic on the real golden sets ($TTIOM_DATA_DIR/refdata): the steps of a schedule, the attn.topk
// override, the Engram contribution. Expected values come from TESTKIT's readers, the Spec's tables and the
// golden `in` points; never opens the device.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "drivers.hpp"
#include "golden.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"
#include "ttiom/dense/step.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

const Golden& c1() {
    static const Golden g = Golden::open("c1");
    return g;
}

const Golden& golden(const std::string& set) { return set == "s2" ? s2() : c1(); }

std::uint32_t bf16_bits(float f) {  // round to nearest even, as fp32 bits; no NaN in the data
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return (u + 0x7FFFU + ((u >> 16) & 1U)) & 0xFFFF0000U;
}

}  // namespace

TEST_CASE("to_steps: s2's prefill, Rows32 + Decode and Score16 schedules as the Spec's table gives them") {
    const auto& runs = dense_fast().runs;
    const Run& s2_run = *std::find_if(runs.begin(), runs.end(), [](const Run& r) { return r.set == "s2"; });
    // dense_fast(): s2 prefill [0, 200), Rows32 [0, 196) + Decode [196, 204), Score16 [0, 204).
    const auto prefill = to_steps(s2(), s2_run.schedules[0], 2'048);
    REQUIRE(prefill.size() == 1);
    CHECK(prefill[0].mode == Mode::Prefill);
    CHECK(prefill[0].start_pos == 0);
    CHECK(prefill[0].tokens.size() == 200);
    CHECK(prefill[0].logits == Logits::Last);

    const auto rows = to_steps(s2(), s2_run.schedules[1], 2'048);
    REQUIRE(rows.size() == 15);  // 6 × 32 + 4, then 8 × 1
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const Step& s = rows[k];
        CAPTURE(s.start_pos);
        if (k < 7) {
            CHECK(s.mode == Mode::Prefill);
            CHECK(s.logits == Logits::None);
            CHECK(s.start_pos == static_cast<std::int64_t>(32 * k));
            CHECK(s.tokens.size() == (k < 6 ? 32U : 4U));
        } else {
            CHECK(s.mode == Mode::Decode);
            CHECK(s.start_pos == static_cast<std::int64_t>(196 + (k - 7)));
            CHECK(s.tokens.size() == 1);
            CHECK(s.logits == (s.start_pos >= 199 ? Logits::Last : Logits::None));
        }
    }

    const auto score = to_steps(s2(), s2_run.schedules[2], 2'048);
    REQUIRE(score.size() == 13);  // 12 × 16 + 12
    CHECK(std::all_of(
        score.begin(), score.end(), [](const Step& s) { return s.mode == Mode::Score && s.logits == Logits::All; }));
    CHECK(score.back().start_pos == 192);
    CHECK(score.back().tokens.size() == 12);
}

TEST_CASE("to_steps: every dense_fast() schedule of s2 and c1, one Step per PlannedStep") {
    for (const Run& run : dense_fast().runs) {
        const Golden& g = golden(run.set);
        for (std::size_t i = 0; i < run.schedules.size(); ++i) {
            CAPTURE(run.set);
            CAPTURE(i);
            const auto planned = run.schedules[i].steps(2'048);
            const auto steps = to_steps(g, run.schedules[i], 2'048);
            REQUIRE(steps.size() == planned.size());
            bool tokens_match = true;
            for (std::size_t k = 0; k < steps.size(); ++k) {
                const PlannedStep& p = planned[k];
                const Step& s = steps[k];
                CAPTURE(p.start);
                CHECK(s.start_pos == p.start);
                CHECK(static_cast<std::int64_t>(s.tokens.size()) == p.rows);
                const Mode mode = p.shape == Shape::Score16  ? Mode::Score
                                  : p.shape == Shape::Decode ? Mode::Decode
                                                             : Mode::Prefill;
                CHECK(s.mode == mode);
                const std::int64_t last = p.start + p.rows - 1;
                const Logits logits = p.shape == Shape::Score16  ? Logits::All
                                      : last >= g.n_tokens() - 1 ? Logits::Last
                                                                 : Logits::None;
                CHECK(s.logits == logits);
                for (std::int64_t r = 0; r < p.rows; ++r) {
                    tokens_match = tokens_match && s.tokens[static_cast<std::size_t>(r)] ==
                                                       g.tokens()[static_cast<std::size_t>(p.start + r)];
                }
            }
            CHECK(tokens_match);
        }
    }
}

TEST_CASE("to_override: [count, 640], the window part padded to 128, then the compressed part padded to 512") {
    for (const char* set : {"s2", "c1"}) {
        const Golden& g = golden(set);
        for (int layer : {2, 3, 20, 21}) {
            CAPTURE(set);
            CAPTURE(layer);
            for (const auto& [first, count] :
                 {std::pair{std::int64_t{0}, g.n_tokens()}, std::pair{g.n_tokens(), std::int64_t{4}}}) {
                CAPTURE(first);
                const AttnTopk topk = g.attn_topk(layer, first, count);
                const HostTensor<std::int32_t> o = to_override(topk);
                REQUIRE(o.shape == std::vector<std::int64_t>{count, 640});
                bool match = true;
                for (std::int64_t r = 0; r < count; ++r) {
                    const auto row = o.row(r);
                    const auto w = topk.window.row(r);
                    const auto c = topk.compressed.row(r);
                    for (std::size_t j = 0; j < 128; ++j) {
                        match = match && row[j] == (j < w.size() ? w[j] : -1);
                    }
                    for (std::size_t j = 0; j < 512; ++j) {
                        match = match && row[128 + j] == (j < c.size() ? c[j] : -1);
                    }
                }
                CHECK(match);
                // Ratio 2 at 200 positions: 100 compressed rows at most; c1 fills 512.
                CHECK(topk.compressed.shape[1] <= 512);
            }
        }
    }
}

TEST_CASE("engram_contribution: bf16(float(engram.in) + contribution) is golden in, bitwise, at layers 1 and 14") {
    const Golden& g = s2();
    for (int layer : {1, 14}) {
        for (const auto& [first, count] :
             {std::pair{std::int64_t{0}, g.n_tokens()}, std::pair{g.n_tokens(), std::int64_t{4}}}) {
            CAPTURE(layer);
            CAPTURE(first);
            const HostTensor<float> c = engram_contribution(g, layer, first, count);
            REQUIRE(c.shape == std::vector<std::int64_t>{count, std::int64_t{4} * kDim});
            const HostTensor<float> x = g.rows(layer, "engram.in", first, count);
            const HostTensor<float> in = g.rows(layer, "in", first, count);
            REQUIRE(x.data.size() == c.data.size());
            REQUIRE(in.data.size() == c.data.size());
            std::size_t differ = 0;
            for (std::size_t i = 0; i < c.data.size(); ++i) {
                differ += bf16_bits(x.data[i] + c.data[i]) != std::bit_cast<std::uint32_t>(in.data[i]) ? 1 : 0;
            }
            CHECK(differ == 0);
            // the contribution is not zero: the check above is not engram.in == in
            CHECK(std::any_of(c.data.begin(), c.data.end(), [](float v) { return v != 0.0f; }));
        }
    }
}

namespace {

std::map<std::pair<char, HookPhase>, int> by_phase(const std::vector<HookCall>& calls) {
    std::map<std::pair<char, HookPhase>, int> n;
    for (const HookCall& c : calls) {
        ++n[{c.hook, c.phase}];
    }
    return n;
}

const std::vector<std::int32_t> kTokens(100, 7);

}  // namespace

TEST_CASE("expected_calls: a Decode step in the Spec's order, with Engram and device phases") {
    const Step decode{
        .mode = Mode::Decode, .tokens = std::span(kTokens).first(1), .start_pos = 5, .logits = Logits::None};
    const auto calls = expected_calls(decode, 32, true, true);
    // Begin E, Begin M; block 0: Route, Hot, Cold; block 1: Upload E 1, Combine 0, Add E 1, Route 1 ...
    const std::vector<std::tuple<char, HookPhase, int>> first8{
        {'E', HookPhase::Begin, -1},
        {'M', HookPhase::Begin, -1},
        {'M', HookPhase::Route, 0},
        {'M', HookPhase::Hot, 0},
        {'M', HookPhase::Cold, 0},
        {'E', HookPhase::Upload, 1},
        {'M', HookPhase::Combine, 0},
        {'E', HookPhase::Add, 1},
    };
    REQUIRE(calls.size() >= first8.size());
    for (std::size_t i = 0; i < first8.size(); ++i) {
        CAPTURE(i);
        CHECK(calls[i].hook == std::get<0>(first8[i]));
        CHECK(calls[i].phase == std::get<1>(first8[i]));
        CHECK(calls[i].layer == std::get<2>(first8[i]));
    }
    const std::map<std::pair<char, HookPhase>, int> want{
        {{'E', HookPhase::Begin}, 1},
        {{'E', HookPhase::Upload}, 2},
        {{'E', HookPhase::Add}, 2},
        {{'E', HookPhase::End}, 1},
        {{'M', HookPhase::Begin}, 1},
        {{'M', HookPhase::Route}, 40},
        {{'M', HookPhase::Hot}, 40},
        {{'M', HookPhase::Cold}, 40},
        {{'M', HookPhase::Combine}, 40},
        {{'M', HookPhase::End}, 1},
    };
    CHECK(by_phase(calls) == want);
    // Segment H: Combine 39, then End E, End M.
    REQUIRE(calls.size() == 168);
    CHECK((calls[165].phase == HookPhase::Combine && calls[165].layer == 39));
    CHECK((calls[166].hook == 'E' && calls[166].phase == HookPhase::End));
    CHECK((calls[167].hook == 'M' && calls[167].phase == HookPhase::End));

    const HookCall& route = calls[2];
    CHECK(route.rows == 1);
    CHECK(route.k == 6);
    CHECK(route.picks == 6);
    CHECK(route.weights == 6);
    CHECK(route.x_host == 5'120);
    const HookCall& hot = calls[3];
    CHECK(hot.R == 32);
    REQUIRE(hot.tensors.size() == 1);
    CHECK(hot.tensors[0].shape == ttnn::Shape({1, 1, 32, 5'120}));
    CHECK(hot.tensors[0].dtype == ttnn::DataType::BFLOAT16);
    CHECK(hot.tensors[0].layout == ttnn::Layout::TILE);
    const HookCall& combine = calls[6];
    REQUIRE(combine.tensors.size() == 2);
    CHECK(combine.tensors[1].shape == ttnn::Shape({1, 1, 32, 5'120}));
    CHECK(combine.tensors[1].dtype == ttnn::DataType::FLOAT32);
    const HookCall& add = calls[7];
    REQUIRE(add.tensors.size() == 1);
    CHECK(add.tensors[0].shape == ttnn::Shape({1, 1, 32, 20'480}));
    CHECK(add.tensors[0].dtype == ttnn::DataType::FLOAT32);
    CHECK(add.tensors[0].layout == ttnn::Layout::TILE);
    CHECK(calls[5].rows == 1);  // Upload: the valid rows
}

TEST_CASE("expected_calls: a 100-row chunk without Engram or device phases has only the MoE host phases") {
    const Step chunk{.mode = Mode::Prefill, .tokens = kTokens, .start_pos = 0, .logits = Logits::Last};
    const auto calls = expected_calls(chunk, 2'048, false, false);
    const std::map<std::pair<char, HookPhase>, int> want{
        {{'M', HookPhase::Begin}, 1},
        {{'M', HookPhase::Route}, 40},
        {{'M', HookPhase::Cold}, 40},
        {{'M', HookPhase::End}, 1},
    };
    CHECK(by_phase(calls) == want);
    REQUIRE(calls.size() == 82);
    for (int L = 0; L < 40; ++L) {
        CAPTURE(L);
        const HookCall& route = calls[1 + (2 * L)];
        CHECK(
            (route.phase == HookPhase::Route && route.layer == L && route.rows == 100 && route.picks == 600 &&
             route.x_host == 512'000));
        CHECK((calls[2 + (2 * L)].phase == HookPhase::Cold && calls[2 + (2 * L)].layer == L));
    }
    const auto with_device = expected_calls(chunk, 2'048, true, true);
    const auto hot = std::find_if(
        with_device.begin(), with_device.end(), [](const HookCall& c) { return c.phase == HookPhase::Hot; });
    REQUIRE(hot != with_device.end());
    CHECK(hot->R == 2'048);
    CHECK(hot->tensors.at(0).shape == ttnn::Shape({1, 1, 2'048, 5'120}));
}

TEST_CASE("first_difference names the index and field of the first changed call; equal logs give none") {
    const Step decode{
        .mode = Mode::Decode, .tokens = std::span(kTokens).first(1), .start_pos = 5, .logits = Logits::None};
    const auto want = expected_calls(decode, 32, true, true);
    CHECK(first_difference(want, want).empty());

    auto got = want;
    got[7].layer = 2;
    const std::string d = first_difference(got, want);
    CHECK(d.find("call 7") != std::string::npos);
    CHECK(d.find("layer") != std::string::npos);

    got = want;
    got[3].tensors[0].dtype = ttnn::DataType::FLOAT32;
    const std::string t = first_difference(got, want);
    CHECK(t.find("call 3") != std::string::npos);
    CHECK(t.find("tensors") != std::string::npos);

    got = want;
    got.pop_back();
    CHECK(first_difference(got, want).find("call 167") != std::string::npos);
}
