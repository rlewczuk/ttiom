// SPDX-License-Identifier: Apache-2.0

// 32-row steps of any Sessions through the attention path (002-ENGINE/BATCH/ROWS/ATTENTION): the per-row top-k
// through ttiom's declaration, the scorer over the span, and, on one LayerStack at four Sessions, the ratio-2
// compressor's partner and state, the readback of logit_rows and the guard of > 32 rows. Every expectation is a
// run of the same row "alone" (docs/architecture.md § 8.2.3, BATCH decision 1) or the top-k's bitwise rule
// (TTMETAL-TOPK-ROW-RANGE spec § The change), never the code under test. The op cases use synthetic tensors and
// no stack; the stack cases share one open, made by the first of them.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/stages/attention/candidates.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "fixture.hpp"
#include "replay_check.hpp"
#include "stack_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttnn_compat/indexer_ops.hpp"

using ttiom::ModelDir;
using ttiom::dense::Config;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::dense::attn::upload;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;
using ttiom::test::dense::raw_bytes;

namespace {

constexpr std::uint32_t kSentinel = 0xFFFF'FFFF;
constexpr float kInf = std::numeric_limits<float>::infinity();

// ---- Top-k ----

// 32 rows (start, length) over width W: starts distinct multiples of 8 (some not of 32), lengths distinct, among them
// 0, one below k and one equal to the width left.
struct Range {
    std::uint32_t start, length;
};
std::vector<Range> topk_ranges(std::uint32_t W, std::uint32_t k) {
    std::vector<Range> out;
    std::set<std::uint32_t> lengths;
    const std::uint32_t pitch = (W - 64) / 32 / 8 * 8;
    for (std::uint32_t r = 0; r < 32; ++r) {
        const std::uint32_t start = (r * pitch) + (8 * (r % 4));
        const std::uint32_t left = W - start;
        std::uint32_t length = 0;
        switch (r) {
            case 0: length = 0; break;
            case 1: length = k / 3; break;  // < k
            case 2: length = left; break;   // the width left
            case 3: length = k; break;
            default: length = std::min(left, (k / 2) + ((r * 977) % (2 * k))); break;
        }
        length = std::min(length, left);
        while (length > 0 && lengths.contains(length)) {
            --length;
        }
        lengths.insert(length);
        out.push_back({start, length});
    }
    return out;
}

// One of 64 levels, exact in bf16: ties everywhere.
float level(std::uint32_t r, std::uint32_t c) {
    return (static_cast<float>(((r * 7919U) + (c * 104'729U)) % 64U) / 8.0f) - 4.0f;
}

ttnn::Tensor bf16_rows(std::uint32_t R, std::uint32_t W, const std::vector<float>& v) {
    std::vector<bfloat16> b(v.begin(), v.end());
    return upload(device(), std::move(b), ttnn::Shape({1, 1, R, W}), ttnn::DataType::BFLOAT16);
}

// The per-row call over 32 rows, each row's values at its range and +inf elsewhere (a read shows as a winner),
// against TTMETAL-TOPK-ROW-RANGE's bitwise rule: start + the ids of a one-row call of the same width holding the
// row's values at [0, length) with scalar valid_length = length; k sentinels at length 0.
void check_topk(std::uint32_t W, std::uint32_t k) {
    CAPTURE(W);
    CAPTURE(k);
    const std::vector<Range> ranges = topk_ranges(W, k);
    std::vector<float> values(std::size_t{32} * W, kInf);
    std::vector<std::uint32_t> table;
    for (std::uint32_t r = 0; r < 32; ++r) {
        for (std::uint32_t j = 0; j < ranges[r].length; ++j) {
            values[(std::size_t{r} * W) + ranges[r].start + j] = level(r, j);
        }
        table.push_back(ranges[r].start);
        table.push_back(ranges[r].length);
    }
    const ttnn::Tensor range_table = upload(device(), std::move(table), ttnn::Shape({32, 2}), ttnn::DataType::UINT32);
    const std::vector<std::uint32_t> got = ttnn::experimental::topk_large_indices(
                                               bf16_rows(32, W, values),
                                               k,
                                               std::nullopt,
                                               std::nullopt,
                                               0,
                                               std::nullopt,
                                               std::nullopt,
                                               std::nullopt,
                                               std::nullopt,
                                               range_table)
                                               .to_vector<std::uint32_t>();
    REQUIRE(got.size() == std::size_t{32} * k);
    for (std::uint32_t r = 0; r < 32; ++r) {
        CAPTURE(r);
        const Range rr = ranges[r];
        CAPTURE(rr.start);
        CAPTURE(rr.length);
        std::vector<std::uint32_t> want(k, kSentinel);
        if (rr.length > 0) {
            std::vector<float> one(W, kInf);
            for (std::uint32_t j = 0; j < rr.length; ++j) {
                one[j] = level(r, j);
            }
            want =
                ttnn::experimental::topk_large_indices(bf16_rows(1, W, one), k, rr.length).to_vector<std::uint32_t>();
            for (std::uint32_t& id : want) {
                id = id == kSentinel ? id : id + rr.start;
            }
        }
        const std::vector<std::uint32_t> row(
            got.begin() + (std::size_t{r} * k), got.begin() + (std::size_t{r + 1} * k));
        const auto diff = std::mismatch(row.begin(), row.end(), want.begin());
        CAPTURE(diff.first - row.begin());
        CHECK(row == want);
    }
}

// ---- Scorer ----

constexpr std::uint32_t kRegion = 4'096;
constexpr std::uint32_t kKeys = (4 * kRegion) + 32;  // 4 regions, then the 32 zero rows

// FP4 E2M1 values, exact in bfp8_b with one scale (B1's inputs).
std::vector<float> fp4(std::size_t n, std::mt19937& g) {
    static constexpr std::array<float, 8> kLevels{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::uniform_int_distribution<int> pick(0, 15);
    std::vector<float> v(n);
    for (float& x : v) {
        const int k = pick(g);
        x = ((k & 8) != 0 ? -1.0f : 1.0f) * kLevels.at(static_cast<std::size_t>(k & 7));
    }
    return v;
}

ttnn::Tensor tiles(std::vector<float> v, const ttnn::Shape& shape, ttnn::DataType dtype) {
    const ttnn::Tensor t = upload(device(), std::move(v), shape, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
    return ttnn::typecast(t, dtype);
}

ttnn::Tensor u32(std::vector<std::uint32_t> v, const ttnn::Shape& shape) {
    return upload(device(), std::move(v), shape, ttnn::DataType::UINT32);
}

struct ScorerRows {
    ttnn::Tensor q, weights;  // [1,32,32,128] bfp8_b, [1,1,32,32] bf16 TILE
};
ScorerRows scorer_rows(std::mt19937& g) {
    std::vector<float> w = fp4(std::size_t{32} * 32, g);
    for (float& x : w) {
        x /= 64.0f;
    }
    return {
        .q = tiles(fp4(std::size_t{32} * 32 * 128, g), ttnn::Shape({1, 32, 32, 128}), ttnn::DataType::BFLOAT8_B),
        .weights = tiles(std::move(w), ttnn::Shape({1, 1, 32, 32}), ttnn::DataType::BFLOAT16)};
}

// The scores' raw rows, [32][kKeys · 2 B].
std::vector<std::vector<std::byte>> score_rows(
    const ScorerRows& in, const ttnn::Tensor& k, std::uint32_t kv_len, const std::vector<std::uint32_t>& row_kv_len) {
    const ttnn::Tensor scores = ttiom::dense::attn::score_block(
        in.q, k, in.weights, u32({kv_len}, ttnn::Shape({1, 1})), u32(row_kv_len, ttnn::Shape({32})));
    REQUIRE(scores.logical_shape() == ttnn::Shape({1, 1, 32, kKeys}));
    const std::vector<std::byte> bytes = raw_bytes(scores);
    REQUIRE(bytes.size() == std::size_t{32} * kKeys * 2);
    std::vector<std::vector<std::byte>> rows;
    for (std::size_t r = 0; r < 32; ++r) {
        const auto* row = &bytes[r * kKeys * 2];
        rows.emplace_back(row, row + (std::size_t{kKeys} * 2));
    }
    return rows;
}

// Columns [from, from + n) of a raw bf16 row.
std::vector<std::byte> columns(const std::vector<std::byte>& row, std::uint32_t from, std::uint32_t n) {
    return {row.begin() + (std::ptrdiff_t{from} * 2), row.begin() + (std::ptrdiff_t{from + n} * 2)};
}

}  // namespace

TEST_CASE("Top-k, ttiom's device check: per-row ranges equal the one-row call over the row's values") {
    // The top-512 over a TILE copy of 4 regions of 4,096 rows + 32; the top-2,048 over its block maxima
    // (max(2,048, ceil32(T / 8)) blocks).
    check_topk((4 * 4'096) + 32, 512);
    check_topk(2'080, 2'048);
}

TEST_CASE("Scorer over the span: a row's scores below its row_kv_len are the bits of its own region alone") {
    std::mt19937 g(20'261'114);
    // Region 3 holds region 0's keys, so a row there must score as a row of region 0.
    std::vector<float> keys(std::size_t{kKeys} * 128, 0.0f);
    {
        const std::vector<float> region = fp4(std::size_t{kRegion} * 128, g);
        std::copy(region.begin(), region.end(), keys.begin());
        std::copy(region.begin(), region.end(), keys.begin() + (std::ptrdiff_t{3} * kRegion * 128));
        const std::vector<float> other = fp4(std::size_t{2} * kRegion * 128, g);
        std::copy(other.begin(), other.end(), keys.begin() + (std::ptrdiff_t{kRegion} * 128));
    }
    const ttnn::Tensor k = tiles(std::move(keys), ttnn::Shape({1, 1, kKeys, 128}), ttnn::DataType::BFLOAT8_B);
    const ScorerRows rows = scorer_rows(g);
    std::vector<std::uint32_t> v(32);  // each row's visible count in its region, some not a multiple of 32
    for (std::uint32_t r = 0; r < 32; ++r) {
        v[r] = 1 + ((r * 1'237) % kRegion);
    }
    v[5] = kRegion;
    std::vector<std::uint32_t> in_region3(v);
    for (std::uint32_t& x : in_region3) {
        x += 3 * kRegion;
    }

    const auto at_4k = score_rows(rows, k, kRegion, v);
    const auto at_16k = score_rows(rows, k, 4 * kRegion, v);
    const auto region3 = score_rows(rows, k, 4 * kRegion, in_region3);
    for (std::uint32_t r = 0; r < 32; ++r) {
        CAPTURE(r);
        const std::vector<std::byte> own = columns(at_4k[r], 0, v[r]);
        CHECK(columns(at_16k[r], 0, v[r]) == own);             // (a) kv_len 4,096 and 16,384
        CHECK(columns(region3[r], 3 * kRegion, v[r]) == own);  // (c) region 3 as region 0
    }

    // (b) the other 31 rows' q, weights and row_kv_len changed: a row at each end and one inside.
    for (const std::uint32_t target : {0U, 17U, 31U}) {
        CAPTURE(target);
        const ScorerRows other = scorer_rows(g);
        // The target's own q and weights, as rows of the other inputs: host values of the other tensors with the
        // target row put back.
        std::vector<float> q = ttnn::typecast(other.q, ttnn::DataType::FLOAT32).to_vector<float>();
        std::vector<float> w = ttnn::typecast(other.weights, ttnn::DataType::FLOAT32).to_vector<float>();
        const std::vector<float> q0 = ttnn::typecast(rows.q, ttnn::DataType::FLOAT32).to_vector<float>();
        const std::vector<float> w0 = ttnn::typecast(rows.weights, ttnn::DataType::FLOAT32).to_vector<float>();
        for (std::size_t h = 0; h < 32; ++h) {
            const std::size_t at = ((h * 32) + target) * 128;
            std::copy(
                q0.begin() + static_cast<std::ptrdiff_t>(at),
                q0.begin() + static_cast<std::ptrdiff_t>(at + 128),
                q.begin() + static_cast<std::ptrdiff_t>(at));
        }
        std::copy(
            w0.begin() + (std::ptrdiff_t{target} * 32),
            w0.begin() + (std::ptrdiff_t{target + 1} * 32),
            w.begin() + (std::ptrdiff_t{target} * 32));
        const ScorerRows mixed{
            .q = tiles(std::move(q), ttnn::Shape({1, 32, 32, 128}), ttnn::DataType::BFLOAT8_B),
            .weights = tiles(std::move(w), ttnn::Shape({1, 1, 32, 32}), ttnn::DataType::BFLOAT16)};
        std::vector<std::uint32_t> lens(32);
        for (std::uint32_t r = 0; r < 32; ++r) {
            lens[r] = r == target ? v[r] : 1 + ((r * 3'571) % (4 * kRegion));
        }
        const auto got = score_rows(mixed, k, 4 * kRegion, lens);
        CHECK(columns(got[target], 0, v[target]) == columns(at_4k[target], 0, v[target]));
    }
}

// ---- The stack at four Sessions ----

namespace {

constexpr int kSessions = 4;
constexpr int kVocab = 129'280;

const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

// dense_blocks' layers (2: a ratio-2 KV source; 20: the candidate blocks; 24: their mask), zero MoE, no Engram: one
// open for the binary, on the first stack case.
struct Open {
    ttiom::test::dense::ZeroMoeHook moe;
    std::unique_ptr<LayerStack> stack;
};
LayerStack& stack() {
    static Open* o = [] {
        auto* p = new Open;
        before_device_close([p] { p->stack.reset(); });
        p->stack = ttiom::dense::testing::open(
            device(),
            model_dir(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = kSessions},
            p->moe,
            nullptr,
            ttiom::dense::testing::OpenOptions{.weight_layers = ttiom::test::dense::kBlocksLayers});
        return p;
    }();
    return *o->stack;
}

std::int32_t token(int s, std::int64_t p) { return static_cast<std::int32_t>(((s * 7'919) + (p * 37)) % 50'000) + 3; }

// A step of parts, each `rows` rows of Session s from position first; owns its per-row spans.
struct Part {
    int s;
    std::int64_t first;
    int rows;
    bool marked = false;
    int tokens_of = -1;  // the Session whose tokens the rows carry; -1: s
    Mode mode = Mode::Prefill;
};
struct RowStep {
    std::vector<Part> parts;
    Logits logits = Logits::None;
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<Mode> modes;
    std::vector<std::uint8_t> logit_rows;

    RowStep(std::vector<Part> parts_, Logits logits_ = Logits::None) : parts(std::move(parts_)), logits(logits_) {
        for (const Part& part : parts) {
            for (int i = 0; i < part.rows; ++i) {
                tokens.push_back(token(part.tokens_of < 0 ? part.s : part.tokens_of, part.first + i));
                sessions.push_back(part.s);
                positions.push_back(part.first + i);
                modes.push_back(part.mode);
                logit_rows.push_back(part.marked ? 1 : 0);
            }
        }
    }
    Step step() const {
        return Step{
            .mode = modes.at(0),
            .tokens = tokens,
            .start_pos = positions.at(0),
            .logits = logits,
            .sessions = sessions,
            .positions = positions,
            .modes = modes,
            .logit_rows =
                logits == Logits::All ? std::span<const std::uint8_t>(logit_rows) : std::span<const std::uint8_t>{}};
    }
    // Session s's parts only, in Session `slot`; empty when it has none.
    std::vector<Part> alone(int s, int slot) const {
        std::vector<Part> out;
        for (const Part& part : parts) {
            if (part.s == s) {
                out.push_back(
                    {slot, part.first, part.rows, part.marked, part.tokens_of < 0 ? s : part.tokens_of, part.mode});
            }
        }
        return out;
    }
};

void run(const std::vector<Part>& parts, Logits logits = Logits::None) {
    if (!parts.empty()) {
        stack().run(RowStep(parts, logits).step());
    }
}

// Session s's steps of `steps` alone, in Session `slot`, from a reset.
void replay_alone(const std::vector<RowStep>& steps, int s, int slot) {
    stack().reset(slot);
    for (const RowStep& step : steps) {
        run(step.alone(s, slot));
    }
}

// Rows [first, first + n) of a ROW_MAJOR tensor, raw.
std::vector<std::byte> rows_of(const ttnn::Tensor& t, std::int64_t first, std::int64_t n) {
    const std::size_t row = t.logical_shape()[-1] * t.element_size();
    std::vector<std::byte> out(static_cast<std::size_t>(n) * row);
    if (n > 0) {
        ttnn::copy_to_host(
            device().mesh_command_queue(0),
            t,
            out.data(),
            tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row, out.size()));
    }
    return out;
}

// Layer 2's state of Session `slot` after P positions: its compressed KV rows and index keys of its region, and its
// compressor slots 2·slot, 2·slot + 1.
struct Layer2 {
    std::vector<std::byte> compressed, index_keys, compressor;
};
Layer2 layer2(int slot, std::int64_t P) {
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    ttiom::dense::KvState& kv = ttiom::dense::testing::kv_state(stack());
    const ttiom::dense::LayerTable& table = ttiom::dense::testing::layer_table(stack());
    const ttiom::dense::LayerInfo& info = table[2];
    const ttiom::dense::KvGroup& group = table.groups()[static_cast<std::size_t>(info.kv_group)];
    const std::int64_t n = (P + 1) / 2;
    return {
        .compressed = rows_of(
            kv.kv_group.at(static_cast<std::size_t>(info.kv_group)), group.compressed_base + (slot * group.stride), n),
        .index_keys = rows_of(kv.index_keys.at(2), slot * group.stride, n),
        .compressor = rows_of(kv.compressor_state.at(2), 2 * slot, 2)};
}

}  // namespace

TEST_CASE("Compressor: layer 2's compressed rows, index keys and state slots of each Session are those alone") {
    LayerStack& st = stack();
    for (int s = 0; s < kSessions; ++s) {
        st.reset(s);
    }
    // Session 3 runs once before the sequence, which has none of its rows.
    run({{3, 0, 5}});
    // Every mixed step holds first rows at both parities; Session 1's first rows at odd positions take their
    // partner from its state slot; Session 0 restarts at 0 inside the last one.
    const std::vector<RowStep> steps{
        RowStep({{1, 0, 3}}),
        RowStep({{0, 0, 4}, {1, 3, 6}}),
        RowStep({{2, 0, 2}, {0, 4, 9}, {1, 9, 1}}),
        RowStep({{1, 10, 11}, {0, 13, 2}, {2, 2, 4}}),
        RowStep({{0, 0, 5}, {1, 21, 10}, {2, 6, 4}}),
    };
    for (const RowStep& step : steps) {
        st.run(step.step());
    }
    const std::array<std::int64_t, kSessions> P{5, 31, 10, 5};
    std::vector<Layer2> mixed;
    for (int s = 0; s < kSessions; ++s) {
        CAPTURE(s);
        CHECK(st.position(s) == P.at(static_cast<std::size_t>(s)));
        mixed.push_back(layer2(s, P.at(static_cast<std::size_t>(s))));
    }
    for (int s = 0; s < 3; ++s) {
        CAPTURE(s);
        replay_alone(steps, s, s);
        CHECK(st.position(s) == P.at(static_cast<std::size_t>(s)));
        const Layer2 alone = layer2(s, P.at(static_cast<std::size_t>(s)));
        const Layer2& got = mixed.at(static_cast<std::size_t>(s));
        CHECK(got.compressed == alone.compressed);
        CHECK(got.index_keys == alone.index_keys);
        CHECK(got.compressor == alone.compressor);
    }
}

namespace {

// logits() of the last step as raw bits.
std::vector<std::uint32_t> logit_bits() {
    const std::span<const float> l = stack().logits();
    std::vector<std::uint32_t> out(l.size());
    std::memcpy(out.data(), l.data(), l.size() * sizeof(float));
    return out;
}

// Rows [first, first + n) of `bits`, rows of kVocab.
std::vector<std::uint32_t> logit_rows_of(const std::vector<std::uint32_t>& bits, int first, int n) {
    return {bits.begin() + (std::ptrdiff_t{first} * kVocab), bits.begin() + (std::ptrdiff_t{first + n} * kVocab)};
}

}  // namespace

TEST_CASE("Logits: logit_rows return the marked rows in row order, each the bits of its row alone") {
    LayerStack& st = stack();
    for (int s = 0; s < kSessions; ++s) {
        st.reset(s);
    }
    // Session 0 past 1,100 positions (the top-512 selects at layers 2, 20 and 24) in 32-row steps of its own, then
    // short prefixes of the others in one mixed step.
    constexpr std::int64_t kLong = 35 * 32;
    std::vector<RowStep> prefix;
    for (std::int64_t p = 0; p < kLong; p += 32) {
        prefix.emplace_back(std::vector<Part>{{0, p, 32}});
    }
    prefix.emplace_back(std::vector<Part>{{1, 0, 5}, {2, 0, 9}, {3, 0, 3}});
    for (const RowStep& step : prefix) {
        st.run(step.step());
    }
    // Two marked Score parts (Session 2's, then the long Session's) with Session 1's unmarked Prefill between them.
    const RowStep mixed(
        {{2, 9, 8, true, -1, Mode::Score}, {1, 5, 8}, {0, kLong, 12, true, -1, Mode::Score}, {3, 3, 4}}, Logits::All);
    st.run(mixed.step());
    const std::vector<std::uint32_t> got = logit_bits();
    REQUIRE(got.size() == std::size_t{20} * kVocab);
    const std::vector<std::uint32_t> got2 = logit_rows_of(got, 0, 8), got0 = logit_rows_of(got, 8, 12);

    // Session s's prefix and part alone in Session `slot`: its logits.
    const auto alone = [&](int s, int slot) {
        replay_alone(prefix, s, slot);
        run(mixed.alone(s, slot), Logits::All);
        return logit_bits();
    };
    CHECK(alone(2, 2) == got2);
    CHECK(alone(2, 0) == got2);  // in Session 0's slot
    CHECK(alone(0, 0) == got0);
}

TEST_CASE("Guard: a 33-row Prefill step of one Session at four Sessions throws, every position unchanged") {
    LayerStack& st = stack();
    run({{2, 0, 5}});
    std::array<std::int64_t, kSessions> before{};
    for (int s = 0; s < kSessions; ++s) {
        before.at(static_cast<std::size_t>(s)) = st.position(s);
    }
    // At Session 2's position, and at 0 (a restart must not reset it either).
    CHECK_THROWS_AS(st.run(RowStep({{2, st.position(2), 33}}).step()), std::logic_error);
    CHECK_THROWS_AS(st.run(RowStep({{2, 0, 33}}).step()), std::logic_error);
    for (int s = 0; s < kSessions; ++s) {
        CAPTURE(s);
        CHECK(st.position(s) == before.at(static_cast<std::size_t>(s)));
    }
}
