// SPDX-License-Identifier: Apache-2.0

// 32-row steps of any Sessions through the attention path (002-ENGINE/BATCH/ROWS/ATTENTION): the per-row top-k
// through ttiom's declaration, the scorer over the span, and, on one LayerStack at four Sessions, the ratio-2
// compressor's partner and state and the readback of logit_rows; then a prefill chunk through the chunk ring
// (002-ENGINE/BATCH/ROWS/CHUNK-RING): the ring copies on a bare KvState, and a chunk of Session 3. Every expectation is
// a run of the same row "alone" (docs/architecture.md § 8.2.3, BATCH decision 1) or the top-k's bitwise rule
// (TTMETAL-TOPK-ROW-RANGE spec § The change), never the code under test. The op cases use synthetic tensors and
// no stack; the stack cases share one open, made by the first of them.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "alloc_check.hpp"
#include "dense/hc.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/ring_copy.hpp"
#include "dense/stages/attention/candidates.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "dense_model_config.hpp"
#include "device_fixture.hpp"
#include "fixture.hpp"
#include "replay_check.hpp"
#include "stack_hooks.hpp"
#include "test_paths.hpp"
#include "transients.hpp"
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
        const auto got_row = std::span(got).subspan(std::size_t{r} * k, k);
        const std::vector<std::uint32_t> row(got_row.begin(), got_row.end());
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

// The scores' raw rows, [32][kKeys · 2 B]; with kv_start, scored from that column.
std::vector<std::vector<std::byte>> score_rows(
    const ScorerRows& in,
    const ttnn::Tensor& k,
    std::uint32_t kv_len,
    const std::vector<std::uint32_t>& row_kv_len,
    std::optional<std::uint32_t> kv_start = std::nullopt) {
    const std::optional<ttnn::Tensor> start =
        kv_start ? std::optional(u32({*kv_start}, ttnn::Shape({1, 1}))) : std::nullopt;
    const ttnn::Tensor scores = ttiom::dense::attn::score_block(
        in.q,
        k,
        in.weights,
        u32({kv_len}, ttnn::Shape({1, 1})),
        u32(row_kv_len, ttnn::Shape({32})),
        start ? &*start : nullptr);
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

TEST_CASE("Top-k: the first step's valid length reads no stale column") {
    // Nothing visible yet: column 0 is -inf (the scorer's row_kv_len mask), the columns past it stale scores of an
    // earlier step. The top-512 over the step tables' valid length must read none of them: all sentinels.
    constexpr std::uint32_t W = 4'096;
    std::vector<float> values(std::size_t{32} * W);
    for (std::uint32_t r = 0; r < 32; ++r) {
        for (std::uint32_t c = 0; c < W; ++c) {
            values[(std::size_t{r} * W) + c] = c == 0 ? -kInf : level(r, c);
        }
    }
    const ttnn::Tensor scores = bf16_rows(32, W, values);
    const auto table = ttiom::dense::LayerTable::build(
        ttiom::dense::ModelArgs::parse(ttiom::test::dense::kModelConfigJson), 131'072, 2'048);
    const ttiom::dense::HostStepTables first = ttiom::dense::compute_step_tables(table, 0, 1, 32);
    const ttiom::dense::HostStepTables warm_up = ttiom::dense::compute_step_tables(table, 0, 0, 32);
    for (const auto& [name, valid] : {
             std::pair{std::string_view{"first step, ratio 2"}, first.valid_len2},
             std::pair{std::string_view{"warm-up, ratio 2"}, warm_up.valid_len2},
             std::pair{std::string_view{"warm-up, ratio 1"}, warm_up.valid_len1},
         }) {
        CAPTURE(name);
        REQUIRE(valid.size() == 1);
        CAPTURE(valid[0]);
        const std::vector<std::uint32_t> got =
            ttiom::dense::attn::top512(scores, u32(valid, ttnn::Shape({1, 1}))).to_vector<std::uint32_t>();
        REQUIRE(got.size() == std::size_t{32} * 512);
        CHECK(std::count(got.begin(), got.end(), kSentinel) == static_cast<std::ptrdiff_t>(got.size()));
    }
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
    // (d) the span from region 3's start; a start that is not a multiple of 32 floors to the same columns.
    const auto from3 = score_rows(rows, k, 4 * kRegion, in_region3, 3 * kRegion);
    const auto from3_17 = score_rows(rows, k, 4 * kRegion, in_region3, (3 * kRegion) + 17);
    for (std::uint32_t r = 0; r < 32; ++r) {
        CAPTURE(r);
        const std::vector<std::byte> own = columns(at_4k[r], 0, v[r]);
        CHECK(columns(at_16k[r], 0, v[r]) == own);             // (a) kv_len 4,096 and 16,384
        CHECK(columns(region3[r], 3 * kRegion, v[r]) == own);  // (c) region 3 as region 0
        CHECK(columns(from3[r], 3 * kRegion, v[r]) == own);    // (d)
        CHECK(columns(from3_17[r], 3 * kRegion, v[r]) == own);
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
    std::shared_ptr<ttiom::test::dense::AllocationLog> allocations;  // installed before open
    std::unique_ptr<LayerStack> stack;
};
Open& opened() {
    static Open* o = [] {
        (void)model_dir();  // opens the Model Directory (or skips) before the device
        auto* p = new Open;
        before_device_close([p] { p->stack.reset(); });
        p->allocations = ttiom::test::dense::AllocationLog::install(device());
        p->stack = ttiom::dense::testing::open(
            device(),
            model_dir(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = kSessions},
            p->moe,
            nullptr,
            ttiom::dense::testing::OpenOptions{.weight_layers = ttiom::test::dense::kBlocksLayers});
        p->allocations->mark_open_done();
        return p;
    }();
    return *o;
}
LayerStack& stack() { return *opened().stack; }

std::int32_t token(int s, std::int64_t p) {
    return static_cast<std::int32_t>(((std::int64_t{s} * 7'919) + (p * 37)) % 50'000) + 3;
}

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
    const std::size_t row = std::size_t{t.logical_shape()[-1]} * t.element_size();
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
        .compressor = rows_of(kv.compressor_state.at(2), std::int64_t{2} * slot, 2)};
}

}  // namespace

namespace {

// Distinct row contents: row r of a fill tagged `tag`, as 512 bf16 bit patterns.
std::vector<std::uint16_t> tagged_rows(std::int64_t n, std::uint16_t tag) {
    std::vector<std::uint16_t> v(static_cast<std::size_t>(n) * 512);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<std::uint16_t>((std::size_t{tag} * 4'099U) + (i / 512 * 131U) + (i % 512));
    }
    return v;
}

void write_rows_at(ttnn::Tensor& t, std::int64_t first, const std::vector<std::uint16_t>& rows) {
    const std::size_t row = std::size_t{t.logical_shape()[-1]} * t.element_size();
    ttnn::copy_to_device(
        device().mesh_command_queue(0),
        reinterpret_cast<const std::byte*>(rows.data()),
        t,
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(first) * row, rows.size() * 2));
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
}

}  // namespace

// The copies on a bare KvState at four Sessions (docs/architecture.md § 8.2.1): Session 2's window KV of layers 3
// and 21 (two KV Groups) into the chunk ring and back, every other Session's ring untouched.
TEST_CASE("Ring copy: Session 2's ring into the chunk ring and back, the other Sessions' rings unchanged") {
    using namespace ttiom::dense;  // NOLINT(google-build-using-namespace)
    const ModelArgs args =
        ModelArgs::parse(model_dir().device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
    const LayerTable table = LayerTable::build(args, 4'096, 2'048, kSessions);
    KvState kv = allocate_kv_state(device(), table, ttnn::DataType::BFLOAT16);
    const std::int64_t S = table.ring_slots();
    constexpr std::int64_t p = 300, rows = 64, e = p + rows;
    const std::array<int, 2> layers{3, 21};
    const auto group = [&](int layer) -> ttnn::Tensor& { return kv.kv_group.at(table[layer].kv_group); };
    const auto small = [&](int layer, int s) { return table[layer].ring_base + table.session_ring_offset(s); };
    const auto chunk = [&](int layer) { return table[layer].ring_base + table.chunk_ring_offset(); };
    const auto row = [](const std::vector<std::byte>& rows_, std::int64_t r) {
        return std::vector<std::byte>(rows_.begin() + (r * 1'024), rows_.begin() + ((r + 1) * 1'024));
    };
    std::vector<std::vector<std::byte>> before;  // per layer and Session: its 160 rows
    for (const int layer : layers) {
        for (int s = 0; s < kSessions; ++s) {
            write_rows_at(group(layer), small(layer, s), tagged_rows(160, static_cast<std::uint16_t>(layer + s)));
            before.push_back(rows_of(group(layer), small(layer, s), 160));
        }
        write_rows_at(group(layer), chunk(layer), tagged_rows(S, static_cast<std::uint16_t>(layer + 50)));
    }

    const RingCopyTables tables = ring_copy_tables(p, rows, static_cast<int>(S));
    write_ring_copy_tables(kv, tables);
    copy_into_chunk_ring(table, kv, 2);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    for (std::size_t l = 0; l < layers.size(); ++l) {
        CAPTURE(layers[l]);
        const std::vector<std::byte> got = rows_of(group(layers[l]), chunk(layers[l]), S);
        const std::vector<std::byte>& own = before[(l * kSessions) + 2];
        for (std::int64_t q = p - 127; q < p; ++q) {
            CAPTURE(q);
            CHECK(row(got, q % S) == row(own, q % 160));
        }
    }

    // The chunk's last 128 positions in the chunk ring, back into the small ring.
    std::vector<std::vector<std::byte>> written;
    for (const int layer : layers) {
        write_rows_at(group(layer), chunk(layer), tagged_rows(S, static_cast<std::uint16_t>(layer + 90)));
        written.push_back(rows_of(group(layer), chunk(layer), S));
    }
    copy_out_of_chunk_ring(table, kv, 2);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    for (std::size_t l = 0; l < layers.size(); ++l) {
        CAPTURE(layers[l]);
        const std::vector<std::byte> got = rows_of(group(layers[l]), small(layers[l], 2), 160);
        for (std::int64_t q = e - 160; q < e; ++q) {
            CAPTURE(q);
            const std::vector<std::byte>& want = q >= e - 128 ? written[l] : before[(l * kSessions) + 2];
            CHECK(row(got, q % 160) == row(want, q >= e - 128 ? q % S : q % 160));
        }
        for (const int s : {0, 1, 3}) {
            CAPTURE(s);
            CHECK(rows_of(group(layers[l]), small(layers[l], s), 160) == before[(l * kSessions) + s]);
        }
    }
}

// Carries the binary's one stack open (layers 2, 20, 24 at 4 Sessions, shared with Logits and Chunk): 4.9 s quiet
// (load 3-7, io full avg60 3.5-4.8), 4.9-5.1 s at io 6-44; 13.3 s at load 1.9-12, io 46. No faster version keeps the
// three cases' coverage (Issue 005-SSD-STREAMING/HOST-TIER/REPLICAS/DENSE-ROWS-COMPRESSOR-13S).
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
    constexpr std::int64_t kLong = std::int64_t{35} * 32;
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

namespace {

// Session `slot`'s state after P positions, per layer of kBlocksLayers that the step writes: its 160 small-ring rows,
// and at a KV source its compressed rows [0, valid) of its region, index keys, TILE-copy rows (through the chunk's view
// of the region) and compressor slots.
struct SessionState {
    std::vector<std::vector<std::byte>> rings, compressed, index_keys, tile_rows, compressor;
};
SessionState session_state(int slot, std::int64_t P) {
    using namespace ttiom::dense;  // NOLINT(google-build-using-namespace)
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    KvState& kv = testing::kv_state(stack());
    const LayerTable& table = testing::layer_table(stack());
    SessionState out;
    for (const int layer : ttiom::test::dense::kBlocksLayers) {
        CAPTURE(layer);
        const LayerInfo& info = table[layer];
        const ttnn::Tensor& group_kv = kv.kv_group.at(static_cast<std::size_t>(info.kv_group));
        out.rings.push_back(rows_of(group_kv, info.ring_base + table.session_ring_offset(slot), 160));
        if (!info.owns_kv) {
            continue;
        }
        const KvGroup& group = table.groups()[static_cast<std::size_t>(info.kv_group)];
        const std::int64_t valid = info.compress_ratio == 2 ? (P + 1) / 2 : P;
        out.compressed.push_back(rows_of(group_kv, group.compressed_base + (slot * group.stride), valid));
        out.index_keys.push_back(rows_of(kv.index_keys.at(layer), slot * group.stride, valid));
        const ttnn::Tensor& tiles = kv.index_key_tiles.at(layer);
        const ttnn::Tensor view = hc::page_view(
            tiles,
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(group.stride + 32), 128}),
            static_cast<std::uint64_t>(slot * group.stride / 8));
        const std::vector<std::byte> rows =
            raw_bytes(ttnn::to_layout(ttnn::typecast(view, ttnn::DataType::BFLOAT16), ttnn::Layout::ROW_MAJOR));
        out.tile_rows.emplace_back(rows.begin(), rows.begin() + (valid * 256));
        if (info.compress_ratio == 2) {
            out.compressor.push_back(rows_of(kv.compressor_state.at(layer), std::int64_t{2} * slot, 2));
        }
    }
    return out;
}

void check_equal(const SessionState& got, const SessionState& alone) {
    CHECK(got.rings == alone.rings);
    CHECK(got.compressed == alone.compressed);
    CHECK(got.index_keys == alone.index_keys);
    CHECK(got.tile_rows == alone.tile_rows);
    CHECK(got.compressor == alone.compressor);
}

// The logits and states one Session's chunk sequence leaves.
struct ChunkRun {
    std::vector<std::vector<std::uint32_t>> logits;  // chunk 1, the 3 decode rows, chunk 2, the last decode row
    SessionState after_chunk2, after_decode;
    double chunk2_ms = 0;
};

}  // namespace

// docs/architecture.md § 8.2.1 and § 8.2.3's chunk row: a chunk of Session 3 at four Sessions, between 32-row steps
// that also hold rows of Session 1, against the same sequence alone in Session 0. Chunk 2 starts at an odd position
// > 127 and reaches over 512 visible positions (layer 20's top-512 selects, layer 24's mask is active); 300 + 3 + 400
// positions write all 160 small-ring slots, so no stale row of an earlier case is compared. Then the copies' cost.
TEST_CASE("Chunk: a prefill chunk of Session 3 through the chunk ring equals the same chunk alone in Session 0") {
    using namespace ttiom::dense;  // NOLINT(google-build-using-namespace)
    using ttiom::test::dense::allocation_around;
    using ttiom::test::dense::expect_no_buffer_in_transients;
    LayerStack& st = stack();
    const auto& log = *opened().allocations;
    for (int s = 0; s < kSessions; ++s) {
        st.reset(s);
    }
    constexpr std::int64_t kChunk1 = 300, kDecodes = 3, kChunk2At = kChunk1 + kDecodes, kChunk2 = 400;
    constexpr std::int64_t kEnd = kChunk2At + kChunk2;
    st.run(RowStep({{1, 0, 32}}).step());

    // with_session1: each decode step also holds a row of Session 1, ahead of the Session's own.
    const auto sequence = [&](int slot, bool with_session1) {
        ChunkRun out;
        const auto chunk = [&](std::int64_t first, std::int64_t rows) {
            const auto [before, after] = allocation_around(device(), [&] {
                const auto t0 = std::chrono::steady_clock::now();
                st.run(RowStep({{slot, first, static_cast<int>(rows), false, 3}}, Logits::Last).step());
                out.logits.push_back(logit_bits());
                out.chunk2_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            });
            CHECK(before.dram == after.dram);
            CHECK(before.l1 == after.l1);
            expect_no_buffer_in_transients(device(), log, testing::trace_ids(st));
        };
        std::int64_t p1 = 32;
        const auto decode = [&](std::int64_t p) {
            std::vector<Part> parts;
            if (with_session1) {
                parts.push_back({1, p1++, 1, false, -1, Mode::Decode});
            }
            parts.push_back({slot, p, 1, true, 3, Mode::Decode});
            st.run(RowStep(parts, Logits::All).step());
            out.logits.push_back(logit_bits());
        };
        chunk(0, kChunk1);
        for (std::int64_t i = 0; i < kDecodes; ++i) {
            decode(kChunk1 + i);
        }
        chunk(kChunk2At, kChunk2);
        CHECK(st.position(slot) == kEnd);
        out.after_chunk2 = session_state(slot, kEnd);
        decode(kEnd);
        out.after_decode = session_state(slot, kEnd + 1);
        return out;
    };
    const ChunkRun got = sequence(3, true);
    CHECK(st.position(1) == 32 + kDecodes + 1);
    st.reset(0);
    const ChunkRun alone = sequence(0, false);
    REQUIRE(got.logits.size() == alone.logits.size());
    for (std::size_t i = 0; i < got.logits.size(); ++i) {
        CAPTURE(i);
        CHECK(got.logits[i].size() == std::size_t{kVocab});
        CHECK(got.logits[i] == alone.logits[i]);
    }
    check_equal(got.after_chunk2, alone.after_chunk2);
    check_equal(got.after_decode, alone.after_decode);

    // The copies' cost, on chunk 2's tables of Session 0 (the last chunk); nothing reads that state afterwards.
    KvState& kv = testing::kv_state(st);
    const LayerTable& table = testing::layer_table(st);
    auto& queue = device().mesh_command_queue(0);
    std::vector<double> ms;
    for (int i = 0; i < 5; ++i) {
        tt::tt_metal::distributed::Finish(queue);
        const auto t0 = std::chrono::steady_clock::now();
        copy_into_chunk_ring(table, kv, 0);
        copy_out_of_chunk_ring(table, kv, 0);
        tt::tt_metal::distributed::Finish(queue);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    std::cout << "dense ring copy: " << ms[2] << " ms a chunk (160 write_rows)\n";
    std::cout << "dense chunk: " << got.chunk2_ms << " ms\n";
}
