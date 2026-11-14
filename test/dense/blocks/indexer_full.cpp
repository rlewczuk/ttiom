// SPDX-License-Identifier: Apache-2.0

// dense_indexer_full (long): INDEXER's breadth on dense-fast's 9 layers at 131,072 positions (the full-context key
// copies, T = 131,104 and 65,568, which the fixture's 4,096 do not reach). The index sources 2, 14, 20 and 24 under
// PerLayer over every dense_fast() schedule of s2 and c1; layers 3, 21 and 39 forced; chained runs with and without
// layer 20's candidate mask; the synthetic candidate check at 32 and 256 rows; the scorer against a host fp64
// reference; the valid-length path against the full-capacity one, bitwise; the allocation check and the key tilize's
// time per decode step. REF's per-layer number beside each point.

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/trace.hpp>

#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "candidates_reference.hpp"
#include "dense/kv_state.hpp"
#include "dense/stages/attention/candidates.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "fixture.hpp"
#include "indexer_golden.hpp"
#include "ttiom/ops/tile_row_write.hpp"
#include "ttnn_compat/indexer_ops.hpp"

using namespace ttiom::test::dense;
namespace attn = ttiom::dense::attn;
namespace testing = ttiom::dense::testing;

namespace {

[[maybe_unused]] const bool configured = [] {
    configure_blocks(BlocksConfig{.layers = kFullLayers, .config = {131'072, 2'048}});
    return true;
}();

bool owns_kv(int layer) { return layer == 2 || layer == 14 || layer == 20; }

// PerLayer at the index sources 2, 14, 20 and 24, unforced: indexer.q, indexer.k and the index keys at the KV
// sources, indexer.score and the candidates at 20, attn.topk on the device's own scores (all kept on s2; >= 95 %
// shared on c1, whose lists see up to 2,032 positions).
void index_sources(Blocks& b, const Golden& g) {
    const std::optional<RefReport> ref = RefReport::open(g.set(), "per-layer");
    const std::vector<Schedule> schedules = schedules_of(g.set());
    const bool shared = g.set() == "c1";
    for (const int layer : {2, 14, 20, 24}) {
        CAPTURE(layer);
        std::vector<std::string> points{"indexer.q", "indexer.score", "attn.topk"};
        if (owns_kv(layer)) {
            points.emplace_back("indexer.k");
        }
        if (layer == 20) {
            points.emplace_back("indexer.candidates");
        }
        const attn_golden::LayerRun run = attn_golden::layer_run(b, g, layer, schedules, points);
        for (std::size_t s = 0; s < schedules.size(); ++s) {
            CAPTURE(s);
            const attn_golden::LayerRun::PerSchedule& r = run.schedules[s];
            indexer_golden::check_q(g, ref, layer, schedules[s], r.probes);
            if (owns_kv(layer)) {
                indexer_golden::check_keys(g, ref, layer, schedules[s], r);
            }
            if (layer == 20) {
                indexer_golden::check_score(g, ref, layer, schedules[s], r);
                indexer_golden::check_candidates(g, layer, schedules[s], r);
            }
            indexer_golden::check_topk(g, ref, layer, r, layer, shared);
        }
    }
}

// Layers 3, 21 and 39 under PerLayer with the golden attn.topk forced (their index source does not run there):
// attn.kv, attn.out and the streams after hc_post at ATTN's measured bounds.
void reusers(Blocks& b, const Golden& g) {
    for (const int layer : {3, 21, 39}) {
        CAPTURE(layer);
        attn_golden::golden_case(b, g, layer, {"attn.kv", "attn.out"}, true, false, true);
    }
}

// Per schedule, two chained runs over the 9 layers, the second with layer 20's candidates as at open: layer 24's
// top-512 bitwise equal (the mask is a no-op below 16,384 positions); 3, 21 and 39 bitwise their source's picks.
void chained_pair(Blocks& b, const Golden& g) {
    std::vector<ProbeKey> probes;
    for (const int L : {2, 3, 20, 21, 24, 39}) {
        probes.push_back({L, "attn.topk"});
    }
    for (const Schedule& schedule : schedules_of(g.set())) {
        const auto steps = indexer_golden::chained_steps(schedule, b.ref_moe.chunk_tokens());
        const attn_golden::LayerRun::PerSchedule with = indexer_golden::chained_run(b, g, b.layers, steps, probes);
        const attn_golden::LayerRun::PerSchedule without =
            indexer_golden::chained_run(b, g, b.layers, steps, probes, true);
        indexer_golden::check_reuse(with, 2, 3);
        indexer_golden::check_reuse(with, 20, 21);
        indexer_golden::check_reuse(with, 24, 39);
        const bool equal =
            with.probes.at({24, "attn.topk"}).indices.data == without.probes.at({24, "attn.topk"}).indices.data;
        std::clog << g.set()
                  << " L24 attn.topk with and without the candidate mask: " << (equal ? "bitwise equal" : "differ")
                  << "\n";
        CHECK(equal);
    }
}

// splitmix64: the synthetic inputs' generator.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// A u32 ROW_MAJOR table in DRAM, as StepTables holds them.
ttnn::Tensor u32_table(ttnn::MeshDevice& device, std::vector<std::uint32_t> shape, std::vector<std::uint32_t> values) {
    return ttnn::Tensor::from_vector(
        std::move(values),
        tt::tt_metal::TensorSpec(
            ttnn::Shape(shape),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{})),
        &device);
}

// An FP4 e2m1 value times 2 (an integer in [-12, 12]): exact in bf16 and bfp8_b, so the device sees what the host
// reference does, and the dot products are exact integers.
int fp4x2(std::uint64_t seed) {
    static constexpr int kValues[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const std::uint64_t r = mix(seed);
    return (r & 8U) != 0 ? -kValues[r & 7U] : kValues[r & 7U];
}

// Synthetic scorer inputs as FP4 values times 2: q [H,S,D], k [T,D] non-zero below T - 32 and zero in the last 32
// rows (as the TILE copies' key padding), w [S,H] bf16 values of [-1/64, 1/64).
struct Synthetic {
    std::vector<int> q, k;
    std::vector<float> w;
};
Synthetic synthetic(std::uint32_t S, std::uint32_t H, std::uint32_t D, std::uint32_t T) {
    Synthetic in{
        .q = std::vector<int>(static_cast<std::size_t>(H) * S * D),
        .k = std::vector<int>(static_cast<std::size_t>(T) * D, 0),
        .w = std::vector<float>(static_cast<std::size_t>(S) * H)};
    for (std::size_t i = 0; i < in.q.size(); ++i) {
        in.q[i] = fp4x2(i);
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(T - 32) * D; ++i) {
        in.k[i] = fp4x2((1ULL << 40) + i);
    }
    for (std::size_t i = 0; i < in.w.size(); ++i) {
        const auto u = static_cast<double>(mix((2ULL << 40) + i) >> 11) / 9007199254740992.0;  // [0, 1)
        in.w[i] = static_cast<float>(bfloat16(static_cast<float>((2 * u) - 1) / 64));
    }
    return in;
}

// Values exact in bf16 as a TILE device tensor of `dtype` (via bf16).
ttnn::Tensor tile_values(
    ttnn::MeshDevice& device, const std::vector<float>& v, std::vector<std::uint32_t> shape, ttnn::DataType dtype) {
    const ttnn::Tensor t = attn::upload(
        device,
        std::vector<bfloat16>(v.begin(), v.end()),
        ttnn::Shape(shape),
        ttnn::DataType::BFLOAT16,
        ttnn::Layout::TILE);
    return dtype == ttnn::DataType::BFLOAT16 ? t : ttnn::typecast(t, dtype);
}

std::vector<float> halves(const std::vector<int>& v) {
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<float>(v[i]) / 2;
    }
    return out;
}

}  // namespace

TEST_CASE("INDEXER full: golden s2 at the index sources 2, 14, 20 and 24") {
    BlocksCase c;
    const Timed timed("INDEXER full s2 index sources");
    index_sources(*c, c->s2);
}

TEST_CASE("INDEXER full: golden c1 at the index sources 2, 14, 20 and 24") {
    BlocksCase c;
    const Timed timed("INDEXER full c1 index sources");
    index_sources(*c, c->c1);
}

TEST_CASE("INDEXER full: golden s2 and c1 at 3, 21 and 39, forced attn.topk") {
    BlocksCase c;
    const Timed timed("INDEXER full reusers");
    reusers(*c, c->s2);
    reusers(*c, c->c1);
}

TEST_CASE("INDEXER full: chained s2 and c1, with and without the candidate mask") {
    BlocksCase c;
    const Timed timed("INDEXER full chained");
    chained_pair(*c, c->s2);
    chained_pair(*c, c->c1);
}

TEST_CASE("INDEXER full: candidate filter, synthetic, 32 rows and a 256-row block") {
    BlocksCase c;
    indexer_golden::check_synthetic_candidates(c->stack.device(), 32);
    indexer_golden::check_synthetic_candidates(c->stack.device(), 256);
}

// The scorer at R = 32 against 131,104 key rows on synthetic FP4 q and k and bf16 weights: rel. L2 to a host fp64
// reference, whose q.k are exact integers (threaded over rows).
TEST_CASE("INDEXER full: indexer_score_dsa against fp64 at 131,104 keys") {
    BlocksCase c;
    constexpr std::uint32_t S = 32, H = 32, D = 128, T = 131'104, kZero = 32;
    const Synthetic in = synthetic(S, H, D, T);
    const std::vector<int>& q = in.q;
    const std::vector<int>& k = in.k;
    const std::vector<float>& w = in.w;
    ttnn::MeshDevice& device = c->stack.device();
    const ttnn::Tensor scores = attn::score_block(
        tile_values(device, halves(q), {1, H, S, D}, ttnn::DataType::BFLOAT8_B),
        tile_values(device, halves(k), {1, 1, T, D}, ttnn::DataType::BFLOAT8_B),
        tile_values(device, w, {1, 1, S, H}, ttnn::DataType::BFLOAT16),
        u32_table(device, {1, 1}, std::vector<std::uint32_t>(1, T - kZero)),
        u32_table(device, {S}, std::vector<std::uint32_t>(S, T - kZero)));
    const std::vector<bfloat16> got = scores.to_vector<bfloat16>();
    REQUIRE(got.size() == static_cast<std::size_t>(S) * T);

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> want(static_cast<std::size_t>(S) * T, 0);
    std::vector<std::thread> threads;
    for (std::uint32_t s0 = 0; s0 < S; s0 += 4) {
        threads.emplace_back([&, s0] {
            for (std::uint32_t s = s0; s < s0 + 4; ++s) {
                for (std::uint32_t t = 0; t < T; ++t) {
                    double sum = 0;
                    for (std::uint32_t h = 0; h < H; ++h) {
                        const int* qr = &q[((static_cast<std::size_t>(h) * S) + s) * D];
                        const int* kr = &k[static_cast<std::size_t>(t) * D];
                        int dot = 0;
                        for (std::uint32_t d = 0; d < D; ++d) {
                            dot += qr[d] * kr[d];
                        }
                        sum += std::max(0.0, dot / 4.0) * w[(static_cast<std::size_t>(s) * H) + h];
                    }
                    want[(static_cast<std::size_t>(s) * T) + t] = sum;
                }
            }
        });
    }
    for (std::thread& t : threads) {
        t.join();
    }
    // The real keys only: row_kv_len puts -inf on the zero key rows.
    double num = 0, den = 0;
    std::size_t nonfinite = 0;
    for (std::uint32_t s = 0; s < S; ++s) {
        for (std::uint32_t t = 0; t < T - kZero; ++t) {
            const std::size_t i = (static_cast<std::size_t>(s) * T) + t;
            const auto v = static_cast<double>(static_cast<float>(got[i]));
            nonfinite += std::isfinite(v) ? 0 : 1;
            num += (v - want[i]) * (v - want[i]);
            den += want[i] * want[i];
        }
    }
    CHECK(nonfinite == 0);
    const double rel = std::sqrt(num / den);
    std::clog << "indexer_score_dsa, 32 rows x 131,104 keys: rel_l2 " << rel << " to fp64 (host reference "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << " s)\n";
    CHECK(rel <= 1e-2);
}

namespace {

// Today's full-capacity path, index_block's reference: every key row scored (the scalar kv_len = T), the causal mask
// by ge/where over all of T, then the layer kind's candidate step and the top-512 as in index_block. At computes the
// candidate blocks go to `blocks`; at applies `blocks` is read. Returns the picks.
ttnn::Tensor full_capacity(
    const candidates_reference::Consts& cc,
    const ttnn::Tensor& col_iota,
    const ttnn::Tensor& q8,
    const ttnn::Tensor& k,
    const ttnn::Tensor& weights,
    const ttnn::Tensor& valid_len,
    const ttnn::Tensor& visible,
    const ttnn::Tensor& pin,
    ttiom::dense::Candidates kind,
    ttnn::Tensor& blocks) {
    using ttiom::dense::Candidates;
    const ttnn::ComputeKernelConfig hifi2{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi2,
        .math_approx_mode = false,
        .fp32_dest_acc_en = false,
        .packer_l1_acc = false,
        .dst_full_sync_en = false};
    const std::uint32_t T = k.logical_shape()[2];
    const ttnn::Tensor raw =
        ttnn::experimental::indexer_score_dsa(q8, k, weights, T - 32, 1, {}, hifi2, std::nullopt, T);
    ttnn::Tensor scores = ttnn::where(
        ttnn::ge(col_iota, candidates_reference::table_column(visible), ttnn::DataType::BFLOAT16),
        -std::numeric_limits<float>::infinity(),
        ttnn::to_layout(raw, ttnn::Layout::TILE));
    if (kind == Candidates::computes) {
        blocks = candidates_reference::candidate_blocks(cc, scores, candidates_reference::table_column(pin));
    } else if (kind == Candidates::applies) {
        scores = candidates_reference::mask_candidates(cc, scores, blocks);
    }
    return attn::top512(scores, valid_len);
}

}  // namespace

// index_block on the op's device lengths against the full-capacity path, on synthetic keys non-zero at every row
// below T - 32, so a column read past valid_len would change the picks: layers 2 (ratio 2, no candidates), 20
// (computes) and 24 (applies 20's), steps of 1 and 32 rows at valid_len 8,447, 8,448 and 8,449. Picks and layer 20's
// candidates bitwise, eager (the op's output on +inf bytes) and replayed from one trace after new step tables.
TEST_CASE("INDEXER full: valid-length path equals the full-capacity path, eager and replayed") {
    using ttiom::dense::Candidates;
    BlocksCase c;
    const Timed timed("INDEXER full valid-length path");
    ttnn::MeshDevice& device = c->stack.device();
    constexpr std::uint32_t R = 32, H = 32, D = 128, T1 = 131'104, T2 = 65'568;
    const Synthetic in = synthetic(R, H, D, T1);
    std::vector<int> k2(in.k.begin(), in.k.begin() + (static_cast<std::ptrdiff_t>(T2 - 32) * D));
    k2.resize(static_cast<std::size_t>(T2) * D, 0);
    const ttnn::Tensor q8 = tile_values(device, halves(in.q), {1, H, R, D}, ttnn::DataType::BFLOAT8_B);
    const ttnn::Tensor weights = tile_values(device, in.w, {1, 1, R, H}, ttnn::DataType::BFLOAT16);
    const ttnn::Tensor k1 = tile_values(device, halves(in.k), {1, 1, T1, D}, ttnn::DataType::BFLOAT8_B);
    const ttnn::Tensor k2_dev = tile_values(device, halves(k2), {1, 1, T2, D}, ttnn::DataType::BFLOAT8_B);
    const candidates_reference::Consts reference = candidates_reference::consts(device, R, T1);
    const ttnn::Tensor col_iota2 = candidates_reference::column_iota(device, T2);
    // Ratio 1 (layers 20, 24) and ratio 2 (layer 2) from their own tables, so each reaches the case's valid_len.
    ttiom::dense::StepTables tables1(device, static_cast<int>(R)), tables2(device, static_cast<int>(R));
    const ttiom::dense::LayerTable& layers = testing::layer_table(c->stack);
    const auto u32_zeros = [&](std::uint32_t width) {
        return u32_table(device, {1, 1, R, width}, std::vector<std::uint32_t>(static_cast<std::size_t>(R) * width, 0));
    };
    ttnn::Tensor picks2 = u32_zeros(attn::kIndexTopk), picks20 = u32_zeros(attn::kIndexTopk),
                 picks24 = u32_zeros(attn::kIndexTopk), candidates = u32_zeros(attn::kCandidateTopBlocks);
    const ttnn::Tensor& pin = tables1.candidate_pin();
    const attn::IndexBlock none{}, computes{.kind = Candidates::computes, .pin = &pin, .candidates = &candidates},
        applies{.kind = Candidates::applies, .candidates = &candidates};
    const auto run_new = [&](bool poison) {
        const auto poisoned = [&](std::uint32_t T) {
            if (poison) {  // freed again at once, so the op's output likely lands on its +inf bytes
                attn::filled(
                    device,
                    static_cast<int>(R),
                    static_cast<int>(T),
                    bfloat16(std::numeric_limits<float>::infinity()),
                    ttnn::DataType::BFLOAT16,
                    ttnn::Layout::ROW_MAJOR)
                    .deallocate();
            }
        };
        poisoned(T2);
        attn::index_block(q8, k2_dev, weights, tables2.valid_len2(), tables2.visible2(), none, 0, picks2);
        poisoned(T1);
        attn::index_block(q8, k1, weights, tables1.valid_len1(), tables1.visible1(), computes, 0, picks20);
        poisoned(T1);
        attn::index_block(q8, k1, weights, tables1.valid_len1(), tables1.visible1(), applies, 0, picks24);
    };
    struct Want {
        std::uint32_t rows, valid_len;
        std::vector<std::uint32_t> picks2{}, picks20{}, picks24{}, candidates{};
    };
    std::vector<Want> wants;
    const auto write_tables = [&](const Want& w) {
        const auto rows = static_cast<int>(w.rows);
        tables1.write(ttiom::dense::compute_step_tables(layers, w.valid_len - w.rows, rows, static_cast<int>(R)));
        tables2.write(ttiom::dense::compute_step_tables(layers, (2 * w.valid_len) - w.rows, rows, static_cast<int>(R)));
    };
    const auto check = [&](const Want& w, const std::string& how) {
        CAPTURE(how);
        CAPTURE(w.rows);
        CAPTURE(w.valid_len);
        CHECK(picks2.to_vector<std::uint32_t>() == w.picks2);
        CHECK(picks20.to_vector<std::uint32_t>() == w.picks20);
        CHECK(picks24.to_vector<std::uint32_t>() == w.picks24);
        CHECK(candidates.to_vector<std::uint32_t>() == w.candidates);
    };
    for (const std::uint32_t rows : {1U, 32U}) {
        for (const std::uint32_t valid_len : {8'447U, 8'448U, 8'449U}) {
            Want w{.rows = rows, .valid_len = valid_len};
            write_tables(w);
            ttnn::Tensor blocks;
            w.picks2 = full_capacity(
                           reference,
                           col_iota2,
                           q8,
                           k2_dev,
                           weights,
                           tables2.valid_len2(),
                           tables2.visible2(),
                           pin,
                           Candidates::none,
                           blocks)
                           .to_vector<std::uint32_t>();
            w.picks20 = full_capacity(
                            reference,
                            reference.col_iota,
                            q8,
                            k1,
                            weights,
                            tables1.valid_len1(),
                            tables1.visible1(),
                            pin,
                            Candidates::computes,
                            blocks)
                            .to_vector<std::uint32_t>();
            w.picks24 = full_capacity(
                            reference,
                            reference.col_iota,
                            q8,
                            k1,
                            weights,
                            tables1.valid_len1(),
                            tables1.visible1(),
                            pin,
                            Candidates::applies,
                            blocks)
                            .to_vector<std::uint32_t>();
            w.candidates = blocks.to_vector<std::uint32_t>();
            run_new(true);
            check(w, "eager");
            wants.push_back(std::move(w));
        }
    }
    const auto trace = ttnn::operations::trace::begin_trace_capture(&device, ttnn::QueueId(0));
    run_new(false);
    ttnn::operations::trace::end_trace_capture(&device, trace, ttnn::QueueId(0));
    for (const Want& w : wants) {
        write_tables(w);
        ttnn::operations::trace::execute_trace(&device, trace, ttnn::QueueId(0), true);
        check(w, "replayed");
    }
    ttnn::operations::trace::release_trace(&device, trace);
}

// The allocation check on this stack, and the time of keeping the four KV sources' TILE copies current per decode
// step: one write_tile_rows each (R = 32, one row written at the source's last real row), eager and replayed from a
// trace, with the full tilize of each copy (stage's tile_index_keys), which the row write replaced, as the reference.
TEST_CASE("INDEXER full: no allocation, transient peak and the time of keeping the key copies current") {
    BlocksCase c;
    check_no_allocation(*c);
    ttnn::MeshDevice& device = c->stack.device();
    auto& queue = device.mesh_command_queue(0);
    ttiom::dense::KvState& kv = testing::kv_state(c->stack);
    const ttnn::Tensor zero =
        attn::filled(device, 32, 128, bfloat16(0.0f), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR);
    struct Copy {
        const ttnn::Tensor* keys;
        ttnn::Tensor tile, src, rows;
    };
    std::vector<Copy> copies;
    for (const auto& [source, keys] : kv.index_keys) {
        const std::uint32_t rows = keys.logical_shape()[-2];
        std::vector<std::uint32_t> ids(32, ttiom::ops::skip_row);
        ids[0] = rows - 1;
        copies.push_back(Copy{
            .keys = &keys,
            .tile = ttnn::zeros(
                ttnn::Shape({1, 1, rows + 32, 128}),
                ttnn::DataType::BFLOAT8_B,
                ttnn::Layout::TILE,
                std::ref(device),
                tt::tt_metal::MemoryConfig{}),
            .src = attn::filled(device, 32, 128, bfloat16(1.5f), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR),
            .rows = ttnn::Tensor::from_vector(
                ids,
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({32}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), {})),
                &device)});
    }
    constexpr int kRepeats = 100;
    const auto mean_ms = [&](const std::function<void()>& step) {
        step();  // compiles the programs
        tt::tt_metal::distributed::Finish(queue);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kRepeats; ++i) {
            step();
        }
        tt::tt_metal::distributed::Finish(queue);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kRepeats;
    };
    const auto write_all = [&] {
        for (const Copy& k : copies) {
            ttiom::ops::write_tile_rows(k.src, k.rows, k.tile);
        }
    };
    const double eager = mean_ms(write_all);
    const auto trace = ttnn::operations::trace::begin_trace_capture(&device, ttnn::QueueId(0));
    write_all();
    ttnn::operations::trace::end_trace_capture(&device, trace, ttnn::QueueId(0));
    const double replayed =
        mean_ms([&] { ttnn::operations::trace::execute_trace(&device, trace, ttnn::QueueId(0), false); });
    ttnn::operations::trace::release_trace(&device, trace);
    const double tilize = mean_ms([&] {
        for (const Copy& k : copies) {
            attn::tile_index_keys(*k.keys, zero, k.tile);
        }
    });
    double load = -1;
    std::ifstream("/proc/loadavg") >> load;
    std::clog << "key copies kept current per decode step (" << copies.size()
              << " KV sources at 131,072 positions, write_tile_rows): " << eager << " ms eager, " << replayed
              << " ms replayed; the full tilize they replace: " << tilize << " ms; 1-minute load " << load << "\n";
}
