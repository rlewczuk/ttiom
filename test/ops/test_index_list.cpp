// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::index_list. The `partition: …` cases are host only (dense_op_index_list_host): the deal and the chunk
// bounds of index_list_partition on several grids. The `device: …` cases (dense_op_index_list_long) check the op
// bitwise against a test-local model of its formula, against host_index_list, and against the composite it replaced
// (a copy of the add, slice_write and gather that attn::build_index_list ran before INDEX-LIST-OPS), on the step
// tables of compute_step_tables and synthetic picks.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/index_list.hpp"
#include "dense/step_tables.hpp"
#include "dense_model_config.hpp"
#include "device_fixture.hpp"
#include "ops/index_list/partition.hpp"
#include "ttiom/ops/index_list.hpp"
#include "ttnn_compat/gather.hpp"

using ttiom::ops::detail::index_list_partition;
using ttiom::ops::detail::IndexListPartition;
using ttiom::ops::detail::kIndexListGranule;
using ttiom::ops::detail::kIndexListGranules;
using ttiom::ops::detail::kIndexListMaxChunks;

static_assert(ttiom::ops::index_list_window == static_cast<std::uint32_t>(ttiom::dense::kWindow));
static_assert(ttiom::ops::index_list_picks == static_cast<std::uint32_t>(ttiom::dense::kCompressedTopk));
static_assert(ttiom::ops::index_list_width == static_cast<std::uint32_t>(ttiom::dense::kListWidth));
static_assert(ttiom::ops::skip_row == ttiom::dense::kSentinel);

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {8, 8}, {1, 1}};

// Every unit (r, c) once, each core's units contiguous, the loads within one of each other; the bounds on granules,
// ascending, covering the row.
void check_partition(const IndexListPartition& p, std::uint32_t rows, std::uint32_t grid) {
    REQUIRE(p.bounds.size() == p.chunks + 1);
    CHECK(p.bounds.front() == 0);
    CHECK(p.bounds.back() == kIndexListGranules);
    for (std::uint32_t c = 0; c < p.chunks; ++c) {
        CHECK(p.bounds[c] < p.bounds[c + 1]);
        CHECK(p.bounds[c + 1] - p.bounds[c] >= p.bounds.back() - p.bounds[p.chunks - 1]);  // the larger first
        CHECK(p.bounds[c + 1] - p.bounds[c] <= p.bounds[1] - p.bounds[0]);
    }
    REQUIRE(p.first.size() == p.cores);
    REQUIRE(p.count.size() == p.cores);
    CHECK(p.rows == rows);
    CHECK(p.cores == std::min(grid, rows * p.chunks));
    std::uint32_t next = 0, lo = p.count.front(), hi = p.count.front();
    for (std::uint32_t i = 0; i < p.cores; ++i) {
        CHECK(p.first[i] == next);
        next += p.count[i];
        lo = std::min(lo, p.count[i]);
        hi = std::max(hi, p.count[i]);
    }
    CHECK(next == rows * p.chunks);
    CHECK(hi - lo <= 1);
    CHECK(lo >= 1);
}

}  // namespace

TEST_CASE("partition: every unit once, chunks on granules, the default C") {
    static_assert(kIndexListGranule * kIndexListGranules == 640);
    for (const auto& [gx, gy] : kGrids) {
        for (const std::uint32_t rows : {1U, 7U, 32U, 2048U}) {
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(rows);
            const std::uint32_t grid = gx * gy;
            const IndexListPartition p = index_list_partition(rows, gx, gy);
            check_partition(p, rows, grid);
            // The largest C <= the cap with R·C <= cores, else 1.
            CHECK(p.chunks >= 1);
            CHECK(p.chunks <= kIndexListMaxChunks);
            CHECK((p.chunks == 1 || rows * p.chunks <= grid));
            CHECK((p.chunks == kIndexListMaxChunks || rows * (p.chunks + 1) > grid));
            for (std::uint32_t c = 1; c <= kIndexListGranules; ++c) {
                check_partition(index_list_partition(rows, gx, gy, c), rows, grid);
            }
        }
    }
    // The p150a's 110 cores.
    CHECK(index_list_partition(1, 11, 10).chunks == 4);
    CHECK(index_list_partition(32, 11, 10).chunks == 3);
    CHECK(index_list_partition(32, 11, 10).bounds == std::vector<std::uint32_t>{0, 14, 27, 40});
    CHECK(index_list_partition(32, 11, 10).cores == 96);
    CHECK(index_list_partition(2048, 11, 10).chunks == 1);
    CHECK(index_list_partition(2048, 11, 10).count.front() == 19);  // 68 cores of 19 rows, 42 of 18
    CHECK(index_list_partition(2048, 11, 10).count.back() == 18);
}

TEST_CASE("partition: invalid inputs throw") {
    CHECK_THROWS_AS(index_list_partition(0, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(index_list_partition(32, 11, 10, 41), std::invalid_argument);
    CHECK_NOTHROW(index_list_partition(32, 11, 10, 40));
}

// ---- device -------------------------------------------------------------------------------------------------------

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttiom::dense::compute_step_tables;
using ttiom::dense::HostStepTables;
using ttiom::dense::LayerTable;
using ttiom::test::dense::device;
using ttnn::DataType;
using Ids = std::vector<std::uint32_t>;

constexpr std::uint32_t kWindow = ttiom::ops::index_list_window;
constexpr std::uint32_t kPicks = ttiom::ops::index_list_picks;
constexpr std::uint32_t kList = ttiom::ops::index_list_width;
constexpr std::uint32_t kNone = 0xFFFF'FFFF;
constexpr int kSourcePadded = 672;  // the composite's source width: 641 padded to a whole number of 32 u32

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    std::uint32_t rows,
    std::uint32_t width,
    DataType dtype = DataType::UINT32,
    const MemoryConfig& memory = dram,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, width}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor u32(const Ids& v, std::uint32_t width, const MemoryConfig& memory = dram) {
    const auto rows = static_cast<std::uint32_t>(v.size() / width);
    return ttnn::Tensor::from_vector(v, spec(rows, width, DataType::UINT32, memory), &device());
}

ttnn::Tensor empty_list(std::uint32_t rows, const MemoryConfig& memory = dram) {
    return ttnn::create_device_tensor(spec(rows, kList, DataType::UINT32, memory), &device());
}

void write(const Ids& v, ttnn::Tensor& t) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
}

const LayerTable& layers() {
    static const LayerTable t =
        LayerTable::build(ttiom::dense::ModelArgs::parse(ttiom::test::dense::kModelConfigJson), 131'072, 2'048);
    return t;
}

// The layer's bases as attn::build_index_list passes them.
std::uint32_t ring_base(int layer) { return static_cast<std::uint32_t>(layers()[layer].ring_base); }
std::uint32_t compressed_base(int layer) {
    const auto& g = layers().groups()[layers()[layer].kv_group];
    return static_cast<std::uint32_t>(g.compressed_base < 0 ? g.rows : g.compressed_base);
}

const Ids& host_perm(const HostStepTables& t, int ratio) {
    return ratio == 0 ? t.index_perm0 : ratio == 1 ? t.index_perm1 : t.index_perm2;
}

// A KV group's picks: in row i < rows, c = min(512, visible) distinct compressed rows below 512, shuffled, then -1
// lanes; padding rows all -1.
Ids synthetic_picks(const HostStepTables& t, int ratio, std::uint32_t seed) {
    Ids v(static_cast<std::size_t>(t.R) * kPicks, kNone);
    std::mt19937 rng(seed);
    for (int i = 0; i < t.rows; ++i) {
        const std::int64_t p = t.start_pos + i;
        const auto c = static_cast<std::uint32_t>(std::min<std::int64_t>(kPicks, (p + 1) / ratio));
        Ids rows(kPicks);
        for (std::uint32_t k = 0; k < kPicks; ++k) {
            rows[k] = k;
        }
        std::shuffle(rows.begin(), rows.end(), rng);
        std::copy_n(rows.begin(), c, v.begin() + static_cast<std::ptrdiff_t>(i) * kPicks);
    }
    return v;
}

// The spec's formula, independent of host_index_list.
Ids formula(const Ids& slots, std::uint32_t rb, const Ids* picks, std::uint32_t cb, const Ids& perm) {
    const std::size_t R = perm.size() / kList;
    Ids list(perm.size());
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t j = 0; j < kList; ++j) {
            const std::uint32_t e = perm[(r * kList) + j];
            std::uint32_t v = kNone;
            if (e < kWindow) {
                v = slots[(r * kWindow) + e] + rb;
            } else if (picks != nullptr && e < kList) {
                v = (*picks)[(r * kPicks) + e - kWindow] + cb;
            }
            list[(r * kList) + j] = v;
        }
    }
    return list;
}

// The five programs attn::build_index_list ran before INDEX-LIST-OPS, line for line, on a sentinel-filled source of
// its own.
Ids composite(
    const ttnn::Tensor& slots,
    std::uint32_t rb,
    const ttnn::Tensor* picks,
    std::uint32_t cb,
    const ttnn::Tensor& perm) {
    const std::uint32_t R = perm.logical_shape()[-2];
    ttnn::Tensor source = ttiom::dense::attn::filled(
        device(),
        static_cast<int>(R),
        kSourcePadded,
        ttiom::dense::kSentinel,
        DataType::UINT32,
        ttnn::Layout::ROW_MAJOR);
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    const auto place = [&](const ttnn::Tensor& part, std::uint32_t base, std::uint32_t first) {
        const std::uint32_t width = part.logical_shape()[-1];
        ttnn::experimental::slice_write(
            ttnn::add(part, base), source, {0, 0, 0, first}, {1, 1, R, first + width}, step);
    };
    place(slots, rb, 0);
    if (picks != nullptr) {
        place(*picks, cb, kWindow);
    }
    const ttnn::Tensor list = empty_list(R);
    ttnn::gather(source, -1, perm, false, std::nullopt, list);
    return list.to_vector<std::uint32_t>();
}

Ids call(
    const ttnn::Tensor& slots,
    std::uint32_t rb,
    const ttnn::Tensor* picks,
    std::uint32_t cb,
    const ttnn::Tensor& perm,
    const MemoryConfig& memory = dram) {
    const ttnn::Tensor list = empty_list(perm.logical_shape()[-2], memory);
    ttiom::ops::index_list(slots, rb, picks, cb, perm, list);
    return list.to_vector<std::uint32_t>();
}

std::size_t differing(const Ids& a, const Ids& b) {
    if (a.size() != b.size()) {
        return std::max(a.size(), b.size());
    }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        n += static_cast<std::size_t>(a[i] != b[i]);
    }
    return n;
}

// A step's tables on the device.
struct Tables {
    HostStepTables host;
    ttnn::Tensor slots, perm[3];

    Tables(std::int64_t start, int rows, int R, const MemoryConfig& memory = dram) :
        host(compute_step_tables(layers(), start, rows, R)),
        slots(u32(host.window_slots, kWindow, memory)),
        perm{
            u32(host.index_perm0, kList, memory),
            u32(host.index_perm1, kList, memory),
            u32(host.index_perm2, kList, memory)} {}
};

constexpr int kLayers[] = {0, 3, 7, 20, 39};

}  // namespace

// The cheapest smoke test first.
TEST_CASE("device: equal to today at R = 32, start 3,001, layer 20") {
    const Tables t(3'001, 32, 32);
    const Ids picks = synthetic_picks(t.host, 1, 1);
    const ttnn::Tensor p = u32(picks, kPicks);
    const Ids got = call(t.slots, ring_base(20), &p, compressed_base(20), t.perm[1]);
    CHECK(
        differing(got, formula(t.host.window_slots, ring_base(20), &picks, compressed_base(20), t.host.index_perm1)) ==
        0);
    CHECK(differing(got, ttiom::dense::attn::host_index_list(t.host, layers(), 20, picks)) == 0);
    CHECK(differing(got, composite(t.slots, ring_base(20), &p, compressed_base(20), t.perm[1])) == 0);
}

TEST_CASE("device: equal to host_index_list and today's composite on real step tables") {
    struct Shape {
        int rows, R;
    };
    for (const std::int64_t start : {0, 5, 700, 3'001}) {
        for (const Shape s : {Shape{1, 32}, Shape{16, 32}, Shape{32, 32}, Shape{2'048, 2'048}}) {
            const Tables t(start, s.rows, s.R);
            for (const int layer : kLayers) {
                const int ratio = layers()[layer].compress_ratio;
                const std::uint32_t rb = ring_base(layer), cb = compressed_base(layer);
                // Without picks (every layer, the perm of ratio 0), and with them on compressed layers.
                for (const bool with : {false, true}) {
                    if (with && ratio == 0) {
                        continue;
                    }
                    CAPTURE(start);
                    CAPTURE(s.rows);
                    CAPTURE(s.R);
                    CAPTURE(layer);
                    CAPTURE(with);
                    const int pr = ttiom::dense::attn::perm_ratio(layers(), layer, with);
                    const Ids picks = with ? synthetic_picks(t.host, ratio, static_cast<std::uint32_t>(layer)) : Ids{};
                    const std::optional<ttnn::Tensor> p =
                        with ? std::optional<ttnn::Tensor>(u32(picks, kPicks)) : std::nullopt;
                    const ttnn::Tensor* pp = p ? &*p : nullptr;
                    const Ids got = call(t.slots, rb, pp, cb, t.perm[pr]);
                    CHECK(differing(got, ttiom::dense::attn::host_index_list(t.host, layers(), layer, picks)) == 0);
                    CHECK(differing(got, composite(t.slots, rb, pp, cb, t.perm[pr])) == 0);
                    CHECK(
                        differing(
                            got,
                            formula(t.host.window_slots, rb, with ? &picks : nullptr, cb, host_perm(t.host, pr))) == 0);
                }
            }
        }
    }
}

TEST_CASE("device: the formula's corners: e >= 640, no picks, -1 lanes and wrapping bases") {
    for (const std::uint32_t R : {32U, 7U}) {
        CAPTURE(R);
        std::mt19937 rng(R);
        Ids slots(std::size_t{R} * kWindow), picks(std::size_t{R} * kPicks), perm(std::size_t{R} * kList);
        for (std::uint32_t& s : slots) {
            s = rng() % 4 == 0 ? kNone : rng() % 2'176;  // sentinel window slots among real ones
        }
        for (std::uint32_t& k : picks) {
            k = rng() % 4 == 0 ? kNone : rng() % 512;  // -1 lanes
        }
        const std::uint32_t specials[] = {640, 641, 671, 672, 1'000, 0x7FFF'FFFF, kNone - 1, kNone};
        for (std::size_t i = 0; i < perm.size(); ++i) {
            switch (rng() % 4) {
                case 0: perm[i] = rng() % kWindow; break;
                case 1: perm[i] = kWindow + (rng() % kPicks); break;
                case 2: perm[i] = specials[rng() % std::size(specials)]; break;
                default: perm[i] = rng() % 1'024; break;
            }
        }
        perm[0] = 640;          // the first entry and
        perm[kList - 1] = 128;  // the last of row 0, at the chunk edges
        const ttnn::Tensor ts = u32(slots, kWindow), tp = u32(picks, kPicks), tm = u32(perm, kList);
        for (const std::uint32_t rb : {0U, 2'176U, 0xFFFF'FF00U}) {
            const std::uint32_t cb = rb + 4'352;  // wraps at the last
            CAPTURE(rb);
            const Ids with = call(ts, rb, &tp, cb, tm), without = call(ts, rb, nullptr, cb, tm);
            const Ids want_with = formula(slots, rb, &picks, cb, perm);
            const Ids want_without = formula(slots, rb, nullptr, cb, perm);
            CHECK(differing(with, want_with) == 0);
            CHECK(differing(without, want_without) == 0);
            // The cases are there: sentinels from each rule, and a wrapped sum.
            std::size_t past = 0, nopicks = 0, wrapped = 0;
            for (std::size_t i = 0; i < perm.size(); ++i) {
                past += static_cast<std::size_t>(perm[i] >= kList && with[i] == kNone);
                nopicks += static_cast<std::size_t>(perm[i] >= kWindow && perm[i] < kList && without[i] == kNone);
                wrapped +=
                    static_cast<std::size_t>(perm[i] < kWindow && slots[(i / kList * kWindow) + perm[i]] == kNone);
            }
            CHECK(past > 0);
            CHECK(nopicks > 0);
            CHECK(wrapped > 0);
        }
    }
}

TEST_CASE("device: runtime args: other bases and buffers hit the program cache; traces replay new inputs") {
    auto& cache = device().get_program_cache();
    for (const bool with : {true, false}) {
        CAPTURE(with);
        const Tables a(700, 32, 32), b(3'001, 32, 32);
        const Ids pa = synthetic_picks(a.host, 2, 3), pb = synthetic_picks(b.host, 1, 4);
        const ttnn::Tensor ta = u32(pa, kPicks), tb = u32(pb, kPicks);
        const int ra = with ? 2 : 0, rbr = with ? 1 : 0;
        // Bases A (layer 3), then other nonzero bases B (layer 20) on other buffers.
        const Ids first = call(a.slots, ring_base(3), with ? &ta : nullptr, compressed_base(3), a.perm[ra]);
        CHECK(
            differing(
                first,
                formula(
                    a.host.window_slots,
                    ring_base(3),
                    with ? &pa : nullptr,
                    compressed_base(3),
                    host_perm(a.host, ra))) == 0);
        const std::size_t entries = cache.num_entries();
        const Ids second =
            call(b.slots, ring_base(20) + 17, with ? &tb : nullptr, compressed_base(20) + 9, b.perm[rbr]);
        CHECK(cache.num_entries() == entries);
        CHECK(
            differing(
                second,
                formula(
                    b.host.window_slots,
                    ring_base(20) + 17,
                    with ? &pb : nullptr,
                    compressed_base(20) + 9,
                    host_perm(b.host, rbr))) == 0);
    }

    // A trace of both variants, replayed after new slots, picks and perms are written into the same buffers; then a
    // second capture with another layer's bases.
    Tables t(700, 32, 32);
    const Tables next(3'001, 32, 32);
    const Ids p0 = synthetic_picks(t.host, 2, 5), p1 = synthetic_picks(next.host, 2, 6);
    ttnn::Tensor picks = u32(p0, kPicks);
    const ttnn::Tensor l_with = empty_list(32), l_without = empty_list(32);
    ttnn::MeshDevice* mesh = &device();
    const auto capture = [&](int layer) {
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        ttiom::ops::index_list(t.slots, ring_base(layer), &picks, compressed_base(layer), t.perm[2], l_with);
        ttiom::ops::index_list(t.slots, ring_base(layer), nullptr, compressed_base(layer), t.perm[0], l_without);
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        return id;
    };
    const std::size_t entries = cache.num_entries();
    for (const int layer : {3, 7}) {
        CAPTURE(layer);
        const auto id = capture(layer);
        write(next.host.window_slots, t.slots);
        write(p1, picks);
        write(next.host.index_perm2, t.perm[2]);
        write(next.host.index_perm0, t.perm[0]);
        ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
        const Ids got_with = l_with.to_vector<std::uint32_t>(), got_without = l_without.to_vector<std::uint32_t>();
        ttnn::operations::trace::release_trace(mesh, id);
        CHECK(differing(got_with, call(t.slots, ring_base(layer), &picks, compressed_base(layer), t.perm[2])) == 0);
        CHECK(differing(got_without, call(t.slots, ring_base(layer), nullptr, compressed_base(layer), t.perm[0])) == 0);
        CHECK(differing(got_with, ttiom::dense::attn::host_index_list(next.host, layers(), layer, p1)) == 0);
        // Back to the first inputs for the next capture.
        write(t.host.window_slots, t.slots);
        write(p0, picks);
        write(t.host.index_perm2, t.perm[2]);
        write(t.host.index_perm0, t.perm[0]);
    }
    CHECK(cache.num_entries() == entries);
}

TEST_CASE("device: inputs and list in L1 equal DRAM") {
    for (const int R : {32, 2'048}) {
        CAPTURE(R);
        const Tables d(3'001, R, R), m(3'001, R, R, l1);
        const Ids picks = synthetic_picks(d.host, 1, 8);
        const ttnn::Tensor pd = u32(picks, kPicks), pm = u32(picks, kPicks, l1);
        const Ids want = call(d.slots, ring_base(20), &pd, compressed_base(20), d.perm[1]);
        CHECK(differing(call(m.slots, ring_base(20), &pm, compressed_base(20), m.perm[1], l1), want) == 0);
        CHECK(differing(call(m.slots, ring_base(20), &pm, compressed_base(20), m.perm[1]), want) == 0);
        CHECK(differing(call(d.slots, ring_base(20), &pd, compressed_base(20), d.perm[1], l1), want) == 0);
    }
}

TEST_CASE("device: calls allocate no device memory") {
    const Tables t(3'001, 2'048, 2'048);
    const ttnn::Tensor p = u32(synthetic_picks(t.host, 1, 9), kPicks);
    const ttnn::Tensor list = empty_list(2'048);
    ttiom::ops::index_list(t.slots, ring_base(20), &p, compressed_base(20), t.perm[1], list);  // compiled
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 3; ++i) {
        ttiom::ops::index_list(t.slots, ring_base(20), &p, compressed_base(20), t.perm[1], list);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
    using Catch = doctest::Contains;
    const Tables t(0, 32, 32);
    const ttnn::Tensor p = u32(synthetic_picks(t.host, 1, 10), kPicks);
    const ttnn::Tensor list = empty_list(32);
    CHECK_NOTHROW(ttiom::ops::index_list(t.slots, 0, &p, 0, t.perm[1], list));
    const auto tensor = [](std::uint32_t rows,
                           std::uint32_t width,
                           DataType dtype = DataType::UINT32,
                           ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
        return ttnn::create_device_tensor(spec(rows, width, dtype, dram, layout), &device());
    };
    const auto throws = [](const ttnn::Tensor& s,
                           const ttnn::Tensor* k,
                           const ttnn::Tensor& m,
                           const ttnn::Tensor& l,
                           const char* name) {
        CAPTURE(name);
        CHECK_THROWS_WITH_AS(ttiom::ops::index_list(s, 0, k, 0, m, l), Catch(name), std::invalid_argument);
    };
    const ttnn::Tensor s96 = tensor(32, 96), k640 = tensor(32, 640), m512 = tensor(32, 512), l128 = tensor(32, 128);
    throws(s96, &p, t.perm[1], list, "slots");  // widths
    throws(t.slots, &k640, t.perm[1], list, "picks");
    throws(t.slots, &p, m512, list, "perm");
    throws(t.slots, &p, t.perm[1], l128, "list");
    const ttnn::Tensor s16 = tensor(16, 128), k16 = tensor(16, 512), l16 = tensor(16, 640);
    throws(s16, &p, t.perm[1], list, "slots");  // R
    throws(t.slots, &k16, t.perm[1], list, "picks");
    throws(t.slots, &p, t.perm[1], l16, "list");
    const ttnn::Tensor sf = tensor(32, 128, DataType::FLOAT32), ki = tensor(32, 512, DataType::INT32);
    throws(sf, &p, t.perm[1], list, "slots");  // dtype
    throws(t.slots, &ki, t.perm[1], list, "picks");
    const ttnn::Tensor mt = tensor(32, 640, DataType::UINT32, ttnn::Layout::TILE);
    throws(t.slots, &p, mt, list, "perm");              // TILE
    throws(t.slots, &p, t.perm[1], t.perm[1], "perm");  // list aliases an input
    throws(t.slots, &p, t.perm[1], p, "picks");
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the programs are built and the kernel JIT-compiled. Not
// registered; a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    for (const std::uint32_t rows : {32U, 2048U}) {
        const ttnn::Tensor s = ttnn::create_device_tensor(spec(rows, kWindow), &device());
        const ttnn::Tensor k = ttnn::create_device_tensor(spec(rows, kPicks), &device());
        const ttnn::Tensor m = ttnn::create_device_tensor(spec(rows, kList), &device());
        const ttnn::Tensor l = ttnn::create_device_tensor(spec(rows, kList), &device());
        ttiom::ops::index_list(s, 0, &k, 0, m, l);
        ttiom::ops::index_list(s, 0, nullptr, 0, m, l);
    }
}
