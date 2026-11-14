// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::write_tile_rows on the device, against a host scatter on a row-major bf16 matrix. A bf16 dst is
// compared bit for bit after tt-metal's host untilize; a bfp8_b dst byte for byte with tt-metal's host packer's pages
// of the expected matrix (pack_as_bfp8_tiles, repacked per touched tile).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/tensor/tensor_apis.hpp>
#include <tt_stl/span.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "device_fixture.hpp"
#include "ttiom/ops/tile_row_write.hpp"

using ttiom::ops::skip_row;
using ttiom::ops::write_tile_rows;
using ttiom::test::dense::device;

namespace {

using Bits = std::vector<std::uint16_t>;  // bf16 bit patterns, row-major
using Ids = std::vector<std::uint32_t>;
using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;

constexpr std::uint32_t kWidth = 128;            // index_head_dim
constexpr std::uint32_t kKeys20 = 131'072 + 32;  // layer 20's TILE copy: its compressed rows + 32 zero rows
constexpr std::uint32_t kKeys2 = 65'536 + 32;    // layers 2, 8, 14

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
    const MemoryConfig& memory = dram) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

float as_float(std::uint16_t b) { return std::bit_cast<float>(std::uint32_t{b} << 16); }

// The values a test fills a matrix with.
enum class Values : std::uint8_t {
    any_bits,  // every bf16 pattern, NaN payloads and -0 among them (bf16 dst only)
    finite,    // finite bf16, exponent spreads up to 20 in a face row, plus zeros, -0, denormals and extremes
    fp4,       // FP4 e2m1 values with an E8M0 scale per 32 (the index keys)
};

std::uint16_t finite_value(Random& rng, std::uint32_t base) {
    const std::uint32_t kind = rng.below(64);
    const auto sign = static_cast<std::uint16_t>(rng.below(2) << 15);
    if (kind == 0) {
        return sign;  // +-0
    }
    if (kind == 1) {
        return static_cast<std::uint16_t>(sign | (1 + rng.below(127)));  // a denormal
    }
    if (kind == 2) {
        return static_cast<std::uint16_t>(sign | 0x7F7F);  // the largest finite
    }
    if (kind == 3) {
        return static_cast<std::uint16_t>(sign | 0x0080);  // the smallest normal: far below a large shared exponent
    }
    const std::uint32_t e = base - std::min(base - 1, rng.below(21));
    return static_cast<std::uint16_t>(sign | (e << 7) | rng.below(128));
}

std::uint16_t fp4_value(Random& rng, std::uint32_t scale_exp) {
    // e2m1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 as bf16 exponent (bias 127) and mantissa, times 2^(scale_exp - 127).
    static constexpr std::uint16_t magnitudes[] = {0, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
    const std::uint16_t m = magnitudes[rng.below(8)];
    if (m == 0) {
        return 0;
    }
    const auto e = static_cast<std::uint32_t>((m >> 7) & 0xFF) + scale_exp - 127;
    return static_cast<std::uint16_t>((rng.below(2) << 15) | (e << 7) | (m & 0x7F));
}

// `rows` rows of `width` values.
Bits matrix(Values kind, std::uint32_t rows, std::uint32_t width, std::uint64_t seed) {
    Random rng{seed};
    Bits b(std::size_t{rows} * width);
    if (kind == Values::any_bits) {
        for (auto& v : b) {
            v = static_cast<std::uint16_t>(rng.next());
        }
        for (std::uint32_t r = 0; r < rows; ++r) {
            const std::uint16_t specials[] = {0x8000, 0x7FC1, 0xFF81, 0x7F80};
            std::copy(
                std::begin(specials),
                std::end(specials),
                b.begin() + static_cast<std::ptrdiff_t>(std::size_t{r} * width));
        }
        return b;
    }
    for (std::size_t at = 0; at < b.size(); at += 16) {
        // A face row of 16 values: one base exponent (finite) or one E8M0 scale per 32 (fp4: every other face row
        // draws a new one, which is no less general).
        const std::uint32_t base = kind == Values::finite ? 1 + rng.below(254) : 100 + rng.below(40);
        for (std::size_t j = 0; j < 16; ++j) {
            b[at + j] = kind == Values::finite ? finite_value(rng, base) : fp4_value(rng, base);
        }
    }
    return b;
}

ttnn::Tensor ids_tensor(const Ids& ids, ttnn::MeshDevice* dev = &device(), const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(
        ids, spec(DataType::UINT32, {static_cast<std::uint32_t>(ids.size())}, ttnn::Layout::ROW_MAJOR, memory), dev);
}

std::vector<bfloat16> bf16_vector(const Bits& b) {
    std::vector<bfloat16> v(b.size());
    std::memcpy(v.data(), b.data(), b.size() * 2);
    return v;
}

// src [1, 1, R, W] bf16 ROW_MAJOR, on the device or (dev == nullptr) on the host.
ttnn::Tensor src_tensor(
    const Bits& b, std::uint32_t width, ttnn::MeshDevice* dev = &device(), const MemoryConfig& memory = dram) {
    const auto num_rows = static_cast<std::uint32_t>(b.size() / width);
    return ttnn::Tensor::from_vector(
        bf16_vector(b), spec(DataType::BFLOAT16, {1, 1, num_rows, width}, ttnn::Layout::ROW_MAJOR, memory), dev);
}

std::vector<std::uint32_t> host_words(const ttnn::Tensor& host) {
    const auto words = tt::tt_metal::host_buffer::get_as<std::uint32_t>(host.host_tensor());
    return {words.begin(), words.end()};
}

// A TILE dst on the device and its expected row-major values, to which every call is applied. For bfp8_b also the
// expected page words, kept by repacking each touched tile with the host packer.
struct Dst {
    DataType dtype;
    std::uint32_t num_rows, width;
    Bits host;
    std::vector<std::uint32_t> pages;  // bfp8_b
    ttnn::Tensor tensor;

    Dst(DataType d, std::uint32_t t, std::uint32_t w, Values kind, std::uint64_t seed) :
        dtype(d), num_rows(t), width(w), host(matrix(kind, t, w, seed)) {
        const TensorSpec s = spec(dtype, {1, 1, t, w}, ttnn::Layout::TILE);
        if (dtype == DataType::BFLOAT16) {
            tensor = ttnn::Tensor::from_vector(bf16_vector(host), s, &device());
        } else {
            std::vector<float> f(host.size());
            std::transform(host.begin(), host.end(), f.begin(), as_float);
            pages = host_words(ttnn::Tensor::from_vector(std::move(f), s));
            tensor = ttnn::Tensor(tt::tt_metal::HostBuffer(pages), s).to_device(&device());
        }
    }

    std::size_t tile_words() const { return 1088 / 4; }

    // The host scatter of one call.
    void apply(const Bits& src, const Ids& ids) {
        std::set<std::uint32_t> tiles;  // tile rows touched
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (ids[r] < num_rows) {
                std::copy_n(
                    src.begin() + static_cast<std::ptrdiff_t>(r * width),
                    width,
                    host.begin() + static_cast<std::ptrdiff_t>(std::size_t{ids[r]} * width));
                tiles.insert(ids[r] / 32);
            }
        }
        if (dtype != DataType::BFLOAT8_B) {
            return;
        }
        std::vector<float> tile(std::size_t{32} * 32);
        for (const std::uint32_t tr : tiles) {
            for (std::uint32_t tc = 0; tc < width / 32; ++tc) {
                for (std::uint32_t i = 0; i < 32; ++i) {
                    for (std::uint32_t j = 0; j < 32; ++j) {
                        tile[i * 32 + j] =
                            as_float(host[(std::size_t{tr} * 32 + i) * width + std::size_t{tc} * 32 + j]);
                    }
                }
                const auto packed = pack_as_bfp8_tiles<float>(ttsl::make_const_span(tile), true, false);
                if (packed.size() != tile_words()) {
                    FAIL("the host packer gave ", packed.size(), " words for one tile");
                }
                std::copy(
                    packed.begin(),
                    packed.end(),
                    pages.begin() + static_cast<std::ptrdiff_t>((std::size_t{tr} * (width / 32) + tc) * tile_words()));
            }
        }
    }

    // Compares every value (bf16) or page byte (bfp8_b) of the device dst with the expected ones. On a difference,
    // lists the first rows that differ, labelled by what the last call did to them.
    void check(const std::string& what, const Ids& ids) const {
        std::set<std::uint32_t> wrong;  // dst rows
        if (dtype == DataType::BFLOAT16) {
            const auto got = tensor.to_vector<bfloat16>();
            REQUIRE(got.size() == host.size());
            for (std::size_t k = 0; k < got.size(); ++k) {
                if (std::bit_cast<std::uint16_t>(got[k]) != host[k]) {
                    wrong.insert(static_cast<std::uint32_t>(k / width));
                }
            }
        } else {
            const ttnn::Tensor cpu = tensor.cpu();
            const auto got = host_words(cpu);
            REQUIRE(got.size() == pages.size());
            for (std::size_t k = 0; k < got.size(); ++k) {
                if (got[k] == pages[k]) {
                    continue;
                }
                // Word k of tile (tr, tc): its face row (exponents, then mantissas) gives the tile's row.
                const std::size_t tile = k / tile_words();
                const std::size_t word = k % tile_words();
                const std::size_t row_in_tile = word < 16
                                                    ? (word * 4 / 16 / 2) * 16 + word * 4 % 16
                                                    : ((word - 16) * 4 / 256 / 2) * 16 + (word - 16) * 4 % 256 / 16;
                wrong.insert(static_cast<std::uint32_t>(tile / (width / 32) * 32 + row_in_tile));
            }
        }
        if (wrong.empty()) {
            CHECK(true);
            return;
        }
        const std::set<std::uint32_t> written(ids.begin(), ids.end());
        std::string first;
        int listed = 0;
        for (const std::uint32_t row : wrong) {
            if (++listed > 8) {
                break;
            }
            first += " " + std::to_string(row) + (written.contains(row) ? " (written)" : " (untouched)");
        }
        FAIL_CHECK(what, ": ", wrong.size(), " dst rows differ, the first:", first);
    }
};

std::string label(const Dst& d, std::size_t num_rows) {
    return std::string(d.dtype == DataType::BFLOAT16 ? "bf16" : "bfp8_b") + " T = " + std::to_string(d.num_rows) +
           " W = " + std::to_string(d.width) + " R = " + std::to_string(num_rows);
}

// The cores the op uses on a dst of T rows (tile row t / 32 goes to core (t / 32) % cores).
std::uint32_t op_cores(std::uint32_t num_dst_rows) {
    const auto grid = device().compute_with_storage_grid_size();
    return std::min<std::uint32_t>(num_dst_rows / 32, grid.x * grid.y);
}

// R row ids for a dst of T rows: the edge targets of spec § Tests first (as many as fit), then distinct random
// targets up to `written`, then skips (skip_row or a target >= T), in the order given (not shuffled: the order of
// interleaved tile rows matters).
Ids row_ids(std::uint32_t num_rows, std::uint32_t num_dst_rows, std::uint32_t written, std::uint64_t seed) {
    const std::uint32_t n = op_cores(num_dst_rows);
    const std::uint32_t far = 32 * n;  // tile row n: core 0 again
    Ids edges{
        0,
        num_dst_rows - 1,
        31,
        32,
        num_dst_rows - 33,
        5,
        70,
        6,  // tile row 0, tile row 2, tile row 0 again
        far + 3,
        7,
        far + 4,  // core 0: tile rows 0 and n interleaved
    };
    for (std::uint32_t i = 0; i < 16; ++i) {
        edges.push_back(1000 + i);  // a Score Window: 16 consecutive rows across tile rows 31 and 32
    }
    Random rng{seed};
    Ids ids;
    std::set<std::uint32_t> used;
    for (const std::uint32_t t : edges) {
        if (ids.size() < written && t < num_dst_rows && used.insert(t).second) {
            ids.push_back(t);
        }
    }
    while (ids.size() < written) {
        const std::uint32_t t = rng.below(num_dst_rows);
        if (used.insert(t).second) {
            ids.push_back(t);
        }
    }
    while (ids.size() < num_rows) {
        ids.push_back(ids.size() % 2 == 0 ? skip_row : num_dst_rows + rng.below(skip_row - num_dst_rows));
    }
    // Skips among the writes, keeping the writes' order.
    for (std::size_t i = written; i < ids.size(); ++i) {
        const std::size_t j = rng.below(i + 1);
        if (ids[j] >= num_dst_rows || j == 0) {
            continue;
        }
        std::rotate(
            ids.begin() + static_cast<std::ptrdiff_t>(j),
            ids.begin() + static_cast<std::ptrdiff_t>(i),
            ids.begin() + static_cast<std::ptrdiff_t>(i) + 1);
    }
    return ids;
}

void call_and_check(Dst& d, Values kind, const Ids& ids, std::uint64_t seed, const MemoryConfig& src_memory = dram) {
    const Bits src = matrix(kind, static_cast<std::uint32_t>(ids.size()), d.width, seed);
    write_tile_rows(src_tensor(src, d.width, &device(), src_memory), ids_tensor(ids), d.tensor);
    d.apply(src, ids);
    d.check(label(d, ids.size()), ids);
}

// Every R of spec § Tests on one dst (reused across R: a T = 131,104 readback is 17-34 MB).
void every_r(Dst& d, Values kind, std::uint64_t& seed) {
    for (const std::uint32_t num_rows : {1U, 32U, 2048U}) {
        const std::uint32_t written = num_rows == 2048 ? 1024 : num_rows;
        const Ids ids = row_ids(num_rows, d.num_rows, written, seed++);
        call_and_check(d, kind, ids, seed++);
    }
}

}  // namespace

TEST_CASE("validation: invalid calls throw") {
    const auto tensor = [](DataType dtype,
                           const std::vector<std::uint32_t>& shape,
                           ttnn::Layout layout = ttnn::Layout::ROW_MAJOR,
                           const MemoryConfig& memory = dram) {
        return ttnn::create_device_tensor(spec(dtype, shape, layout, memory), &device());
    };
    const auto tile = ttnn::Layout::TILE;
    const ttnn::Tensor src = tensor(DataType::BFLOAT16, {1, 1, 32, 128});
    const ttnn::Tensor dst = tensor(DataType::BFLOAT8_B, {1, 1, 64, 128}, tile);
    const ttnn::Tensor rows = ids_tensor(Ids(32, skip_row));
    CHECK_NOTHROW(write_tile_rows(src, rows, dst));
    CHECK_NOTHROW(write_tile_rows(src, rows, tensor(DataType::BFLOAT16, {1, 1, 64, 128}, tile)));

    // Built outside the checks, so that each throw comes from write_tile_rows's own validation.
    const ttnn::Tensor src_tile = tensor(DataType::BFLOAT16, {1, 1, 32, 128}, tile);
    const ttnn::Tensor src_fp32 = tensor(DataType::FLOAT32, {1, 1, 32, 128});
    const ttnn::Tensor dst_rm = tensor(DataType::BFLOAT16, {1, 1, 64, 128});
    const ttnn::Tensor dst_fp32 = tensor(DataType::FLOAT32, {1, 1, 64, 128}, tile);
    const ttnn::Tensor dst_l1 = tensor(DataType::BFLOAT8_B, {1, 1, 64, 128}, tile, l1);
    const ttnn::Tensor dst_wide = tensor(DataType::BFLOAT8_B, {1, 1, 64, 256}, tile);
    const ttnn::Tensor dst_short = tensor(DataType::BFLOAT8_B, {1, 1, 48, 128}, tile);  // T not a multiple of 32
    const ttnn::Tensor src_narrow = tensor(DataType::BFLOAT16, {1, 1, 32, 48});
    const ttnn::Tensor dst_narrow = tensor(DataType::BFLOAT16, {1, 1, 64, 48}, tile);  // W not a multiple of 32
    const ttnn::Tensor rows_int32 = tensor(DataType::INT32, {32});
    const ttnn::Tensor rows_short = ids_tensor(Ids(16, skip_row));
    const ttnn::Tensor src_rank3 = tensor(DataType::BFLOAT16, {1, 32, 128});
    CHECK_THROWS_WITH(write_tile_rows(src_tile, rows, dst), doctest::Contains("src is not in ROW_MAJOR"));
    CHECK_THROWS_WITH(write_tile_rows(src_fp32, rows, dst), doctest::Contains("not BFLOAT16"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows, dst_rm), doctest::Contains("dst is not in TILE"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows, dst_fp32), doctest::Contains("not BFLOAT16 or BFLOAT8_B"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows, dst_l1), doctest::Contains("dst is not in DRAM"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows, dst_wide), doctest::Contains("dst has shape"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows, dst_short), doctest::Contains("dst has shape"));
    CHECK_THROWS_WITH(write_tile_rows(src_narrow, rows, dst_narrow), doctest::Contains("dst has shape"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows_int32, dst), doctest::Contains("not UINT32"));
    CHECK_THROWS_WITH(write_tile_rows(src, rows_short, dst), doctest::Contains("rows has shape"));
    CHECK_THROWS_WITH(write_tile_rows(src_rank3, rows, dst), doctest::Contains("src has shape"));
    CHECK_THROWS(write_tile_rows(src_tensor(Bits(std::size_t{32} * 128), 128, nullptr), rows, dst));
    CHECK_THROWS(write_tile_rows(src, ids_tensor(Ids(32, skip_row), nullptr), dst));
    // The L1 bound: the 256 tiles of a tile row of a 8,192-wide bf16 dst alone take 512 KiB.
    const ttnn::Tensor big_src = tensor(DataType::BFLOAT16, {1, 1, 1, 8'192});
    const ttnn::Tensor big_rows = ids_tensor(Ids{0});
    const ttnn::Tensor big_dst = tensor(DataType::BFLOAT16, {1, 1, 32, 8'192}, tile);
    CHECK_THROWS_WITH(write_tile_rows(big_src, big_rows, big_dst), doctest::Contains("L1 scratch"));
    const MemoryConfig sharded{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {0, 0})),
            {32, 128},
            tt::tt_metal::ShardOrientation::ROW_MAJOR)};
    CHECK_THROWS_WITH(
        write_tile_rows(tensor(DataType::BFLOAT16, {1, 1, 32, 128}, ttnn::Layout::ROW_MAJOR, sharded), rows, dst),
        doctest::Contains("not interleaved"));
}

TEST_CASE("bf16: every target kind at R = 1, 32 and 2048") {
    std::uint64_t seed = 1;
    for (const std::uint32_t t : {kKeys2, kKeys20}) {
        Dst d(DataType::BFLOAT16, t, kWidth, Values::any_bits, seed++);
        every_r(d, Values::any_bits, seed);
    }
    Dst small(DataType::BFLOAT16, 64, 256, Values::any_bits, seed++);
    const Ids ids = row_ids(32, 64, 32, seed++);
    call_and_check(small, Values::any_bits, ids, seed++);
}

TEST_CASE("bfp8_b: FP4 keys and general values at R = 1, 32 and 2048, against the host packer") {
    std::uint64_t seed = 101;
    for (const Values kind : {Values::fp4, Values::finite}) {
        CAPTURE(kind == Values::fp4 ? "fp4" : "finite");
        for (const std::uint32_t t : {kKeys20, kKeys2}) {
            Dst d(DataType::BFLOAT8_B, t, kWidth, kind, seed++);
            every_r(d, kind, seed);
        }
    }
    Dst small(DataType::BFLOAT8_B, 64, 256, Values::finite, seed++);
    const Ids ids = row_ids(32, 64, 32, seed++);
    call_and_check(small, Values::finite, ids, seed++);
}

TEST_CASE("bfp8_b: src in L1") {
    Dst d(DataType::BFLOAT8_B, kKeys2, kWidth, Values::fp4, 201);
    call_and_check(d, Values::fp4, row_ids(32, kKeys2, 32, 202), 203, l1);
}

TEST_CASE("calls on other tensors of the same shapes reuse the cached program") {
    Dst first(DataType::BFLOAT8_B, kKeys2, kWidth, Values::fp4, 301);
    call_and_check(first, Values::fp4, row_ids(32, kKeys2, 32, 302), 303);
    const std::size_t entries = device().get_program_cache().num_entries();
    Dst other(DataType::BFLOAT8_B, kKeys2, kWidth, Values::fp4, 304);
    call_and_check(other, Values::fp4, row_ids(32, kKeys2, 32, 305), 306);
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("a trace replays with new src and rows at two positions") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t t = kKeys20;
    constexpr std::uint32_t num_rows = 32;
    Dst d(DataType::BFLOAT8_B, t, kWidth, Values::fp4, 401);
    std::uint64_t seed = 402;
    Ids ids(num_rows, skip_row);
    ids[0] = 50;
    Bits src = matrix(Values::fp4, num_rows, kWidth, seed++);
    ttnn::Tensor rows = ids_tensor(ids);
    ttnn::Tensor src_t = src_tensor(src, kWidth);
    write_tile_rows(src_t, rows, d.tensor);  // compiled before the capture
    d.apply(src, ids);
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    write_tile_rows(src_t, rows, d.tensor);  // the same bytes again
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    struct Replay {
        const char* what;
        Ids targets;
    };
    Ids window;
    for (std::uint32_t i = 0; i < 16; ++i) {
        window.push_back(120'000 + 24 + i);  // tile rows 3,750 and 3,751
    }
    const Replay replays[] = {{"row 100", {100}}, {"row 65,000", {65'000}}, {"a window across a tile row", window}};
    for (const Replay& r : replays) {
        CAPTURE(r.what);
        ids.assign(num_rows, skip_row);
        std::copy(r.targets.begin(), r.targets.end(), ids.begin() + 3);
        src = matrix(Values::fp4, num_rows, kWidth, seed++);
        ttnn::copy_to_device(ids_tensor(ids, nullptr), rows, ttnn::QueueId(0));
        ttnn::copy_to_device(src_tensor(src, kWidth, nullptr), src_t, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        d.apply(src, ids);
        d.check(std::string("trace replay: ") + r.what, ids);  // and every earlier write is kept
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("calls allocate no device memory") {
    const ttnn::Tensor dst =
        ttnn::create_device_tensor(spec(DataType::BFLOAT8_B, {1, 1, kKeys2, kWidth}, ttnn::Layout::TILE), &device());
    const ttnn::Tensor src = src_tensor(matrix(Values::fp4, 2048, kWidth, 501), kWidth);
    const ttnn::Tensor rows = ids_tensor(row_ids(2048, kKeys2, 2048, 502));
    for (int i = 0; i < 3; ++i) {
        write_tile_rows(src, rows, dst);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 100; ++i) {
        write_tile_rows(src, rows, dst);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("time per call, eager and replayed") {
    ttnn::MeshDevice* mesh = &device();
    const ttnn::Tensor dst =
        ttnn::create_device_tensor(spec(DataType::BFLOAT8_B, {1, 1, kKeys20, kWidth}, ttnn::Layout::TILE), mesh);
    const ttnn::Tensor src = src_tensor(matrix(Values::fp4, 32, kWidth, 601), kWidth);
    Ids ids(32, skip_row);
    ids[0] = kKeys20 - 33;  // the last real key row
    const ttnn::Tensor rows = ids_tensor(ids);
    constexpr int kRepeats = 100;
    const auto mean_us = [&](const auto& call) {
        for (int i = 0; i < 10; ++i) {
            call();
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < kRepeats; ++i) {
            call();
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / kRepeats;
    };
    const double eager = mean_us([&] { write_tile_rows(src, rows, dst); });
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    write_tile_rows(src, rows, dst);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    const double replayed =
        mean_us([&] { ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false); });
    ttnn::operations::trace::release_trace(mesh, trace);
    MESSAGE(
        "bfp8_b T = ", kKeys20, " R = 32, one row written: ", eager, " us per call eager, ", replayed, " us replayed");
}
