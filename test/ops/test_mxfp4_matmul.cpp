// SPDX-License-Identifier: Apache-2.0

// mxfp4_matmul's tests. host: the testkit's decode of Coded Form pages against the fixture oracle's values
// (test/ops/mxfp4_fixture.py, written to TTIOM_MXFP4_INPUTS), make_coded_pages' properties, and the op's host
// planning (src/ops/mxfp4_matmul/partition.hpp). device: ttiom::ops::mxfp4_matmul through its header, bitwise on the
// oracle's lossless case and against an fp64 host matmul on decode_coded weights at the production shapes.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "ops/mxfp4_matmul/partition.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

using namespace ttiom::test::devexp;
using namespace ttiom::ops::detail;

namespace {

const std::filesystem::path kInputs = TTIOM_MXFP4_INPUTS;

std::vector<std::byte> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in, "cannot open " << path.string());
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(raw.size());
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

// The magnitude of v over 2^(s - 127) is one of the FP4 magnitudes.
bool fp4_at(float v, int s) {
    const float m = std::ldexp(std::fabs(v), 127 - s);
    for (const float q : {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F}) {
        if (m == q) {
            return true;
        }
    }
    return false;
}

// The production shapes: gate and up W [2304, 5120], down W [5120, 2304].
struct Shape {
    const char* name;
    std::uint32_t n, k;
};
constexpr Shape kShapes[] = {{"gate", 2304, 5120}, {"up", 2304, 5120}, {"down", 5120, 2304}};
constexpr std::uint32_t kCores = 110;  // Blackhole's 11 x 10 worker grid

// Every (unit, column) on exactly one core, item g = u · nt + c on core g mod cores, at most max_items per unit and
// core.
void check_items(std::uint32_t units, std::uint32_t nt, std::uint32_t cores) {
    std::vector<int> seen(std::size_t{units} * nt, 0);
    const std::uint32_t most = mxfp4_max_items(nt, cores);
    for (std::uint32_t i = 0; i < cores; ++i) {
        for (std::uint32_t u = 0; u < units; ++u) {
            const Mxfp4Items it = mxfp4_items(u, nt, cores, i);
            CHECK(it.count <= most);
            for (std::uint32_t j = 0; j < it.count; ++j) {
                const std::uint32_t c = it.first + (j * cores);
                REQUIRE(c < nt);
                CHECK((std::uint64_t{u} * nt + c) % cores == i);
                ++seen[(std::size_t{u} * nt) + c];
            }
            CHECK(it.first + (it.count * cores) >= nt);  // no column left out after the last
        }
    }
    CHECK(std::count(seen.begin(), seen.end(), 1) == static_cast<std::ptrdiff_t>(seen.size()));
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("partition: block_k at the production shapes and the small ones") {
        struct Want {
            std::uint32_t mg, gate, down;
        };
        for (const Want w : {Want{32, 160, 72}, Want{64, 80, 72}, Want{128, 40, 24}}) {
            CAPTURE(w.mg);
            const std::uint32_t mt = w.mg / 32;
            CHECK(mxfp4_block_k(5120 / 32, mt) == w.gate);
            CHECK(mxfp4_block_k(2304 / 32, mt) == w.down);
        }
        CHECK(5120 / 32 / mxfp4_block_k(5120 / 32, 4) == 4);  // nb at Mg 128
        CHECK(2304 / 32 / mxfp4_block_k(2304 / 32, 4) == 3);
        // No multiple of 8 divides kt: the largest even divisor that fits.
        CHECK(mxfp4_block_k(2, 1) == 2);
        CHECK(mxfp4_block_k(2, 4) == 2);
        CHECK(mxfp4_block_k(6, 4) == 6);
        CHECK(mxfp4_block_k(12, 4) == 12);
        CHECK(mxfp4_block_k(100, 4) == 20);  // 8 does not divide 100; 40 > 160 / 4, 20 fits
        CHECK(mxfp4_block_k(16, 4) == 16);
        for (std::uint32_t kt = 2; kt <= 400; kt += 2) {
            for (std::uint32_t mt = 1; mt <= 4; ++mt) {
                const std::uint32_t kb = mxfp4_block_k(kt, mt);
                CHECK(kt % kb == 0);
                CHECK(kb % 2 == 0);
                CHECK(mt * kb <= kMxfp4XBlockTiles);
            }
        }
        CHECK_THROWS_AS(mxfp4_block_k(0, 1), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_block_k(7, 1), std::invalid_argument);
    }

    TEST_CASE("partition: every item once at the production shapes, scan and grouped") {
        for (const Shape& s : kShapes) {
            CAPTURE(s.name);
            const std::uint32_t nt = s.n / 32;
            for (std::uint32_t units = 0; units <= 4; ++units) {  // scan, S_l = 4: 0 to 4 active slots
                CAPTURE(units);
                check_items(units, nt, kCores);
            }
            for (const std::uint32_t groups : {1U, 3U, 8U}) {  // grouped: the units are the groups, at any Mg
                CAPTURE(groups);
                check_items(groups, nt, kCores);
            }
        }
        CHECK(mxfp4_max_items(72, kCores) == 1);
        CHECK(mxfp4_max_items(160, kCores) == 2);
        CHECK(mxfp4_max_items(1, kCores) == 1);
        check_items(3, 1, kCores);
        check_items(5, 7, 3);
        check_items(2, 160, 1);
        // The round robin goes on across units: down's unit 1 starts at core 160 mod 110 = 50.
        CHECK(mxfp4_items(1, 160, kCores, 50).first == 0);
        CHECK(mxfp4_items(1, 160, kCores, 49).first == 109);
        CHECK(mxfp4_items(1, 160, kCores, 49).count == 1);
        CHECK(mxfp4_items(0, 160, kCores, 49).count == 2);
    }

    TEST_CASE("partition: the multicast rectangle of a Blackhole-like grid") {
        // Logical core i = (i / 10, i % 10) of an 11 x 10 grid; virtual x 1-7 and 10-13 (8 and 9 are not Tensix),
        // y 2-11.
        constexpr std::uint32_t kVx[] = {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13};
        std::vector<std::pair<std::uint32_t, std::uint32_t>> coords;
        coords.reserve(kCores);
        for (std::uint32_t i = 0; i < kCores; ++i) {
            coords.emplace_back(kVx[i / 10], 2 + (i % 10));
        }
        const Mxfp4Rect r = mxfp4_mcast_rect(coords, 10);
        CHECK(r.x0 == 1);
        CHECK(r.y0 == 2);
        CHECK(r.x1 == 13);
        CHECK(r.y1 == 11);
        auto twice = coords;
        twice[5] = twice[4];
        CHECK_THROWS_AS(mxfp4_mcast_rect(twice, 10), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_mcast_rect(coords, 11), std::invalid_argument);
        CHECK_THROWS_AS(mxfp4_mcast_rect({}, 10), std::invalid_argument);
        const std::pair<std::uint32_t, std::uint32_t> one[] = {{3, 4}};
        const Mxfp4Rect r1 = mxfp4_mcast_rect(one, 1);
        CHECK(r1.x0 == 3);
        CHECK(r1.x1 == 3);
        CHECK(r1.y0 == 4);
        CHECK(r1.y1 == 4);
    }

    TEST_CASE("partition: scan units from the mask, grouped units are the groups") {
        constexpr std::uint16_t kOne = 0x3F80, kZero = 0, kNegZero = 0x8000;
        using Units = std::vector<std::uint32_t>;
        const std::uint16_t none[] = {kZero, kZero, kZero, kZero};
        const std::uint16_t one[] = {kZero, kOne, kZero, kZero};
        const std::uint16_t two[] = {kOne, kNegZero, kOne, kZero};
        const std::uint16_t all[] = {kOne, kOne, kOne, kOne};
        const std::uint16_t odd[] = {0x0001, 0xBF80, kNegZero, 0x7F80};  // out of contract but defined: nonzero bits
        CHECK(mxfp4_scan_units(none).empty());
        CHECK(mxfp4_scan_units(one) == Units{1});
        CHECK(mxfp4_scan_units(two) == Units{0, 2});
        CHECK(mxfp4_scan_units(all) == Units{0, 1, 2, 3});
        CHECK(mxfp4_scan_units(odd) == Units{0, 1, 3});
    }

    TEST_CASE("decode_coded equals the oracle's values bitwise") {
        std::ifstream in(kInputs / "cases.json");
        REQUIRE_MESSAGE(in, "cannot open " << (kInputs / "cases.json").string());
        const auto cases = nlohmann::json::parse(in);
        REQUIRE(cases.size() >= 2);
        for (const auto& c : cases) {
            const auto name = c.at("name").get<std::string>();
            const int rows = c.at("rows").get<int>();
            const int cols = c.at("cols").get<int>();
            CAPTURE(name);
            const auto pages = read_bytes(kInputs / (name + ".pages"));
            const auto want = read_bytes(kInputs / (name + ".values"));
            const Matrix w = decode_coded(pages, rows, cols);
            REQUIRE(w.rows == rows);
            REQUIRE(w.cols == cols);
            REQUIRE(w.data->size() * sizeof(float) == want.size());
            CHECK(std::memcmp(w.data->data(), want.data(), want.size()) == 0);
        }
    }

    TEST_CASE("make_coded_pages is deterministic") {
        const auto a = make_coded_pages(64, 128, 7);
        CHECK(a == make_coded_pages(64, 128, 7));
        CHECK(a != make_coded_pages(64, 128, 8));
    }

    TEST_CASE("make_coded_pages holds FP4 values of one scale per block, no -0") {
        constexpr int kRows = 64, kCols = 128;
        const Matrix w = decode_coded(make_coded_pages(kRows, kCols, 11), kRows, kCols);
        int nonzero = 0;
        for (int r = 0; r < kRows; ++r) {
            for (int b = 0; b < kCols / 32; ++b) {
                const float* blk = w.row(r) + std::ptrdiff_t{32} * b;
                bool some_s = false;
                for (int s = 117; s <= 127 && !some_s; ++s) {
                    bool all = true;
                    for (int j = 0; j < 32; ++j) {
                        all = all && fp4_at(blk[j], s);
                    }
                    some_s = all;
                }
                CAPTURE(r);
                CAPTURE(b);
                CHECK(some_s);
                for (int j = 0; j < 32; ++j) {
                    if (blk[j] == 0) {
                        CHECK_FALSE(std::signbit(blk[j]));
                    } else {
                        ++nonzero;
                    }
                }
            }
        }
        CHECK(nonzero > kRows * kCols / 2);
    }

    TEST_CASE("make_coded_pages of a real matrix shape") {
        // gate/up [kInter, kDim]: 5,760 pages, ~6.3 MB in memory
        CHECK(make_coded_pages(kInter, kDim, 1).size() == std::size_t{5760} * 1088);
    }

    TEST_CASE("the size checks throw") {
        const auto pages = make_coded_pages(32, 64, 1);
        REQUIRE(pages.size() == 1088);
        CHECK_THROWS_AS(decode_coded(std::span(pages).first(1087), 32, 64), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 48, 64), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 32, 96), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 0, 64), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(48, 64, 1), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(32, 96, 1), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(0, 64, 1), std::invalid_argument);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// device: ttiom::ops::mxfp4_matmul through its public header.

namespace {

using tt::tt_metal::DataType;
using ttiom::ops::Mxfp4Mode;
using ttiom::test::dense::device;
using Layout = ttnn::Layout;

tt::tt_metal::TensorSpec spec(DataType dtype, Layout layout, std::vector<std::uint32_t> shape) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), {}));
}

// The slot tensor [1, S, P, 272] UINT32 of each slot's pages.
ttnn::Tensor slot_tensor(const std::vector<std::vector<std::byte>>& slots) {
    const std::size_t bytes = slots.front().size();
    std::vector<std::uint32_t> v(slots.size() * bytes / 4);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        REQUIRE(slots[s].size() == bytes);
        std::memcpy(v.data() + (s * bytes / 4), slots[s].data(), bytes);
    }
    const auto pages = static_cast<std::uint32_t>(bytes / 1088);
    return ttnn::Tensor::from_vector(
        v,
        spec(DataType::UINT32, Layout::ROW_MAJOR, {1, static_cast<std::uint32_t>(slots.size()), pages, 272}),
        &device());
}

tt::tt_metal::TensorSpec mask_spec(std::uint32_t slots) {
    return spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 1, slots});
}

ttnn::Tensor mask_tensor(const std::vector<float>& m) {
    return ttnn::Tensor::from_vector(m, mask_spec(static_cast<std::uint32_t>(m.size())), &device());
}

ttnn::Tensor index_tensor(const std::vector<std::uint16_t>& g) {
    return ttnn::Tensor::from_vector(
        g, spec(DataType::UINT16, Layout::ROW_MAJOR, {1, 1, 1, static_cast<std::uint32_t>(g.size())}), &device());
}

ttnn::Tensor tile_tensor(const std::vector<float>& v, DataType dtype, std::vector<std::uint32_t> shape) {
    return ttnn::Tensor::from_vector(v, spec(dtype, Layout::TILE, std::move(shape)), &device());
}

// An output filled with `value` before the call, so that a place the op leaves out shows.
ttnn::Tensor filled(DataType dtype, std::vector<std::uint32_t> shape, float value = 7.0F) {
    std::size_t n = 1;
    for (const std::uint32_t d : shape) {
        n *= d;
    }
    return tile_tensor(std::vector<float>(n, value), dtype, std::move(shape));
}

std::size_t differing_bits(std::span<const float> got, std::span<const float> want) {
    REQUIRE(got.size() == want.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact is intended (NaN, +0 and -0 by their bits)
        d += static_cast<std::size_t>(std::memcmp(&got[i], &want[i], sizeof(float)) != 0);
    }
    return d;
}

std::vector<float> as_floats(const std::vector<std::byte>& raw) {
    std::vector<float> v(raw.size() / sizeof(float));
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
}

// The matmul cases' weights: make_coded_pages of W [N, K] per (matrix, slot), seeded per slot and matrix, and their
// decode, made once per binary (decode of a gate-sized matrix ~ 0.1 s).
struct Weights {
    std::vector<std::byte> pages;
    Matrix w;
};
constexpr int kSlots = 4;  // S_l

const Weights& weights(const Shape& m, int slot) {
    static std::map<std::pair<std::string, int>, Weights> cache;
    const auto key = std::pair(std::string(m.name), slot);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const std::uint64_t seed = (std::uint64_t{m.n} * 31) + m.k + (std::uint64_t{1000} * slot);
        Weights wt{make_coded_pages(static_cast<int>(m.n), static_cast<int>(m.k), seed), {}};
        wt.w = decode_coded(wt.pages, static_cast<int>(m.n), static_cast<int>(m.k));
        it = cache.emplace(key, std::move(wt)).first;
    }
    return it->second;
}

ttnn::Tensor slots_of(const Shape& m) {
    std::vector<std::vector<std::byte>> pages;
    pages.reserve(static_cast<std::size_t>(kSlots));
    for (int s = 0; s < kSlots; ++s) {
        pages.push_back(weights(m, s).pages);
    }
    return slot_tensor(pages);
}

// FP8-grid activations [rows, K] (act_quant of a normal sample; sigma 1.0 for gate and up, 0.05 for down's h).
std::vector<float> fp8_rows(std::size_t rows, std::size_t cols, std::uint32_t seed, float sigma) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> nd(0.0F, sigma);
    std::vector<float> x(rows * cols);
    for (auto& v : x) {
        v = round_bf16(nd(gen));
    }
    return act_quant_fp8(std::span<const float>(x));
}

// out[r, n] = sum_k x[r, k] W[n, k] in double, for the rows of x [rows, K]; threads over the columns.
std::vector<float> host_mm(std::span<const float> x, std::size_t rows, const Matrix& w) {
    const auto n = static_cast<std::size_t>(w.rows), k = static_cast<std::size_t>(w.cols);
    std::vector<float> out(rows * n);
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 16);
    std::vector<std::future<void>> jobs;
    jobs.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        jobs.push_back(std::async(std::launch::async, [&, t] {
            for (std::size_t j = t; j < n; j += threads) {
                const float* wr = w.row(static_cast<int>(j));
                for (std::size_t r = 0; r < rows; ++r) {
                    double acc = 0;
                    for (std::size_t i = 0; i < k; ++i) {
                        acc += double(x[(r * k) + i]) * wr[i];
                    }
                    out[(r * n) + j] = static_cast<float>(acc);
                }
            }
        }));
    }
    for (auto& j : jobs) {
        j.get();
    }
    return out;
}

struct Compared {
    double pcc = 0, rel_l2 = 0;
};
Compared compare(std::span<const float> got, std::span<const float> want) {
    double sg = 0, sw = 0, sgg = 0, sww = 0, sgw = 0, d2 = 0;
    const auto n = static_cast<double>(got.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], w = want[i];
        sg += g, sw += w, sgg += g * g, sww += w * w, sgw += g * w;
        d2 += (g - w) * (g - w);
    }
    const double cov = (sgw / n) - (sg / n * sw / n);
    return {cov / std::sqrt(((sgg / n) - (sg / n * sg / n)) * ((sww / n) - (sw / n * sw / n))), std::sqrt(d2 / sww)};
}

// The bounds of MXFP4-MATMUL's mm check against the fp64 reference: bf16 out (rounded once) or fp32 out.
void check_close(std::span<const float> got, std::span<const float> exact, bool fp32) {
    std::vector<float> want(exact.begin(), exact.end());
    if (!fp32) {
        for (auto& v : want) {
            v = round_bf16(v);
        }
    }
    const Compared c = compare(got, want);
    CAPTURE(c.pcc);
    CAPTURE(c.rel_l2);
    CHECK(c.pcc >= 0.99999);
    CHECK(c.rel_l2 <= (fp32 ? 1e-3 : 4e-3));
}

// Rows [first, first + count) of a row-major [*, cols] vector.
std::span<const float> rows_of(std::span<const float> v, std::size_t first, std::size_t count, std::size_t cols) {
    return v.subspan(first * cols, count * cols);
}

bool all_pos_zero(std::span<const float> v) {
    return std::all_of(v.begin(), v.end(), [](float f) {
        std::uint32_t b = 0;
        std::memcpy(&b, &f, 4);
        return b == 0;
    });
}

const Shape& gate() { return kShapes[0]; }
const Shape& down() { return kShapes[2]; }

// Scan mode at a production shape: gate with the shared x and bf16 out, down with per-slot x and fp32 out.
void scan_case(const Shape& m, bool per_slot, bool fp32) {
    const ttnn::Tensor w = slots_of(m);
    const std::uint32_t xs = per_slot ? kSlots : 1;
    const auto x = fp8_rows(std::size_t{xs} * 32, m.k, 7 + m.n, per_slot ? 0.05F : 1.0F);
    const ttnn::Tensor xt = tile_tensor(x, DataType::BFLOAT16, {1, xs, 32, m.k});
    std::vector<std::vector<float>> want;  // per slot: [32, N]
    want.reserve(static_cast<std::size_t>(kSlots));
    for (int s = 0; s < kSlots; ++s) {
        want.push_back(host_mm(rows_of(x, per_slot ? 32 * s : 0, 32, m.k), 32, weights(m, s).w));
    }
    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    for (const std::vector<int>& active : {std::vector<int>{}, {1}, {0, 2}, {0, 1, 2, 3}}) {
        CAPTURE(active.size());
        std::vector<float> mask(kSlots, 0.0F);
        for (const int s : active) {
            mask[s] = 1.0F;
        }
        const ttnn::Tensor out = filled(dtype, {1, kSlots, 32, m.n});
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask_tensor(mask), out);
        const auto got = out.to_vector<float>();
        for (int s = 0; s < kSlots; ++s) {
            CAPTURE(s);
            const auto place = rows_of(got, std::size_t{32} * s, 32, m.n);
            if (mask[s] != 0) {
                check_close(place, want[s], fp32);
            } else {
                CHECK(all_pos_zero(place));
            }
        }
    }
}

// Grouped mode at a production shape: n = 3 groups, slot 2 twice.
void grouped_case(const Shape& m, bool fp32) {
    const ttnn::Tensor w = slots_of(m);
    const std::vector<std::uint16_t> idx = {2, 0, 2};
    const auto groups = static_cast<std::uint32_t>(idx.size());
    const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
    for (const std::uint32_t mg : {32U, 64U, 128U}) {
        CAPTURE(mg);
        if (mg == 128) {
            CHECK(m.k / 32 / mxfp4_block_k(m.k / 32, 4) > 1);  // the K-blocked path
        }
        const auto x = fp8_rows(std::size_t{groups} * mg, m.k, 11 + mg, m.n == 5120 ? 0.05F : 1.0F);
        const ttnn::Tensor out = filled(dtype, {1, groups, mg, m.n});
        ttiom::ops::mxfp4_matmul(
            Mxfp4Mode::grouped, tile_tensor(x, DataType::BFLOAT16, {1, groups, mg, m.k}), w, index_tensor(idx), out);
        const auto got = out.to_vector<float>();
        for (std::uint32_t g = 0; g < groups; ++g) {
            CAPTURE(g);
            const auto want = host_mm(rows_of(x, std::size_t{g} * mg, mg, m.k), mg, weights(m, idx[g]).w);
            check_close(rows_of(got, std::size_t{g} * mg, mg, m.n), want, fp32);
        }
    }
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("device: losslessness on the oracle's lossless case, fp32 and bf16 out") {
        // W [32, 64], one page: tile A = columns 0-31, tile B = 32-63. x row m one-hot at column m (A) or 32 + m
        // (B), so out[m, n] = W[n, m] (A) or W[n, 32 + m] (B): one decoded weight times 1.0.
        const auto pages = read_bytes(kInputs / "lossless.pages");
        const std::vector<float> values = as_floats(read_bytes(kInputs / "lossless.values"));
        REQUIRE(pages.size() == 1088);
        REQUIRE(values.size() == 32 * 64);
        const ttnn::Tensor w = slot_tensor({pages});
        const ttnn::Tensor mask = mask_tensor({1.0F});
        for (const DataType dtype : {DataType::FLOAT32, DataType::BFLOAT16}) {
            for (const int tile : {0, 1}) {
                CAPTURE(tile);
                CAPTURE(dtype == DataType::FLOAT32);
                std::vector<float> x(std::size_t{32} * 64, 0.0F), want(std::size_t{32} * 32);
                for (int m = 0; m < 32; ++m) {
                    x[(m * 64) + (32 * tile) + m] = 1.0F;
                    for (int n = 0; n < 32; ++n) {
                        want[(m * 32) + n] = values[(n * 64) + (32 * tile) + m];
                    }
                }
                const ttnn::Tensor xt = tile_tensor(x, DataType::BFLOAT16, {1, 1, 32, 64});
                const ttnn::Tensor out = filled(dtype, {1, 1, 32, 32});
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xt, w, mask, out);
                const auto got = out.to_vector<float>();
                CHECK(differing_bits(got, want) == 0);
            }
        }
    }

    TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
        using Has = doctest::Contains;
        // A valid call: S = 2, W [32, 64] (P = 1), scan and grouped.
        const auto pages = make_coded_pages(32, 64, 3);
        const ttnn::Tensor w = slot_tensor({pages, pages});
        const ttnn::Tensor mask = mask_tensor({1.0F, 0.0F});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 1, 32, 64}, 1.0F);
        const ttnn::Tensor xg = filled(DataType::BFLOAT16, {1, 2, 32, 64}, 1.0F);
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 32});
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, out);
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xg, w, idx, out);
        const auto scan =
            [&](const ttnn::Tensor& xx, const ttnn::Tensor& ww, const ttnn::Tensor& ss, const ttnn::Tensor& oo) {
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, xx, ww, ss, oo);
            };
        const auto grouped =
            [&](const ttnn::Tensor& xx, const ttnn::Tensor& ww, const ttnn::Tensor& ss, const ttnn::Tensor& oo) {
                ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, xx, ww, ss, oo);
            };
        // dtypes and layouts
        CHECK_THROWS_WITH_AS(
            scan(filled(DataType::FLOAT32, {1, 1, 32, 64}), w, mask, out),
            Has("x is not BFLOAT16"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{32} * 64),
                    spec(DataType::BFLOAT16, Layout::ROW_MAJOR, {1, 1, 32, 64}),
                    &device()),
                w,
                mask,
                out),
            Has("x is not in TILE layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{2} * 272),
                    spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1, 2, 1, 272}),
                    &device()),
                mask,
                out),
            Has("w is not UINT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(scan(x, w, idx, out), Has("select is not BFLOAT16"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(grouped(xg, w, mask, out), Has("select is not UINT16"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask, filled(DataType::BFLOAT8_B, {1, 2, 32, 32})),
            Has("out is not BFLOAT16 or FLOAT32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                w,
                mask,
                ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{2} * 32 * 32),
                    spec(DataType::FLOAT32, Layout::ROW_MAJOR, {1, 2, 32, 32}),
                    &device())),
            Has("out is not in TILE layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{2} * 32 * 288),
                    spec(DataType::UINT32, Layout::TILE, {1, 2, 32, 288}),
                    &device()),
                mask,
                out),
            Has("w is not in ROW_MAJOR layout"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, tile_tensor(std::vector<float>(std::size_t{32} * 32), DataType::BFLOAT16, {1, 1, 32, 32}), out),
            Has("select is not in ROW_MAJOR layout"),
            std::invalid_argument);
        // memory
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                w,
                mask,
                ttnn::Tensor::from_vector(
                    std::vector<float>(std::size_t{2} * 32 * 32),
                    tt::tt_metal::TensorSpec(
                        ttnn::Shape({1, 2, 32, 32}),
                        tt::tt_metal::TensorLayout(
                            DataType::FLOAT32,
                            tt::tt_metal::PageConfig(Layout::TILE),
                            tt::tt_metal::MemoryConfig{
                                tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1})),
                    &device())),
            Has("out is not DRAM interleaved"),
            std::invalid_argument);
        // shapes
        CHECK_THROWS_WITH_AS(
            scan(filled(DataType::BFLOAT16, {1, 1, 32, 96}), w, mask, out),
            Has("K = 96 is not a multiple of 64"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask, filled(DataType::FLOAT32, {1, 2, 32, 48})),
            Has("N = 48 is not a multiple of 32"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(  // the x/W K mismatch: x K 128, W built for K 64
            scan(filled(DataType::BFLOAT16, {1, 1, 32, 128}), w, mask, out),
            Has("w [1, 2, 1, 272] has 1 pages"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(  // P != N·K / 2048
            scan(x, slot_tensor({make_coded_pages(64, 64, 1), make_coded_pages(64, 64, 2)}), mask, out),
            Has("w [1, 2, 2, 272] has 2 pages"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(
                x,
                ttnn::Tensor::from_vector(
                    std::vector<std::uint32_t>(std::size_t{2} * 271),
                    spec(DataType::UINT32, Layout::ROW_MAJOR, {1, 2, 1, 271}),
                    &device()),
                mask,
                out),
            Has("w [1, 2, 1, 271] is not [1, S, P, 272]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask_tensor({1.0F, 0.0F, 0.0F}), out),
            Has("select [1, 1, 1, 3] is not [1, 1, 1, S]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(filled(DataType::BFLOAT16, {1, 1, 64, 64}), w, mask, out),
            Has("x [1, 1, 64, 64] has not 32 rows"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(filled(DataType::BFLOAT16, {1, 3, 32, 64}), w, mask, out),
            Has("x [1, 3, 32, 64] is neither"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            scan(x, w, mask, filled(DataType::FLOAT32, {1, 1, 32, 32})),
            Has("out [1, 1, 32, 32] is not [1, S, 32, N]"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            grouped(filled(DataType::BFLOAT16, {1, 2, 96, 64}), w, idx, filled(DataType::FLOAT32, {1, 2, 96, 32})),
            Has("Mg is not 32, 64 or 128"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            grouped(xg, w, index_tensor({1, 0, 1}), out),
            Has("x [1, 2, 32, 64] has not select's 3 groups"),
            std::invalid_argument);
        CHECK_THROWS_WITH_AS(
            grouped(xg, w, idx, filled(DataType::FLOAT32, {1, 2, 64, 32})),
            Has("out [1, 2, 64, 32] is not [1, n, Mg, N]"),
            std::invalid_argument);
        // aliasing and the host
        const ttnn::Tensor xo = filled(DataType::BFLOAT16, {1, 2, 32, 64});
        CHECK_THROWS_WITH_AS(grouped(xo, w, idx, xo), Has("out and x are the same buffer"), std::invalid_argument);
        CHECK_THROWS_WITH_AS(scan(x.cpu(), w, mask, out), Has("x is not on the device"), std::invalid_argument);
    }

    TEST_CASE("device: scan gate, shared x, bf16 out") { scan_case(gate(), false, false); }

    TEST_CASE("device: scan down, per-slot x, fp32 out") { scan_case(down(), true, true); }

    TEST_CASE("device: grouped gate, bf16 out") { grouped_case(gate(), false); }

    TEST_CASE("device: grouped down, fp32 out") { grouped_case(down(), true); }

    TEST_CASE("device: same bits in both modes") {
        // Slot 1's scan output rows against the grouped output of the same x rows and slot, at Mg 32 (one K block)
        // and Mg 128 (gate 4, down 3 K blocks; the x rows are the group's first 32).
        constexpr std::uint32_t kSlot = 1;
        for (const Shape* m : {&gate(), &down()}) {
            CAPTURE(m->name);
            const bool fp32 = m == &down();
            const DataType dtype = fp32 ? DataType::FLOAT32 : DataType::BFLOAT16;
            const ttnn::Tensor w = slots_of(*m);
            const std::uint32_t xs = fp32 ? kSlots : 1;  // down: per-slot x
            const auto x = fp8_rows(std::size_t{128} * m->k, 1, 21, fp32 ? 0.05F : 1.0F);
            const auto rows = rows_of(x, 0, 32, m->k);
            std::vector<float> xscan(std::size_t{xs} * 32 * m->k, 0.0F);
            std::copy(rows.begin(), rows.end(), xscan.begin() + (fp32 ? std::ptrdiff_t{kSlot} * 32 * m->k : 0));
            std::vector<float> mask(kSlots, 0.0F);
            mask[kSlot] = 1.0F;
            const ttnn::Tensor scan_out = filled(dtype, {1, kSlots, 32, m->n});
            ttiom::ops::mxfp4_matmul(
                Mxfp4Mode::scan,
                tile_tensor(xscan, DataType::BFLOAT16, {1, xs, 32, m->k}),
                w,
                mask_tensor(mask),
                scan_out);
            const auto scan = scan_out.to_vector<float>();
            for (const std::uint32_t mg : {32U, 128U}) {
                CAPTURE(mg);
                const ttnn::Tensor out = filled(dtype, {1, 1, mg, m->n});
                ttiom::ops::mxfp4_matmul(
                    Mxfp4Mode::grouped,
                    tile_tensor(
                        std::vector<float>(x.begin(), x.begin() + std::ptrdiff_t{mg} * m->k),
                        DataType::BFLOAT16,
                        {1, 1, mg, m->k}),
                    w,
                    index_tensor({kSlot}),
                    out);
                const auto got = out.to_vector<float>();
                CHECK(differing_bits(rows_of(got, 0, 32, m->n), rows_of(scan, std::size_t{32} * kSlot, 32, m->n)) == 0);
            }
        }
    }

    TEST_CASE("device: trace replay with new masks") {
        // One captured scan call (gate, shared x, bf16 out), replayed after each of three masks is written into the
        // same select buffer; each replay equals the eager call on that mask, bitwise, and no program is added.
        const ttnn::Tensor w = slots_of(gate());
        const ttnn::Tensor x = tile_tensor(fp8_rows(32, gate().k, 31, 1.0F), DataType::BFLOAT16, {1, 1, 32, gate().k});
        ttnn::Tensor mask = mask_tensor({1.0F, 1.0F, 1.0F, 1.0F});
        const ttnn::Tensor out = filled(DataType::BFLOAT16, {1, kSlots, 32, gate().n});
        const ttnn::Tensor eager = filled(DataType::BFLOAT16, {1, kSlots, 32, gate().n});
        ttnn::MeshDevice* mesh = &device();
        auto& cache = device().get_program_cache();
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, out);  // compiled
        const std::size_t entries = cache.num_entries();
        const auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, out);
        ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
        for (const std::vector<float>& m :
             {std::vector<float>{0.0F, 1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 1.0F, 1.0F}, {0.0F, 0.0F, 0.0F, 0.0F}}) {
            ttnn::copy_to_device(ttnn::Tensor::from_vector(m, mask.tensor_spec()), mask, ttnn::QueueId(0));
            ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), true);
            const auto replayed = out.to_vector<float>();
            ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, eager);
            CHECK(differing_bits(replayed, eager.to_vector<float>()) == 0);
            CHECK(cache.num_entries() == entries);
        }
        ttnn::operations::trace::release_trace(mesh, id);
    }

    TEST_CASE("device: calls allocate no device memory") {
        const auto pages = make_coded_pages(64, 128, 5);
        const ttnn::Tensor w = slot_tensor({pages, pages});
        const ttnn::Tensor x = filled(DataType::BFLOAT16, {1, 2, 32, 128}, 1.0F);
        const ttnn::Tensor mask = mask_tensor({1.0F, 0.0F});
        const ttnn::Tensor idx = index_tensor({1, 0});
        const ttnn::Tensor out = filled(DataType::FLOAT32, {1, 2, 32, 64});
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, out);  // compiled
        ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, x, w, idx, out);
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 3; ++i) {
            ttiom::ops::mxfp4_matmul(Mxfp4Mode::scan, x, w, mask, out);
            ttiom::ops::mxfp4_matmul(Mxfp4Mode::grouped, x, w, idx, out);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes == l1);
    }
}
