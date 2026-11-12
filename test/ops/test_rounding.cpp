// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::round_fp8_e4m3 and round_fp4_e2m1 on the device, against REF's rounding fixture and the golden
// data. bf16 values are compared as uint16 bits.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <nlohmann/json.hpp>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "device_fixture.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "ttiom/ops/rounding.hpp"

using ttiom::test::RefDump;
using ttiom::test::dense::device;

namespace {

using Bits = std::vector<std::uint16_t>;

struct Op {
    const char* name;  // REF's variant
    std::uint32_t block;
    bool fp8;
    ttiom::ops::Fp4Scale scale;
};

const Op fp8_op{"fp8_e8m0", 32, true, ttiom::ops::Fp4Scale::E8M0_per32};
const Op fp4_e8m0_op{"fp4_e8m0", 32, false, ttiom::ops::Fp4Scale::E8M0_per32};
const Op fp4_e4m3_op{"fp4_e4m3", 16, false, ttiom::ops::Fp4Scale::E4M3_per16};
const Op* const ops[] = {&fp8_op, &fp4_e8m0_op, &fp4_e4m3_op};

void run(const Op& op, const ttnn::Tensor& in, const ttnn::Tensor& out) {
    if (op.fp8) {
        ttiom::ops::round_fp8_e4m3(in, out);
    } else {
        ttiom::ops::round_fp4_e2m1(in, out, op.scale);
    }
}

tt::tt_metal::TensorSpec bf16_spec(
    const std::vector<std::uint32_t>& shape, const tt::tt_metal::MemoryConfig& memory = tt::tt_metal::MemoryConfig{}) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(shape),
        tt::tt_metal::TensorLayout(ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), memory));
}

std::vector<bfloat16> bf16_values(const Bits& bits) {
    std::vector<bfloat16> v(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
        v[i] = std::bit_cast<bfloat16>(bits[i]);
    }
    return v;
}

ttnn::Tensor to_host_tensor(const Bits& bits, const tt::tt_metal::TensorSpec& spec) {
    return ttnn::Tensor::from_vector(bf16_values(bits), spec);
}

ttnn::Tensor to_device(const Bits& bits, const tt::tt_metal::TensorSpec& spec) {
    return ttnn::Tensor::from_vector(bf16_values(bits), spec, &device());
}

std::string text(const std::vector<std::uint32_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return out + "]";
}

std::size_t volume(const std::vector<std::uint32_t>& shape) {
    std::size_t n = 1;
    for (const std::uint32_t d : shape) {
        n *= d;
    }
    return n;
}

Bits to_host(const ttnn::Tensor& t) {
    const auto v = t.to_vector<bfloat16>();
    Bits bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        bits[i] = std::bit_cast<std::uint16_t>(v[i]);
    }
    return bits;
}

// Rounds x of the given shape on the device into a separate output.
Bits round_on_device(const Op& op, const Bits& x, const std::vector<std::uint32_t>& shape) {
    const auto spec = bf16_spec(shape);
    const ttnn::Tensor in = to_device(x, spec);
    const ttnn::Tensor out = ttnn::create_device_tensor(spec, &device());
    run(op, in, out);
    return to_host(out);
}

// Whether a block lies outside the ops' contract: NaN, Inf or a bf16 subnormal in it, or (E8M0_per32 only)
// amax < 2^-120, whose outputs would be subnormal.
bool out_of_contract(const Op& op, const std::uint16_t* block) {
    std::uint16_t amax = 0;
    for (std::uint32_t i = 0; i < op.block; ++i) {
        const std::uint16_t a = block[i] & 0x7FFF;
        const std::uint16_t exponent = a >> 7;
        if (exponent == 0xFF || (exponent == 0 && a != 0)) {
            return true;
        }
        amax = a > amax ? a : amax;
    }
    constexpr std::uint16_t two_to_minus_120 = (127 - 120) << 7;
    return !op.fp8 && op.block == 32 && amax < two_to_minus_120;
}

std::string hex_block(const std::uint16_t* p, std::uint32_t n) {
    std::string s;
    char buf[8];
    for (std::uint32_t i = 0; i < n; ++i) {
        std::snprintf(buf, sizeof buf, "%04x ", p[i]);
        s += buf;
    }
    return s;
}

struct Compared {
    std::size_t values = 0;
    std::size_t skipped_blocks = 0;
    std::size_t wrong_blocks = 0;
};

// Compares got with expected block by block, skipping out-of-contract blocks of x; reports the first few
// wrong blocks.
Compared compare(const Op& op, const std::string& what, const Bits& x, const Bits& expected, const Bits& got) {
    REQUIRE(got.size() == expected.size());
    REQUIRE(x.size() == expected.size());
    Compared c;
    for (std::size_t b = 0; b < x.size() / op.block; ++b) {
        const std::size_t at = b * op.block;
        if (out_of_contract(op, &x[at])) {
            ++c.skipped_blocks;
            continue;
        }
        c.values += op.block;
        bool same = true;
        for (std::uint32_t i = 0; i < op.block; ++i) {
            same = same && got[at + i] == expected[at + i];
        }
        if (!same) {
            if (c.wrong_blocks < 4) {
                MESSAGE(
                    std::string(op.name),
                    " ",
                    what,
                    " block ",
                    b,
                    "\n  x:        ",
                    hex_block(&x[at], op.block),
                    "\n  expected: ",
                    hex_block(&expected[at], op.block),
                    "\n  got:      ",
                    hex_block(&got[at], op.block));
            }
            ++c.wrong_blocks;
        }
    }
    return c;
}

// REF's rounding fixture: x and y of <variant>_<block>.safetensors, then of ..._extra.safetensors.
struct Pool {
    Bits x;
    Bits y;
};

Bits copy_bf16(const RefDump& d, const std::string& name) {
    const auto span = d.data<std::uint16_t>(name);
    return {span.begin(), span.end()};
}

const Pool& pool(const Op& op) {
    static Pool pools[3];
    const std::size_t i = &op == &fp8_op ? 0 : &op == &fp4_e8m0_op ? 1 : 2;
    if (pools[i].x.empty()) {
        const auto dir = ttiom::test::require_path("TTIOM_DATA_DIR") / "ref" / "rounding";
        for (const char* suffix : {"", "_extra"}) {
            const auto d =
                RefDump::open(dir / (std::string(op.name) + "_" + std::to_string(op.block) + suffix + ".safetensors"));
            const Bits x = copy_bf16(d, "x");
            const Bits y = copy_bf16(d, "y");
            pools[i].x.insert(pools[i].x.end(), x.begin(), x.end());
            pools[i].y.insert(pools[i].y.end(), y.begin(), y.end());
        }
    }
    return pools[i];
}

// x and expected y of the given shape from the pool, starting at the value offset (wrapping around).
std::pair<Bits, Bits> from_pool(const Op& op, const std::vector<std::uint32_t>& shape, std::size_t offset) {
    const Pool& p = pool(op);
    const std::size_t n = volume(shape);
    Bits x(n);
    Bits y(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = p.x[(offset + i) % p.x.size()];
        y[i] = p.y[(offset + i) % p.y.size()];
    }
    return {x, y};
}

Compared check_pool_shape(const Op& op, const std::vector<std::uint32_t>& shape, std::size_t offset) {
    const auto [x, y] = from_pool(op, shape, offset);
    const Bits got = round_on_device(op, x, shape);
    const std::string what = text(shape);
    const Compared c = compare(op, what, x, y, got);
    CHECK_MESSAGE(c.wrong_blocks == 0, std::string(op.name), " ", what, ": ", c.wrong_blocks, " wrong blocks");
    return c;
}

}  // namespace

TEST_CASE("the ops refuse tensors outside the contract") {
    const auto spec = bf16_spec({32, 64});
    const ttnn::Tensor in = ttnn::create_device_tensor(spec, &device());
    const ttnn::Tensor other_shape = ttnn::create_device_tensor(bf16_spec({32, 96}), &device());
    const ttnn::Tensor fp32 = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({32, 64}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{})),
        &device());
    const ttnn::Tensor odd_last_dim = ttnn::create_device_tensor(bf16_spec({32, 48}), &device());
    const ttnn::Tensor rank1 = ttnn::create_device_tensor(bf16_spec({64}), &device());
    const ttnn::Tensor row_major = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            ttnn::Shape({32, 64}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::BFLOAT16,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{})),
        &device());
    const ttnn::Tensor l1 = ttnn::create_device_tensor(
        bf16_spec(
            {32, 64},
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1}),
        &device());
    const ttnn::Tensor host = to_host_tensor(Bits(volume({32, 64})), spec);
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        CHECK_THROWS(run(*op, in, other_shape));
        CHECK_THROWS(run(*op, fp32, fp32));
        CHECK_THROWS(run(*op, odd_last_dim, odd_last_dim));
        CHECK_THROWS(run(*op, rank1, rank1));
        CHECK_THROWS(run(*op, row_major, row_major));
        CHECK_THROWS(run(*op, in, l1));
        CHECK_THROWS(run(*op, host, host));
    }
}

TEST_CASE("an empty tensor is left as it is") {
    const ttnn::Tensor empty = ttnn::create_device_tensor(bf16_spec({0, 64}), &device());
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        CHECK_NOTHROW(run(*op, empty, empty));
    }
}

TEST_CASE("fixture cases at [32, 512]") {
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        check_pool_shape(*op, {32, 512}, 0);
    }
}

TEST_CASE("in place gives the same bits as a separate output") {
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        const std::vector<std::uint32_t> shape{64, 512};
        const auto [x, y] = from_pool(*op, shape, 0);
        const auto spec = bf16_spec(shape);
        const ttnn::Tensor separate_in = to_device(x, spec);
        const ttnn::Tensor separate_out = ttnn::create_device_tensor(spec, &device());
        run(*op, separate_in, separate_out);
        const ttnn::Tensor in_place = to_device(x, spec);
        run(*op, in_place, in_place);
        const Bits separate = to_host(separate_out);
        CHECK(to_host(in_place) == separate);
        CHECK(compare(*op, "in place", x, y, separate).wrong_blocks == 0);
    }
}

TEST_CASE("repeated calls reuse the cached program, and L1 inputs work") {
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        const auto spec = bf16_spec({32, 1024});
        const ttnn::Tensor in = ttnn::create_device_tensor(spec, &device());
        const ttnn::Tensor out = ttnn::create_device_tensor(spec, &device());
        run(*op, in, out);
        const std::size_t entries = device().get_program_cache().num_entries();
        for (int i = 0; i < 3; ++i) {
            const ttnn::Tensor other = ttnn::create_device_tensor(spec, &device());  // new addresses
            run(*op, in, other);
        }
        CHECK(device().get_program_cache().num_entries() == entries);
    }
    const std::vector<std::uint32_t> shape{32, 512};
    const auto l1 = bf16_spec(
        shape, tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1});
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        const auto [x, y] = from_pool(*op, shape, 4096);
        const ttnn::Tensor in = to_device(x, l1);
        const ttnn::Tensor out = ttnn::create_device_tensor(l1, &device());
        run(*op, in, out);
        CHECK(compare(*op, "L1", x, y, to_host(out)).wrong_blocks == 0);
    }
}

namespace {

// The last dims of spec § Semantics, and each op's 4-D shape at R rows.
struct Sweep {
    const Op* op;
    std::vector<std::uint32_t> last_dims;
    std::vector<std::uint32_t> (*four_d)(std::uint32_t rows);
};

const Sweep sweeps[] = {
    {&fp8_op,
     {5120, 1280, 2304, 8192, 6144, 512},
     [](std::uint32_t r) { return std::vector<std::uint32_t>{1, 8, r, 4096}; }},
    {&fp4_e8m0_op, {128}, [](std::uint32_t r) { return std::vector<std::uint32_t>{1, r, 32, 128}; }},
    {&fp4_e4m3_op, {512}, [](std::uint32_t r) { return std::vector<std::uint32_t>{1, 1, r, 512}; }},
};

// The shapes a sweep runs: [R, d] for every last dim, and the 4-D shape, at 32 and 2048 rows.
std::vector<std::vector<std::uint32_t>> shapes(const Sweep& sweep) {
    std::vector<std::vector<std::uint32_t>> out;
    for (const std::uint32_t rows : {32U, 2048U}) {
        for (const std::uint32_t d : sweep.last_dims) {
            out.push_back({rows, d});
        }
        out.push_back(sweep.four_d(rows));
    }
    return out;
}

}  // namespace

TEST_CASE("random and edge cases at 32 and 2048 rows and every last dim, 16M values per op") {
    constexpr std::size_t enough = std::size_t{16} << 20;
    for (const Sweep& sweep : sweeps) {
        const Op& op = *sweep.op;
        CAPTURE(std::string(op.name));
        const auto shapes_run = shapes(sweep);
        std::size_t offset = 0;
        Compared total;
        const auto add = [&](const std::vector<std::uint32_t>& shape) {
            const Compared c = check_pool_shape(op, shape, offset);
            offset += volume(shape);
            total.values += c.values;
            total.skipped_blocks += c.skipped_blocks;
            total.wrong_blocks += c.wrong_blocks;
        };
        for (const auto& shape : shapes_run) {
            add(shape);
        }
        const auto largest = *std::max_element(
            shapes_run.begin(), shapes_run.end(), [](const auto& a, const auto& b) { return volume(a) < volume(b); });
        while (total.values < enough || offset < pool(op).x.size()) {
            add(largest);
        }
        MESSAGE(
            std::string(op.name),
            ": ",
            total.values,
            " values compared in ",
            offset / op.block,
            " blocks, ",
            total.skipped_blocks,
            " out-of-contract blocks skipped, ",
            total.wrong_blocks,
            " wrong");
        CHECK(total.values >= enough);
    }
}

TEST_CASE("the GPU golden rounding set") {
    const auto dir = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata" / "kernels" / "rounding";
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        const auto d = RefDump::open(dir / (std::string(op->name) + "_" + std::to_string(op->block) + ".safetensors"));
        const Bits x = copy_bf16(d, "x");
        const Bits y = copy_bf16(d, "y");
        const auto& shape = d.shape("x");
        REQUIRE(shape.size() == 2);
        const std::vector<std::uint32_t> dims{
            static_cast<std::uint32_t>(shape[0]), static_cast<std::uint32_t>(shape[1])};
        const Compared c = compare(*op, "golden set", x, y, round_on_device(*op, x, dims));
        MESSAGE(
            std::string(op->name),
            " golden set: ",
            c.values,
            " values compared, ",
            c.skipped_blocks,
            " out-of-contract blocks left out");
        CHECK(c.wrong_blocks == 0);
    }
}

namespace {

// e4m3fn byte -> value (NaN is not a code act_quant produces).
double e4m3(std::uint8_t b) {
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return (b & 0x80) != 0 ? -v : v;
}

std::uint16_t bf16_bits(float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); }

// The op of a call record's args, or nullptr.
const Op* op_of(const std::string& kernel, const nlohmann::json& args) {
    const int block = args.value("block_size", 0);
    const std::string scale_dtype = args.value("scale_dtype", "");
    if (kernel == "act_quant" && block == 32 && args.value("scale_fmt", "") == "ue8m0" &&
        scale_dtype == "torch.float8_e8m0fnu") {
        return &fp8_op;
    }
    if (kernel == "fp4_act_quant" && block == 32 && scale_dtype == "torch.float8_e8m0fnu") {
        return &fp4_e8m0_op;
    }
    if (kernel == "fp4_act_quant" && block == 16 && scale_dtype == "torch.float8_e4m3fn") {
        return &fp4_e4m3_op;
    }
    return nullptr;
}

// The call site of a record: the op, the module with numbers replaced by N, the last dim and, for the
// indexer's FP4 rounding, q (32 heads) or k.
std::string site_of(const Op& op, const std::string& module, const std::vector<std::int64_t>& shape) {
    std::string m;
    for (const char ch : module) {
        if (ch >= '0' && ch <= '9') {
            if (m.empty() || m.back() != 'N') {
                m += 'N';
            }
        } else {
            m += ch;
        }
    }
    std::string site = std::string(op.name) + " " + m + " " + std::to_string(shape.back());
    if (!op.fp8 && op.block == 32) {
        site += shape.size() >= 2 && shape[shape.size() - 2] == 32 ? " q" : " k";
    }
    return site;
}

// The call sites of spec § Semantics, as site_of names them.
const char* const required_sites[] = {
    "fp8_e8m0 layers.N.attn.wq_a 5120",
    "fp8_e8m0 layers.N.attn.wkv 5120",
    "fp8_e8m0 layers.N.attn.wq_b 1280",
    "fp8_e8m0 layers.N.attn.wo_b 8192",
    "fp8_e8m0 layers.N.attn.indexer.wq_b 1280",
    "fp8_e8m0 layers.N.ffn.shared_experts.wN 5120",
    "fp8_e8m0 layers.N.ffn.shared_experts.wN 2304",
    "fp8_e8m0 layers.N.ffn.experts.N.wN 5120",
    "fp8_e8m0 layers.N.ffn.experts.N.wN 2304",
    "fp8_e8m0 layers.N.attn 512",   // window KV
    "fp8_e8m0 layers.N.attn 4096",  // attention output, 8 groups
    "fp8_e8m0 layers.N.engram.wkv 6144",
    "fp4_e8m0 layers.N.attn.indexer 128 q",
    "fp4_e8m0 layers.N.attn.indexer 128 k",
    "fp4_e4m3 layers.N.attn 512",  // compressed KV latent
};

// The padding and looping paths a shape reaches: rank; rows (dim -2) as 1, fewer than a tile, whole tiles or
// more than a tile with a partial one; and whether leading dims add more rows.
std::string tile_class(const std::vector<std::int64_t>& shape) {
    const std::int64_t rows = shape.size() >= 2 ? shape[shape.size() - 2] : 1;
    std::int64_t lead = 1;
    for (std::size_t i = 0; i + 2 < shape.size(); ++i) {
        lead *= shape[i];
    }
    const char* r = rows == 1 ? "1" : rows < 32 ? "<32" : rows % 32 == 0 ? "32k" : ">32";
    return "rank " + std::to_string(shape.size()) + " rows " + r + (lead > 1 ? " lead" : "");
}

// Which call records run: every one, or the first (in path order) of each phase, site, in-place and tile class.
enum class Records : std::uint8_t { every, sample };

void check_call_records(const std::string& set, Records which) {
    const auto root = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata" / "model" / "real" / set / "calls";
    REQUIRE(std::filesystem::is_directory(root));
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::recursive_directory_iterator(root)) {
        const std::string name = e.path().filename().string();
        if (e.is_regular_file() && name.ends_with("act_quant.safetensors")) {
            files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::map<std::string, std::size_t> sites;  // "<phase> <site>" -> records run
    std::set<std::string> groups;
    std::size_t records = 0;
    std::size_t values = 0;
    std::size_t skipped = 0;
    std::size_t wrong = 0;
    // The sample is picked from every record's metadata and x shape, so every header is read. 16 threads: on a
    // disk busy with other jobs' reads each cold open waits ~20 ms, whatever its size, so the waits overlap.
    auto dumps = RefDump::open_all(files, 16);
    for (std::size_t f = 0; f < files.size(); ++f) {
        const std::filesystem::path& path = files[f];
        const RefDump d = std::move(dumps[f]);  // unmapped after its record, so a run over every record stays small
        const std::string kernel = d.metadata("kernel");
        const auto args = nlohmann::json::parse(d.metadata("args"));
        const Op* op = op_of(kernel, args);
        REQUIRE_MESSAGE(op != nullptr, path.string(), ": unknown kernel ", kernel, " with args ", args.dump());
        const bool in_place = args.value("inplace", false);
        const std::string x_name = in_place ? "before.x" : "x";
        const auto& shape = d.shape(x_name);
        const std::string phase = path.string().find("/prefill/") != std::string::npos ? "prefill" : "decode";
        const std::string site = phase + " " + site_of(*op, d.metadata("module"), shape);
        if (which == Records::sample &&
            !groups.insert(site + (in_place ? " in place " : " ") + tile_class(shape)).second) {
            continue;
        }
        const Bits x = copy_bf16(d, x_name);
        Bits expected;
        if (in_place) {
            expected = copy_bf16(d, "after.x");
        } else {
            REQUIRE(op->fp8);
            const auto codes = d.data<std::uint8_t>("out.0");
            const auto scales = d.data<std::uint8_t>("out.1");
            REQUIRE(codes.size() == x.size());
            REQUIRE(scales.size() * op->block == x.size());
            expected.resize(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) {
                const double v = std::ldexp(e4m3(codes[i]), static_cast<int>(scales[i / op->block]) - 127);
                expected[i] = bf16_bits(static_cast<float>(v));  // exact, or Inf as in kernel.py
            }
        }
        std::vector<std::uint32_t> dims(shape.begin(), shape.end());
        const Compared c = compare(*op, path.string(), x, expected, round_on_device(*op, x, dims));
        CHECK_MESSAGE(c.wrong_blocks == 0, path.string());
        ++records;
        values += c.values;
        skipped += c.skipped_blocks;
        wrong += c.wrong_blocks;
        ++sites[site];
    }
    for (const auto& [site, n] : sites) {
        MESSAGE(set, " ", site, ": ", n, " records");
    }
    MESSAGE(
        set,
        ": ",
        records,
        " of ",
        files.size(),
        " records, ",
        values,
        " values compared, ",
        skipped,
        " out-of-contract blocks left out, ",
        wrong,
        " wrong blocks");
    for (const char* phase : {"prefill", "decode"}) {
        for (const char* site : required_sites) {
            CHECK_MESSAGE(
                sites.contains(std::string(phase) + " " + site),
                set,
                ": no ",
                std::string(phase),
                " record of ",
                std::string(site));
        }
    }
}

}  // namespace

// A sample: s2's ~3150 records are mostly routed experts, each a ~3 ms round trip; rounding_long runs them all.
// ~0.5 s warm, ~1.1 s cold, ~9 s cold on a disk saturated by other readers: it reads every header to pick the
// sample (002-ENGINE/ROUNDING-DEVICE-ONE-OFF-62S).
TEST_CASE("golden call records s2") { check_call_records("s2", Records::sample); }

TEST_CASE("golden call records s2 all") { check_call_records("s2", Records::every); }

TEST_CASE("golden call records cs1") { check_call_records("cs1", Records::every); }

TEST_CASE("one trace holds the three ops and replays with new inputs") {
    ttnn::MeshDevice* mesh = &device();
    const std::vector<std::uint32_t> shape{32, 1024};
    const auto spec = bf16_spec(shape);
    std::vector<ttnn::Tensor> ins;
    std::vector<ttnn::Tensor> outs;
    for (const Op* op : ops) {
        ins.push_back(to_device(from_pool(*op, shape, 0).first, spec));
        outs.push_back(ttnn::create_device_tensor(spec, mesh));
    }
    const auto all_ops = [&] {
        for (std::size_t i = 0; i < 3; ++i) {
            run(*ops[i], ins[i], outs[i]);
        }
    };
    all_ops();  // compiled before the capture
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    all_ops();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (std::size_t replay = 1; replay <= 3; ++replay) {
        std::vector<std::pair<Bits, Bits>> cases;
        for (std::size_t i = 0; i < 3; ++i) {
            cases.push_back(from_pool(*ops[i], shape, replay * 3 * volume(shape)));
            ttnn::copy_to_device(to_host_tensor(cases[i].first, spec), ins[i], ttnn::QueueId(0));
        }
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        for (std::size_t i = 0; i < 3; ++i) {
            CAPTURE(std::string(ops[i]->name));
            CAPTURE(replay);
            CHECK(compare(*ops[i], "trace", cases[i].first, cases[i].second, to_host(outs[i])).wrong_blocks == 0);
        }
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("calls allocate no device memory") {
    using tt::tt_metal::BufferType;
    const auto spec = bf16_spec({2048, 512});
    const ttnn::Tensor in = ttnn::create_device_tensor(spec, &device());
    const ttnn::Tensor out = ttnn::create_device_tensor(spec, &device());
    for (const Op* op : ops) {
        CAPTURE(std::string(op->name));
        for (int i = 0; i < 3; ++i) {
            run(*op, in, out);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto& allocator = device().allocator();
        const std::size_t dram = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
        const std::size_t l1 = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
        for (int i = 0; i < 100; ++i) {
            run(*op, in, out);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram);
        CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1);
    }
}

TEST_CASE("time per call") {
    for (const Sweep& sweep : sweeps) {
        const Op& op = *sweep.op;
        for (const auto& shape : shapes(sweep)) {
            const auto spec = bf16_spec(shape);
            const ttnn::Tensor in = ttnn::create_device_tensor(spec, &device());
            const ttnn::Tensor out = ttnn::create_device_tensor(spec, &device());
            for (int i = 0; i < 10; ++i) {
                run(op, in, out);
            }
            tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) {
                run(op, in, out);
            }
            tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
            const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
            MESSAGE(std::string(op.name), " ", text(shape), ": ", took.count() / 100, " us per call");
        }
    }
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): each variant's program is built and its kernels JIT-compiled,
// in place and into a separate output. Excluded from rounding_device; a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    const auto spec = bf16_spec({32, 512});
    const ttnn::Tensor in = ttnn::create_device_tensor(spec, &device());
    const ttnn::Tensor out = ttnn::create_device_tensor(spec, &device());
    for (const Op* op : ops) {
        run(*op, in, in);
        run(*op, in, out);
    }
}
