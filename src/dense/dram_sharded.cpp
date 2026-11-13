// SPDX-License-Identifier: Apache-2.0

#include "dense/dram_sharded.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/stages/compute_config.hpp"

namespace ttiom::dense::ds {

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;

constexpr std::uint32_t kTile = 32;
constexpr std::uint64_t kBf16Tile = 2048, kFp32Tile = 4096;
constexpr ttnn::DataType kBf16 = ttnn::DataType::BFLOAT16, kFp32 = ttnn::DataType::FLOAT32;

// Readers per bank from opbench (docs/PERF.md § Op microbenchmarks): 2 where 1 overflows a circular buffer (wq_b,
// the head) or 2 is faster. `pads`: the router's scores, the head's logits and the indexer's weights (N 1 → 16 tiles)
// are page views of a padded output; every other stage writes into a buffer of the model's N. The compressor's wkv is
// fp32 for its ratio-2 calls; its ratio-1 call asks Linear::of for bf16. Engram's wkv in 2 chunks (1 overflows the
// circular buffers, 4 is slower), uploaded by its hook (Context::upload_sharded), not by Weights.
constexpr std::array kTable{
    Entry{.name = "attn.wq_a.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "attn.wkv.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "attn.wq_b.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "attn.wo_b.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "attn.wo_a.weight", .readers = 0, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "ffn.gate.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = true},
    Entry{.name = "ffn.shared_experts.w1.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "ffn.shared_experts.w3.weight", .readers = 1, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "ffn.shared_experts.w2.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = false},
    Entry{.name = "head.weight", .readers = 2, .chunks = 8, .out = kFp32, .pads = true},
    Entry{.name = "attn.compressor.wkv.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
    Entry{.name = "attn.compressor.wgate.weight", .readers = 2, .chunks = 1, .out = kFp32, .pads = false},
    Entry{.name = "attn.indexer.weights_proj.weight", .readers = 2, .chunks = 1, .out = kBf16, .pads = true},
    Entry{.name = "engram.wkv.weight", .readers = 2, .chunks = 2, .out = kBf16, .pads = false},
};

std::uint64_t tile_bytes(ttnn::DataType t) {
    switch (t) {
        case ttnn::DataType::BFLOAT16: return kBf16Tile;
        case ttnn::DataType::FLOAT32: return kFp32Tile;
        default: throw std::invalid_argument("ds: only bf16 and fp32 outputs are planned");
    }
}

std::uint32_t largest_divisor_le(std::uint32_t n, std::uint32_t cap) {
    for (std::uint32_t d = std::max<std::uint32_t>(1, std::min(n, cap)); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

std::uint32_t whole_tiles(std::uint32_t n, const char* what) {
    if (n == 0 || n % kTile != 0) {
        throw std::invalid_argument(std::string("ds: ") + what + " " + std::to_string(n) + " is not whole tiles");
    }
    return n / kTile;
}

// The circular buffers of the DRAM-sharded factories ($TT_METAL_SRC/ttnn/cpp/ttnn/operations/matmul/device/factory/
// matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp, sizes before the DataflowBufferSpecs): in0 double-
// buffered, in1 triple-buffered, the output block, and the fp32 partials (fp32_dest_acc, packer_l1_acc) unless the
// output is fp32 itself.
std::uint64_t cb_bytes(std::uint32_t in0_block_w, std::uint32_t per_worker_n, std::uint64_t out_tile) {
    const std::uint64_t in0 = 2ULL * in0_block_w * kBf16Tile;
    const std::uint64_t in1 = 3ULL * in0_block_w * per_worker_n * kBf16Tile;
    const std::uint64_t out = per_worker_n * out_tile;
    const std::uint64_t interm = out_tile == kFp32Tile ? 0 : per_worker_n * kFp32Tile;
    return in0 + in1 + out + interm;
}

void check_budget(std::uint64_t bytes, const std::string& what) {
    if (bytes > kCbBudget) {
        throw std::invalid_argument(
            "ds: " + what + ": circular buffers of " + std::to_string(bytes) + " B exceed the " +
            std::to_string(kCbBudget) + " B budget");
    }
}

CoreRangeSet dram_grid(ttnn::MeshDevice& dev) {
    const CoreCoord dg = dev.dram_grid_size();
    return CoreRangeSet(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
}

// The batched program's in0 cores: each bank's optimal worker, in bank order.
CoreRangeSet bank_workers(ttnn::MeshDevice& dev) {
    const auto workers = dev.get_optimal_dram_bank_to_logical_worker_assignment(
        tt::tt_metal::NOC::NOC_0, tt::tt_metal::distributed::MeshCoordinate(0, 0));
    std::vector<CoreRange> ranges;
    ranges.reserve(workers.size());
    for (std::uint32_t bank = 0; bank < workers.size(); ++bank) {
        const CoreCoord c = workers.at(bank);
        ranges.emplace_back(c, c);
    }
    return CoreRangeSet(ranges);
}

ttnn::Tensor linear(
    const ttnn::Tensor& x,
    const ttnn::Tensor& w,
    ttnn::DataType out_dtype,
    const ttnn::ComputeKernelConfig& cfg,
    const ttnn::Tensor& out) {
    return ttnn::linear(
        x,
        w,
        std::nullopt,
        false,
        false,
        std::nullopt,
        out_dtype,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        out);
}

}  // namespace

const Entry* entry(std::string_view name) {
    const auto it = std::find_if(kTable.begin(), kTable.end(), [&](const Entry& e) { return e.name == name; });
    return it == kTable.end() ? nullptr : &*it;
}

Device device_facts(ttnn::MeshDevice& dev) {
    const CoreCoord dg = dev.dram_grid_size(), g = dev.compute_with_storage_grid_size();
    return {.banks = static_cast<std::uint32_t>(dg.x * dg.y), .cores = static_cast<std::uint32_t>(g.x * g.y)};
}

Plan plan(
    std::uint32_t K,
    std::uint32_t N,
    std::uint32_t readers,
    std::uint32_t chunks,
    const Device& d,
    ttnn::DataType out) {
    const std::string what = "[" + std::to_string(K) + ", " + std::to_string(N) + "] at " + std::to_string(readers) +
                             " readers, " + std::to_string(chunks) + " chunks";
    if (readers == 0 || chunks == 0 || d.banks == 0) {
        throw std::invalid_argument("ds: " + what + ": no readers, chunks or banks");
    }
    Plan p{};
    p.k_tiles = whole_tiles(K, "K");
    p.n_tiles = whole_tiles(N, "N");
    p.chunks = chunks;
    p.readers = readers;
    const std::uint32_t unit = d.banks * readers;
    const std::uint32_t chunk = (p.n_tiles + chunks - 1) / chunks;
    p.chunk_tiles = (chunk + unit - 1) / unit * unit;
    p.shard_tiles = p.chunk_tiles / d.banks;
    for (const std::uint32_t c : {8U, 16U, 10U, 4U, 5U, 2U, 20U, 40U}) {
        if (c <= d.cores && p.k_tiles % c == 0 && p.chunk_tiles % c == 0) {
            p.in0_cores = c;
            break;
        }
    }
    if (p.in0_cores == 0) {
        throw std::invalid_argument("ds: " + what + ": no in0 core count divides K's and a chunk's tiles");
    }
    p.per_core_n = p.chunk_tiles / p.in0_cores;
    const std::uint32_t shard_w = p.k_tiles / p.in0_cores;
    p.in0_block_w = largest_divisor_le(shard_w, std::max<std::uint32_t>(1, shard_w / 4));
    p.cb_bytes = cb_bytes(p.in0_block_w, p.chunk_tiles / unit, tile_bytes(out));
    check_budget(p.cb_bytes, what);
    return p;
}

Plan plan(const Entry& e, std::uint32_t K, std::uint32_t N, const Device& d) {
    const Plan p = plan(K, N, e.readers, e.chunks, d, e.out);
    if (!e.pads && p.chunk_tiles * p.chunks != p.n_tiles) {
        throw std::invalid_argument(
            "ds: " + std::string(e.name) + " [" + std::to_string(K) + ", " + std::to_string(N) + "] would pad to " +
            std::to_string(p.chunk_tiles * p.chunks * kTile) + " columns over " + std::to_string(d.banks) +
            " banks at " + std::to_string(e.readers) + " readers; only a padding entry may (dense/dram_sharded.cpp)");
    }
    return p;
}

BatchedPlan plan_batched(std::uint32_t G, std::uint32_t K, std::uint32_t N, const Device& d) {
    const std::string what = "[" + std::to_string(G) + ", " + std::to_string(K) + ", " + std::to_string(N) + "]";
    if (d.banks == 0 || G == 0 || G % d.banks != 0) {
        throw std::invalid_argument(
            "ds: " + what + ": groups not a multiple of the " + std::to_string(d.banks) + " banks");
    }
    BatchedPlan p{
        .groups_per_bank = G / d.banks,
        .k_tiles = whole_tiles(K, "K"),
        .n_tiles = whole_tiles(N, "N"),
        .in0_block_w = 4,
        .cb_bytes = 0};
    if (p.k_tiles % p.in0_block_w != 0) {
        throw std::invalid_argument("ds: " + what + ": K tiles not a multiple of in0_block_w 4");
    }
    p.cb_bytes = cb_bytes(p.in0_block_w, p.n_tiles, kBf16Tile);
    check_budget(p.cb_bytes, what);
    return p;
}

std::vector<std::byte> column_pages(
    std::span<const std::byte> pages,
    std::size_t page,
    std::uint32_t rows,
    std::uint32_t cols,
    std::uint32_t first,
    std::uint32_t count) {
    if (pages.size() != std::size_t{rows} * cols * page) {
        throw std::invalid_argument(
            "column_pages: " + std::to_string(pages.size()) + " B is not " + std::to_string(rows) + " × " +
            std::to_string(cols) + " pages");
    }
    std::vector<std::byte> out(std::size_t{rows} * count * page);  // zeros
    const std::uint32_t copied = first >= cols ? 0 : std::min(count, cols - first);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::memcpy(
            out.data() + (std::size_t{r} * count * page),
            pages.data() + ((std::size_t{r} * cols + first) * page),
            std::size_t{copied} * page);
    }
    return out;
}

MemoryConfig weight_memory_config(const Plan& p, ttnn::MeshDevice& dev) {
    return MemoryConfig(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid(dev), {p.k_tiles * kTile, p.shard_tiles * kTile}, ShardOrientation::ROW_MAJOR));
}

MemoryConfig batched_weight_memory_config(const BatchedPlan& p, ttnn::MeshDevice& dev) {
    return MemoryConfig(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::DRAM,
        ShardSpec(
            dram_grid(dev), {p.groups_per_bank * p.k_tiles * kTile, p.n_tiles * kTile}, ShardOrientation::ROW_MAJOR));
}

Linear::Linear(
    ttnn::MeshDevice& dev, const Plan& p, std::uint32_t rows, tt::tt_metal::MathFidelity fidelity, ttnn::DataType out) :
    plan_(p),
    rows_(rows),
    out_(out),
    compute_(matmul_config(fidelity)),
    x_mc_(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(
            tt::tt_metal::num_cores_to_corerangeset(p.in0_cores, dev.compute_with_storage_grid_size(), true),
            {kTile, p.k_tiles / p.in0_cores * kTile},
            ShardOrientation::ROW_MAJOR)),
    pc_{.in0_block_w = p.in0_block_w,
        .per_core_M = 1,
        .per_core_N = p.per_core_n,
        .fused_activation = std::nullopt,
        .num_workers_per_dram_bank = p.readers,
        .use_multicore_pipeline = p.readers > 1} {}

Linear Linear::of(
    ttnn::MeshDevice& dev,
    std::string_view name,
    const ttnn::Tensor& weight,
    std::uint32_t rows,
    tt::tt_metal::MathFidelity fidelity,
    std::optional<ttnn::DataType> out) {
    const Entry* e = entry(name);
    if (e == nullptr || e->readers == 0) {
        throw std::invalid_argument("ds::Linear: " + std::string(name) + " is not a width-sharded entry");
    }
    const auto& s = weight.logical_shape();
    // A chunk's tensor holds chunk_tiles of N; the plan of one chunk is the plan of the padded whole.
    const ttnn::DataType dt = out.value_or(e->out);
    const Plan p = ds::plan(s[-2], s[-1], e->readers, 1, device_facts(dev), dt);
    return {dev, p, rows, fidelity, dt};
}

void Linear::run(const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& out) const {
    run(x, std::span(&weight, 1), std::span(&out, 1));
}

void Linear::run(
    const ttnn::Tensor& x, std::span<const ttnn::Tensor> weights, std::span<const ttnn::Tensor> outs) const {
    if (outs.size() != weights.size()) {
        throw std::invalid_argument(
            "ds::Linear: " + std::to_string(weights.size()) + " weights, " + std::to_string(outs.size()) + " outputs");
    }
    if (rows_ != kTile) {
        for (std::size_t c = 0; c < weights.size(); ++c) {
            linear(x, ttnn::to_memory_config(weights[c], MemoryConfig{}), out_, compute_, outs[c]);
        }
        return;
    }
    const ttnn::Tensor xs = ttnn::to_memory_config(x, x_mc_);
    const MemoryConfig o_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);
    for (std::size_t c = 0; c < weights.size(); ++c) {
        const ttnn::Tensor o = ttnn::matmul(xs, weights[c], false, false, o_mc, out_, pc_, std::nullopt, compute_);
        ttnn::to_memory_config(o, MemoryConfig{}, std::nullopt, outs[c]);
    }
}

void batched_matmul(
    const ttnn::Tensor& a, const ttnn::Tensor& w, const ttnn::ComputeKernelConfig& cfg, const ttnn::Tensor& out) {
    ttnn::matmul(
        a,
        w,
        false,
        false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        cfg,
        std::nullopt,
        std::nullopt,
        out);
}

BatchedLinear::BatchedLinear(
    ttnn::MeshDevice& dev, const BatchedPlan& p, std::uint32_t rows, tt::tt_metal::MathFidelity f) :
    sharded_(true),
    rows_(rows),
    compute_(matmul_config(f)),
    in0_mc_(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(bank_workers(dev), {p.groups_per_bank * kTile, p.k_tiles * kTile}, ShardOrientation::ROW_MAJOR)),
    out_mc_(
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        ShardSpec(bank_workers(dev), {p.groups_per_bank * kTile, p.n_tiles * kTile}, ShardOrientation::ROW_MAJOR)),
    pc_{.in0_block_w = p.in0_block_w, .per_core_M = 1, .per_core_N = p.n_tiles, .fused_activation = std::nullopt} {}

BatchedLinear::BatchedLinear(tt::tt_metal::MathFidelity f) : compute_(matmul_config(f)) {}

BatchedLinear BatchedLinear::of(
    ttnn::MeshDevice& dev,
    std::string_view name,
    const ttnn::Tensor& weight,
    std::uint32_t rows,
    tt::tt_metal::MathFidelity f) {
    const Entry* e = entry(name);
    if (e == nullptr || e->readers != 0) {
        throw std::invalid_argument("ds::BatchedLinear: " + std::string(name) + " is not a batched entry");
    }
    if (!weight.memory_config().is_sharded()) {
        return BatchedLinear(f);
    }
    const auto& s = weight.logical_shape();
    return {dev, plan_batched(s[-3], s[-2], s[-1], device_facts(dev)), rows, f};
}

void BatchedLinear::run(const ttnn::Tensor& a, const ttnn::Tensor& weight, const ttnn::Tensor& out) const {
    if (!sharded_) {
        batched_matmul(a, weight, compute_, out);
        return;
    }
    if (rows_ != kTile) {
        batched_matmul(a, ttnn::to_memory_config(weight, MemoryConfig{}), compute_, out);
        return;
    }
    const ttnn::Tensor as = ttnn::to_memory_config(a, in0_mc_);
    const ttnn::Tensor o = ttnn::matmul(as, weight, false, false, out_mc_, std::nullopt, pc_, std::nullopt, compute_);
    ttnn::to_memory_config(o, MemoryConfig{}, std::nullopt, out);
}

}  // namespace ttiom::dense::ds
