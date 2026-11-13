// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/device/config/matmul_program_config_types.hpp>
#include <ttnn/tensor/tensor.hpp>

// DRAM-sharded dense weight matmuls (docs/architecture.md § 4.2): the weights of the table below are width-sharded
// over the DRAM banks at load (the grouped wo_a height-sharded, one group per bank), N padded with zero tiles at its
// end to a multiple of banks × readers (× chunks). At R = 32 a call reshards x to L1, runs tt-metal's DRAM-sharded
// program and copies the L1 output back into an interleaved DRAM tensor. At R > 32 (a prefill chunk) a call copies
// the weight to an interleaved DRAM transient and runs today's ttnn::linear / ttnn::matmul on it: ttnn's own program
// config refuses a sharded in1 for some weights and chunk sizes (opbench prefill-direct at 2,048 rows; moe_repro's
// 256-row chunk), and the copy costs ≈ 1.8 ms per layer per chunk. Bank counts and core grids come from the
// device; nothing assumes 8 banks.
namespace ttiom::dense::ds {

// One resharded weight, by its name without "layers.L.".
struct Entry {
    std::string_view name;
    std::uint32_t readers;  // DRAM-sharded readers per bank; 0: the batched program, one group per bank
    std::uint32_t chunks;   // N cut into this many tensors (the head, Engram's wkv), else 1
    ttnn::DataType out;     // the matmul's output (sizes its circular buffers)
    bool pads;              // its stage reads a padded output (the router, the head, weights_proj); no other may pad
};

const Entry* entry(std::string_view name);  // nullptr: the weight stays interleaved

// What a plan depends on: the DRAM bank count and the compute cores in0 may use.
struct Device {
    std::uint32_t banks;
    std::uint32_t cores;
};
Device device_facts(ttnn::MeshDevice&);

// The L1 the DRAM-sharded programs' circular buffers may take on a worker core. Calibrated on opbench's measured
// configs (docs/PERF.md § Op microbenchmarks): every one that ran fits (≤ 1.14 MB: wo_b at 1 reader, the head's
// chunks at 2), every one refused for its circular buffers does not (≥ 1.58 MB: wq_b at 1 reader, the head's chunks
// at 1, the head unchunked, batched wo_a at in0_block_w 8).
inline constexpr std::uint64_t kCbBudget = std::uint64_t{1280} << 10;

// A width-sharded weight [K, N] (bf16 in, `out` dtype out, fp32 accumulation): all counts in tiles.
struct Plan {
    std::uint32_t k_tiles;
    std::uint32_t n_tiles;      // the weight's N
    std::uint32_t chunks;       // tensors the padded N is cut into
    std::uint32_t chunk_tiles;  // one chunk's N: N padded to chunks × banks × readers, ÷ chunks
    std::uint32_t shard_tiles;  // a chunk's width in each DRAM bank
    std::uint32_t in0_cores;    // x's L1 width shards
    std::uint32_t per_core_n;   // chunk_tiles / in0_cores, the program config's per_core_N
    std::uint32_t in0_block_w;
    std::uint32_t readers;
    std::uint64_t cb_bytes;  // the program's circular buffers on one worker core
};

// The grouped weight [G, K, N], one group (or G / banks) per bank.
struct BatchedPlan {
    std::uint32_t groups_per_bank;
    std::uint32_t k_tiles, n_tiles;
    std::uint32_t in0_block_w;
    std::uint64_t cb_bytes;
};

// in0 cores: the first of {8, 16, 10, 4, 5, 2, 20, 40} dividing K's tiles and a chunk's, at most the device's cores;
// in0_block_w: the largest divisor of K tiles / in0 cores that is ≤ max(1, that / 4). std::invalid_argument when
// no core count fits, a dimension is not whole tiles, or the circular buffers exceed kCbBudget.
Plan plan(
    std::uint32_t K, std::uint32_t N, std::uint32_t readers, std::uint32_t chunks, const Device&, ttnn::DataType out);
// A table entry's weight [K, N]: plan() at the entry's readers and chunks, and std::invalid_argument naming the weight
// and the bank count when an entry that may not pad would (its stage's output is sized from the model's N).
Plan plan(const Entry&, std::uint32_t K, std::uint32_t N, const Device&);
// in0_block_w 4. std::invalid_argument when G is not a multiple of the banks or the buffers exceed kCbBudget.
BatchedPlan plan_batched(std::uint32_t G, std::uint32_t K, std::uint32_t N, const Device&);

// Host: of a TILE tensor's pages (rows × cols tile pages, row-major, `page` bytes each), tile columns
// [first, first + count) of every tile row, in order; columns past `cols` are zero pages.
std::vector<std::byte> column_pages(
    std::span<const std::byte> pages,
    std::size_t page,
    std::uint32_t rows,
    std::uint32_t cols,
    std::uint32_t first,
    std::uint32_t count);

// The DRAM memory configs the weights are loaded in: a chunk [K, chunk_tiles·32] width-sharded; [G, K, N]
// height-sharded over the banks.
tt::tt_metal::MemoryConfig weight_memory_config(const Plan&, ttnn::MeshDevice&);
tt::tt_metal::MemoryConfig batched_weight_memory_config(const BatchedPlan&, ttnn::MeshDevice&);

// x [1,1,R,K] bf16 TILE interleaved · one chunk of a width-sharded weight into a preallocated interleaved TILE
// `out` [1,1,R,chunk_tiles·32]. The same ops at every call.
class Linear {
public:
    Linear(ttnn::MeshDevice&, const Plan&, std::uint32_t rows, tt::tt_metal::MathFidelity, ttnn::DataType out);
    // Weights loaded by Weights for `name` (one tensor; its shape gives K and the padded N); `out` defaults to the
    // entry's.
    static Linear of(
        ttnn::MeshDevice&,
        std::string_view name,
        const ttnn::Tensor& weight,
        std::uint32_t rows,
        tt::tt_metal::MathFidelity,
        std::optional<ttnn::DataType> out = std::nullopt);

    void run(const ttnn::Tensor& x, const ttnn::Tensor& weight, const ttnn::Tensor& out) const;
    // x resharded once, then one matmul per weight (a weight's chunks, or weights of one plan) into outs[c];
    // std::invalid_argument when the counts differ.
    void run(const ttnn::Tensor& x, std::span<const ttnn::Tensor> weights, std::span<const ttnn::Tensor> outs) const;

    const Plan& plan() const { return plan_; }

private:
    Plan plan_;
    std::uint32_t rows_;
    ttnn::DataType out_;
    ttnn::ComputeKernelConfig compute_;
    tt::tt_metal::MemoryConfig x_mc_;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc_;
};

// a [1,G,R,K] bf16 TILE interleaved · w [1,G,K,N] interleaved into a preallocated [1,G,R,N] `out`: today's
// ttnn::matmul, the grouped wo_a's call wherever its weight is not height-sharded or R > 32.
void batched_matmul(
    const ttnn::Tensor& a, const ttnn::Tensor& w, const ttnn::ComputeKernelConfig&, const ttnn::Tensor& out);

// a [1,G,R,K] bf16 TILE interleaved · w [G,K,N] (viewed [1,G,K,N]) into a preallocated interleaved [1,G,R,N] `out`,
// LoFi class (bf16 out): height-sharded over the banks, the batched DRAM-sharded program at R = 32; interleaved
// (its groups do not divide over the banks), batched_matmul.
class BatchedLinear {
public:
    BatchedLinear(ttnn::MeshDevice&, const BatchedPlan&, std::uint32_t rows, tt::tt_metal::MathFidelity);
    // The weight's memory config picks the program.
    static BatchedLinear of(
        ttnn::MeshDevice&,
        std::string_view name,
        const ttnn::Tensor& weight,
        std::uint32_t rows,
        tt::tt_metal::MathFidelity);

    void run(const ttnn::Tensor& a, const ttnn::Tensor& weight, const ttnn::Tensor& out) const;

private:
    explicit BatchedLinear(tt::tt_metal::MathFidelity);  // interleaved

    bool sharded_ = false;
    std::uint32_t rows_ = 0;
    ttnn::ComputeKernelConfig compute_;
    tt::tt_metal::MemoryConfig in0_mc_, out_mc_;
    ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig pc_{};
};

}  // namespace ttiom::dense::ds
