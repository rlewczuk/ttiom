// SPDX-License-Identifier: Apache-2.0

// opbench (docs/PERF.md § Op microbenchmarks): times alternative configurations of one TTNN or ttiom op at the decode
// segments' shapes (R = 32). Each bench runs eagerly twice (compile, validate), then `reps` calls are captured in one
// trace and replayed 6 times; the first replay is dropped and the median and best of the rest, ÷ reps, are printed.
// The host clock spans execute_trace + Finish, so a call's time includes the in-trace dispatch gap, as an op's share
// of a segment does, and no device profiler is needed.
//   opbench [--list] [--reps N] [glob ...]     (globs: fnmatch on the bench names; none: all)
// A bench is one table entry {name, reps, weight bytes, make}; make builds its tensors on the device and returns the
// Case to time, so --list never opens the device. A family of variants is one add_<family>() function, listed in
// benches().

#include <fnmatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor/mesh_tensor.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/operations/trace.hpp>

#include "dense/hc.hpp"
#include "dense/stages/compute_config.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/ops/rounding.hpp"
#include "ttiom/ops/sinkhorn.hpp"

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MathFidelity;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::TensorMemoryLayout;
using ttiom::dense::matmul_config;
using ttnn::Tensor;
namespace mm = ttnn::operations::matmul;
namespace hc = ttiom::dense::hc;

constexpr std::uint32_t R = 32;  // decode rows

// What one bench times: `run` is one call of the variant; `check`, if set, is the relative L2 of the variant's output
// against today's, both computed eagerly on the same inputs.
struct Case {
    std::function<void()> run;
    std::function<double()> check;
};

struct Bench {
    std::string name;  // <family>/<variant>
    int reps;          // calls per trace
    double bytes;      // the model weight's bytes the call reads (GB/s), 0: none printed
    std::function<Case(ttnn::MeshDevice&)> make;
};

using Table = std::vector<Bench>;

// ---- tensors -------------------------------------------------------------------------------------------------------

ttnn::Shape shape(std::vector<std::uint32_t> d) {
    while (d.size() < 4) {
        d.insert(d.begin(), 1);
    }
    return ttnn::Shape(ttsl::SmallVector<std::uint32_t>(d.begin(), d.end()));
}

std::vector<float> normal(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<float> v(n);
    std::mt19937 g(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) {
        x = dist(g);
    }
    return v;
}

// Host values as an fp32 TILE DRAM tensor, then typecast (exact for values `dt` represents) and laid out.
Tensor upload(
    ttnn::MeshDevice& dev,
    std::vector<float> v,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE) {
    const tt::tt_metal::TensorSpec spec(
        shape(d),
        tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    Tensor t = Tensor::from_vector(std::move(v), spec, &dev);
    if (dt != DataType::FLOAT32) {
        t = ttnn::typecast(t, dt);
    }
    if (layout != Layout::TILE) {
        t = ttnn::to_layout(t, layout);
    }
    return t;
}

std::size_t volume(const std::vector<std::uint32_t>& d) {
    std::size_t n = 1;
    for (const std::uint32_t x : d) {
        n *= x;
    }
    return n;
}

Tensor rnd(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    float scale = 1.0f,
    Layout layout = Layout::TILE) {
    const std::size_t n = volume(d);
    return upload(dev, normal(n, scale, 1234 + static_cast<std::uint32_t>(n)), d, dt, layout);
}

// Weights and outputs are zeros: a matmul's time does not depend on the values, and a 1.3 GB head weight needs no
// host upload.
Tensor zeros(
    ttnn::MeshDevice& dev,
    const std::vector<std::uint32_t>& d,
    DataType dt,
    Layout layout = Layout::TILE,
    const MemoryConfig& mc = MemoryConfig{}) {
    return ttnn::zeros(shape(d), dt, layout, std::ref(dev), mc);
}

void finish(ttnn::MeshDevice& dev) { tt::tt_metal::distributed::Finish(dev.mesh_command_queue(0)); }

double rel_l2(const Tensor& a, const Tensor& b) {
    const auto host = [](const Tensor& t) {
        return ttnn::to_layout(ttnn::typecast(t, DataType::FLOAT32), Layout::ROW_MAJOR).to_vector<float>();
    };
    const std::vector<float> va = host(a), vb = host(b);
    if (va.size() != vb.size()) {
        throw std::runtime_error("rel_l2: sizes differ");
    }
    double num = 0, den = 0;
    for (std::size_t i = 0; i < va.size(); ++i) {
        const double d = double(va[i]) - double(vb[i]);
        num += d * d;
        den += double(vb[i]) * vb[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// A view of t's DRAM-interleaved TILE buffer with another logical shape of the same pages in the same order (as
// hc::halves_view): [1,1,32,20480]'s pages are its 640 tile columns, [1,S,32,20480/S]'s batch-major, the same order.
// Non-owning: t must outlive it.
Tensor page_view(const Tensor& t, const std::vector<std::uint32_t>& d) {
    const tt::tt_metal::TensorSpec spec(
        shape(d), tt::tt_metal::TensorLayout(t.dtype(), tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    if (spec.compute_packed_buffer_size_bytes() != t.tensor_spec().compute_packed_buffer_size_bytes()) {
        throw std::invalid_argument("page_view: sizes differ");
    }
    const auto& buffer = t.device_storage().get_mesh_buffer();
    const auto local = buffer.device_local_config();
    const tt::tt_metal::distributed::ReplicatedBufferConfig global{.size = spec.compute_packed_buffer_size_bytes()};
    auto view = tt::tt_metal::distributed::MeshBuffer::create(global, local, buffer.device(), buffer.address());
    return Tensor(tt::tt_metal::MeshTensor::from_buffer(std::move(*view), spec));
}

ttnn::Tensor slice(const Tensor& t, std::array<std::uint32_t, 4> begin, std::array<std::uint32_t, 4> end) {
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>(begin.begin(), begin.end()),
        ttsl::SmallVector<std::uint32_t>(end.begin(), end.end()),
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

std::uint32_t largest_divisor_le(std::uint32_t n, std::uint32_t cap) {
    for (std::uint32_t d = std::max<std::uint32_t>(1, std::min(n, cap)); d >= 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

std::uint32_t dram_banks(ttnn::MeshDevice& dev) {
    const CoreCoord dg = dev.dram_grid_size();
    return static_cast<std::uint32_t>(dg.x * dg.y);
}

CoreRangeSet dram_grid(ttnn::MeshDevice& dev) {
    const CoreCoord dg = dev.dram_grid_size();
    return CoreRangeSet(CoreRange({0, 0}, {dg.x - 1, dg.y - 1}));
}

// ---- weight matmuls: today's interleaved call against DRAM-sharded configs ----------------------------------------

struct WeightMatmul {
    std::uint32_t K, N;
    MathFidelity fidelity;
    std::optional<DataType> out_dtype;  // nullopt: the input's (bf16), as attention.cpp's linear
};

// x [R, K] bf16 · w [K, N] bf16, as the engine's stage matmuls call ttnn::linear: attention.cpp:226 (LoFi, out
// dtype nullopt), shared_expert.cpp:69 (LoFi, bf16), router.cpp:55 (HiFi4, fp32), all into a preallocated output.
Case weight_today(ttnn::MeshDevice& dev, const WeightMatmul& m) {
    const Tensor x = rnd(dev, {R, m.K}, DataType::BFLOAT16);
    const Tensor w = zeros(dev, {m.K, m.N}, DataType::BFLOAT16);
    const Tensor out = zeros(dev, {R, m.N}, m.out_dtype.value_or(DataType::BFLOAT16));
    const auto cfg = matmul_config(m.fidelity);
    return {.run = [=] {
        ttnn::linear(
            x,
            w,
            std::nullopt,
            false,
            false,
            std::nullopt,
            m.out_dtype,
            std::nullopt,
            std::nullopt,
            cfg,
            std::nullopt,
            std::nullopt,
            out);
    }};
}

// The weight width-sharded over the DRAM banks (N padded to a multiple of banks × workers tiles), x resharded to
// `cores` L1 cores per call (the first count that divides K's and the padded N's tiles), `workers` readers per bank;
// with `reshard`, the L1 output is copied back to an interleaved DRAM tensor, as a stage would need it.
Case weight_dram_sharded(ttnn::MeshDevice& dev, const WeightMatmul& m, std::uint32_t workers, bool reshard) {
    const std::uint32_t banks = dram_banks(dev);
    const std::uint32_t kt = m.K / 32, unit = banks * workers;
    const std::uint32_t nt = ((m.N / 32) + unit - 1) / unit * unit;
    std::uint32_t cores = 0;
    for (const std::uint32_t c : {8U, 16U, 10U, 4U, 5U, 2U, 20U, 40U}) {
        if (kt % c == 0 && nt % c == 0) {
            cores = c;
            break;
        }
    }
    if (cores == 0) {
        throw std::runtime_error("no in0 core count divides K and N tiles");
    }
    const DataType out_dt = m.out_dtype.value_or(DataType::BFLOAT16);
    const MemoryConfig w_mc(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::DRAM,
        ShardSpec(dram_grid(dev), {m.K, nt * 32 / banks}, ShardOrientation::ROW_MAJOR));
    const CoreRangeSet in0 = tt::tt_metal::num_cores_to_corerangeset(cores, dev.compute_with_storage_grid_size(), true);
    const MemoryConfig x_mc(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        ShardSpec(in0, {R, m.K / cores}, ShardOrientation::ROW_MAJOR));
    const MemoryConfig o_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);
    const std::uint32_t shard_w = kt / cores;
    const mm::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc{
        .in0_block_w = largest_divisor_le(shard_w, std::max<std::uint32_t>(1, shard_w / 4)),
        .per_core_M = 1,
        .per_core_N = nt / cores,
        .fused_activation = std::nullopt,
        .num_workers_per_dram_bank = workers,
        .use_multicore_pipeline = workers > 1};
    const Tensor x = rnd(dev, {R, m.K}, DataType::BFLOAT16);
    const Tensor w = zeros(dev, {m.K, nt * 32}, DataType::BFLOAT16, Layout::TILE, w_mc);
    const Tensor out = zeros(dev, {R, nt * 32}, out_dt);
    const auto cfg = matmul_config(m.fidelity);
    return {.run = [=] {
        const Tensor xs = ttnn::to_memory_config(x, x_mc);
        const Tensor o = ttnn::matmul(xs, w, false, false, o_mc, out_dt, pc, std::nullopt, cfg);
        if (reshard) {
            ttnn::to_memory_config(o, MemoryConfig{}, std::nullopt, out);
        }
    }};
}

// today, ds-w1, ds-w1-reshard, ds-w2, ds-w2-reshard. Without -reshard the bench has the in0 reshard but leaves the
// output in L1.
void add_weight_matmul(Table& t, const std::string& family, WeightMatmul m, int reps) {
    const double bytes = 2.0 * m.K * m.N;
    t.push_back({family + "/today", reps, bytes, [m](ttnn::MeshDevice& d) { return weight_today(d, m); }});
    for (const std::uint32_t workers : {1U, 2U}) {
        for (const bool reshard : {false, true}) {
            const std::string name = family + "/ds-w" + std::to_string(workers) + (reshard ? "-reshard" : "");
            t.push_back({name, reps, bytes, [m, workers, reshard](ttnn::MeshDevice& d) {
                             return weight_dram_sharded(d, m, workers, reshard);
                         }});
        }
    }
}

void add_weight_matmuls(Table& t) {
    const auto lofi = MathFidelity::LoFi;
    add_weight_matmul(t, "wq_a", {5120, 1280, lofi, std::nullopt}, 20);
    add_weight_matmul(t, "wkv", {5120, 512, lofi, std::nullopt}, 20);
    add_weight_matmul(t, "router", {5120, 384, MathFidelity::HiFi4, DataType::FLOAT32}, 20);
    add_weight_matmul(t, "w1", {5120, 2304, lofi, DataType::BFLOAT16}, 20);
    add_weight_matmul(t, "w2", {2304, 5120, lofi, DataType::BFLOAT16}, 20);
    add_weight_matmul(t, "wq_b", {1280, 32768, lofi, std::nullopt}, 10);
    add_weight_matmul(t, "wo_b", {8192, 5120, lofi, std::nullopt}, 20);
    add_weight_matmul(t, "wo_a_group", {4096, 1024, lofi, std::nullopt}, 20);  // one of wo_a's 8 groups
}

// ---- wo_a: the grouped [1,8,R,4096] · [1,8,4096,1024] (attention.cpp:203) ----------------------------------------

void add_wo_a(Table& t) {
    const double bytes = 2.0 * 8 * 4096 * 1024;
    const auto lofi = matmul_config(MathFidelity::LoFi);
    t.push_back({"wo_a/today", 10, bytes, [lofi](ttnn::MeshDevice& d) {
                     const Tensor a = rnd(d, {1, 8, R, 4096}, DataType::BFLOAT16);
                     const Tensor w = zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16);
                     const Tensor o = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                     return Case{.run = [=] {
                         ttnn::matmul(
                             a,
                             w,
                             false,
                             false,
                             std::nullopt,
                             std::nullopt,
                             std::nullopt,
                             std::nullopt,
                             lofi,
                             std::nullopt,
                             std::nullopt,
                             o);
                     }};
                 }});
    // One group per DRAM bank: the weight height-sharded over the banks, a resharded to each bank's optimal worker.
    t.push_back({"wo_a/batched-ds-bw4-reshard", 10, bytes, [lofi](ttnn::MeshDevice& d) {
                     const auto workers = d.get_optimal_dram_bank_to_logical_worker_assignment(
                         tt::tt_metal::NOC::NOC_0, tt::tt_metal::distributed::MeshCoordinate(0, 0));
                     std::vector<CoreRange> ranges;
                     for (std::uint32_t bank = 0; bank < workers.size(); ++bank) {
                         const CoreCoord c = workers.at(bank);
                         ranges.emplace_back(c, c);
                     }
                     const CoreRangeSet wgrid(ranges);
                     const auto nb = static_cast<std::uint32_t>(workers.size());
                     const CoreRangeSet dgrid(CoreRange({0, 0}, {nb - 1, 0}));
                     const std::uint32_t per = 8 / nb;
                     const MemoryConfig in0_mc(
                         TensorMemoryLayout::HEIGHT_SHARDED,
                         BufferType::L1,
                         ShardSpec(wgrid, {per * R, 4096}, ShardOrientation::ROW_MAJOR));
                     const MemoryConfig in1_mc(
                         TensorMemoryLayout::HEIGHT_SHARDED,
                         BufferType::DRAM,
                         ShardSpec(dgrid, {per * 4096, 1024}, ShardOrientation::ROW_MAJOR));
                     const MemoryConfig out_mc(
                         TensorMemoryLayout::HEIGHT_SHARDED,
                         BufferType::L1,
                         ShardSpec(wgrid, {per * R, 1024}, ShardOrientation::ROW_MAJOR));
                     const mm::MatmulMultiCoreReuseMultiCastBatchedDRAMShardedProgramConfig pc{
                         .in0_block_w = 4, .per_core_M = 1, .per_core_N = 32, .fused_activation = std::nullopt};
                     const Tensor a = rnd(d, {1, 8, R, 4096}, DataType::BFLOAT16);
                     const Tensor w = zeros(d, {1, 8, 4096, 1024}, DataType::BFLOAT16, Layout::TILE, in1_mc);
                     const Tensor o = zeros(d, {1, 8, R, 1024}, DataType::BFLOAT16);
                     return Case{.run = [=] {
                         const Tensor as = ttnn::to_memory_config(a, in0_mc);
                         const Tensor os =
                             ttnn::matmul(as, w, false, false, out_mc, std::nullopt, pc, std::nullopt, lofi);
                         ttnn::to_memory_config(os, MemoryConfig{}, std::nullopt, o);
                     }};
                 }});
    t.push_back({"wo_a/eight-separate", 10, bytes, [lofi](ttnn::MeshDevice& d) {
                     std::vector<Tensor> as, ws, os;
                     for (int g = 0; g < 8; ++g) {
                         as.push_back(rnd(d, {R, 4096}, DataType::BFLOAT16));
                         ws.push_back(zeros(d, {4096, 1024}, DataType::BFLOAT16));
                         os.push_back(zeros(d, {R, 1024}, DataType::BFLOAT16));
                     }
                     return Case{.run = [=] {
                         for (std::size_t g = 0; g < 8; ++g) {
                             ttnn::linear(
                                 as[g],
                                 ws[g],
                                 std::nullopt,
                                 false,
                                 false,
                                 std::nullopt,
                                 std::nullopt,
                                 std::nullopt,
                                 std::nullopt,
                                 lofi,
                                 std::nullopt,
                                 std::nullopt,
                                 os[g]);
                         }
                     }};
                 }});
}

// ---- head: [R,5120] · [5120,129280] fp32 HiFi4 (head.cpp:95) ------------------------------------------------------

constexpr std::uint32_t kDim = 5120, kVocab = 129280;

void add_head(Table& t) {
    const double bytes = 2.0 * kDim * kVocab;
    t.push_back({"head/today", 4, bytes, [](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                     const Tensor w = zeros(d, {kDim, kVocab}, DataType::BFLOAT16);
                     const auto cfg = matmul_config(MathFidelity::HiFi4);
                     return Case{.run = [=] {
                         ttnn::linear(
                             x,
                             w,
                             std::nullopt,
                             false,
                             false,
                             std::nullopt,
                             DataType::FLOAT32,
                             std::nullopt,
                             std::nullopt,
                             cfg);
                     }};
                 }});
    // N in `chunks` DRAM-sharded weights (the whole N's output does not fit the cores' L1), 2 readers per bank, x
    // resharded once, each chunk's output copied back.
    for (const std::uint32_t chunks : {8U, 10U}) {
        t.push_back(
            {"head/ds-" + std::to_string(chunks) + "chunks-w2-reshard", 4, bytes, [chunks](ttnn::MeshDevice& d) {
                 const std::uint32_t banks = dram_banks(d), cores = 8;
                 const std::uint32_t nt = (kVocab / 32 + chunks - 1) / chunks;
                 const std::uint32_t nt_pad = (nt + banks * 2 - 1) / (banks * 2) * (banks * 2);
                 const MemoryConfig w_mc(
                     TensorMemoryLayout::WIDTH_SHARDED,
                     BufferType::DRAM,
                     ShardSpec(dram_grid(d), {kDim, nt_pad * 32 / banks}, ShardOrientation::ROW_MAJOR));
                 const CoreRangeSet in0 =
                     tt::tt_metal::num_cores_to_corerangeset(cores, d.compute_with_storage_grid_size(), true);
                 const MemoryConfig x_mc(
                     TensorMemoryLayout::WIDTH_SHARDED,
                     BufferType::L1,
                     ShardSpec(in0, {R, kDim / cores}, ShardOrientation::ROW_MAJOR));
                 const MemoryConfig o_mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);
                 const mm::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc{
                     .in0_block_w = 5,
                     .per_core_M = 1,
                     .per_core_N = nt_pad / cores,
                     .fused_activation = std::nullopt,
                     .num_workers_per_dram_bank = 2,
                     .use_multicore_pipeline = true};
                 const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                 std::vector<Tensor> ws, outs;
                 for (std::uint32_t c = 0; c < chunks; ++c) {
                     ws.push_back(zeros(d, {kDim, nt_pad * 32}, DataType::BFLOAT16, Layout::TILE, w_mc));
                     outs.push_back(zeros(d, {R, nt_pad * 32}, DataType::FLOAT32));
                 }
                 const auto cfg = matmul_config(MathFidelity::HiFi4);
                 return Case{.run = [=] {
                     const Tensor xs = ttnn::to_memory_config(x, x_mc);
                     for (std::size_t c = 0; c < ws.size(); ++c) {
                         const Tensor o =
                             ttnn::matmul(xs, ws[c], false, false, o_mc, DataType::FLOAT32, pc, std::nullopt, cfg);
                         ttnn::to_memory_config(o, MemoryConfig{}, std::nullopt, outs[c]);
                     }
                 }};
             }});
    }
}

// ---- HC's mixes projection: x [R,20480] (bf16 hi, lo) · fn [20480,24] (hi, lo), fp32 HiFi4 (hc.cpp mixes) ----------

constexpr std::uint32_t kStreamsW = 4 * kDim;  // 20480
constexpr auto kMixes = static_cast<std::uint32_t>(hc::kMixes);
constexpr auto kPitch = static_cast<std::uint32_t>(hc::kColumnPitch);  // the mixes' column pitch (sinkhorn.hpp)

float bf16_value(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

// x and fn split into bf16 halves on the host (hc::split_bf16), as hc::split and the loader do; kept as the fp32 values
// of the halves so that they can be stacked and padded.
struct MixOperands {
    std::vector<float> x_hi, x_lo, fn_hi, fn_lo;  // [R, 20480], [20480, 24]

    MixOperands() {
        const auto halves = [](const std::vector<float>& v, std::vector<float>& hi, std::vector<float>& lo) {
            std::vector<std::uint16_t> h(v.size()), l(v.size());
            hc::split_bf16(v, h, l);
            hi.resize(v.size());
            lo.resize(v.size());
            std::transform(h.begin(), h.end(), hi.begin(), bf16_value);
            std::transform(l.begin(), l.end(), lo.begin(), bf16_value);
        };
        halves(normal(std::size_t{R} * kStreamsW, 1.0f, 1), x_hi, x_lo);
        halves(normal(std::size_t{kStreamsW} * kMixes, 0.02f, 2), fn_hi, fn_lo);
    }
};

Tensor project(const Tensor& a, const Tensor& b, const std::optional<Tensor>& out) {
    return ttnn::linear(
        a,
        b,
        std::nullopt,
        false,
        false,
        std::nullopt,
        DataType::FLOAT32,
        std::nullopt,
        std::nullopt,
        matmul_config(MathFidelity::HiFi4),
        std::nullopt,
        std::nullopt,
        out);
}

struct MixTensors {
    Tensor xh, xl, fh, fl, m;  // m: today's [R,24] fp32 result

    MixTensors(ttnn::MeshDevice& d, const MixOperands& o) :
        xh(upload(d, o.x_hi, {R, kStreamsW}, DataType::BFLOAT16)),
        xl(upload(d, o.x_lo, {R, kStreamsW}, DataType::BFLOAT16)),
        fh(upload(d, o.fn_hi, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        fl(upload(d, o.fn_lo, {kStreamsW, kMixes}, DataType::BFLOAT16)),
        m(zeros(d, {R, kMixes}, DataType::FLOAT32)) {}

    // today: hi·hi + hi·lo + lo·hi, as hc::mixes
    void today() const {
        project(xh, fh, m);
        ttnn::add(m, project(xh, fl, std::nullopt), std::nullopt, std::nullopt, m);
        ttnn::add(m, project(xl, fh, std::nullopt), std::nullopt, std::nullopt, m);
    }
};

void add_hc_mixes(Table& t) {
    t.push_back({"hc_mixes/today-3mm-2add", 20, 0, [](ttnn::MeshDevice& d) {
                     const auto m = std::make_shared<MixTensors>(d, MixOperands());
                     return Case{.run = [m] { m->today(); }};
                 }});
    t.push_back({"hc_mixes/one-matmul", 20, 0, [](ttnn::MeshDevice& d) {
                     const auto m = std::make_shared<MixTensors>(d, MixOperands());
                     return Case{.run = [m] { project(m->xh, m->fh, m->m); }};
                 }});
    // K split S ways by page views ([1,S,R,K/S] · [1,S,K/S,24], batched), the partials summed over the batch.
    for (const std::uint32_t S : {10U, 20U, 40U}) {
        t.push_back({"hc_mixes/ksplit-S" + std::to_string(S), 20, 0, [S](ttnn::MeshDevice& d) {
                         const auto m = std::make_shared<MixTensors>(d, MixOperands());
                         const std::uint32_t Kc = kStreamsW / S;
                         const Tensor xhv = page_view(m->xh, {1, S, R, Kc}), xlv = page_view(m->xl, {1, S, R, Kc});
                         const Tensor fhv = page_view(m->fh, {1, S, Kc, kMixes}),
                                      flv = page_view(m->fl, {1, S, Kc, kMixes});
                         const Tensor out = zeros(d, {R, kMixes}, DataType::FLOAT32);
                         const auto run = [=] {
                             const auto part = [](const Tensor& a, const Tensor& b) {
                                 return ttnn::sum(
                                     ttnn::matmul(
                                         a,
                                         b,
                                         false,
                                         false,
                                         std::nullopt,
                                         DataType::FLOAT32,
                                         std::nullopt,
                                         std::nullopt,
                                         matmul_config(MathFidelity::HiFi4)),
                                     1,
                                     true);
                             };
                             const Tensor a = part(xhv, fhv), b = part(xhv, flv), c = part(xlv, fhv);
                             ttnn::add(a, b, std::nullopt, std::nullopt, out);
                             ttnn::add(out, c, std::nullopt, std::nullopt, out);
                         };
                         return Case{.run = run, .check = [m, run, out] {
                                         m->today();
                                         run();
                                         return rel_l2(out, m->m);
                                     }};
                     }});
    }
    // The three products as one: [x_hi; x_lo] [2R,20480] · [fn_hi | fn_lo] [20480,64] (each half in its own 32
    // columns, so every slice starts on a tile), hi·hi + hi·lo + lo·hi taken from three of the 4 output tiles.
    const auto stacked = [](ttnn::MeshDevice& d, bool with_sum) {
        const MixOperands o;
        const auto m = std::make_shared<MixTensors>(d, o);
        std::vector<float> xs(o.x_hi);
        xs.insert(xs.end(), o.x_lo.begin(), o.x_lo.end());
        std::vector<float> fs(std::size_t{kStreamsW} * 64, 0.0f);
        for (std::size_t k = 0; k < kStreamsW; ++k) {
            for (std::size_t j = 0; j < kMixes; ++j) {
                fs[(k * 64) + j] = o.fn_hi[(k * kMixes) + j];
                fs[(k * 64) + 32 + j] = o.fn_lo[(k * kMixes) + j];
            }
        }
        const Tensor x2 = upload(d, std::move(xs), {2 * R, kStreamsW}, DataType::BFLOAT16);
        const Tensor f2 = upload(d, std::move(fs), {kStreamsW, 64}, DataType::BFLOAT16);
        const Tensor out4 = zeros(d, {2 * R, 64}, DataType::FLOAT32);
        const Tensor out = zeros(d, {R, kMixes}, DataType::FLOAT32);
        const auto run = [=](bool sum) {
            project(x2, f2, out4);
            if (sum) {
                ttnn::add(
                    slice(out4, {0, 0, 0, 0}, {1, 1, R, kMixes}),
                    slice(out4, {0, 0, 0, 32}, {1, 1, R, 32 + kMixes}),
                    std::nullopt,
                    std::nullopt,
                    out);
                ttnn::add(out, slice(out4, {0, 0, R, 0}, {1, 1, 2 * R, kMixes}), std::nullopt, std::nullopt, out);
            }
        };
        return Case{
            .run = [run, with_sum] { run(with_sum); },
            .check =
                [m, run, out] {
                    m->today();
                    run(true);
                    return rel_l2(out, m->m);
                }};
    };
    t.push_back({"hc_mixes/stacked", 20, 0, [stacked](ttnn::MeshDevice& d) { return stacked(d, true); }});
    t.push_back({"hc_mixes/stacked-matmul", 20, 0, [stacked](ttnn::MeshDevice& d) { return stacked(d, false); }});
}

// ---- rms: rms_scale's Σ x² over a row of fp32 (hc.cpp rms_scale) -------------------------------------------------

void add_rms(Table& t) {
    const auto sumsq = [](const Tensor& x) { return ttnn::sum(ttnn::multiply(x, x), -1, true); };
    t.push_back({"rms/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    // Row sums of S page-view slices [1,S,R,20480/S], then the sum over the S.
    for (const std::uint32_t S : {20U, 40U}) {
        t.push_back({"rms/ksplit-S" + std::to_string(S), 20, 0, [S, sumsq](ttnn::MeshDevice& d) {
                         const Tensor x = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                         const Tensor xv = page_view(x, {1, S, R, kStreamsW / S});
                         return Case{
                             .run = [=] { ttnn::sum(sumsq(xv), 1, true); },
                             .check = [=] { return rel_l2(ttnn::sum(sumsq(xv), 1, true), sumsq(x)); }};
                     }});
    }
    // A 5120-wide row (block_norm's statistic), for reference.
    t.push_back({"sum5120/today", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     return Case{.run = [=] { sumsq(x); }};
                 }});
    t.push_back({"sum5120/ksplit-S5", 20, 0, [sumsq](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::FLOAT32);
                     const Tensor xv = page_view(x, {1, 5, R, kDim / 5});
                     return Case{
                         .run = [=] { ttnn::sum(sumsq(xv), 1, true); },
                         .check = [=] { return rel_l2(ttnn::sum(sumsq(xv), 1, true), sumsq(x)); }};
                 }});
}

// ---- hc_column: HC's column(mix, c) and the products with it (hc.cpp pre, post) ------------------------------------

void add_hc_column(Table& t) {
    // today: hc::column of a mix at the column pitch, a tile-aligned slice
    t.push_back({"hc_column/today", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::column(mix, 2); }};
                 }});
    // unaligned: the slice of a [R,4] fp32 mix before the pitch (untilize, slice, tilize inside the op)
    t.push_back({"hc_column/unaligned", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor mix = rnd(d, {R, 4}, DataType::FLOAT32);
                     return Case{.run = [=] { slice(mix, {0, 0, 0, 2}, {1, 1, R, 3}); }};
                 }});
    const auto operands = [](ttnn::MeshDevice& d) {
        const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32);
        return std::array<Tensor, 3>{
            rnd(d, {R, kDim}, DataType::FLOAT32), hc::column(mix, 2), zeros(d, {R, kDim}, DataType::FLOAT32)};
    };
    t.push_back({"hc_column/multiply", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::multiply(x, col, std::nullopt, std::nullopt, y); }};
                 }});
    t.push_back({"hc_column/addcmul", 20, 0, [operands](ttnn::MeshDevice& d) {
                     const auto [x, col, y] = operands(d);
                     return Case{.run = [=] { ttnn::addcmul(y, x, col, 1.0f, std::nullopt, y); }};
                 }});
}

// ---- hc: the engine's own HC functions at R = 32, so a baseline follows the code -----------------------------------

void add_hc(Table& t) {
    constexpr float kEps = 1e-6f;  // norm_eps, hc_eps
    t.push_back({"hc/pre", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     const Tensor mix = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
                     const Tensor out = zeros(d, {R, kDim}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::pre(streams, mix, out); }};
                 }});
    t.push_back({"hc/post", 20, 0, [](ttnn::MeshDevice& d) {
                     const Tensor x = rnd(d, {R, kDim}, DataType::BFLOAT16);
                     const Tensor residual = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     const Tensor post = rnd(d, {R, 4 * kPitch}, DataType::FLOAT32, 0.5f);
                     const Tensor comb = rnd(d, {R, 16 * kPitch}, DataType::FLOAT32, 0.25f);
                     const Tensor out = zeros(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::post(x, residual, post, comb, out); }};
                 }});
    t.push_back({"hc/rms_scale", 20, 0, [kEps](ttnn::MeshDevice& d) {
                     const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     return Case{.run = [=] { hc::rms_scale(streams, kEps); }};
                 }});
    // The whole of Block.hc_mixes: split, the 3 products, rms_scale and the Sinkhorn split (20 iterations, compiled
    // in; scale and base are runtime arguments, so their values do not change the time).
    t.push_back({"hc/mixes", 20, 0, [kEps](ttnn::MeshDevice& d) {
                     const MixOperands o;
                     const Tensor streams = rnd(d, {R, kStreamsW}, DataType::FLOAT32);
                     const Tensor fn_hi = upload(d, o.fn_hi, {kStreamsW, kMixes}, DataType::BFLOAT16);
                     const Tensor fn_lo = upload(d, o.fn_lo, {kStreamsW, kMixes}, DataType::BFLOAT16);
                     const Tensor x_hi = zeros(d, {R, kStreamsW}, DataType::BFLOAT16);
                     const Tensor x_lo = zeros(d, {R, kStreamsW}, DataType::BFLOAT16);
                     const Tensor m = zeros(d, {R, kMixes}, DataType::FLOAT32);
                     const Tensor pre = zeros(d, {R, 4 * kPitch}, DataType::FLOAT32);
                     const Tensor post = zeros(d, {R, 4 * kPitch}, DataType::FLOAT32);
                     const Tensor comb = zeros(d, {R, 16 * kPitch}, DataType::FLOAT32);
                     ttiom::ops::SinkhornParams params{
                         .scale = {1.0f, 1.0f, 1.0f}, .base = {}, .iters = 20, .eps = kEps};
                     return Case{.run = [=] {
                         hc::mixes(
                             streams,
                             {.fn_hi = fn_hi, .fn_lo = fn_lo, .sinkhorn = params},
                             {.x_hi = x_hi, .x_lo = x_lo, .mixes = m},
                             kEps,
                             pre,
                             post,
                             comb);
                     }};
                 }});
}

// ---- the head's tail: logits untilize + copy, argmax (head.cpp:106-108) -------------------------------------------

void add_head_tail(Table& t) {
    t.push_back({"head_tail/untilize-copy", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     const Tensor rm = zeros(d, {R, kVocab}, DataType::FLOAT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::copy(ttnn::untilize(logits), rm); }};
                 }});
    t.push_back({"head_tail/untilize", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor logits = rnd(d, {R, kVocab}, DataType::FLOAT32);
                     return Case{.run = [=] { ttnn::untilize(logits); }};
                 }});
    t.push_back({"argmax/today-32rows", 4, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {R, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/one-row", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {1, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] { ttnn::argmax(rm, -1, true, std::nullopt, std::nullopt, am); }};
                 }});
    t.push_back({"argmax/slice-row0", 10, 0, [](ttnn::MeshDevice& d) {
                     const Tensor rm = rnd(d, {R, kVocab}, DataType::FLOAT32, 1.0f, Layout::ROW_MAJOR);
                     const Tensor am = zeros(d, {1, 1}, DataType::UINT32, Layout::ROW_MAJOR);
                     return Case{.run = [=] {
                         ttnn::argmax(
                             slice(rm, {0, 0, 0, 0}, {1, 1, 1, kVocab}), -1, true, std::nullopt, std::nullopt, am);
                     }};
                 }});
}

// ---- round_fp8: ttiom's FP8 rounding op at its A_L shapes, against a typecast of the same tensor ------------------

void add_round_fp8(Table& t) {
    const auto add = [&t](const std::string& tag, const std::vector<std::uint32_t>& d, int reps) {
        t.push_back({"round_fp8/" + tag + "-today", reps, 0, [d](ttnn::MeshDevice& dev) {
                         const Tensor x = rnd(dev, d, DataType::BFLOAT16);
                         const Tensor out = zeros(dev, d, DataType::BFLOAT16);
                         return Case{.run = [=] { ttiom::ops::round_fp8_e4m3(x, out); }};
                     }});
        t.push_back({"round_fp8/" + tag + "-typecast-bound", reps, 0, [d](ttnn::MeshDevice& dev) {
                         const Tensor x = rnd(dev, d, DataType::BFLOAT16);
                         return Case{.run = [=] { ttnn::typecast(x, DataType::FLOAT32); }};
                     }});
    };
    add("al", {1, 64, R, 512}, 10);  // attention's [1,64,R,512] (o before wo_a)
    add("x", {R, kDim}, 20);         // a [R,5120] block input
}

Table benches() {
    Table t;
    add_weight_matmuls(t);
    add_wo_a(t);
    add_head(t);
    add_hc_mixes(t);
    add_rms(t);
    add_hc_column(t);
    add_hc(t);
    add_head_tail(t);
    add_round_fp8(t);
    return t;
}

// ---- the timing core -----------------------------------------------------------------------------------------------

constexpr int kReplays = 6;  // the first is dropped

void time_bench(ttnn::MeshDevice& dev, const Bench& b, int reps) {
    namespace trace = ttnn::operations::trace;
    Case c;
    try {
        c = b.make(dev);
        c.run();
        c.run();
        finish(dev);
    } catch (const std::exception& e) {
        std::printf("%-34s FAILED eager: %.300s\n", b.name.c_str(), e.what());
        std::fflush(stdout);
        return;
    }
    std::vector<double> us;
    const auto id = trace::begin_trace_capture(&dev, ttnn::QueueId(0));
    for (int i = 0; i < reps; ++i) {
        c.run();
    }
    trace::end_trace_capture(&dev, id, ttnn::QueueId(0));
    for (int r = 0; r < kReplays; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        trace::execute_trace(&dev, id, ttnn::QueueId(0), false);
        finish(dev);
        const auto t1 = std::chrono::steady_clock::now();
        if (r > 0) {
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
        }
    }
    trace::release_trace(&dev, id);
    std::sort(us.begin(), us.end());
    const double median = us[us.size() / 2];
    std::printf("%-34s %9.1f us/call (best %9.1f)", b.name.c_str(), median, us.front());
    if (b.bytes > 0) {
        std::printf("  %6.1f GB/s", b.bytes / (median * 1e3));
    }
    std::printf("\n");
    if (c.check) {
        try {
            std::printf("  %s check rel L2 vs today: %.3g\n", b.name.c_str(), c.check());
        } catch (const std::exception& e) {
            std::printf("  %s check FAILED: %.300s\n", b.name.c_str(), e.what());
        }
    }
    std::fflush(stdout);
}

std::string command_output(const std::string& command) {
    std::string out;
    if (FILE* pipe = ::popen(command.c_str(), "r")) {  // NOLINT(cert-env33-c): fixed commands, no user input
        std::array<char, 256> buffer{};
        while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            out += buffer.data();
        }
        ::pclose(pipe);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string ttiom_commit() {
    const std::string git = "git -C '" TTIOM_SOURCE_DIR "' ";
    std::string commit = command_output(git + "rev-parse --short=10 HEAD 2>/dev/null");
    if (!command_output(git + "status --porcelain --untracked-files=no 2>/dev/null").empty()) {
        commit += "-dirty";
    }
    return commit;
}

// "1-min load <l>, io full avg60 <p>", as the model benchmarks' machine_state() (test/dense/support/model_stack.hpp),
// whose library brings doctest's main.
std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

constexpr const char* kUsage =
    "usage: opbench [--list] [--reps N] [glob ...]\n"
    "  glob     fnmatch pattern on the bench names, e.g. 'w1/*' (none: every bench)\n"
    "  --list   print the selected benches (name, reps, weight MB) without opening the device\n"
    "  --reps N calls per trace for every selected bench (default: each bench's own)\n"
    "  TTIOM_OPBENCH_ARGS: more arguments, split on spaces, after the command line's\n";

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (const char* extra = std::getenv("TTIOM_OPBENCH_ARGS")) {
        std::istringstream words(extra);
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }
    bool list = false;
    std::optional<int> reps;
    std::vector<std::string> globs;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--help" || a == "-h") {
            std::cout << kUsage;
            return 0;
        }
        if (a == "--list") {
            list = true;
        } else if (a == "--reps") {
            std::size_t used = 0;
            int n = 0;
            try {
                n = i + 1 < args.size() ? std::stoi(args[i + 1], &used) : 0;
            } catch (const std::exception&) {
                used = 0;
            }
            if (i + 1 >= args.size() || used != args[i + 1].size() || n < 1) {
                std::cerr << "opbench: --reps needs a positive integer\n" << kUsage;
                return 2;
            }
            reps = n;
            ++i;
        } else if (a.starts_with("-")) {
            std::cerr << "opbench: unknown option '" << a << "'\n" << kUsage;
            return 2;
        } else {
            globs.push_back(a);
        }
    }
    const Table table = benches();
    std::vector<const Bench*> selected;
    for (const std::string& g : globs) {
        if (std::none_of(table.begin(), table.end(), [&](const Bench& b) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            std::cerr << "opbench: '" << g << "' matches no bench (--list shows them)\n";
            return 2;
        }
    }
    for (const Bench& b : table) {
        if (globs.empty() || std::any_of(globs.begin(), globs.end(), [&](const std::string& g) {
                return ::fnmatch(g.c_str(), b.name.c_str(), 0) == 0;
            })) {
            selected.push_back(&b);
        }
    }
    if (list) {
        for (const Bench* b : selected) {
            std::printf("%-34s reps %3d", b->name.c_str(), reps.value_or(b->reps));
            if (b->bytes > 0) {
                std::printf("  weight %7.1f MB", b->bytes / 1e6);
            }
            std::printf("\n");
        }
        return 0;
    }

    std::printf(
        "opbench: ttiom %s, tt-metal %s\n",
        ttiom_commit().c_str(),
        command_output("dpkg-query -W -f '${Version}' tt-metalium 2>/dev/null").c_str());
    std::printf("opbench: start: %s\n", machine_state().c_str());
    std::fflush(stdout);
    {
        // The engine's device configuration (L1 layout, trace region, CQs), so ops are placed as in the engine.
        const auto device = ttiom::dense::open_device(ttiom::dense::DeviceConfig{});
        const CoreCoord g = device->compute_with_storage_grid_size(), dg = device->dram_grid_size();
        std::printf("opbench: grid %zux%zu, dram grid %zux%zu, %zu benches\n", g.x, g.y, dg.x, dg.y, selected.size());
        std::fflush(stdout);
        for (const Bench* b : selected) {
            time_bench(*device, *b, reps.value_or(b->reps));  // its tensors are freed before the next bench
        }
    }
    std::printf("opbench: end: %s\n", machine_state().c_str());
    return 0;
}
