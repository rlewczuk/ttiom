// SPDX-License-Identifier: Apache-2.0

#include "ttiom/devexp/hot_expert_ffn.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/experimental/distributed_tensor/distributed_tensor_apis.hpp>
#include <tt-metalium/mesh_buffer.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "devexp/tables.hpp"
#include "ttiom/ops/rounding.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom {

namespace {

namespace mt = tt::tt_metal;
using ttnn::DataType;
using ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig;
using ttnn::operations::matmul::MatmulProgramConfig;
using ttnn::operations::unary::EltwiseUnaryWithParam;
using ttnn::operations::unary::UnaryOpType;

constexpr std::uint32_t kDim = 5120;
constexpr std::uint32_t kInter = 2304;
constexpr std::uint32_t kTile = 32;
constexpr float kSwigluLimit = 10.0F;
constexpr std::uint64_t kScanBytesPerSlot =
    std::uint64_t{devexp::kScanRows} * (kInter * 2 * 3 + kDim * 4);  // gate, up, h bf16; y fp32

mt::TensorSpec tile_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)), mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
}

mt::TensorSpec row_major_spec(DataType dtype, std::vector<std::uint32_t> shape) {
    return mt::TensorSpec(
        ttnn::Shape(std::move(shape)),
        mt::TensorLayout(dtype, mt::PageConfig(ttnn::Layout::ROW_MAJOR), mt::MemoryConfig{}));
}

// A tensor of `spec` over base's memory, sharing it, its buffer at base's address + offset bytes in every bank: TTNN
// has no public view of a part of a buffer; this is what ttnn::narrow and the view reshape do for DRAM-interleaved
// tensors. The caller checks that the view stays inside base's footprint in every bank.
ttnn::Tensor at_address(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    auto config = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config());
    config.size = spec.compute_packed_buffer_size_bytes();
    auto local = buffer.device_local_config();
    local.page_size = spec.compute_page_size_bytes();
    auto part = mt::distributed::MeshBuffer::create(config, local, buffer.device(), buffer.address() + offset);
    return ttnn::Tensor(ttnn::DeviceStorage(
        base.device_storage(),
        mt::mesh_tensor_from_buffer_with_topology(std::move(*part), spec, base.tensor_topology())));
}

std::uint32_t dram_banks(const ttnn::Tensor& t) {
    return t.device_storage().get_mesh_buffer().device()->allocator()->get_num_banks(mt::BufferType::DRAM);
}

// Bytes of an interleaved buffer in its fullest bank.
std::uint64_t bank_bytes(std::uint64_t size, std::uint64_t page_size, std::uint32_t banks) {
    const std::uint64_t pages = (size + page_size - 1) / page_size;
    return (pages + banks - 1) / banks * page_size;
}

// The pages of base from first_page on, with base's page size; first_page a multiple of the DRAM banks (every slot
// boundary is: 72 or 160 tiles).
ttnn::Tensor view(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t first_page) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint64_t page = buffer.device_local_config().page_size;
    const std::uint32_t banks = dram_banks(base);
    if (page != spec.compute_page_size_bytes() || first_page % banks != 0 ||
        first_page * page + spec.compute_packed_buffer_size_bytes() >
            std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size) {
        throw std::logic_error("HotExpertFfn: a view outside its buffer or misaligned");
    }
    return at_address(base, spec, first_page / banks * page);
}

// base's memory seen as another tensor with other pages, from its start: a scratch alias of a buffer that is idle
// meanwhile. It must fit base's footprint in every bank.
ttnn::Tensor alias(const ttnn::Tensor& base, const mt::TensorSpec& spec) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const std::uint32_t banks = dram_banks(base);
    const auto base_size = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size;
    if (bank_bytes(spec.compute_packed_buffer_size_bytes(), spec.compute_page_size_bytes(), banks) >
        bank_bytes(base_size, buffer.device_local_config().page_size, banks)) {
        throw std::logic_error("HotExpertFfn: an alias larger than its buffer");
    }
    return at_address(base, spec, 0);
}

// A one-page row-major tensor of `spec` inside base's single page, at a byte offset (DRAM-aligned): the per-pass
// pieces of the flat prefill tables.
ttnn::Tensor in_page(const ttnn::Tensor& base, const mt::TensorSpec& spec, std::uint64_t offset) {
    const auto& buffer = base.device_storage().get_mesh_buffer();
    const auto base_size = std::get<mt::distributed::ReplicatedBufferConfig>(buffer.global_config()).size;
    const std::uint32_t alignment = buffer.device()->allocator()->get_alignment(mt::BufferType::DRAM);
    if (buffer.device_local_config().page_size != base_size || offset % alignment != 0 ||
        offset + spec.compute_page_size_bytes() > base_size ||
        spec.compute_page_size_bytes() != spec.compute_packed_buffer_size_bytes()) {
        throw std::logic_error("HotExpertFfn: a table piece outside its page or misaligned");
    }
    return at_address(base, spec, offset);
}

// E2's program config for M = m_tiles tile rows and an output of n_tiles tile columns, per_core_n per core.
MatmulProgramConfig program_config(
    const ttnn::MeshDevice& device, std::uint32_t m_tiles, std::uint32_t n_tiles, std::uint32_t per_core_n) {
    const std::uint32_t cores = n_tiles / per_core_n;
    std::uint32_t cy = std::min(10U, cores);
    while (cores % cy != 0 || cores / cy > 11) {
        --cy;
    }
    const auto grid = device.compute_with_storage_grid_size();
    if (cores / cy > grid.x || cy > grid.y) {
        throw std::runtime_error("HotExpertFfn: the device's core grid is too small for the program config");
    }
    return MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = mt::CoreCoord(cores / cy, cy),
        .in0_block_w = 8,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = per_core_n,
        .per_core_M = m_tiles,
        .per_core_N = per_core_n,
        .fuse_batch = false,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .hop_cores = {}};
}

// The one sparse_matmul call: C++ has no keyword arguments, and transpose_b is its last parameter. The slot tensors
// are W [N, K] (nk), read as the transposed in1 (ARCH § 5.2). A given output is zero-filled by the op before the
// active places are written, so an inactive slot's place is exactly 0 (research/probes.md, probe 1).
void sparse_matmul(
    const ttnn::Tensor& a,
    const ttnn::Tensor& b,
    const ttnn::Tensor& sparsity,
    const MatmulProgramConfig& config,
    bool a_sparse,
    DataType dtype,
    const ttnn::DeviceComputeKernelConfig& compute,
    const ttnn::Tensor& out,
    const std::optional<ttnn::Tensor>& indices = std::nullopt) {
    (void)ttnn::sparse_matmul(
        a,
        b,
        sparsity,
        config,
        /*nnz=*/std::nullopt,
        a_sparse,
        /*is_input_b_sparse=*/true,
        /*memory_config=*/std::nullopt,
        dtype,
        compute,
        /*core_grid=*/std::nullopt,
        /*output_tile=*/std::nullopt,
        out,
        /*global_cb=*/std::nullopt,
        /*sub_device_id=*/std::nullopt,
        indices,
        /*bias=*/std::nullopt,
        /*prefetcher_pipes=*/{},
        /*transpose_b=*/true);
}

void check_tensor(const ttnn::Tensor& t, DataType dtype, const ttnn::Shape& shape, const char* what) {
    if (t.storage_type() != ttnn::StorageType::DEVICE || t.dtype() != dtype || t.layout() != ttnn::Layout::TILE ||
        t.logical_shape() != shape) {
        throw std::invalid_argument(std::string("HotExpertFfn: ") + what + " is not a device tensor of the shape");
    }
}

}  // namespace

// The FFN's buffers seen at one pass's shape [1, n, M, ...] (the 32-row shape: n = S, M = 32): gate_out and up_out
// as the gate and up GEMMs write them (scan mode: [1, 1, 1, S, 32, 2304]), gate and up as the elementwise ops read
// them, the same memory; gate32 and up32, their fp32 copies, over y's first pages, which the down GEMM writes only
// after they are consumed; h; y.
struct FfnViews {
    ttnn::Tensor gate_out, up_out, gate, up, gate32, up32, h, y;
};

struct LayerTables {
    int slots = 0;
    ttnn::Tensor mask;           // [1, 1, 1, S] bf16 ROW_MAJOR
    ttnn::Tensor weights;        // [1, S, 32, 1] fp32 TILE
    devexp::ScanStage stage{0};  // what mask and weights hold; write_scan() is their only writer
};

// One prefill pass's tables and buffers (devexp::PrefillPass), seen at its n' x Mg rows.
struct PassViews {
    int rows = 0;
    std::uint32_t group_rows = 0;
    ttnn::Tensor gather, indices, weights;  // pieces of the flat tables
    std::vector<ttnn::Tensor> targets;      // per rank
    ttnn::Tensor x_rows, x, y_rows;
    FfnViews ffn;
};

struct HotExpertFfn::State {
    ttnn::MeshDevice& device;
    int max_rows;
    ttnn::DeviceComputeKernelConfig compute;
    MatmulProgramConfig gate_config, down_config;  // 32 rows

    bool scan_allocated = false;
    ttnn::Tensor gate_buf, up_buf, h_buf, y_buf;
    std::map<int, FfnViews> views;     // per distinct slot count
    std::vector<ttnn::Tensor> y_slot;  // [1, 1, 32, 5120] views of y, per slot
    std::vector<LayerTables> layers;

    // The prefill shape (R = max_rows > 32): buffers for ARCH's 2R grouped rows (x, gate, up and h bf16; y fp32, which
    // also holds gate's and up's fp32 copies); the row-major fp32 [R, 5120] stage of the back-scatter over x's memory,
    // idle by then.
    ttnn::Tensor pre_x, pre_gate, pre_up, pre_h, pre_y, stage;
    // The flat prefill tables (allocate_scan, sized by devexp::max_prefill_rows for the largest layer), one layer's
    // at a time, and their host copies.
    ttnn::Tensor gather_table, target_table, index_table, weight_table;
    std::size_t table_rows = 0, pass_cap = 0, index_stride = 0, weight_rows = 0;
    std::size_t weight_align = 0;  // rows: each pass's weights start at a tile in DRAM bank 0, as view() needs
    std::vector<std::uint32_t> gather_host, target_host;
    std::vector<std::uint16_t> index_host;
    std::vector<float> weight_host;
    int prefill_layer = -1;
    std::vector<PassViews> prefill;
    std::map<std::uint32_t, std::pair<MatmulProgramConfig, MatmulProgramConfig>> prefill_configs;  // per Mg

    State(ttnn::MeshDevice& d, int rows) :
        device(d),
        max_rows(rows),
        compute(ttnn::init_device_compute_kernel_config(
            d.arch(),
            std::nullopt,
            mt::MathFidelity::LoFi,
            /*default_approx_mode=*/false,
            /*default_fp32_acc=*/true,
            /*default_l1_acc=*/true)),
        gate_config(program_config(d, 1, kInter / kTile, 1)),
        down_config(program_config(d, 1, kDim / kTile, 2)) {
        if (max_rows > static_cast<int>(kTile)) {
            const auto T = static_cast<std::uint32_t>(2 * max_rows);
            pre_x = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, kDim}));
            pre_gate = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, kInter}));
            pre_up = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, kInter}));
            pre_h = zeros(tile_spec(DataType::BFLOAT16, {1, 1, T, kInter}));
            pre_y = zeros(tile_spec(DataType::FLOAT32, {1, 1, T, kDim}));
            stage = alias(pre_x, row_major_spec(DataType::FLOAT32, {1, 1, static_cast<std::uint32_t>(max_rows), kDim}));
        }
    }

    template <class T>
    ttnn::Tensor table(DataType dtype, std::size_t n) {
        return ttnn::Tensor::from_vector(
            std::vector<T>(n, T{0}), row_major_spec(dtype, {1, static_cast<std::uint32_t>(n)}), &device);
    }

    void allocate_prefill_tables(int largest) {
        table_rows = devexp::max_prefill_rows(largest, max_rows);
        pass_cap = table_rows / (std::size_t{2} * devexp::kMaxGroupRows);  // >= the groups, so >= the passes
        const std::uint32_t alignment = device.allocator()->get_alignment(mt::BufferType::DRAM);
        index_stride = (static_cast<std::size_t>(largest) * 2 + alignment - 1) / alignment * alignment / 2;
        weight_align = std::size_t{device.allocator()->get_num_banks(mt::BufferType::DRAM)} * kTile;
        weight_rows = table_rows + pass_cap * weight_align;
        gather_host.assign(table_rows, 0);
        target_host.assign(table_rows * devexp::kMaxRowPicks, ops::skip_row);
        index_host.assign(pass_cap * index_stride, 0);
        weight_host.assign(weight_rows / kTile * kTile * kTile, 0.0F);
        gather_table = table<std::uint32_t>(DataType::UINT32, gather_host.size());
        target_table = table<std::uint32_t>(DataType::UINT32, target_host.size());
        index_table = table<std::uint16_t>(DataType::UINT16, index_host.size());
        weight_table = zeros(tile_spec(DataType::FLOAT32, {1, 1, static_cast<std::uint32_t>(weight_rows), 1}));
    }

    const std::pair<MatmulProgramConfig, MatmulProgramConfig>& prefill_config(std::uint32_t group_rows) {
        auto it = prefill_configs.find(group_rows);
        if (it == prefill_configs.end()) {
            it = prefill_configs
                     .emplace(
                         group_rows,
                         std::pair(
                             program_config(device, group_rows / kTile, kInter / kTile, 1),
                             program_config(device, group_rows / kTile, kDim / kTile, 2)))
                     .first;
        }
        return it->second;
    }

    // The host part of the prefill shape: the layer's passes into the flat tables, and their views. The kept passes
    // change only at the end, so a refused call leaves the previous ones (and the device tables) as they were.
    int write_prefill(int layer, std::span<const HotPick> picks) {
        const LayerTables& t = tables(layer);
        const std::vector<devexp::PrefillPass> passes = devexp::prefill_passes(t.slots, max_rows, picks);
        std::size_t all_rows = 0, all_targets = 0, all_weights = 0;
        for (const devexp::PrefillPass& p : passes) {
            const auto rows = static_cast<std::size_t>(p.rows());
            all_rows += rows;
            all_targets += rows * p.targets.size();
            all_weights += (rows + weight_align - 1) / weight_align * weight_align;
        }
        if (passes.size() > pass_cap || all_rows > table_rows || all_targets > target_host.size() ||
            all_weights > weight_rows) {
            throw std::logic_error("HotExpertFfn: the prefill passes exceed their tables");
        }
        std::vector<PassViews> built;
        std::size_t gather_at = 0, target_at = 0, weight_at = 0;
        for (std::size_t i = 0; i < passes.size(); ++i) {
            const devexp::PrefillPass& p = passes[i];
            const auto rows = static_cast<std::size_t>(p.rows());
            PassViews v;
            v.rows = p.rows();
            v.group_rows = static_cast<std::uint32_t>(p.group_rows);
            const auto n = static_cast<std::uint32_t>(p.groups);
            const auto m = v.group_rows;
            const auto r = static_cast<std::uint32_t>(rows);
            std::copy(p.gather.begin(), p.gather.end(), gather_host.begin() + static_cast<std::ptrdiff_t>(gather_at));
            v.gather = in_page(gather_table, row_major_spec(DataType::UINT32, {1, r}), gather_at * 4);
            for (const auto& targets : p.targets) {
                std::copy(targets.begin(), targets.end(), target_host.begin() + static_cast<std::ptrdiff_t>(target_at));
                v.targets.push_back(in_page(target_table, row_major_spec(DataType::UINT32, {r}), target_at * 4));
                target_at += rows;
            }
            std::copy(
                p.slots.begin(), p.slots.end(), index_host.begin() + static_cast<std::ptrdiff_t>(i * index_stride));
            v.indices = in_page(index_table, row_major_spec(DataType::UINT16, {1, 1, 1, n}), i * index_stride * 2);
            // Column 0 of each 32 x 32 fp32 tile, in its faces: rows 0-15 in face 0, rows 16-31 in face 2.
            for (std::size_t j = 0; j < rows; ++j) {
                const std::size_t row = weight_at + j;
                const std::size_t in_tile = row % kTile;
                weight_host[row / kTile * kTile * kTile + (in_tile < 16 ? in_tile * 16 : 512 + (in_tile - 16) * 16)] =
                    p.weights[j];
            }
            v.weights = view(weight_table, tile_spec(DataType::FLOAT32, {1, n, m, 1}), weight_at / kTile);
            v.x_rows = view(pre_x, tile_spec(DataType::BFLOAT16, {1, 1, r, kDim}), 0);
            v.x = view(pre_x, tile_spec(DataType::BFLOAT16, {1, n, m, kDim}), 0);
            v.ffn.gate = view(pre_gate, tile_spec(DataType::BFLOAT16, {1, n, m, kInter}), 0);
            v.ffn.up = view(pre_up, tile_spec(DataType::BFLOAT16, {1, n, m, kInter}), 0);
            v.ffn.gate_out = v.ffn.gate;
            v.ffn.up_out = v.ffn.up;
            v.ffn.h = view(pre_h, tile_spec(DataType::BFLOAT16, {1, n, m, kInter}), 0);
            v.ffn.gate32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, kInter}), 0);
            v.ffn.up32 = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, kInter}), rows / kTile * (kInter / kTile));
            v.ffn.y = view(pre_y, tile_spec(DataType::FLOAT32, {1, n, m, kDim}), 0);
            v.y_rows = view(pre_y, tile_spec(DataType::FLOAT32, {1, 1, r, kDim}), 0);
            built.push_back(std::move(v));
            gather_at += rows;
            weight_at += (rows + weight_align - 1) / weight_align * weight_align;
        }
        if (!built.empty()) {
            auto& queue = device.mesh_command_queue(0);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(gather_host.data()), gather_table);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(target_host.data()), target_table);
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(index_host.data()), index_table);
            ttnn::copy_to_device(
                queue,
                reinterpret_cast<const std::byte*>(weight_host.data()),
                weight_table,
                mt::BufferRegion(0, weight_at * kTile * sizeof(float)));
        }
        const int writes = built.empty() ? 0 : 4;
        prefill = std::move(built);
        prefill_layer = layer;
        return writes;
    }

    // The Numerics (Spec § Numerics) over one pass's buffers, into v.y: the gate and up GEMMs, the SiLU-GLU and the
    // routing weight in fp32, bf16 and FP8 rounding, the down GEMM. Scan mode (no indices) reads all of x against every
    // slot; grouped mode reads x as the pass's groups, group g against slot indices[g]. Both shapes run this one chain,
    // so prefill adds each row's picks with the bits of the 32-row path.
    void ffn(
        const FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const ttnn::Tensor& weights,
        const MatmulProgramConfig& gate_config,
        const MatmulProgramConfig& down_config,
        const std::optional<ttnn::Tensor>& indices) const {
        const bool grouped = indices.has_value();
        sparse_matmul(x, slots.gate, mask, gate_config, grouped, DataType::BFLOAT16, compute, v.gate_out, indices);
        sparse_matmul(x, slots.up, mask, gate_config, grouped, DataType::BFLOAT16, compute, v.up_out, indices);
        ttnn::typecast(v.gate, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.up, DataType::FLOAT32, std::nullopt, v.up32);
        // ttnn::clamped_silu_glu's multiply, here with an output: silu(min(gate, 10)) * clamp(up, -10, 10), fp32.
        const EltwiseUnaryWithParam gate_acts[] = {{UnaryOpType::MINIMUM, kSwigluLimit}, {UnaryOpType::SILU}};
        const EltwiseUnaryWithParam up_acts[] = {{UnaryOpType::CLAMP_TSS, -kSwigluLimit, kSwigluLimit}};
        ttnn::multiply(v.gate32, v.up32, DataType::FLOAT32, std::nullopt, v.gate32, {}, gate_acts, up_acts);
        // The routing weight before w2, as REF: a row without a pick in the slot gets exactly 0 there.
        ttnn::multiply(v.gate32, weights, DataType::FLOAT32, std::nullopt, v.gate32);
        ttnn::typecast(v.gate32, DataType::BFLOAT16, std::nullopt, v.h);
        ops::round_fp8_e4m3(v.h, v.h);
        sparse_matmul(v.h, slots.down, mask, down_config, true, DataType::FLOAT32, compute, v.y, indices);
    }

    // ARCH § 5.2's grouped rows, pass by pass; eager, so it follows the passes write_prefill kept.
    void enqueue_prefill(
        int layer, const LayerTables& t, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out) {
        if (prefill_layer != layer) {
            throw std::logic_error("HotExpertFfn: the prefill tables hold another layer's picks: write_picks() first");
        }
        ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
        if (prefill.empty()) {
            return;
        }
        const ttnn::Tensor x_rm = ttnn::untilize(x);
        for (const PassViews& v : prefill) {
            const auto& [gate_config, down_config] = prefill_config(v.group_rows);
            (void)ttnn::embedding(
                v.gather,
                x_rm,
                std::nullopt,
                ttnn::Layout::TILE,
                ttnn::prim::EmbeddingsType::GENERIC,
                std::nullopt,
                std::nullopt,
                v.x_rows);
            ffn(v.ffn, slots, t.mask, v.x, v.weights, gate_config, down_config, v.indices);
            // Back to the rows, one rank at a time: rank k of every row, or 0, into the stage, then added.
            const ttnn::Tensor y_rm = ttnn::untilize(v.y_rows);
            for (const ttnn::Tensor& targets : v.targets) {
                ttnn::zeros_like(stage, std::nullopt, std::nullopt, std::nullopt, std::nullopt, stage);
                ops::write_rows(y_rm, targets, stage, 0);
                ttnn::add(out, ttnn::tilize_with_zero_padding(stage), std::nullopt, std::nullopt, out);
            }
        }
    }

    ttnn::Tensor zeros(const mt::TensorSpec& spec) {
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &device);
        return ttnn::zeros_like(t, std::nullopt, std::nullopt, std::nullopt, std::nullopt, t);
    }

    FfnViews make_views(int s) {
        const auto S = static_cast<std::uint32_t>(s);
        const std::uint64_t inter_pages = std::uint64_t{S} * (kInter / kTile);
        return {
            .gate_out = view(gate_buf, tile_spec(DataType::BFLOAT16, {1, 1, 1, S, kTile, kInter}), 0),
            .up_out = view(up_buf, tile_spec(DataType::BFLOAT16, {1, 1, 1, S, kTile, kInter}), 0),
            .gate = view(gate_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}), 0),
            .up = view(up_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}), 0),
            .gate32 = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, kInter}), 0),
            .up32 = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, kInter}), inter_pages),
            .h = view(h_buf, tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}), 0),
            .y = view(y_buf, tile_spec(DataType::FLOAT32, {1, S, kTile, kDim}), 0)};
    }

    const LayerTables& tables(int layer) const {
        if (!scan_allocated) {
            throw std::logic_error("HotExpertFfn: allocate_scan() has not run");
        }
        if (layer < 0 || static_cast<std::size_t>(layer) >= layers.size()) {
            throw std::out_of_range("HotExpertFfn: layer " + std::to_string(layer) + " outside the allocated layers");
        }
        return layers[layer];
    }

    // The layer's tables for an enqueue() with its slot tensors.
    const LayerTables& tables(int layer, const SlotTensors& slots) const {
        const LayerTables& t = tables(layer);
        if (slots.count != t.slots) {
            throw std::invalid_argument(
                "HotExpertFfn: layer " + std::to_string(layer) + " has " + std::to_string(slots.count) +
                " slots, allocate_scan() was given " + std::to_string(t.slots));
        }
        return t;
    }

    // Writes only the tables whose bytes changed; a non-blocking write copies its payload at the call.
    int write_scan(int layer, std::span<const HotPick> picks) {
        tables(layer);  // the checks
        LayerTables& t = layers[layer];
        const devexp::ScanStage::Changed changed = t.stage.update(picks);
        auto& queue = device.mesh_command_queue(0);
        int writes = 0;
        if (changed.mask) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.mask_bits().data()), t.mask);
            ++writes;
        }
        if (changed.weights) {
            ttnn::copy_to_device(queue, reinterpret_cast<const std::byte*>(t.stage.weight_tiles().data()), t.weights);
            ++writes;
        }
        return writes;
    }

    // ARCH § 5.2's scan mode: every op on the same buffers whatever the picks.
    void enqueue_scan(const LayerTables& t, const SlotTensors& slots, const ttnn::Tensor& x, ttnn::Tensor& out) {
        if (t.slots == 0) {
            ttnn::zeros_like(out, std::nullopt, std::nullopt, std::nullopt, std::nullopt, out);
            return;
        }
        ffn(views.at(t.slots), slots, t.mask, x, t.weights, gate_config, down_config, std::nullopt);
        // The fp32 sum over slots in ascending slot order from +0, as the prefill path adds (slot 0 plus +0, then
        // the others, one path for every S); inactive slots add exactly 0.
        ttnn::add(y_slot[0], 0.0F, std::nullopt, std::nullopt, out);
        for (int s = 1; s < t.slots; ++s) {
            ttnn::add(out, y_slot[s], std::nullopt, std::nullopt, out);
        }
    }
};

HotExpertFfn::HotExpertFfn(ttnn::MeshDevice& device, int max_rows) {
    if (max_rows < static_cast<int>(kTile) || max_rows % kTile != 0) {
        throw std::invalid_argument("HotExpertFfn: max_rows must be a positive multiple of 32");
    }
    state_ = std::make_unique<State>(device, max_rows);
}

HotExpertFfn::~HotExpertFfn() = default;

std::uint64_t HotExpertFfn::scan_bytes(int slots) {
    if (slots < 0) {
        throw std::invalid_argument("HotExpertFfn::scan_bytes: negative slots");
    }
    return kScanBytesPerSlot * static_cast<std::uint64_t>(slots);
}

void HotExpertFfn::allocate_scan(std::span<const std::uint16_t> slots) {
    State& s = *state_;
    if (s.scan_allocated) {
        throw std::logic_error("HotExpertFfn: allocate_scan() runs once");
    }
    const int largest = slots.empty() ? 0 : *std::max_element(slots.begin(), slots.end());
    if (largest > 0) {
        const auto S = static_cast<std::uint32_t>(largest);
        s.gate_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}));
        s.up_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}));
        s.h_buf = s.zeros(tile_spec(DataType::BFLOAT16, {1, S, kTile, kInter}));
        s.y_buf = s.zeros(tile_spec(DataType::FLOAT32, {1, S, kTile, kDim}));
        for (std::uint32_t slot = 0; slot < S; ++slot) {
            s.y_slot.push_back(
                view(s.y_buf, tile_spec(DataType::FLOAT32, {1, 1, kTile, kDim}), std::uint64_t{slot} * (kDim / kTile)));
        }
    }
    for (const std::uint16_t count : slots) {
        LayerTables t;
        t.slots = count;
        t.stage = devexp::ScanStage(count);
        if (count > 0) {
            const std::uint32_t S = count;
            t.mask = s.zeros(mt::TensorSpec(
                ttnn::Shape({1, 1, 1, S}),
                mt::TensorLayout(DataType::BFLOAT16, mt::PageConfig(ttnn::Layout::ROW_MAJOR), mt::MemoryConfig{})));
            t.weights = s.zeros(tile_spec(DataType::FLOAT32, {1, S, kTile, 1}));
            if (!s.views.contains(count)) {
                s.views.emplace(count, s.make_views(count));
            }
        }
        s.layers.push_back(std::move(t));
    }
    if (s.max_rows > static_cast<int>(kTile) && largest > 0) {
        s.allocate_prefill_tables(largest);
    }
    s.scan_allocated = true;
}

int HotExpertFfn::write_picks(int layer, int R, std::span<const HotPick> picks) {
    if (R == static_cast<int>(kTile)) {
        return state_->write_scan(layer, picks);
    }
    if (R == state_->max_rows) {
        return state_->write_prefill(layer, picks);
    }
    throw std::invalid_argument("HotExpertFfn: R must be 32 or max_rows");
}

void HotExpertFfn::enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out) {
    if (slots.form != ExpertForm::native) {
        throw std::invalid_argument(
            "HotExpertFfn: layer " + std::to_string(layer) +
            ": slot tensors in Coded Form; HotExpertFfn reads Native Form");
    }
    const std::uint32_t R = x_fp8.logical_shape().rank() == 4 ? x_fp8.logical_shape()[2] : 0;
    check_tensor(x_fp8, DataType::BFLOAT16, ttnn::Shape({1, 1, R, kDim}), "x_fp8");
    check_tensor(out, DataType::FLOAT32, ttnn::Shape({1, 1, R, kDim}), "out");
    if (R != kTile && static_cast<int>(R) != state_->max_rows) {
        throw std::invalid_argument("HotExpertFfn: x_fp8 must have 32 or max_rows rows");
    }
    const LayerTables& t = state_->tables(layer, slots);
    if (R == kTile) {
        state_->enqueue_scan(t, slots, x_fp8, out);
    } else {
        state_->enqueue_prefill(layer, t, slots, x_fp8, out);
    }
}

void HotExpertFfn::run(
    int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, std::span<const HotPick> picks, ttnn::Tensor& out) {
    const std::uint32_t R = x_fp8.logical_shape().rank() == 4 ? x_fp8.logical_shape()[2] : 0;
    write_picks(layer, static_cast<int>(R), picks);
    enqueue(layer, slots, x_fp8, out);
}

}  // namespace ttiom
