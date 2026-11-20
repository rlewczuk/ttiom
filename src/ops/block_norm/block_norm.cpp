// SPDX-License-Identifier: Apache-2.0
//
// The path of every value, so that no fp32 value passes through srcA or srcB (docs/architecture.md § 1.4):
// - x (fp32) -> reader RISC -> an fp32 CB -> copy_tile with UnpackToDestFp32 (straight to Dest) -> x² and its sum on
//   the SFPU, row-reduced (row_sum) -> packed fp32 (identity) -> the writer's NoC write into the reducer's fp32
//   receive slot -> copy_tile with UnpackToDestFp32 -> SFPU adds, · fp32(1/W), + eps, rsqrt -> packed fp32 -> the
//   writer's NoC writes into the scale slots of the row's units;
// - weight (bf16) -> reader RISC: row 0 of each tile widened << 16 (exact) into an fp32 CB;
// - x, the scale and the widened weight -> copy_tile with UnpackToDestFp32 -> x · s (column broadcast), · weight (row
//   broadcast) on the SFPU in fp32, typecast fp32 -> bf16 to nearest even in Dest -> packed bf16 (exact) -> out.
// The W partition and the order of every sum: partition.hpp.

#include "ttiom/ops/block_norm.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/block_norm/block_norm_detail.hpp"
#include "ops/block_norm/block_norm_kernel_sources.hpp"
#include "ops/block_norm/partition.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// Core i of the program, in the order the units are dealt (partition.hpp).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

detail::BlockNormPartition partition_of(const Tensor& in, std::uint32_t chunks) {
    const CoreCoord grid = in.device()->compute_with_storage_grid_size();
    return detail::block_norm_partition(
        in.logical_shape()[-2],
        in.logical_shape()[-1],
        static_cast<std::uint32_t>(grid.x),
        static_cast<std::uint32_t>(grid.y),
        chunks);
}

std::uint32_t noc_xy(IDevice* device, const CoreCoord& logical) {
    const CoreCoord noc = device->worker_core_from_logical_core(logical);
    return (static_cast<std::uint32_t>(noc.x) << 16) | static_cast<std::uint32_t>(noc.y);
}

struct BlockNormDeviceOperation {
    struct operation_attributes_t {
        float eps;
        std::uint32_t chunks;  // 0: the default
        std::uint32_t launch;  // the index of this program's row tiles in BlockNormPartition::launches
    };
    struct tensor_args_t {
        const Tensor& in;
        const Tensor& weight;
        std::optional<Tensor> out;  // preallocated by the caller
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // Every runtime argument but the buffer addresses depends only on R, W, the grid, C and the launch, all in the
    // hash, and the descriptor fast path patches the addresses on a cache hit; so no override_runtime_arguments.
    // Compile-time arguments do not depend on the launch: every launch of a (W, C) runs the same kernel binaries.
    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const detail::BlockNormPartition p = partition_of(args.in, attrs.chunks);
            const detail::BlockNormLaunch& l = p.launches.at(attrs.launch);
            const std::uint32_t page_offset = l.row_tile0 * p.width_tiles;  // the launch's first x and out page
            IDevice* device = args.in.device();
            const CoreCoord grid = device->compute_with_storage_grid_size();
            const CoreRangeSet all = num_cores_to_corerangeset(l.cores, grid, false);
            const std::uint32_t kc = p.chunk_tiles;
            const std::uint32_t group = detail::block_norm_group(kc);

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_wraw = tt::CBIndex::c_1;   // the reader's scratch: raw bf16 weight tiles
            constexpr std::uint32_t cb_w = tt::CBIndex::c_2;      // row 0 of the weight tiles, fp32
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_3;   // the reducer's C slots, one per chunk
            constexpr std::uint32_t cb_scale = tt::CBIndex::c_4;  // one slot per unit of this core, from its reducer
            constexpr std::uint32_t cb_part = tt::CBIndex::c_16;
            constexpr std::uint32_t cb_s = tt::CBIndex::c_17;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_18;
            constexpr std::uint32_t sem_partials = 0;
            constexpr std::uint32_t sem_scales = 1;
            ProgramDescriptor desc;
            const auto add_cb = [&](std::uint32_t index, tt::DataFormat format, std::uint32_t pages) {
                const std::uint32_t page = tt::tile_size(format);
                desc.cbs.push_back(CBDescriptor{
                    .total_size = pages * page,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = format,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            // block_norm_l1_bytes counts these.
            add_cb(cb_x, tt::DataFormat::Float32, kc);
            add_cb(cb_wraw, tt::DataFormat::Float16_b, group);
            add_cb(cb_w, tt::DataFormat::Float32, 2 * group);
            add_cb(cb_out, tt::DataFormat::Float16_b, 2 * group);
            add_cb(cb_part, tt::DataFormat::Float32, 2);
            add_cb(cb_recv, tt::DataFormat::Float32, p.chunks);
            add_cb(cb_s, tt::DataFormat::Float32, 1);
            add_cb(cb_scale, tt::DataFormat::Float32, p.chunks);
            for (const std::uint32_t id : {sem_partials, sem_scales}) {
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = id, .core_type = tt::CoreType::WORKER, .core_ranges = all, .initial_value = 0});
            }

            const auto kernel = [&](const char* text) {
                KernelDescriptor k;
                k.kernel_source = text;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            KernelDescriptor reader = kernel(block_norm_kernels::reader);
            reader.compile_time_args = {
                cb_x, cb_wraw, cb_w, cb_recv, cb_scale, p.chunks, kc, p.width_tiles, group, sem_partials, sem_scales};
            TensorAccessorArgs(*args.in.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.weight.buffer()).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer = kernel(block_norm_kernels::writer);
            writer.compile_time_args = {
                cb_part, cb_s, cb_out, cb_recv, cb_scale, p.chunks, kc, p.width_tiles, group, sem_partials, sem_scales};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            for (std::uint32_t t = 0; t < l.row_tiles; ++t) {
                writer.common_runtime_args.push_back(noc_xy(device, core_at(t, grid)));
            }

            KernelDescriptor compute = kernel(block_norm_kernels::compute);
            compute.compile_time_args = {
                cb_x,
                cb_w,
                cb_recv,
                cb_scale,
                cb_part,
                cb_s,
                cb_out,
                p.chunks,
                kc,
                std::bit_cast<std::uint32_t>(attrs.eps),
                std::bit_cast<std::uint32_t>(1.0F / static_cast<float>(args.in.logical_shape()[-1]))};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (const std::uint32_t cb : {cb_x, cb_w, cb_recv, cb_scale}) {
                to_dest[cb] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            // The owner core of each unit, so that a reducer knows where its row's scale slots are.
            std::vector<std::uint32_t> owner(static_cast<std::size_t>(l.row_tiles) * p.chunks);
            for (std::uint32_t i = 0; i < l.cores; ++i) {
                for (std::uint32_t u = l.first[i]; u < l.first[i] + l.count[i]; ++u) {
                    owner[u] = i;
                }
            }
            for (std::uint32_t i = 0; i < l.cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                const std::uint32_t reduces = i < l.row_tiles ? 1 : 0;
                reader.emplace_runtime_args(
                    core, {args.in.buffer(), args.weight.buffer(), l.first[i], l.count[i], reduces, page_offset});
                // Then on reducer t, per chunk c: unit u = t·C + c's core (NoC xy) and its slot there.
                std::vector<std::variant<std::uint32_t, Buffer*>> w{
                    out.buffer(), l.first[i], l.count[i], reduces, page_offset};
                if (reduces != 0) {
                    for (std::uint32_t c = 0; c < p.chunks; ++c) {
                        const std::uint32_t u = (i * p.chunks) + c;
                        w.emplace_back(noc_xy(device, core_at(owner[u], grid)));
                        w.emplace_back(u - l.first[owner[u]]);
                    }
                }
                writer.emplace_runtime_args(core, w);
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{l.count[i], reduces});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output(const std::optional<Tensor>& t) {
        TT_FATAL(t.has_value(), "block_norm: the out tensor is missing");
        return *t;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            std::bit_cast<std::uint32_t>(attrs.eps),
            attrs.chunks,
            attrs.launch,
            args.in.tensor_spec(),
            args.weight.tensor_spec(),
            output(args.out).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // block_norm() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.out).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.out);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("block_norm: " + what);
    }
}

// [1, ..., 1, rows, cols]
bool has_shape(const Tensor& t, std::uint32_t rows, std::uint32_t cols) {
    const auto& s = t.logical_shape();
    if (s.rank() < 2 || s[-2] != rows || s[-1] != cols) {
        return false;
    }
    for (int i = 0; i + 2 < static_cast<int>(s.rank()); ++i) {
        if (s[i] != 1) {
            return false;
        }
    }
    return true;
}

// The partition, for the launches.
detail::BlockNormPartition validate(const Tensor& in, const Tensor& weight, const Tensor& out, std::uint32_t chunks) {
    const std::pair<const char*, const Tensor*> tensors[] = {{"in", &in}, {"weight", &weight}, {"out", &out}};
    for (const auto& [name, t] : tensors) {
        require(t->storage_type() == ttnn::StorageType::DEVICE, std::string(name) + " is not on the device");
    }
    // Before the shapes, so that an aliased tensor is reported as such.
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = i + 1; j < 3; ++j) {
            require(
                tensors[i].second->buffer() != tensors[j].second->buffer(),
                std::string(tensors[i].first) + " and " + tensors[j].first + " are the same buffer");
        }
    }
    for (const auto& [name, t] : tensors) {
        const std::string n = name;
        require(t->layout() == Layout::TILE, n + " is not in TILE layout");
        require(t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, n + " is not interleaved");
        require(t->device() == in.device(), n + " is on another device");
    }
    require(in.dtype() == DataType::FLOAT32, "in is not FLOAT32");
    require(weight.dtype() == DataType::BFLOAT16, "weight is not BFLOAT16");
    require(out.dtype() == DataType::BFLOAT16, "out is not BFLOAT16");
    const auto& s = in.logical_shape();
    require(s.rank() == 4 && s[0] == 1 && s[1] == 1, "in is not [1, 1, R, W]");
    const std::uint32_t rows = s[2];
    const std::uint32_t width = s[3];
    require(rows >= 32 && rows % 32 == 0, "in: R = " + std::to_string(rows) + " is not a positive multiple of 32");
    require(width >= 32 && width % 32 == 0, "in: W = " + std::to_string(width) + " is not a positive multiple of 32");
    const auto& o = out.logical_shape();
    require(
        o.rank() == 4 && o[0] == 1 && o[1] == 1 && o[2] == rows && o[3] == width,
        "out is not [1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]");
    require(has_shape(weight, 1, width), "weight is not [1, " + std::to_string(width) + "]");
    return partition_of(in, chunks);  // the chunk override and L1
}

}  // namespace

void detail::block_norm(
    const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out, std::uint32_t chunks) {
    const detail::BlockNormPartition p = validate(in, weight, out, chunks);
    for (std::uint32_t k = 0; k < p.launches.size(); ++k) {
        ttnn::device_operation::launch<BlockNormDeviceOperation>(
            BlockNormDeviceOperation::operation_attributes_t{eps, chunks, k},
            BlockNormDeviceOperation::tensor_args_t{in, weight, out});
    }
}

void block_norm(const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out) {
    detail::block_norm(in, weight, eps, out, 0);
}

}  // namespace ttiom::ops
