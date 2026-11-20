// SPDX-License-Identifier: Apache-2.0
//
// The path of every value, so that no fp32 value passes through srcA or srcB (docs/architecture.md § 1.4):
// - x (fp32) -> reader RISC -> an fp32 CB -> copy_tile with UnpackToDestFp32 (straight to Dest) -> the SFPU forms hi,
//   x − hi and lo, and x² and its sum, in fp32 Dest -> hi and lo packed to bf16 CBs (bf16-exact values: exact);
// - hi, lo (bf16) and fn_hi, fn_lo (bf16) -> srcB and srcA -> matmul_tiles at HiFi4, every bf16 product exact,
//   accumulated in fp32 Dest;
// - the two fp32 partials of each unit -> packed to an fp32 CB (identity) -> the writer's NoC writes into the
//   reducers' fp32 receive slots -> copy_tile with UnpackToDestFp32 -> SFPU adds, row sum and scale in fp32 -> on a
//   split square reducer, packed fp32 and NoC-written into the projection reducer's slot C, unpacked the same way ->
//   the column multiply in fp32 -> packed fp32 -> mixes.
// The K partition and the order of every sum: partition.hpp.

#include "ttiom/ops/hc_mixes.hpp"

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

#include "ops/hc_mixes/hc_mixes_detail.hpp"
#include "ops/hc_mixes/hc_mixes_kernel_sources.hpp"
#include "ops/hc_mixes/partition.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// Core i of the program, in the order the units are dealt (partition.hpp).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

detail::HcMixesPartition partition_of(const Tensor& streams, std::uint32_t chunks) {
    const CoreCoord grid = streams.device()->compute_with_storage_grid_size();
    return detail::hc_mixes_partition(
        streams.logical_shape()[-2], static_cast<std::uint32_t>(grid.x), static_cast<std::uint32_t>(grid.y), chunks);
}

struct HcMixesDeviceOperation {
    struct operation_attributes_t {
        float norm_eps;
        std::uint32_t chunks;  // 0: the grid's default
        std::uint32_t launch;  // the index of this program's row tiles in HcMixesPartition::launches
    };
    struct tensor_args_t {
        const Tensor& streams;
        const Tensor& fn_hi;
        const Tensor& fn_lo;
        std::optional<Tensor> mixes;  // preallocated by the caller
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // Every runtime argument but the buffer addresses depends only on R, the grid, C and the launch, all in the hash,
    // and the descriptor fast path patches the addresses on a cache hit; so no override_runtime_arguments.
    // Compile-time arguments do not depend on the launch: every launch of a C runs the same kernel binaries.
    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const detail::HcMixesPartition p = partition_of(args.streams, attrs.chunks);
            const detail::HcMixesLaunch& l = p.launches.at(attrs.launch);
            IDevice* device = args.streams.device();
            const CoreCoord grid = device->compute_with_storage_grid_size();
            const CoreRangeSet all = num_cores_to_corerangeset(l.cores, grid, false);
            const std::uint32_t kc = p.chunk_tiles;

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_fn_hi = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_fn_lo = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_hi = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_lo = tt::CBIndex::c_4;
            // A reducer's 2C slots: projection c, Σ x² C + c; on a split projection reducer the scale in slot C.
            constexpr std::uint32_t cb_recv = tt::CBIndex::c_5;
            constexpr std::uint32_t cb_part = tt::CBIndex::c_16;  // a unit's partials: Σ x², projection
            constexpr std::uint32_t cb_out = tt::CBIndex::c_17;
            constexpr std::uint32_t sem_id = 0;        // the partials' writes
            constexpr std::uint32_t scale_sem_id = 1;  // the scale's write to a split projection reducer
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
            // hc_mixes_l1_bytes counts these.
            add_cb(cb_x, tt::DataFormat::Float32, 2 * kc);
            add_cb(cb_fn_hi, tt::DataFormat::Float16_b, 2 * kc);
            add_cb(cb_fn_lo, tt::DataFormat::Float16_b, 2 * kc);
            add_cb(cb_hi, tt::DataFormat::Float16_b, kc);
            add_cb(cb_lo, tt::DataFormat::Float16_b, kc);
            add_cb(cb_recv, tt::DataFormat::Float32, 2 * p.chunks);
            add_cb(cb_part, tt::DataFormat::Float32, 4);
            add_cb(cb_out, tt::DataFormat::Float32, 1);
            for (const std::uint32_t id : {sem_id, scale_sem_id}) {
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
            KernelDescriptor reader = kernel(hc_mixes_kernels::reader);
            reader.compile_time_args = {cb_x, cb_fn_hi, cb_fn_lo, cb_recv, p.chunks, kc, sem_id, scale_sem_id};
            TensorAccessorArgs(*args.streams.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.fn_hi.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.fn_lo.buffer()).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer = kernel(hc_mixes_kernels::writer);
            writer.compile_time_args = {cb_part, cb_out, cb_recv, p.chunks, sem_id, scale_sem_id};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            const auto push_noc_xy = [&](std::uint32_t i) {
                const CoreCoord noc = device->worker_core_from_logical_core(core_at(i, grid));
                writer.common_runtime_args.push_back(
                    (static_cast<std::uint32_t>(noc.x) << 16) | static_cast<std::uint32_t>(noc.y));
            };
            for (std::uint32_t t = 0; t < l.row_tiles; ++t) {
                push_noc_xy(t);  // the projection reducers
            }
            for (std::uint32_t t = 0; t < l.row_tiles; ++t) {
                push_noc_xy(detail::hc_mixes_square_reducer(l, t));
            }

            KernelDescriptor compute = kernel(hc_mixes_kernels::compute);
            compute.compile_time_args = {
                cb_x,
                cb_fn_hi,
                cb_fn_lo,
                cb_hi,
                cb_lo,
                cb_recv,
                cb_part,
                cb_out,
                p.chunks,
                kc,
                std::bit_cast<std::uint32_t>(attrs.norm_eps),
                std::bit_cast<std::uint32_t>(1.0F / static_cast<float>(detail::kHcMixesK))};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[cb_x] = UnpackToDestMode::UnpackToDestFp32;
            to_dest[cb_recv] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            for (std::uint32_t i = 0; i < l.cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                const detail::HcMixesRole r = detail::hc_mixes_role(l, p.chunks, i);
                reader.emplace_runtime_args(
                    core,
                    {args.streams.buffer(),
                     args.fn_hi.buffer(),
                     args.fn_lo.buffer(),
                     l.first[i],
                     l.count[i],
                     r.waits,
                     r.role,
                     l.row_tile0});
                writer.emplace_runtime_args(
                    core, {out.buffer(), l.first[i], l.count[i], r.role, r.tile, l.row_tiles, l.row_tile0});
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{l.count[i], r.role});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output(const std::optional<Tensor>& t) {
        TT_FATAL(t.has_value(), "hc_mixes: the mixes tensor is missing");
        return *t;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            std::bit_cast<std::uint32_t>(attrs.norm_eps),
            attrs.chunks,
            attrs.launch,
            args.streams.tensor_spec(),
            args.fn_hi.tensor_spec(),
            args.fn_lo.tensor_spec(),
            output(args.mixes).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // hc_mixes() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.mixes).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.mixes);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("hc_mixes: " + what);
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
detail::HcMixesPartition validate(
    const Tensor& streams, const Tensor& fn_hi, const Tensor& fn_lo, const Tensor& mixes, std::uint32_t chunks) {
    const std::pair<const char*, const Tensor*> tensors[] = {
        {"streams", &streams}, {"fn_hi", &fn_hi}, {"fn_lo", &fn_lo}, {"mixes", &mixes}};
    for (const auto& [name, t] : tensors) {
        require(t->storage_type() == ttnn::StorageType::DEVICE, std::string(name) + " is not on the device");
    }
    // Before the shapes, so that an aliased tensor is reported as such.
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            require(
                tensors[i].second->buffer() != tensors[j].second->buffer(),
                std::string(tensors[i].first) + " and " + tensors[j].first + " are the same buffer");
        }
    }
    for (const auto& [name, t] : tensors) {
        const std::string n = name;
        require(t->layout() == Layout::TILE, n + " is not in TILE layout");
        require(t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, n + " is not interleaved");
        require(t->device() == streams.device(), n + " is on another device");
    }
    require(streams.dtype() == DataType::FLOAT32, "streams is not FLOAT32");
    require(mixes.dtype() == DataType::FLOAT32, "mixes is not FLOAT32");
    require(fn_hi.dtype() == DataType::BFLOAT16, "fn_hi is not BFLOAT16");
    require(fn_lo.dtype() == DataType::BFLOAT16, "fn_lo is not BFLOAT16");
    const auto& s = streams.logical_shape();
    require(s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[3] == detail::kHcMixesK, "streams is not [1, 1, R, 20480]");
    const std::uint32_t rows = s[2];
    require(rows >= 32 && rows % 32 == 0, "R = " + std::to_string(rows) + " is not a positive multiple of 32");
    require(has_shape(fn_hi, detail::kHcMixesK, 24), "fn_hi is not [20480, 24]");
    require(has_shape(fn_lo, detail::kHcMixesK, 24), "fn_lo is not [20480, 24]");
    for (const Tensor* fn : {&fn_hi, &fn_lo}) {
        require(fn->memory_config().buffer_type() == BufferType::DRAM, "fn_hi and fn_lo must be in DRAM");
    }
    const auto& m = mixes.logical_shape();
    require(
        m.rank() == 4 && m[0] == 1 && m[1] == 1 && m[2] == rows && m[3] == 24,
        "mixes is not [1, 1, " + std::to_string(rows) + ", 24]");
    return partition_of(streams, chunks);  // the chunk override and L1
}

}  // namespace

void detail::hc_mixes(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& mixes,
    std::uint32_t chunks) {
    const detail::HcMixesPartition p = validate(streams, fn_hi, fn_lo, mixes, chunks);
    for (std::uint32_t k = 0; k < p.launches.size(); ++k) {
        ttnn::device_operation::launch<HcMixesDeviceOperation>(
            HcMixesDeviceOperation::operation_attributes_t{norm_eps, chunks, k},
            HcMixesDeviceOperation::tensor_args_t{streams, fn_hi, fn_lo, mixes});
    }
}

void hc_mixes(
    const ttnn::Tensor& streams,
    const ttnn::Tensor& fn_hi,
    const ttnn::Tensor& fn_lo,
    float norm_eps,
    const ttnn::Tensor& mixes) {
    detail::hc_mixes(streams, fn_hi, fn_lo, norm_eps, mixes, 0);
}

}  // namespace ttiom::ops
