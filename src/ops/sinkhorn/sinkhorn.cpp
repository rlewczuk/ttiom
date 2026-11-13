// SPDX-License-Identifier: Apache-2.0
//
// The path of every value, so that no fp32 value passes through srcA or srcB (docs/architecture.md § 1.4):
// - mixes' page (fp32) -> reader RISC, 32-bit word moves into an fp32 CB page in the plane layout below;
// - -> copy_tile from that CB with UnpackToDestFp32 (straight to DST, no srcA) -> the SFPU does all the
//   arithmetic in fp32 DST -> pack_tile into an fp32 CB (an identity conversion);
// - -> writer RISC, word moves into column 0 of 24 output tile pages -> pre, post, comb.
// scale and base reach the SFPU as fp32 bit patterns in the compute kernel's common runtime args, eps as a
// compile-time arg. No FPU operation touches a value.
//
// The plane layout (kernels/reader.cpp): lane L of SFPU vector dst_reg[d] holds L1 tile element
// 64 (d / 2) + 16 (L / 8) + 2 (L % 8) + d % 2 of a tile unpacked to an fp32 DST. The reader puts column c of
// a tile's 32 rows into dst_reg[c], row r in lane r, so every step of the Sinkhorn is lane-wise arithmetic
// between dst_reg[0..23] and one SFPU instruction serves all 32 rows.
//
// The cores (partition.hpp): at small R a tile's work is split by its outputs over S cores, one core pre and post
// (columns 0-7), the others a share of comb's planes each, all from columns 8-23; each core computes only its part.
// The reader's and writer's word moves, not the SFPU, are most of a tile's time, so the split shortens them.

#include "ttiom/ops/sinkhorn.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/sinkhorn/partition.hpp"
#include "ops/sinkhorn/sinkhorn_detail.hpp"
#include "ops/sinkhorn/sinkhorn_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// The kernels' handles: their order in desc.kernels.
constexpr KernelHandle reader_kernel = 0, writer_kernel = 1, compute_kernel = 2;

constexpr std::uint32_t num_common_args = 27;  // scale[3], base[24]

// Core i of the program, in the order tiles are dealt to cores (as rounding).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t num_tiles(const Tensor& mixes) { return mixes.logical_shape()[-2] / tt::constants::TILE_HEIGHT; }

detail::SinkhornPartition partition_of(const Tensor& mixes, std::uint32_t cores_per_tile) {
    const CoreCoord grid = mixes.device()->compute_with_storage_grid_size();
    return detail::sinkhorn_partition(
        num_tiles(mixes), static_cast<std::uint32_t>(grid.x), static_cast<std::uint32_t>(grid.y), cores_per_tile);
}

std::vector<std::uint32_t> common_args(const SinkhornParams& p) {
    std::vector<std::uint32_t> a;
    a.reserve(num_common_args);
    for (const float s : p.scale) {
        a.push_back(std::bit_cast<std::uint32_t>(s));
    }
    for (const float b : p.base) {
        a.push_back(std::bit_cast<std::uint32_t>(b));
    }
    return a;
}

struct SinkhornDeviceOperation {
    struct operation_attributes_t {
        SinkhornParams params;
        std::uint32_t cores_per_tile = 0;  // 0: the default (partition.hpp)
    };
    struct tensor_args_t {
        const Tensor& mixes;
        std::optional<Tensor> pre;  // the outputs, preallocated by the caller
        std::optional<Tensor> post;
        std::optional<Tensor> comb;
    };
    using spec_return_value_t = std::array<TensorSpec, 3>;
    using tensor_return_value_t = std::array<Tensor, 3>;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* mixes = args.mixes.buffer();
            const detail::SinkhornPartition part = partition_of(args.mixes, attrs.cores_per_tile);
            const CoreCoord grid = args.mixes.device()->compute_with_storage_grid_size();
            const CoreRangeSet all =
                num_cores_to_corerangeset(static_cast<std::uint32_t>(part.cores.size()), grid, false);

            constexpr std::uint32_t cb_raw = tt::CBIndex::c_0;       // the reader's scratch: mixes' page
            constexpr std::uint32_t cb_planes = tt::CBIndex::c_1;    // reader -> compute, the plane layout
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;      // compute -> writer, the plane layout
            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_17;  // the writer's output pages, one a plane
            ProgramDescriptor desc;
            const auto add_cb = [&](std::uint32_t index, std::uint32_t pages) {
                const std::uint32_t page = tt::tile_size(tt::DataFormat::Float32);
                desc.cbs.push_back(CBDescriptor{
                    .total_size = pages * page,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = tt::DataFormat::Float32,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            std::uint32_t most_planes = 0;
            for (const detail::SinkhornCore& c : part.cores) {
                most_planes = std::max(most_planes, c.plane_end - c.plane_begin);
            }
            add_cb(cb_raw, 1);
            add_cb(cb_planes, 2);
            add_cb(cb_out, 2);
            add_cb(cb_scratch, most_planes);

            const auto kernel = [&](const char* text) {
                KernelDescriptor k;
                k.kernel_source = text;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            KernelDescriptor reader = kernel(sinkhorn_kernels::reader);
            reader.compile_time_args = {cb_raw, cb_planes};
            TensorAccessorArgs(*mixes).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};
            KernelDescriptor writer = kernel(sinkhorn_kernels::writer);
            writer.compile_time_args = {cb_out, cb_scratch};
            for (Tensor& t : out) {
                TensorAccessorArgs(*t.buffer()).append_to(writer.compile_time_args);
            }
            writer.config = WriterConfigDescriptor{};
            KernelDescriptor compute = kernel(sinkhorn_kernels::compute);
            compute.compile_time_args = {
                cb_planes, cb_out, attrs.params.iters, std::bit_cast<std::uint32_t>(attrs.params.eps)};
            compute.common_runtime_args = common_args(attrs.params);
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[cb_planes] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            for (std::uint32_t i = 0; i < part.cores.size(); ++i) {
                const CoreCoord core = core_at(i, grid);
                const detail::SinkhornCore& c = part.cores[i];
                reader.emplace_runtime_args(core, {mixes, c.tiles, c.first_tile, c.column_begin, c.column_end});
                writer.emplace_runtime_args(
                    core,
                    {out[0].buffer(),
                     out[1].buffer(),
                     out[2].buffer(),
                     c.tiles,
                     c.first_tile,
                     c.plane_begin,
                     c.plane_end});
                compute.runtime_args.emplace_back(
                    core,
                    KernelDescriptor::CoreRuntimeArgs{
                        c.tiles, static_cast<std::uint32_t>(c.pre_post), static_cast<std::uint32_t>(c.comb)});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }

        // On a cache hit: the four addresses of every core and the common args, since scale and base are out
        // of the hash and the descriptor fast path would patch only the addresses. The partition depends only
        // on R and cores_per_tile, which are in the hash.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::uint32_t mixes = args.mixes.buffer()->address();
            const CoreCoord grid = args.mixes.device()->compute_with_storage_grid_size();
            const auto n = static_cast<std::uint32_t>(partition_of(args.mixes, attrs.cores_per_tile).cores.size());
            for (std::uint32_t i = 0; i < n; ++i) {
                const CoreCoord core = core_at(i, grid);
                GetRuntimeArgs(program, reader_kernel, core)[0] = mixes;
                auto& w = GetRuntimeArgs(program, writer_kernel, core);
                for (std::uint32_t j = 0; j < 3; ++j) {
                    w[j] = out[j].buffer()->address();
                }
            }
            auto& c = GetCommonRuntimeArgs(program, compute_kernel);
            const std::vector<std::uint32_t> a = common_args(attrs.params);
            for (std::size_t j = 0; j < a.size(); ++j) {
                c[j] = a[j];
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output(const std::optional<Tensor>& t) {
        TT_FATAL(t.has_value(), "split_sinkhorn: an output tensor is missing");
        return *t;
    }

    // scale and base stay out, so that all call sites share one program per shape.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.cores_per_tile,
            attrs.params.iters,
            std::bit_cast<std::uint32_t>(attrs.params.eps),
            args.mixes.tensor_spec(),
            output(args.pre).tensor_spec(),
            output(args.post).tensor_spec(),
            output(args.comb).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call: there is no validate_on_program_cache_hit. Host tensors are refused by the framework
    // before this.
    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        const std::pair<const char*, const Tensor*> tensors[] = {
            {"mixes", &args.mixes},
            {"pre", &output(args.pre)},
            {"post", &output(args.post)},
            {"comb", &output(args.comb)}};
        for (const auto& [name, t] : tensors) {
            TT_FATAL(t->storage_type() == ttnn::StorageType::DEVICE, "split_sinkhorn: {} is not on the device", name);
        }
        // Before the shapes, so that an aliased output is reported as such.
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = i + 1; j < 4; ++j) {
                TT_FATAL(
                    tensors[i].second->buffer() != tensors[j].second->buffer(),
                    "split_sinkhorn: {} and {} are the same buffer",
                    tensors[i].first,
                    tensors[j].first);
            }
        }
        const auto& m = args.mixes.logical_shape();
        TT_FATAL(
            m.rank() == 4 && m[0] == 1 && m[1] == 1 && m[2] >= 32 && m[2] % 32 == 0 && m[3] == 24,
            "split_sinkhorn: mixes has shape {}, not [1, 1, R, 24] with R >= 32 a multiple of 32",
            m);
        const std::uint32_t rows = m[2];
        const std::uint32_t widths[] = {24, 128, 128, 512};  // the outputs at the column pitch of 32
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& [name, t] = tensors[i];
            const auto& s = t->logical_shape();
            TT_FATAL(
                s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == widths[i],
                "split_sinkhorn: {} has shape {}, not [1, 1, {}, {}]",
                name,
                s,
                rows,
                widths[i]);
            TT_FATAL(t->dtype() == DataType::FLOAT32, "split_sinkhorn: {} is {}, not FLOAT32", name, t->dtype());
            TT_FATAL(t->layout() == Layout::TILE, "split_sinkhorn: {} is not in TILE layout", name);
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "split_sinkhorn: {} is not interleaved",
                name);
            TT_FATAL(t->device() == args.mixes.device(), "split_sinkhorn: {} is on another device", name);
        }
        TT_FATAL(attrs.params.iters >= 1, "split_sinkhorn: iters is 0");
        partition_of(args.mixes, attrs.cores_per_tile);  // the cores_per_tile override
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return {output(args.pre).tensor_spec(), output(args.post).tensor_spec(), output(args.comb).tensor_spec()};
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return {output(args.pre), output(args.post), output(args.comb)};
    }
};

}  // namespace

void detail::split_sinkhorn(
    const ttnn::Tensor& mixes,
    const SinkhornParams& params,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb,
    std::uint32_t cores_per_tile) {
    ttnn::device_operation::launch<SinkhornDeviceOperation>(
        SinkhornDeviceOperation::operation_attributes_t{params, cores_per_tile},
        SinkhornDeviceOperation::tensor_args_t{mixes, pre, post, comb});
}

void split_sinkhorn(
    const ttnn::Tensor& mixes,
    const SinkhornParams& params,
    const ttnn::Tensor& pre,
    const ttnn::Tensor& post,
    const ttnn::Tensor& comb) {
    detail::split_sinkhorn(mixes, params, pre, post, comb, 0);
}

}  // namespace ttiom::ops
