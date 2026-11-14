// SPDX-License-Identifier: Apache-2.0
//
// Bitwise equal to hc::post by construction: the compute kernel runs the SFPU calls of the composite's
// ttnn::multiply (binary_ng's SFPU MUL, x bf16 or fp32 times an fp32 column, every CB UnpackToDestFp32, fp32 DST)
// and ttnn::addcmul (the ternary COL_BCAST SFPU kernel, addcmul_tile<Float32> with value 1.0), on the same operands
// in the same order; the composite's slices, concat and copy move bits. Values pass srcA/srcB never
// (docs/architecture.md § 1.4).
//
// Work unit = (tile row t, column tile c), u = t·Wt + c, dealt to cores in contiguous ranges, so a core reads a
// row's 20 mix tiles only when its row changes; no reduction crosses cores.

#include "ttiom/ops/hc_post.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/hc_post/hc_post_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// The kernels' handles: their order in desc.kernels.
constexpr KernelHandle reader_kernel = 0, writer_kernel = 1;  // compute is kernel 2

// Core i of the program, column-major as num_cores_to_corerangeset deals them.
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t tiles_wide(const Tensor& x) { return x.logical_shape()[-1] / tt::constants::TILE_WIDTH; }
std::uint32_t num_units(const Tensor& x) {
    return (x.logical_shape()[-2] / tt::constants::TILE_HEIGHT) * tiles_wide(x);
}

// The cores used and each one's units: n = min(units, grid), core i gets units/n, the first units % n one more.
// (Fewer cores at R = 32, so fewer mix reads, was 5 us faster with the mixes in DRAM and 3-7 us slower with them in
// L1, by opbench: no cap.)
struct Split {
    std::uint32_t cores, per_core, extra;
    std::uint32_t count(std::uint32_t i) const { return per_core + (i < extra ? 1 : 0); }
};

Split split(const Tensor& x) {
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    const std::uint32_t units = num_units(x);
    const std::uint32_t cores = std::min<std::uint32_t>(grid.x * grid.y, units);
    return {cores, units / cores, units % cores};
}

struct HcPostDeviceOperation {
    struct operation_attributes_t {};
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& residual;
        const Tensor& post;
        const Tensor& comb;
        std::optional<Tensor> out;  // preallocated by the caller
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t&, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = args.x.device()->compute_with_storage_grid_size();
            const Split s = split(args.x);
            const CoreRangeSet all = num_cores_to_corerangeset(s.cores, grid, false);
            const std::uint32_t Wt = tiles_wide(args.x);

            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_res = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_mix = tt::CBIndex::c_2;     // the row's 20 mix tiles, faces 0 and 2 read
            constexpr std::uint32_t cb_filled = tt::CBIndex::c_3;  // the 20 broadcast columns made from them
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            ProgramDescriptor desc;
            const auto add_cb = [&](std::uint32_t index, std::uint32_t pages, tt::DataFormat format) {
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
            constexpr auto f32 = tt::DataFormat::Float32;
            add_cb(cb_x, 2, datatype_to_dataformat_converter(args.x.dtype()));
            add_cb(cb_res, 8, f32);
            add_cb(cb_mix, 20, f32);
            add_cb(cb_filled, 20, f32);
            add_cb(cb_out, 8, f32);

            const auto kernel = [&](const char* text) {
                KernelDescriptor k;
                k.kernel_source = text;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            KernelDescriptor reader = kernel(hc_post_kernels::reader);
            reader.compile_time_args = {cb_x, cb_res, cb_mix, Wt};
            for (const Tensor* t : {&args.x, &args.residual, &args.post, &args.comb}) {
                TensorAccessorArgs(*t->buffer()).append_to(reader.compile_time_args);
            }
            reader.config = ReaderConfigDescriptor{};
            KernelDescriptor writer = kernel(hc_post_kernels::writer);
            writer.compile_time_args = {cb_out, Wt};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            KernelDescriptor compute = kernel(hc_post_kernels::compute);
            compute.compile_time_args = {cb_x, cb_res, cb_mix, cb_filled, cb_out, Wt};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (const std::uint32_t cb : {cb_x, cb_res, cb_mix, cb_filled}) {
                to_dest[cb] = UnpackToDestMode::UnpackToDestFp32;
            }
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            for (std::uint32_t i = 0, done = 0; i < s.cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                const std::uint32_t n = s.count(i);
                reader.emplace_runtime_args(
                    core, {args.x.buffer(), args.residual.buffer(), args.post.buffer(), args.comb.buffer(), done, n});
                writer.emplace_runtime_args(core, {out.buffer(), done, n});
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{done, n});
                done += n;
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }

        // On a cache hit: the five addresses of every core. The split depends only on the shapes (in the hash).
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t&,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = args.x.device()->compute_with_storage_grid_size();
            const Split s = split(args.x);
            const std::uint32_t addresses[] = {
                args.x.buffer()->address(),
                args.residual.buffer()->address(),
                args.post.buffer()->address(),
                args.comb.buffer()->address()};
            for (std::uint32_t i = 0; i < s.cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                auto& r = GetRuntimeArgs(program, reader_kernel, core);
                for (std::size_t k = 0; k < 4; ++k) {
                    r[k] = addresses[k];
                }
                GetRuntimeArgs(program, writer_kernel, core)[0] = out.buffer()->address();
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output(const std::optional<Tensor>& t) {
        TT_FATAL(t.has_value(), "hc_post: out is missing");
        return *t;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.x.tensor_spec(),
            args.residual.tensor_spec(),
            args.post.tensor_spec(),
            args.comb.tensor_spec(),
            output(args.out).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call: there is no validate_on_program_cache_hit. Host tensors are refused by the framework
    // before this.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const std::pair<const char*, const Tensor*> tensors[] = {
            {"x", &args.x},
            {"residual", &args.residual},
            {"post_mix", &args.post},
            {"comb", &args.comb},
            {"out", &output(args.out)}};
        for (const auto& [name, t] : tensors) {
            TT_FATAL(t->storage_type() == ttnn::StorageType::DEVICE, "hc_post: {} is not on the device", name);
            TT_FATAL(t->device() == args.x.device(), "hc_post: {} is on another device", name);
        }
        // Before the shapes, so that an aliased argument is reported as such.
        for (std::size_t i = 0; i < 5; ++i) {
            for (std::size_t j = i + 1; j < 5; ++j) {
                const Buffer* a = tensors[i].second->buffer();
                const Buffer* b = tensors[j].second->buffer();
                TT_FATAL(
                    a != b && (a->address() != b->address() || a->buffer_type() != b->buffer_type()),
                    "hc_post: {} and {} are the same buffer",
                    tensors[i].first,
                    tensors[j].first);
            }
        }
        for (const auto& [name, t] : tensors) {
            TT_FATAL(t->layout() == Layout::TILE, "hc_post: {} is not in TILE layout", name);
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && !t->is_sharded(),
                "hc_post: {} is not interleaved",
                name);
            const bool bf16_ok = t == &args.x && t->dtype() == DataType::BFLOAT16;
            TT_FATAL(
                t->dtype() == DataType::FLOAT32 || bf16_ok,
                "hc_post: {} is {}, not {}",
                name,
                t->dtype(),
                t == &args.x ? "BFLOAT16 or FLOAT32" : "FLOAT32");
        }
        const auto& xs = args.x.logical_shape();
        TT_FATAL(
            xs.rank() == 4 && xs[0] == 1 && xs[1] == 1 && xs[2] >= 32 && xs[2] % 32 == 0 && xs[3] >= 32 &&
                xs[3] % 32 == 0,
            "hc_post: x has shape {}, not [1, 1, R, W] with R >= 32 and W multiples of 32",
            xs);
        const std::uint32_t rows = xs[2];
        const std::uint32_t widths[] = {xs[3], 4 * xs[3], 128, 512, 4 * xs[3]};
        for (std::size_t i = 1; i < 5; ++i) {
            const auto& [name, t] = tensors[i];
            const auto& s = t->logical_shape();
            TT_FATAL(
                s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == widths[i],
                "hc_post: {} has shape {}, not [1, 1, {}, {}]",
                name,
                s,
                rows,
                widths[i]);
        }
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.out).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return output(args.out);
    }
};

}  // namespace

void hc_post(
    const ttnn::Tensor& x,
    const ttnn::Tensor& residual,
    const ttnn::Tensor& post_mix,
    const ttnn::Tensor& comb,
    const ttnn::Tensor& out) {
    ttnn::device_operation::launch<HcPostDeviceOperation>(
        HcPostDeviceOperation::operation_attributes_t{},
        HcPostDeviceOperation::tensor_args_t{x, residual, post_mix, comb, out});
}

}  // namespace ttiom::ops
