// SPDX-License-Identifier: Apache-2.0
//
// Bitwise equal to hc::pre by construction: the compute kernel runs the SFPU calls of the composite's ttnn::multiply
// (binary_ng's SFPU MUL, fp32 stream 0 times an fp32 column, every CB UnpackToDestFp32, fp32 DST) and ttnn::addcmul
// (the ternary COL_BCAST SFPU kernel, addcmul_tile<Float32> with value 1.0), on the same operands in the same order;
// the composite's slices move bits. Values pass srcA/srcB never (docs/architecture.md § 1.4). hc_post's design, cut
// down (src/ops/hc_post/; its measured choices are kept).
//
// Work unit = output tile (tile row t, column tile c), u = t·Wt + c, dealt to cores in contiguous ranges, so a core
// reads a row's 4 mix tiles only when its row changes; no reduction crosses cores.

#include "ttiom/ops/hc_pre.hpp"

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

#include "ops/hc_pre/hc_pre_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// The kernels' handles: their order in desc.kernels.
constexpr KernelHandle reader_kernel = 0, writer_kernel = 1;  // compute is kernel 2

// Core i of the program, column-major as num_cores_to_corerangeset deals them.
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t tiles_wide(const Tensor& out) { return out.logical_shape()[-1] / tt::constants::TILE_WIDTH; }
std::uint32_t num_units(const Tensor& out) {
    return (out.logical_shape()[-2] / tt::constants::TILE_HEIGHT) * tiles_wide(out);
}

// At least this many units a core while the grid allows (fewer cores read fewer mix tiles): 54 cores at R = 32
// (160 units), the whole grid from R = 96. By opbench at R = 32, the mix in DRAM / in L1, us: 110 cores 20.3 / 15.1,
// 80 19.0 / 15.2, 70 19.5 / 14.4, 60 18.4 / 14.2, 54 17.0 / 13.4, 50 18.2 / 16.0, 45 19.8 / 18.3, 40 22.9 / 21.0,
// 32 15.9 / 15.3; not monotonic, so not tuned further.
constexpr std::uint32_t min_units_per_core = 3;

// The cores used and each one's units: n = min(ceil(units / min_units_per_core), grid), core i gets units/n, the
// first units % n one more.
struct Split {
    std::uint32_t cores, per_core, extra;
    std::uint32_t count(std::uint32_t i) const { return per_core + (i < extra ? 1 : 0); }
};

Split split(const Tensor& out) {
    const CoreCoord grid = out.device()->compute_with_storage_grid_size();
    const std::uint32_t units = num_units(out);
    const std::uint32_t cores =
        std::min<std::uint32_t>(grid.x * grid.y, (units + min_units_per_core - 1) / min_units_per_core);
    return {cores, units / cores, units % cores};
}

struct HcPreDeviceOperation {
    struct operation_attributes_t {};
    struct tensor_args_t {
        const Tensor& streams;
        const Tensor& mix;
        std::optional<Tensor> out;  // preallocated by the caller
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t&, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const Split s = split(out);
            const CoreRangeSet all = num_cores_to_corerangeset(s.cores, grid, false);
            const std::uint32_t Wt = tiles_wide(out);

            constexpr std::uint32_t cb_streams = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_mix = tt::CBIndex::c_1;     // the row's 4 mix tiles, faces 0 and 2 read
            constexpr std::uint32_t cb_filled = tt::CBIndex::c_2;  // the 4 broadcast columns made from them
            constexpr std::uint32_t cb_out = tt::CBIndex::c_16;
            ProgramDescriptor desc;
            constexpr auto f32 = tt::DataFormat::Float32;
            const std::uint32_t page = tt::tile_size(f32);
            const auto add_cb = [&](std::uint32_t index, std::uint32_t pages) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = pages * page,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = f32,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            add_cb(cb_streams, 8);  // two units
            add_cb(cb_mix, 4);
            add_cb(cb_filled, 4);
            add_cb(cb_out, 4);

            const auto kernel = [&](const char* text) {
                KernelDescriptor k;
                k.kernel_source = text;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            KernelDescriptor reader = kernel(hc_pre_kernels::reader);
            reader.compile_time_args = {cb_streams, cb_mix, Wt};
            for (const Tensor* t : {&args.streams, &args.mix}) {
                TensorAccessorArgs(*t->buffer()).append_to(reader.compile_time_args);
            }
            reader.config = ReaderConfigDescriptor{};
            KernelDescriptor writer = kernel(hc_pre_kernels::writer);
            writer.compile_time_args = {cb_out};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            KernelDescriptor compute = kernel(hc_pre_kernels::compute);
            compute.compile_time_args = {cb_streams, cb_mix, cb_filled, cb_out, Wt};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            for (const std::uint32_t cb : {cb_streams, cb_mix, cb_filled}) {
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
                reader.emplace_runtime_args(core, {args.streams.buffer(), args.mix.buffer(), done, n});
                writer.emplace_runtime_args(core, {out.buffer(), done, n});
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{done, n});
                done += n;
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }

        // On a cache hit: the three addresses of every core. The split depends only on the shapes (in the hash).
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t&,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const Split s = split(out);
            for (std::uint32_t i = 0; i < s.cores; ++i) {
                const CoreCoord core = core_at(i, grid);
                auto& r = GetRuntimeArgs(program, reader_kernel, core);
                r[0] = args.streams.buffer()->address();
                r[1] = args.mix.buffer()->address();
                GetRuntimeArgs(program, writer_kernel, core)[0] = out.buffer()->address();
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output(const std::optional<Tensor>& t) {
        TT_FATAL(t.has_value(), "hc_pre: out is missing");
        return *t;
    }

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.streams.tensor_spec(), args.mix.tensor_spec(), output(args.out).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call: there is no validate_on_program_cache_hit. Host tensors are refused by the framework
    // before this.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const std::pair<const char*, const Tensor*> tensors[] = {
            {"streams", &args.streams}, {"pre_mix", &args.mix}, {"out", &output(args.out)}};
        for (const auto& [name, t] : tensors) {
            TT_FATAL(t->storage_type() == ttnn::StorageType::DEVICE, "hc_pre: {} is not on the device", name);
            TT_FATAL(t->device() == args.streams.device(), "hc_pre: {} is on another device", name);
        }
        // Before the shapes, so that an aliased argument is reported as such.
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t j = i + 1; j < 3; ++j) {
                const Buffer* a = tensors[i].second->buffer();
                const Buffer* b = tensors[j].second->buffer();
                TT_FATAL(
                    a != b && (a->address() != b->address() || a->buffer_type() != b->buffer_type()),
                    "hc_pre: {} and {} are the same buffer",
                    tensors[i].first,
                    tensors[j].first);
            }
        }
        for (const auto& [name, t] : tensors) {
            TT_FATAL(t->layout() == Layout::TILE, "hc_pre: {} is not in TILE layout", name);
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED && !t->is_sharded(),
                "hc_pre: {} is not interleaved",
                name);
            TT_FATAL(t->dtype() == DataType::FLOAT32, "hc_pre: {} is {}, not FLOAT32", name, t->dtype());
        }
        const auto& os = output(args.out).logical_shape();
        TT_FATAL(
            os.rank() == 4 && os[0] == 1 && os[1] == 1 && os[2] >= 32 && os[2] % 32 == 0 && os[3] >= 32 &&
                os[3] % 32 == 0,
            "hc_pre: out has shape {}, not [1, 1, R, W] with R >= 32 and W multiples of 32",
            os);
        const std::uint32_t rows = os[2];
        const std::uint32_t widths[] = {4 * os[3], 128};
        for (std::size_t i = 0; i < 2; ++i) {
            const auto& [name, t] = tensors[i];
            const auto& s = t->logical_shape();
            TT_FATAL(
                s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] == rows && s[3] == widths[i],
                "hc_pre: {} has shape {}, not [1, 1, {}, {}]",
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

void hc_pre(const ttnn::Tensor& streams, const ttnn::Tensor& pre_mix, const ttnn::Tensor& out) {
    ttnn::device_operation::launch<HcPreDeviceOperation>(
        HcPreDeviceOperation::operation_attributes_t{}, HcPreDeviceOperation::tensor_args_t{streams, pre_mix, out});
}

}  // namespace ttiom::ops
