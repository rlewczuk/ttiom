// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/rounding.hpp"

#include <bit>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/rounding/rounding_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// Numbered as the compute kernel numbers them.
enum class Variant : std::uint8_t { fp8_e8m0_32 = 0, fp4_e8m0_32 = 1, fp4_e4m3_16 = 2 };

// The compile-time constants of a variant's scale (compute.cpp). For a power-of-two scale, REF computes
// p = fl(max(amax, floor) * c) in IEEE fp32 and k = ceil(log2(p)) from p's bits. amax is a bf16 value
// 1.m * 2^e, and scaling by 2^e is exact for every amax >= floor, so k = e + K(m) with K from the 128 bf16
// mantissas, here computed with the host's IEEE fp32 multiply. K takes two neighbouring values, the larger
// from the mantissa j on.
struct ScaleConstants {
    std::uint32_t floor_bits = 0;
    std::int32_t base = 0;  // biased k = biased e + base (+ 1 from j_mant on)
    std::uint32_t j_mant = 0;
    std::int32_t kfloor = 0;  // biased k of the floor
};

std::int32_t ceil_log2_biased(float p) {
    const auto bits = std::bit_cast<std::uint32_t>(p);
    return static_cast<std::int32_t>(bits >> 23) + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
}

ScaleConstants pow2_constants(float c, float floor) {
    ScaleConstants k{.floor_bits = std::bit_cast<std::uint32_t>(floor)};
    k.kfloor = ceil_log2_biased(floor * c);
    // K(m) for amax = 1.m (biased exponent 127)
    const auto big_k = [c](std::uint32_t m) {
        return ceil_log2_biased(std::bit_cast<float>(0x3F800000U | (m << 16)) * c) - 127;
    };
    k.base = big_k(0);
    std::uint32_t j = 0;
    while (j < 128 && big_k(j) == k.base) {
        ++j;
    }
    for (std::uint32_t m = 0; m < 128; ++m) {
        TT_FATAL(big_k(m) == k.base + (m >= j ? 1 : 0), "rounding: K({}) is not base + (m >= {})", m, j);
    }
    k.j_mant = j << 16;
    return k;
}

ScaleConstants scale_constants(Variant v) {
    switch (v) {
        // kernel.py's Python constants become fp32 in tilelang: fp32(1/448), fp32(1e-4), fp32(1/6)
        case Variant::fp8_e8m0_32: return pow2_constants(static_cast<float>(1.0 / 448.0), 1e-4F);
        case Variant::fp4_e8m0_32: return pow2_constants(static_cast<float>(1.0 / 6.0), 6.0F * 0x1p-126F);
        case Variant::fp4_e4m3_16: return {.floor_bits = std::bit_cast<std::uint32_t>(6.0F * 0x1p-9F)};
    }
    TT_THROW("rounding: unknown variant");
}

struct RoundingDeviceOperation {
    struct operation_attributes_t {
        Variant variant = Variant::fp8_e8m0_32;
    };
    struct tensor_args_t {
        const Tensor& input;
        std::optional<Tensor> output;  // preallocated by the caller; may be input
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src = args.input.buffer();
            Buffer* dst = out.buffer();
            const std::uint32_t num_tiles = args.input.physical_volume() / tt::constants::TILE_HW;
            const CoreCoord grid = args.input.device()->compute_with_storage_grid_size();
            const auto [num_cores, cores, group1, group2, per_core1, per_core2] = split_work_to_cores(grid, num_tiles);
            const CoreRangeSet all = cores;  // a structured binding captured by the lambdas below confuses clang-tidy

            // x, amax and y travel as fp32 between the kernels, so that only identity conversions touch them
            // in the unpacker and the packer; the bf16 pages are the reader's and the writer's scratch.
            constexpr std::uint32_t cb_x = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_amax = tt::CBIndex::c_1;
            constexpr std::uint32_t cb_in = tt::CBIndex::c_2;
            constexpr std::uint32_t cb_out = tt::CBIndex::c_3;
            constexpr std::uint32_t cb_y = tt::CBIndex::c_16;
            ProgramDescriptor desc;
            const auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t pages) {
                const std::uint32_t page = tt::tile_size(fmt);
                desc.cbs.push_back(CBDescriptor{
                    .total_size = pages * page,
                    .core_ranges = all,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = fmt,
                        .page_size = page,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            add_cb(cb_x, tt::DataFormat::Float32, 2);
            add_cb(cb_amax, tt::DataFormat::Float32, 2);
            add_cb(cb_y, tt::DataFormat::Float32, 2);
            add_cb(cb_in, tt::DataFormat::Float16_b, 1);
            add_cb(cb_out, tt::DataFormat::Float16_b, 1);

            const auto kernel = [&](const char* text) {
                KernelDescriptor k;
                k.kernel_source = text;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            KernelDescriptor reader = kernel(kernel_sources::reader);
            reader.compile_time_args = {cb_in, cb_x, cb_amax, attrs.variant == Variant::fp4_e4m3_16 ? 1U : 0U};
            TensorAccessorArgs(*src).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};
            KernelDescriptor writer = kernel(kernel_sources::writer);
            writer.compile_time_args = {cb_y, cb_out};
            TensorAccessorArgs(*dst).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};
            KernelDescriptor compute = kernel(kernel_sources::compute);
            const ScaleConstants k = scale_constants(attrs.variant);
            compute.compile_time_args = {
                static_cast<std::uint32_t>(attrs.variant),
                k.floor_bits,
                static_cast<std::uint32_t>(k.base),
                k.j_mant,
                static_cast<std::uint32_t>(k.kfloor),
                cb_x,
                cb_amax,
                cb_y};
            ComputeConfigDescriptor::UnpackToDestModes to_dest(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            to_dest[cb_x] = UnpackToDestMode::UnpackToDestFp32;
            to_dest[cb_amax] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = ComputeConfigDescriptor{
                .math_fidelity = MathFidelity::HiFi4,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = std::move(to_dest),
                .math_approx_mode = false};

            for (std::uint32_t i = 0, done = 0; i < num_cores; ++i) {
                const CoreCoord core = {i / grid.y, i % grid.y};
                const std::uint32_t n = group1.contains(core) ? per_core1 : per_core2;
                reader.emplace_runtime_args(core, {src, n, done});
                writer.emplace_runtime_args(core, {dst, n, done});
                compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{n});
                done += n;
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& output_of(const tensor_args_t& args) {
        TT_FATAL(args.output.has_value(), "rounding: the output tensor is missing");
        return *args.output;
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const Tensor& in = args.input;
        const Tensor& out = output_of(args);
        TT_FATAL(in.storage_type() == ttnn::StorageType::DEVICE, "rounding: the input is not on the device");
        TT_FATAL(out.storage_type() == ttnn::StorageType::DEVICE, "rounding: the output is not on the device");
        TT_FATAL(in.dtype() == DataType::BFLOAT16, "rounding: the input is {}, not BFLOAT16", in.dtype());
        TT_FATAL(in.layout() == Layout::TILE, "rounding: the input is not in TILE layout");
        TT_FATAL(
            in.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "rounding: the input is not interleaved");
        TT_FATAL(
            in.logical_shape().rank() >= 2, "rounding: the input has rank {}, not >= 2", in.logical_shape().rank());
        TT_FATAL(
            in.logical_shape()[-1] % 32 == 0,
            "rounding: the last dim {} is not a multiple of 32",
            in.logical_shape()[-1]);
        TT_FATAL(out.tensor_spec() == in.tensor_spec(), "rounding: the output's spec differs from the input's");
        TT_FATAL(out.device() == in.device(), "rounding: the output is on another device");
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return output_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return output_of(args);
    }
};

void run(Variant variant, const Tensor& input, const Tensor& output) {
    ttnn::device_operation::launch<RoundingDeviceOperation>(
        RoundingDeviceOperation::operation_attributes_t{variant},
        RoundingDeviceOperation::tensor_args_t{input, output});
}

}  // namespace

void round_fp8_e4m3(const ttnn::Tensor& input, const ttnn::Tensor& output) { run(Variant::fp8_e8m0_32, input, output); }

void round_fp4_e2m1(const ttnn::Tensor& input, const ttnn::Tensor& output, Fp4Scale scale) {
    run(scale == Fp4Scale::E8M0_per32 ? Variant::fp4_e8m0_32 : Variant::fp4_e4m3_16, input, output);
}

}  // namespace ttiom::ops
