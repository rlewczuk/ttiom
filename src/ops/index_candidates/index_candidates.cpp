// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/index_candidates.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/index_candidates/index_candidates_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// Columns per unit (kernels/*.cpp): 4 KiB of bf16, so a decode prefix spreads over one core per row.
constexpr std::uint32_t chunk = 2048;
constexpr std::uint32_t num_ids = 2048;  // candidate blocks per row (candidate_topk_blocks)
constexpr std::uint32_t block = 8;       // candidate_block_size

std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

// Core i of the program (as row_write).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

std::uint32_t rows_of(const Tensor& scores) { return scores.logical_shape()[-2]; }
std::uint32_t width_of(const Tensor& scores) { return scores.logical_shape()[-1]; }

std::uint32_t padded_blocks(std::uint32_t T) { return std::max(num_ids, (T / block + 31) / 32 * 32); }

// Units (row, chunk of C columns), chunk-major: the mask's chunks cover T, the maxima's the nbp blocks.
enum class Op : std::uint8_t { maxima, mask };
std::uint32_t num_units(const Tensor& scores, Op op) {
    const std::uint32_t columns = op == Op::maxima ? padded_blocks(width_of(scores)) * block : width_of(scores);
    return rows_of(scores) * ((columns + chunk - 1) / chunk);
}
// The cores the units are dealt to.
std::uint32_t cores_used(const Tensor& scores, Op op) {
    const CoreCoord grid = scores.device()->compute_with_storage_grid_size();
    return std::min<std::uint32_t>(num_units(scores, op), grid.x * grid.y);
}

// A one-buffer scratch CB on `cores` (raw bytes: the format only sizes the page).
CBDescriptor scratch_cb(std::uint32_t index, std::uint32_t size, const CoreRangeSet& cores) {
    return CBDescriptor{
        .total_size = size,
        .core_ranges = cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<std::uint8_t>(index),
            .data_format = tt::DataFormat::UInt32,
            .page_size = size,
            .tile = std::nullopt,
            .face_geometry = std::nullopt}}},
        .remote_format_descriptors = {},
    };
}

void check_interleaved_rm(const Tensor& t, const char* op, const char* name, DataType dtype) {
    TT_FATAL(t.layout() == Layout::ROW_MAJOR, "{}: {} is not in ROW_MAJOR layout", op, name);
    TT_FATAL(
        t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, "{}: {} is not interleaved", op, name);
    TT_FATAL(t.dtype() == dtype, "{}: {} is {}, not {}", op, name, t.dtype(), dtype);
}

// The checks both ops make of the scores and valid_len.
void check_scores(const Tensor& scores, const Tensor& valid_len, const char* op) {
    check_interleaved_rm(scores, op, "scores", DataType::BFLOAT16);
    check_interleaved_rm(valid_len, op, "valid_len", DataType::UINT32);
    const auto& s = scores.logical_shape();
    TT_FATAL(
        s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= 1 && s[3] >= 32 && s[3] % 32 == 0,
        "{}: scores has shape {}, not [1, 1, B, T] with T a positive multiple of 32",
        op,
        s);
    TT_FATAL(scores.memory_config().buffer_type() == BufferType::DRAM, "{}: scores is not in DRAM", op);
    TT_FATAL(
        valid_len.logical_shape().volume() == 1 && valid_len.memory_config().buffer_type() == BufferType::DRAM,
        "{}: valid_len has shape {}, not one value in DRAM",
        op,
        valid_len.logical_shape());
    TT_FATAL(scores.device() == valid_len.device(), "{}: the tensors are on two devices", op);
}

// The checks both range forms make of the scores, the table and region.
void check_ranges(const Tensor& scores, const RowRanges& ranges, std::uint32_t row_offset, const char* op) {
    check_interleaved_rm(scores, op, "scores", DataType::BFLOAT16);
    check_interleaved_rm(ranges.table, op, "table", DataType::UINT32);
    const auto& s = scores.logical_shape();
    TT_FATAL(
        s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= 1 && s[3] >= 32 && s[3] % 32 == 0,
        "{}: scores has shape {}, not [1, 1, B, T] with T a positive multiple of 32",
        op,
        s);
    TT_FATAL(scores.memory_config().buffer_type() == BufferType::DRAM, "{}: scores is not in DRAM", op);
    const auto& t = ranges.table.logical_shape();
    TT_FATAL(
        t.rank() == 2 && t[1] == 2 && row_offset <= t[0] && s[2] <= t[0] - row_offset &&
            ranges.table.memory_config().buffer_type() == BufferType::DRAM,
        "{}: table has shape {}, not [R, 2] in DRAM with rows {} .. {}",
        op,
        t,
        row_offset,
        row_offset + s[2]);
    TT_FATAL(
        ranges.region > 0 && ranges.region % 32 == 0 && ranges.region <= s[3],
        "{}: region {} is not a positive multiple of 32 up to T = {}",
        op,
        ranges.region,
        s[3]);
    TT_FATAL(scores.device() == ranges.table.device(), "{}: the tensors are on two devices", op);
}

// A range form's units: B rows by the chunks of the region.
std::uint32_t range_units(const Tensor& scores, std::uint32_t region) {
    return rows_of(scores) * ((region + chunk - 1) / chunk);
}
std::uint32_t range_cores(const Tensor& scores, std::uint32_t region) {
    const CoreCoord grid = scores.device()->compute_with_storage_grid_size();
    return std::min<std::uint32_t>(range_units(scores, region), grid.x * grid.y);
}

struct BlockMaximaDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& scores;
        const Tensor& valid_len;
        const Tensor& pin;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // valid_len (align bytes), the pins (B from an index aligned down, rounded up to their alignment), a chunk,
    // its maxima; each part aligned, plus `align` for the CB's start.
    static std::size_t pins_bytes(const tensor_args_t& args) {
        const std::size_t a = args.pin.buffer()->alignment();
        return round_up(round_up((std::size_t{rows_of(args.scores)} + a / 4) * 4, a), noc_alignment());
    }
    static std::size_t scratch_bytes(const tensor_args_t& args) {
        const std::size_t align = noc_alignment();
        return align + align + pins_bytes(args) + (std::size_t{chunk} * 2) +
               round_up(std::size_t{chunk} / block * 2, align);
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const std::uint32_t n = cores_used(args.scores, Op::maxima);
            const CoreRangeSet cores = num_cores_to_corerangeset(n, grid, false);
            constexpr std::uint32_t cb = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(scratch_cb(cb, static_cast<std::uint32_t>(scratch_bytes(args)), cores));

            Buffer* scores = args.scores.buffer();
            Buffer* valid = args.valid_len.buffer();
            Buffer* pin = args.pin.buffer();
            KernelDescriptor k;
            k.kernel_source = index_candidates_kernels::block_maxima;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {
                cb,
                noc_alignment(),
                pin->alignment(),
                static_cast<std::uint32_t>(pins_bytes(args)),
                rows_of(args.scores),
                width_of(args.scores),
                padded_blocks(width_of(args.scores)),
                chunk,
                n,
                num_units(args.scores, Op::maxima)};
            TensorAccessorArgs(*valid).append_to(k.compile_time_args);
            TensorAccessorArgs(*pin).append_to(k.compile_time_args);
            TensorAccessorArgs(*scores).append_to(k.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < n; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {scores, valid, pin, out.buffer(), i, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core, since row_offset is out of the hash and the
        // descriptor fast path would patch only the addresses.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = args.scores.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = cores_used(args.scores, Op::maxima); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));
                a[0] = args.scores.buffer()->address();
                a[1] = args.valid_len.buffer()->address();
                a[2] = args.pin.buffer()->address();
                a[3] = out.buffer()->address();
                a[5] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.scores.tensor_spec(), args.valid_len.tensor_spec(), args.pin.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call (no validate_on_program_cache_hit), so row_offset is checked each time.
    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        constexpr const char* op = "candidate_block_maxima";
        check_scores(args.scores, args.valid_len, op);
        check_interleaved_rm(args.pin, op, "pin", DataType::UINT32);
        const std::uint32_t B = rows_of(args.scores);
        TT_FATAL(
            args.pin.logical_shape().rank() == 1 && attrs.row_offset <= args.pin.logical_shape()[0] &&
                B <= args.pin.logical_shape()[0] - attrs.row_offset,
            "{}: pin has shape {}, which has no rows {} .. {}",
            op,
            args.pin.logical_shape(),
            attrs.row_offset,
            attrs.row_offset + B);
        TT_FATAL(args.scores.device() == args.pin.device(), "{}: the tensors are on two devices", op);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return TensorSpec(
            ttnn::Shape({1, 1, rows_of(args.scores), padded_blocks(width_of(args.scores))}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.scores.device());
    }
};

struct BlockMaximaRangesDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t region = 0;
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& scores;
        const Tensor& table;
        const Tensor& pin;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // The pins as BlockMaximaDeviceOperation reads them.
    static std::size_t pins_bytes(const tensor_args_t& args) {
        const std::size_t a = args.pin.buffer()->alignment();
        return round_up(round_up((std::size_t{rows_of(args.scores)} + a / 4) * 4, a), noc_alignment());
    }
    // A table row (align bytes), the pins, a chunk, its maxima with `align` for their offset; plus `align` for the
    // CB's start.
    static std::size_t scratch_bytes(const tensor_args_t& args) {
        const std::size_t align = noc_alignment();
        return align + align + pins_bytes(args) + (std::size_t{chunk} * 2) +
               round_up(std::size_t{chunk} / block * 2, align) + align;
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const std::uint32_t n = range_cores(args.scores, attrs.region);
            const CoreRangeSet cores = num_cores_to_corerangeset(n, grid, false);
            constexpr std::uint32_t cb = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(scratch_cb(cb, static_cast<std::uint32_t>(scratch_bytes(args)), cores));

            Buffer* scores = args.scores.buffer();
            Buffer* table = args.table.buffer();
            Buffer* pin = args.pin.buffer();
            KernelDescriptor k;
            k.kernel_source = index_candidates_kernels::block_maxima_ranges;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {
                cb,
                noc_alignment(),
                pin->alignment(),
                static_cast<std::uint32_t>(pins_bytes(args)),
                rows_of(args.scores),
                width_of(args.scores),
                attrs.region,
                chunk,
                n,
                range_units(args.scores, attrs.region)};
            TensorAccessorArgs(*table).append_to(k.compile_time_args);
            TensorAccessorArgs(*pin).append_to(k.compile_time_args);
            TensorAccessorArgs(*scores).append_to(k.compile_time_args);
            TensorAccessorArgs(*out.buffer()).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < n; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {scores, table, pin, out.buffer(), i, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core (as BlockMaximaDeviceOperation).
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = args.scores.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = range_cores(args.scores, attrs.region); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));
                a[0] = args.scores.buffer()->address();
                a[1] = args.table.buffer()->address();
                a[2] = args.pin.buffer()->address();
                a[3] = out.buffer()->address();
                a[5] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    // region is fixed per configuration (stride_1), so it is hashed; row_offset is not.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.region, args.scores.tensor_spec(), args.table.tensor_spec(), args.pin.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call (no validate_on_program_cache_hit), so row_offset is checked each time.
    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        constexpr const char* op = "candidate_block_maxima";
        check_ranges(args.scores, {args.table, attrs.region}, attrs.row_offset, op);
        check_interleaved_rm(args.pin, op, "pin", DataType::UINT32);
        const std::uint32_t B = rows_of(args.scores);
        TT_FATAL(
            args.pin.logical_shape().rank() == 1 && attrs.row_offset <= args.pin.logical_shape()[0] &&
                B <= args.pin.logical_shape()[0] - attrs.row_offset,
            "{}: pin has shape {}, which has no rows {} .. {}",
            op,
            args.pin.logical_shape(),
            attrs.row_offset,
            attrs.row_offset + B);
        TT_FATAL(args.scores.device() == args.pin.device(), "{}: the tensors are on two devices", op);
    }

    // v1's output.
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return TensorSpec(
            ttnn::Shape({1, 1, rows_of(args.scores), padded_blocks(width_of(args.scores))}),
            TensorLayout(DataType::BFLOAT16, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttnn::create_device_tensor(compute_output_specs(attrs, args), args.scores.device());
    }
};

struct MaskBlocksDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& scores;  // written in place
        const Tensor& valid_len;
        const Tensor& candidates;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // valid_len (align bytes), a row of candidates, a chunk; plus `align` for the CB's start.
    static std::size_t scratch_bytes() {
        const std::size_t align = noc_alignment();
        return align + align + (std::size_t{num_ids} * 4) + (std::size_t{chunk} * 2);
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const std::uint32_t n = cores_used(args.scores, Op::mask);
            const CoreRangeSet cores = num_cores_to_corerangeset(n, grid, false);
            constexpr std::uint32_t cb = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(scratch_cb(cb, static_cast<std::uint32_t>(scratch_bytes()), cores));

            Buffer* scores = out.buffer();
            Buffer* valid = args.valid_len.buffer();
            Buffer* ids = args.candidates.buffer();
            KernelDescriptor k;
            k.kernel_source = index_candidates_kernels::mask_blocks;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {
                cb,
                noc_alignment(),
                rows_of(args.scores),
                width_of(args.scores),
                chunk,
                n,
                num_units(args.scores, Op::mask)};
            TensorAccessorArgs(*valid).append_to(k.compile_time_args);
            TensorAccessorArgs(*ids).append_to(k.compile_time_args);
            TensorAccessorArgs(*scores).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < n; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {scores, valid, ids, i, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core (as BlockMaximaDeviceOperation).
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = args.scores.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = cores_used(args.scores, Op::mask); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));
                a[0] = out.buffer()->address();
                a[1] = args.valid_len.buffer()->address();
                a[2] = args.candidates.buffer()->address();
                a[4] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.scores.tensor_spec(), args.valid_len.tensor_spec(), args.candidates.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        constexpr const char* op = "mask_candidate_blocks";
        check_scores(args.scores, args.valid_len, op);
        check_interleaved_rm(args.candidates, op, "candidates", DataType::UINT32);
        const auto& c = args.candidates.logical_shape();
        const std::uint32_t B = rows_of(args.scores);
        TT_FATAL(
            c.rank() == 4 && c[0] == 1 && c[1] == 1 && c[3] == num_ids && attrs.row_offset <= c[2] &&
                B <= c[2] - attrs.row_offset,
            "{}: candidates has shape {}, not [1, 1, R, {}] with rows {} .. {}",
            op,
            c,
            num_ids,
            attrs.row_offset,
            attrs.row_offset + B);
        TT_FATAL(args.scores.device() == args.candidates.device(), "{}: the tensors are on two devices", op);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores;
    }
};

struct MaskBlocksRangesDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t region = 0;
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& scores;  // written in place
        const Tensor& table;
        const Tensor& candidates;
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // A table row (align bytes), a row of candidates, a chunk; plus `align` for the CB's start.
    static std::size_t scratch_bytes() {
        const std::size_t align = noc_alignment();
        return align + align + (std::size_t{num_ids} * 4) + (std::size_t{chunk} * 2);
    }

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const std::uint32_t n = range_cores(args.scores, attrs.region);
            const CoreRangeSet cores = num_cores_to_corerangeset(n, grid, false);
            constexpr std::uint32_t cb = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            desc.cbs.push_back(scratch_cb(cb, static_cast<std::uint32_t>(scratch_bytes()), cores));

            Buffer* scores = out.buffer();
            Buffer* table = args.table.buffer();
            Buffer* ids = args.candidates.buffer();
            KernelDescriptor k;
            k.kernel_source = index_candidates_kernels::mask_blocks_ranges;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {
                cb,
                noc_alignment(),
                rows_of(args.scores),
                width_of(args.scores),
                attrs.region,
                chunk,
                n,
                range_units(args.scores, attrs.region)};
            TensorAccessorArgs(*table).append_to(k.compile_time_args);
            TensorAccessorArgs(*ids).append_to(k.compile_time_args);
            TensorAccessorArgs(*scores).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < n; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {scores, table, ids, i, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core (as BlockMaximaDeviceOperation).
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const CoreCoord grid = args.scores.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = range_cores(args.scores, attrs.region); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));
                a[0] = out.buffer()->address();
                a[1] = args.table.buffer()->address();
                a[2] = args.candidates.buffer()->address();
                a[4] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.region, args.scores.tensor_spec(), args.table.tensor_spec(), args.candidates.tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& args) {
        constexpr const char* op = "mask_candidate_blocks";
        check_ranges(args.scores, {args.table, attrs.region}, attrs.row_offset, op);
        check_interleaved_rm(args.candidates, op, "candidates", DataType::UINT32);
        const auto& c = args.candidates.logical_shape();
        const std::uint32_t B = rows_of(args.scores);
        TT_FATAL(
            c.rank() == 4 && c[0] == 1 && c[1] == 1 && c[3] == num_ids && attrs.row_offset <= c[2] &&
                B <= c[2] - attrs.row_offset,
            "{}: candidates has shape {}, not [1, 1, R, {}] with rows {} .. {}",
            op,
            c,
            num_ids,
            attrs.row_offset,
            attrs.row_offset + B);
        TT_FATAL(args.scores.device() == args.candidates.device(), "{}: the tensors are on two devices", op);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores.tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return args.scores;
    }
};

}  // namespace

ttnn::Tensor candidate_block_maxima(
    const ttnn::Tensor& scores, RowRanges ranges, const ttnn::Tensor& pin, std::uint32_t row_offset) {
    return ttnn::device_operation::launch<BlockMaximaRangesDeviceOperation>(
        BlockMaximaRangesDeviceOperation::operation_attributes_t{ranges.region, row_offset},
        BlockMaximaRangesDeviceOperation::tensor_args_t{scores, ranges.table, pin});
}

ttnn::Tensor candidate_block_maxima(
    const ttnn::Tensor& scores, const ttnn::Tensor& valid_len, const ttnn::Tensor& pin, std::uint32_t row_offset) {
    return ttnn::device_operation::launch<BlockMaximaDeviceOperation>(
        BlockMaximaDeviceOperation::operation_attributes_t{row_offset},
        BlockMaximaDeviceOperation::tensor_args_t{scores, valid_len, pin});
}

void mask_candidate_blocks(
    const ttnn::Tensor& scores,
    const ttnn::Tensor& valid_len,
    const ttnn::Tensor& candidates,
    std::uint32_t row_offset) {
    ttnn::device_operation::launch<MaskBlocksDeviceOperation>(
        MaskBlocksDeviceOperation::operation_attributes_t{row_offset},
        MaskBlocksDeviceOperation::tensor_args_t{scores, valid_len, candidates});
}

void mask_candidate_blocks(
    const ttnn::Tensor& scores, RowRanges ranges, const ttnn::Tensor& candidates, std::uint32_t row_offset) {
    ttnn::device_operation::launch<MaskBlocksRangesDeviceOperation>(
        MaskBlocksRangesDeviceOperation::operation_attributes_t{ranges.region, row_offset},
        MaskBlocksRangesDeviceOperation::tensor_args_t{scores, ranges.table, candidates});
}

}  // namespace ttiom::ops
