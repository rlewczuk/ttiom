// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/row_write.hpp"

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
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/row_write/row_write_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// Rows in flight per core (kernels/row_write.cpp).
constexpr std::uint32_t slots = 8;
// The CB bytes per core the op allows itself, leaving most of L1 to L1 tensors.
constexpr std::size_t l1_scratch_budget = std::size_t{512} * 1024;

// The NoC alignment the kernel aligns its L1 scratch and its row-id reads to: the larger of DRAM's and L1's.
std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::size_t row_bytes(const Tensor& t) { return std::size_t{t.logical_shape()[-1]} * t.element_size(); }

std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

// Core i of the program, in the order rows are dealt to cores (as rounding).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

// The cores split_work_to_cores uses for R rows, and the most rows one of them gets.
std::uint32_t cores_used(const Tensor& src) {
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    return std::min<std::uint32_t>(src.logical_shape()[-2], grid.x * grid.y);
}
std::uint32_t max_rows_per_core(const Tensor& src) {
    const std::uint32_t n = cores_used(src);
    return (src.logical_shape()[-2] + n - 1) / n;
}

// The two CBs of each core. ids: a core's slice of `rows`, read in one NoC read from an entry index aligned
// down to the alignment of `rows`, its length rounded up to that alignment (kernels/row_write.cpp). Both get
// `align` more bytes, since the kernel aligns their L1 start up. A slot holds one piece of a row: the whole row
// when `slots` rows fit the budget, else the most aligned bytes that do (0 when the ids leave no room).
struct Scratch {
    std::size_t ids;
    std::size_t piece;
    std::size_t slots;
};
Scratch scratch(const Tensor& src, const Tensor& rows) {
    const std::size_t align = noc_alignment();
    const std::size_t ids_align = rows.buffer()->alignment();
    const std::size_t ids = round_up((std::size_t{max_rows_per_core(src)} + ids_align / 4) * 4, ids_align) + align;
    const std::size_t room = l1_scratch_budget - std::min(l1_scratch_budget, ids + align);
    const std::size_t piece = std::min(row_bytes(src), room / slots / align * align);
    return {.ids = ids, .piece = piece, .slots = slots * piece + align};
}

// Which source rows each core copies: rows [start, start + count) on core, in the order the program uses.
struct CoreWork {
    CoreCoord core;
    std::uint32_t start = 0;
    std::uint32_t count = 0;
};

struct WorkSplit {
    CoreRangeSet cores;
    std::vector<CoreWork> work;
};

WorkSplit split(const Tensor& src) {
    const std::uint32_t num_rows = src.logical_shape()[-2];
    const CoreCoord grid = src.device()->compute_with_storage_grid_size();
    const auto [num_cores, cores, group1, group2, per_core1, per_core2] = split_work_to_cores(grid, num_rows);
    WorkSplit s{.cores = cores, .work = {}};
    for (std::uint32_t i = 0, done = 0; i < num_cores; ++i) {
        const CoreCoord core = core_at(i, grid);
        const std::uint32_t n = group1.contains(core) ? per_core1 : per_core2;
        s.work.push_back({core, done, n});
        done += n;
    }
    return s;
}

struct RowWriteDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t row_offset = 0;
    };
    struct tensor_args_t {
        const Tensor& src;
        const Tensor& rows;
        std::optional<Tensor> dst;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src = args.src.buffer();
            Buffer* rows = args.rows.buffer();
            Buffer* dst = out.buffer();
            const WorkSplit s = split(args.src);
            const Scratch scratch_bytes = scratch(args.src, args.rows);  // fits L1: validated

            constexpr std::uint32_t cb_ids = tt::CBIndex::c_0;
            constexpr std::uint32_t cb_slots = tt::CBIndex::c_1;
            ProgramDescriptor desc;
            // Raw bytes, never touched by an unpacker or packer: the CB format only sizes the page.
            const auto add_cb = [&](std::uint32_t index, std::uint32_t size) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = size,
                    .core_ranges = s.cores,
                    .format_descriptors = {{CBFormatDescriptor{
                        .buffer_index = static_cast<std::uint8_t>(index),
                        .data_format = tt::DataFormat::UInt32,
                        .page_size = size,
                        .tile = std::nullopt,
                        .face_geometry = std::nullopt}}},
                    .remote_format_descriptors = {},
                });
            };
            add_cb(cb_ids, static_cast<std::uint32_t>(scratch_bytes.ids));
            add_cb(cb_slots, static_cast<std::uint32_t>(scratch_bytes.slots));

            KernelDescriptor k;
            k.kernel_source = row_write_kernels::row_write;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = s.cores;
            k.compile_time_args = {
                cb_ids,
                cb_slots,
                slots,
                noc_alignment(),
                rows->alignment(),
                out.logical_shape()[-2],
                static_cast<std::uint32_t>(row_bytes(args.src)),
                static_cast<std::uint32_t>(scratch_bytes.piece)};
            TensorAccessorArgs(*rows).append_to(k.compile_time_args);
            TensorAccessorArgs(*src).append_to(k.compile_time_args);
            TensorAccessorArgs(*dst).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (const CoreWork& w : s.work) {
                k.emplace_runtime_args(w.core, {src, rows, dst, w.start, w.count, attrs.row_offset});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and row_offset of every core, since row_offset is out of the hash and
        // the descriptor fast path would patch only the addresses. start and count depend only on R, which is
        // in the hash.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const std::uint32_t src = args.src.buffer()->address();
            const std::uint32_t rows = args.rows.buffer()->address();
            const std::uint32_t dst = out.buffer()->address();
            const CoreCoord grid = args.src.device()->compute_with_storage_grid_size();
            for (std::uint32_t i = 0, n = cores_used(args.src); i < n; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));  // the one kernel
                a[0] = src;
                a[1] = rows;
                a[2] = dst;
                a[5] = attrs.row_offset;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& dst_of(const tensor_args_t& args) {
        TT_FATAL(args.dst.has_value(), "write_rows: the dst tensor is missing");
        return *args.dst;
    }

    // row_offset stays out, so that calls at every offset share one program.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            args.src.tensor_spec(), args.rows.tensor_spec(), dst_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // Runs on every call: there is no validate_on_program_cache_hit. Host tensors are refused by the framework
    // before this.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t& args) {
        const Tensor& src = args.src;
        const Tensor& rows = args.rows;
        const Tensor& dst = dst_of(args);
        for (const auto& [name, t] : {std::pair{"src", &src}, std::pair{"rows", &rows}, std::pair{"dst", &dst}}) {
            TT_FATAL(t->layout() == Layout::ROW_MAJOR, "write_rows: {} is not in ROW_MAJOR layout", name);
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "write_rows: {} is not interleaved",
                name);
        }
        const auto& s = src.logical_shape();
        const auto& d = dst.logical_shape();
        TT_FATAL(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= 1,
            "write_rows: src has shape {}, not [1, 1, R, W] with R >= 1",
            s);
        TT_FATAL(
            d.rank() == 4 && d[0] == 1 && d[1] == 1 && d[2] >= 1 && d[3] == s[3],
            "write_rows: dst has shape {}, not [1, 1, T, {}] with T >= 1",
            d,
            s[3]);
        TT_FATAL(
            rows.logical_shape().rank() == 1 && rows.logical_shape()[0] == s[2],
            "write_rows: rows has shape {}, not [{}]",
            rows.logical_shape(),
            s[2]);
        TT_FATAL(rows.dtype() == DataType::UINT32, "write_rows: rows is {}, not UINT32", rows.dtype());
        TT_FATAL(dst.dtype() == src.dtype(), "write_rows: dst is {}, src is {}", dst.dtype(), src.dtype());
        TT_FATAL(dst.memory_config().buffer_type() == BufferType::DRAM, "write_rows: dst is not in DRAM");
        TT_FATAL(
            row_bytes(src) % hal::get_dram_alignment() == 0,
            "write_rows: a row of {} bytes is not a multiple of the DRAM alignment {}",
            row_bytes(src),
            hal::get_dram_alignment());
        TT_FATAL(
            src.device() == rows.device() && src.device() == dst.device(),
            "write_rows: the tensors are on two devices");
        TT_FATAL(src.buffer() != dst.buffer(), "write_rows: src and dst are the same buffer");
        const Scratch need = scratch(src, rows);
        TT_FATAL(
            need.piece >= noc_alignment(),
            "write_rows: L1 scratch: {} row ids per core leave no room for {} slots in {} bytes",
            max_rows_per_core(src),
            slots,
            l1_scratch_budget);
    }

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return dst_of(args);
    }
};

}  // namespace

void write_rows(const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst, std::uint32_t row_offset) {
    ttnn::device_operation::launch<RowWriteDeviceOperation>(
        RowWriteDeviceOperation::operation_attributes_t{row_offset},
        RowWriteDeviceOperation::tensor_args_t{src, rows, dst});
}

}  // namespace ttiom::ops
