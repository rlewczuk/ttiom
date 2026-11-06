// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/tile_row_write.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/tile_row_write/tile_row_write_kernel_sources.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t tile_side = 32;
// The CB bytes per core the op allows itself, leaving most of L1 to L1 tensors.
constexpr std::size_t l1_scratch_budget = std::size_t{512} * 1024;

// The NoC alignment the kernel aligns its L1 scratch parts to: the larger of DRAM's and L1's.
std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }

std::size_t row_bytes(const Tensor& t) { return std::size_t{t.logical_shape()[-1]} * t.element_size(); }

// Core i of the program (as row_write).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

// Core (t / 32) % cores_used owns dst tile row t / 32, so no two cores touch one tile.
std::uint32_t cores_used(const Tensor& dst) {
    const CoreCoord grid = dst.device()->compute_with_storage_grid_size();
    return std::min<std::uint32_t>(dst.logical_shape()[-2] / tile_side, grid.x * grid.y);
}

// The one scratch CB of a core (kernels/tile_row_write.cpp): all row ids, rounded up to the alignment of `rows`;
// the W / 32 tiles of one dst tile row; one src row. Each part starts aligned, so the CB gets `align` more bytes.
struct Scratch {
    std::size_t ids, tiles, src, total;
};
Scratch scratch(const Tensor& src, const Tensor& rows, const Tensor& dst) {
    const std::size_t align = noc_alignment();
    Scratch s{
        .ids = round_up(round_up(std::size_t{rows.logical_shape()[-1]} * 4, rows.buffer()->alignment()), align),
        .tiles = round_up(std::size_t{dst.logical_shape()[-1] / tile_side} * dst.buffer()->page_size(), align),
        .src = round_up(row_bytes(src), align),
        .total = 0};
    s.total = s.ids + s.tiles + s.src + align;
    return s;
}

struct TileRowWriteDeviceOperation {
    struct operation_attributes_t {};
    struct tensor_args_t {
        const Tensor& src;
        const Tensor& rows;
        std::optional<Tensor> dst;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    // Every runtime argument but the core index is a buffer address, which the descriptor fast path patches on a
    // cache hit; so no override_runtime_arguments.
    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t&, const tensor_args_t& args, tensor_return_value_t& out) {
            Buffer* src = args.src.buffer();
            Buffer* rows = args.rows.buffer();
            Buffer* dst = out.buffer();
            const CoreCoord grid = out.device()->compute_with_storage_grid_size();
            const std::uint32_t n = cores_used(out);
            const CoreRangeSet cores = num_cores_to_corerangeset(n, grid, false);
            const Scratch s = scratch(args.src, args.rows, out);  // fits L1: validated

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            ProgramDescriptor desc;
            // Raw bytes, never touched by an unpacker or packer: the CB format only sizes the page.
            desc.cbs.push_back(CBDescriptor{
                .total_size = static_cast<std::uint32_t>(s.total),
                .core_ranges = cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = static_cast<std::uint32_t>(s.total),
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            KernelDescriptor k;
            k.kernel_source = tile_row_write_kernels::tile_row_write;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {
                cb_scratch,
                noc_alignment(),
                static_cast<std::uint32_t>(s.ids),
                static_cast<std::uint32_t>(s.tiles),
                rows->alignment(),
                args.src.logical_shape()[-2],
                out.logical_shape()[-2],
                out.logical_shape()[-1] / tile_side,
                static_cast<std::uint32_t>(dst->page_size()),
                out.dtype() == DataType::BFLOAT8_B ? 1U : 0U,
                n};
            TensorAccessorArgs(*rows).append_to(k.compile_time_args);
            TensorAccessorArgs(*src).append_to(k.compile_time_args);
            TensorAccessorArgs(*dst).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < n; ++i) {
                k.emplace_runtime_args(core_at(i, grid), {src, rows, dst, i});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& dst_of(const tensor_args_t& args) {
        TT_FATAL(args.dst.has_value(), "write_tile_rows: the dst tensor is missing");
        return *args.dst;
    }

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
            TT_FATAL(
                t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                "write_tile_rows: {} is not interleaved",
                name);
        }
        TT_FATAL(src.layout() == Layout::ROW_MAJOR, "write_tile_rows: src is not in ROW_MAJOR layout");
        TT_FATAL(rows.layout() == Layout::ROW_MAJOR, "write_tile_rows: rows is not in ROW_MAJOR layout");
        TT_FATAL(dst.layout() == Layout::TILE, "write_tile_rows: dst is not in TILE layout");
        TT_FATAL(src.dtype() == DataType::BFLOAT16, "write_tile_rows: src is {}, not BFLOAT16", src.dtype());
        TT_FATAL(
            dst.dtype() == DataType::BFLOAT16 || dst.dtype() == DataType::BFLOAT8_B,
            "write_tile_rows: dst is {}, not BFLOAT16 or BFLOAT8_B",
            dst.dtype());
        TT_FATAL(rows.dtype() == DataType::UINT32, "write_tile_rows: rows is {}, not UINT32", rows.dtype());
        const auto& s = src.logical_shape();
        const auto& d = dst.logical_shape();
        TT_FATAL(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[2] >= 1,
            "write_tile_rows: src has shape {}, not [1, 1, R, W] with R >= 1",
            s);
        TT_FATAL(
            d.rank() == 4 && d[0] == 1 && d[1] == 1 && d[2] >= tile_side && d[2] % tile_side == 0 &&
                d[3] % tile_side == 0 && d[3] == s[3],
            "write_tile_rows: dst has shape {}, not [1, 1, T, {}] with T and W positive multiples of 32",
            d,
            s[3]);
        TT_FATAL(
            rows.logical_shape().rank() == 1 && rows.logical_shape()[0] == s[2],
            "write_tile_rows: rows has shape {}, not [{}]",
            rows.logical_shape(),
            s[2]);
        TT_FATAL(dst.memory_config().buffer_type() == BufferType::DRAM, "write_tile_rows: dst is not in DRAM");
        TT_FATAL(
            row_bytes(src) % hal::get_dram_alignment() == 0,
            "write_tile_rows: a src row of {} bytes is not a multiple of the DRAM alignment {}",
            row_bytes(src),
            hal::get_dram_alignment());
        TT_FATAL(
            src.device() == rows.device() && src.device() == dst.device(),
            "write_tile_rows: the tensors are on two devices");
        const Scratch need = scratch(src, rows, dst);
        TT_FATAL(
            need.total <= l1_scratch_budget,
            "write_tile_rows: L1 scratch of {} bytes per core ({} row ids, {} bytes of tiles, a src row of {} bytes) "
            "is over {} bytes",
            need.total,
            s[2],
            need.tiles,
            row_bytes(src),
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

void write_tile_rows(const ttnn::Tensor& src, const ttnn::Tensor& rows, const ttnn::Tensor& dst) {
    ttnn::device_operation::launch<TileRowWriteDeviceOperation>(
        TileRowWriteDeviceOperation::operation_attributes_t{},
        TileRowWriteDeviceOperation::tensor_args_t{src, rows, dst});
}

}  // namespace ttiom::ops
