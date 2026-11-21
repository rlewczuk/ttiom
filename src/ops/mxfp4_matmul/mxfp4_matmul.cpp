// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/mxfp4_matmul.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/mxfp4_matmul/mxfp4_matmul_kernel_sources.hpp"
#include "ops/mxfp4_matmul/partition.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

constexpr std::uint32_t kTile = 32;
constexpr std::uint32_t kPageWords = 272;  // a Coded Form page: 1,088 B, two tiles
constexpr std::uint32_t kInTiles = 32;     // cb_in: bfp4_b tiles in flight from the reader to the decode
constexpr std::uint32_t kAlign = 64;       // the select scratch's alignment, the largest NoC alignment

// Core i of the program: logical (i / grid.y, i % grid.y), the order the items are dealt in (partition.hpp).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

// The shapes and sizes of one call, from the validated tensors.
struct Plan {
    bool grouped = false;
    bool x_shared = false;         // scan: x [1, 1, 32, K]
    std::uint32_t select_len = 0;  // S (scan) or n (grouped)
    std::uint32_t slots = 0;       // S
    std::uint32_t mt = 1, kt = 0, nt = 0, kb = 0, nb = 0;
    std::uint32_t slot_pages = 0;    // P
    std::uint32_t select_bytes = 0;  // select's aligned page
    bool out_fp32 = false;
    std::uint32_t cores = 0;
    std::uint32_t max_items = 0;
};

std::uint32_t tile_bytes(tt::DataFormat f) { return tt::tile_size(f); }

struct Cbs {
    std::uint32_t in, w, x, part, count, sel, zero, out;
};

Cbs cb_bytes(const Plan& p) {
    const tt::DataFormat out = p.out_fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    return Cbs{
        .in = kInTiles * tile_bytes(tt::DataFormat::Bfp4_b),
        .w = p.kb * tile_bytes(tt::DataFormat::Bfp8_b),
        .x = 2 * p.mt * p.kb * tile_bytes(tt::DataFormat::Float16_b),
        .part = (p.nb > 1 ? p.max_items * p.mt : 1) * tile_bytes(tt::DataFormat::Float32),
        .count = kAlign,
        .sel = p.select_bytes + kAlign,
        .zero = tile_bytes(out),
        .out = 2 * p.mt * tile_bytes(out),
    };
}

std::uint32_t total(const Cbs& c) { return c.in + c.w + c.x + c.part + c.count + c.sel + c.zero + c.out; }

Plan plan_of(Mxfp4Mode mode, const Tensor& x, const Tensor& w, const Tensor& select, const Tensor& out) {
    Plan p;
    p.grouped = mode == Mxfp4Mode::grouped;
    p.slots = w.logical_shape()[1];
    p.select_len = select.logical_shape()[3];
    p.x_shared = !p.grouped && x.logical_shape()[1] == 1;
    p.mt = x.logical_shape()[2] / kTile;
    p.kt = x.logical_shape()[3] / kTile;
    p.nt = out.logical_shape()[3] / kTile;
    p.kb = detail::mxfp4_block_k(p.kt, p.mt);
    p.nb = p.kt / p.kb;
    p.slot_pages = w.logical_shape()[2];
    p.select_bytes = static_cast<std::uint32_t>(select.buffer()->aligned_page_size());
    p.out_fp32 = out.dtype() == DataType::FLOAT32;
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    p.cores = static_cast<std::uint32_t>(grid.x * grid.y);
    p.max_items = detail::mxfp4_max_items(p.nt, p.cores);
    return p;
}

struct Mxfp4MatmulDeviceOperation {
    struct operation_attributes_t {
        Mxfp4Mode mode = Mxfp4Mode::scan;
    };
    struct tensor_args_t {
        const Tensor& x;
        const Tensor& w;
        const Tensor& select;
        std::optional<Tensor> out;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const Plan p = plan_of(attrs.mode, args.x, args.w, args.select, out);
            auto* dev = args.x.device();
            const CoreCoord grid = dev->compute_with_storage_grid_size();
            std::vector<std::pair<std::uint32_t, std::uint32_t>> coords;
            std::vector<CoreRange> ranges;
            for (std::uint32_t i = 0; i < p.cores; ++i) {
                const CoreCoord v = dev->worker_core_from_logical_core(core_at(i, grid));
                coords.emplace_back(static_cast<std::uint32_t>(v.x), static_cast<std::uint32_t>(v.y));
                ranges.emplace_back(core_at(i, grid), core_at(i, grid));
            }
            const detail::Mxfp4Rect rect = detail::mxfp4_mcast_rect(coords, static_cast<std::uint32_t>(grid.y));
            const CoreRangeSet all(ranges);
            const Cbs bytes = cb_bytes(p);

            ProgramDescriptor desc;
            auto add_cb = [&](std::uint32_t index, tt::DataFormat fmt, std::uint32_t size, std::uint32_t page) {
                desc.cbs.push_back(CBDescriptor{
                    .total_size = size,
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
            constexpr std::uint32_t cb_in = tt::CBIndex::c_0, cb_w = tt::CBIndex::c_1, cb_x = tt::CBIndex::c_2,
                                    cb_part = tt::CBIndex::c_3, cb_count = tt::CBIndex::c_4,
                                    cb_sel_r = tt::CBIndex::c_5, cb_sel_w = tt::CBIndex::c_6,
                                    cb_zero = tt::CBIndex::c_7, cb_out = tt::CBIndex::c_16;
            const tt::DataFormat out_fmt = p.out_fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
            add_cb(cb_in, tt::DataFormat::Bfp4_b, bytes.in, tile_bytes(tt::DataFormat::Bfp4_b));
            add_cb(cb_w, tt::DataFormat::Bfp8_b, bytes.w, tile_bytes(tt::DataFormat::Bfp8_b));
            add_cb(cb_x, tt::DataFormat::Float16_b, bytes.x, tile_bytes(tt::DataFormat::Float16_b));
            add_cb(cb_part, tt::DataFormat::Float32, bytes.part, tile_bytes(tt::DataFormat::Float32));
            add_cb(cb_out, out_fmt, bytes.out, tile_bytes(out_fmt));
            // Raw bytes, never touched by an unpacker or packer: the format only sizes the page.
            add_cb(cb_count, tt::DataFormat::UInt32, bytes.count, bytes.count);
            add_cb(cb_sel_r, tt::DataFormat::UInt32, bytes.sel, bytes.sel);
            add_cb(cb_sel_w, tt::DataFormat::UInt32, bytes.sel, bytes.sel);
            add_cb(cb_zero, out_fmt, bytes.zero, bytes.zero);
            constexpr std::uint32_t sem_ready = 0, sem_valid = 1, sem_one = 2;
            for (const std::uint32_t id : {sem_ready, sem_valid, sem_one}) {
                desc.semaphores.push_back(SemaphoreDescriptor{.id = id, .core_ranges = all, .initial_value = 0});
            }

            const auto kernel = [&](const char* source) {
                KernelDescriptor k;
                k.kernel_source = source;
                k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
                k.core_ranges = all;
                return k;
            };
            const bool shared = p.x_shared && p.nb == 1;
            KernelDescriptor reader = kernel(mxfp4_matmul_kernels::reader);
            reader.compile_time_args = {
                cb_in,
                cb_x,
                cb_count,
                cb_sel_r,
                p.kb,
                p.nb,
                p.mt,
                p.kt,
                p.nt,
                p.slot_pages,
                p.select_len,
                p.grouped ? 1U : 0U,
                p.x_shared ? 1U : 0U,
                p.select_bytes,
                p.cores,
                sem_ready,
                sem_valid,
                sem_one};
            TensorAccessorArgs(*args.w.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.x.buffer()).append_to(reader.compile_time_args);
            TensorAccessorArgs(*args.select.buffer()).append_to(reader.compile_time_args);
            reader.config = ReaderConfigDescriptor{};

            KernelDescriptor writer = kernel(mxfp4_matmul_kernels::writer);
            writer.compile_time_args = {
                cb_out,
                cb_sel_w,
                cb_zero,
                p.mt,
                p.nt,
                p.select_len,
                p.grouped ? 1U : 0U,
                p.select_bytes,
                p.cores,
                tile_bytes(out_fmt)};
            TensorAccessorArgs(*out.buffer()).append_to(writer.compile_time_args);
            TensorAccessorArgs(*args.select.buffer()).append_to(writer.compile_time_args);
            writer.config = WriterConfigDescriptor{};

            KernelDescriptor compute = kernel(mxfp4_matmul_kernels::compute);
            compute.compile_time_args = {
                cb_in,
                cb_w,
                cb_x,
                cb_part,
                cb_out,
                cb_count,
                p.kb,
                p.nb,
                p.mt,
                p.nt,
                p.cores,
                p.grouped ? p.select_len : 0U,
                shared ? 1U : 0U};
            ComputeConfigDescriptor cc{
                .math_fidelity = MathFidelity::LoFi,
                .fp32_dest_acc_en = true,
                .unpack_to_dest_mode = {},
                .math_approx_mode = false};
            cc.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
            cc.unpack_to_dest_mode[cb_part] = UnpackToDestMode::UnpackToDestFp32;
            compute.config = cc;

            const CoreCoord sender = dev->worker_core_from_logical_core(core_at(0, grid));
            for (std::uint32_t i = 0; i < p.cores; ++i) {
                const CoreCoord c = core_at(i, grid);
                reader.emplace_runtime_args(
                    c,
                    {args.w.buffer(),
                     args.x.buffer(),
                     args.select.buffer(),
                     i,
                     i == 0 ? 1U : 0U,
                     static_cast<std::uint32_t>(sender.x),
                     static_cast<std::uint32_t>(sender.y),
                     rect.x0,
                     rect.y0,
                     rect.x1,
                     rect.y1});
                writer.emplace_runtime_args(c, {out.buffer(), args.select.buffer(), i});
                compute.runtime_args.emplace_back(c, KernelDescriptor::CoreRuntimeArgs{i});
            }
            desc.kernels.push_back(std::move(reader));
            desc.kernels.push_back(std::move(writer));
            desc.kernels.push_back(std::move(compute));
            return desc;
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& out_of(const tensor_args_t& args) {
        TT_FATAL(args.out.has_value(), "mxfp4_matmul: the out tensor is missing");
        return *args.out;
    }

    // DESIGN's key (docs/architecture.md § 5.4): the mode, the shapes and out's dtype; never the mask or index
    // values, which the kernels read on the device.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.mode,
            args.x.tensor_spec(),
            args.w.tensor_spec(),
            args.select.tensor_spec(),
            out_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // mxfp4_matmul() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return out_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("mxfp4_matmul: " + what);
    }
}

std::string shape_str(const ttnn::Shape& s) {
    std::string r = "[";
    for (std::int32_t i = 0; std::cmp_less(i, s.rank()); ++i) {
        r += (i != 0 ? ", " : "") + std::to_string(s[i]);
    }
    return r + "]";
}

void validate(Mxfp4Mode mode, const Tensor& x, const Tensor& w, const Tensor& select, const Tensor& out) {
    const bool grouped = mode == Mxfp4Mode::grouped;
    require(mode == Mxfp4Mode::scan || grouped, "unknown mode");
    struct Named {
        const char* name;
        const Tensor* t;
        DataType dtype;
        Layout layout;
    };
    const Named tensors[] = {
        {"x", &x, DataType::BFLOAT16, Layout::TILE},
        {"w", &w, DataType::UINT32, Layout::ROW_MAJOR},
        {"select", &select, grouped ? DataType::UINT16 : DataType::BFLOAT16, Layout::ROW_MAJOR},
        {"out", &out, out.dtype() == DataType::FLOAT32 ? DataType::FLOAT32 : DataType::BFLOAT16, Layout::TILE},
    };
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    for (const Named& n : tensors) {
        const std::string name = n.name;
        if (name != "out") {
            require(n.t->buffer() != out.buffer(), "out and " + name + " are the same buffer");
        }
        require(n.t->device() == x.device(), name + " is on another device");
        require(n.t->logical_shape().rank() == 4, name + " is not of rank 4");
        require(n.t->logical_shape()[0] == 1, name + " " + shape_str(n.t->logical_shape()) + " has dim 0 != 1");
        require(
            n.t->dtype() == n.dtype,
            name + (name == "out" ? " is not BFLOAT16 or FLOAT32"
                                  : (n.dtype == DataType::BFLOAT16 ? " is not BFLOAT16"
                                     : n.dtype == DataType::UINT16 ? " is not UINT16"
                                                                   : " is not UINT32")));
        require(
            n.t->layout() == n.layout,
            name + (n.layout == Layout::TILE ? " is not in TILE layout" : " is not in ROW_MAJOR layout"));
        require(
            n.t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                n.t->memory_config().buffer_type() == BufferType::DRAM,
            name + " is not DRAM interleaved");
    }
    const auto& xs = x.logical_shape();
    const auto& ws = w.logical_shape();
    const auto& ss = select.logical_shape();
    const auto& os = out.logical_shape();
    const std::uint32_t slots = ws[1], k = xs[3], n_out = os[3];
    require(slots >= 1 && ws[3] == kPageWords, "w " + shape_str(ws) + " is not [1, S, P, 272] with S >= 1");
    require(ss[1] == 1 && ss[2] == 1 && ss[3] >= 1, "select " + shape_str(ss) + " is not [1, 1, 1, len]");
    require(k > 0 && k % 64 == 0, "x " + shape_str(xs) + ": K = " + std::to_string(k) + " is not a multiple of 64");
    require(
        n_out > 0 && n_out % kTile == 0,
        "out " + shape_str(os) + ": N = " + std::to_string(n_out) + " is not a multiple of 32");
    if (grouped) {
        const std::uint32_t groups = ss[3], mg = xs[2];
        require(mg == 32 || mg == 64 || mg == 128, "x " + shape_str(xs) + ": Mg is not 32, 64 or 128");
        require(xs[1] == groups, "x " + shape_str(xs) + " has not select's " + std::to_string(groups) + " groups");
        require(
            os[1] == groups && os[2] == mg, "out " + shape_str(os) + " is not [1, n, Mg, N] for x " + shape_str(xs));
    } else {
        require(ss[3] == slots, "select " + shape_str(ss) + " is not [1, 1, 1, S] for w " + shape_str(ws));
        require(xs[2] == kTile, "x " + shape_str(xs) + " has not 32 rows");
        require(xs[1] == 1 || xs[1] == slots, "x " + shape_str(xs) + " is neither [1, 1, 32, K] nor [1, S, 32, K]");
        require(os[1] == slots && os[2] == kTile, "out " + shape_str(os) + " is not [1, S, 32, N]");
    }
    require(
        std::uint64_t{ws[2]} * 2048 == std::uint64_t{n_out} * k,
        "w " + shape_str(ws) + " has " + std::to_string(ws[2]) +
            " pages a slot, not N·K / 2048 = " + std::to_string(std::uint64_t{n_out} * k / 2048) + " for x's K " +
            std::to_string(k) + " and out's N " + std::to_string(n_out));
    const Plan p = plan_of(mode, x, w, select, out);
    const std::uint64_t l1 =
        x.device()->l1_size_per_core() - x.device()->allocator()->get_base_allocator_addr(HalMemType::L1);
    require(
        total(cb_bytes(p)) <= l1,
        "x " + shape_str(xs) + " and out " + shape_str(os) + " need " + std::to_string(total(cb_bytes(p))) +
            " B of L1 a core, over " + std::to_string(l1));
}

}  // namespace

void mxfp4_matmul(Mxfp4Mode mode, const Tensor& x, const Tensor& w, const Tensor& select, const Tensor& out) {
    validate(mode, x, w, select, out);
    ttnn::device_operation::launch<Mxfp4MatmulDeviceOperation>(
        Mxfp4MatmulDeviceOperation::operation_attributes_t{mode},
        Mxfp4MatmulDeviceOperation::tensor_args_t{x, w, select, out});
}

}  // namespace ttiom::ops
