// SPDX-License-Identifier: Apache-2.0

#include "ttiom/ops/index_list.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device_operation.hpp>
#include <ttnn/tensor/tensor_utils.hpp>

#include "ops/index_list/index_list_detail.hpp"
#include "ops/index_list/index_list_kernel_sources.hpp"
#include "ops/index_list/partition.hpp"

namespace ttiom::ops {

namespace {

using namespace tt::tt_metal;
using ttnn::Tensor;

// The NoC alignment the kernel aligns its L1 scratch to: the larger of DRAM's and L1's. Every offset it reads or
// writes at is a multiple of 64 B, which this must divide.
std::uint32_t noc_alignment() { return std::max(hal::get_dram_alignment(), hal::get_l1_alignment()); }

// Core i of the program, in the order the units are dealt (partition.hpp).
CoreCoord core_at(std::uint32_t i, const CoreCoord& grid) { return {i / grid.y, i % grid.y}; }

detail::IndexListPartition partition_of(const Tensor& perm, std::uint32_t chunks) {
    const CoreCoord grid = perm.device()->compute_with_storage_grid_size();
    return detail::index_list_partition(
        perm.logical_shape()[-2], static_cast<std::uint32_t>(grid.x), static_cast<std::uint32_t>(grid.y), chunks);
}

// Two slots of kernels/index_list.cpp: the largest perm chunk, the picks row (with picks) and the slots row.
std::uint32_t scratch_bytes(const detail::IndexListPartition& p, bool has_picks) {
    const std::uint32_t chunk_granules =
        (detail::kIndexListGranules + p.chunks - 1) / p.chunks;  // the first chunk is the largest
    const std::uint32_t slot = (chunk_granules * detail::kIndexListGranule * 4) +
                               (has_picks ? index_list_picks * 4 : 0) + (index_list_window * 4);
    return (2 * slot) + noc_alignment();
}

struct IndexListDeviceOperation {
    struct operation_attributes_t {
        std::uint32_t ring_base = 0;
        std::uint32_t compressed_base = 0;
        std::uint32_t chunks = 0;  // 0: the default
    };
    struct tensor_args_t {
        const Tensor& slots;
        std::optional<Tensor> picks;
        const Tensor& perm;
        std::optional<Tensor> list;  // preallocated by the caller, written in place
    };
    using spec_return_value_t = TensorSpec;
    using tensor_return_value_t = Tensor;

    struct MultiCore {
        static ProgramDescriptor create_descriptor(
            const operation_attributes_t& attrs, const tensor_args_t& args, tensor_return_value_t& out) {
            const detail::IndexListPartition p = partition_of(args.perm, attrs.chunks);
            const CoreCoord grid = args.perm.device()->compute_with_storage_grid_size();
            const CoreRangeSet cores = num_cores_to_corerangeset(p.cores, grid, false);
            const bool has_picks = args.picks.has_value();
            Buffer* slots = args.slots.buffer();
            Buffer* perm = args.perm.buffer();
            Buffer* list = out.buffer();
            Buffer* picks = has_picks ? args.picks->buffer() : perm;  // a placeholder, never read without picks

            constexpr std::uint32_t cb_scratch = tt::CBIndex::c_0;
            const std::uint32_t bytes = scratch_bytes(p, has_picks);
            ProgramDescriptor desc;
            // Raw bytes, never touched by an unpacker or packer: the CB format only sizes the page.
            desc.cbs.push_back(CBDescriptor{
                .total_size = bytes,
                .core_ranges = cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = static_cast<std::uint8_t>(cb_scratch),
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = bytes,
                    .tile = std::nullopt,
                    .face_geometry = std::nullopt}}},
                .remote_format_descriptors = {},
            });

            KernelDescriptor k;
            k.kernel_source = index_list_kernels::index_list;
            k.source_type = KernelDescriptor::SourceType::SOURCE_CODE;
            k.core_ranges = cores;
            k.compile_time_args = {cb_scratch, noc_alignment(), p.chunks, has_picks ? 1U : 0U};
            TensorAccessorArgs(*slots).append_to(k.compile_time_args);
            TensorAccessorArgs(*perm).append_to(k.compile_time_args);
            TensorAccessorArgs(*list).append_to(k.compile_time_args);
            TensorAccessorArgs(*picks).append_to(k.compile_time_args);
            k.config = ReaderConfigDescriptor{};
            for (std::uint32_t i = 0; i < p.cores; ++i) {
                k.emplace_runtime_args(
                    core_at(i, grid),
                    {slots, picks, perm, list, attrs.ring_base, attrs.compressed_base, p.first[i], p.count[i]});
            }
            desc.kernels.push_back(std::move(k));
            return desc;
        }

        // On a cache hit: the addresses and both bases of every core, since the bases are out of the hash and the
        // descriptor fast path would patch only the addresses. first and count depend only on R, the grid and C,
        // all in the hash.
        static void override_runtime_arguments(
            Program& program,
            const operation_attributes_t& attrs,
            const tensor_args_t& args,
            tensor_return_value_t& out,
            const std::optional<ttnn::MeshCoordinate>&) {
            const detail::IndexListPartition p = partition_of(args.perm, attrs.chunks);
            const CoreCoord grid = args.perm.device()->compute_with_storage_grid_size();
            const std::uint32_t perm = args.perm.buffer()->address();
            const std::uint32_t picks = args.picks.has_value() ? args.picks->buffer()->address() : perm;
            for (std::uint32_t i = 0; i < p.cores; ++i) {
                auto& a = GetRuntimeArgs(program, 0, core_at(i, grid));  // the one kernel
                a[0] = args.slots.buffer()->address();
                a[1] = picks;
                a[2] = perm;
                a[3] = out.buffer()->address();
                a[4] = attrs.ring_base;
                a[5] = attrs.compressed_base;
            }
        }
    };
    using program_factory_t = std::variant<MultiCore>;

    static const Tensor& list_of(const tensor_args_t& args) {
        TT_FATAL(args.list.has_value(), "index_list: the list tensor is missing");
        return *args.list;
    }

    // The bases stay out, so that the layers' calls share one program per variant.
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t& attrs, const tensor_args_t& args) {
        return ttsl::hash::hash_objects_with_default_seed(
            attrs.chunks,
            args.slots.tensor_spec(),
            args.picks.has_value() ? std::optional<TensorSpec>(args.picks->tensor_spec()) : std::nullopt,
            args.perm.tensor_spec(),
            list_of(args).tensor_spec());
    }

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return MultiCore{};
    }

    // index_list() validates before the launch, with std::invalid_argument.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&) {}

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& args) {
        return list_of(args).tensor_spec();
    }

    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& args) {
        return list_of(args);
    }
};

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::invalid_argument("index_list: " + what);
    }
}

void validate(const Tensor& slots, const Tensor* picks, const Tensor& perm, const Tensor& list, std::uint32_t chunks) {
    struct Named {
        const char* name;
        const Tensor* t;
        std::uint32_t width;
    };
    std::vector<Named> tensors = {{"slots", &slots, index_list_window}};
    if (picks != nullptr) {
        tensors.push_back({"picks", picks, index_list_picks});
    }
    tensors.push_back({"perm", &perm, index_list_width});
    for (const Named& n : tensors) {
        require(n.t->storage_type() == ttnn::StorageType::DEVICE, std::string(n.name) + " is not on the device");
    }
    require(list.storage_type() == ttnn::StorageType::DEVICE, "list is not on the device");
    // Before the shapes, so that an aliased list is reported as such.
    for (const Named& n : tensors) {
        require(n.t->buffer() != list.buffer(), std::string("list and ") + n.name + " are the same buffer");
    }
    tensors.push_back({"list", &list, index_list_width});
    const std::uint32_t rows = perm.logical_shape().rank() == 4 ? perm.logical_shape()[2] : 0;
    for (const auto& [name, t, width] : tensors) {
        const std::string n = name;
        const auto& s = t->logical_shape();
        require(
            s.rank() == 4 && s[0] == 1 && s[1] == 1 && s[3] == width,
            n + " is not [1, 1, R, " + std::to_string(width) + "]");
        require(s[2] >= 1 && s[2] == rows, n + " has " + std::to_string(s[2]) + " rows, perm " + std::to_string(rows));
        require(t->dtype() == DataType::UINT32, n + " is not UINT32");
        require(t->layout() == Layout::ROW_MAJOR, n + " is not in ROW_MAJOR layout");
        require(t->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED, n + " is not interleaved");
        const BufferType type = t->memory_config().buffer_type();
        require(type == BufferType::DRAM || type == BufferType::L1, n + " is not in DRAM or L1");
        require(t->device() == perm.device(), n + " is on another device");
    }
    require(64 % noc_alignment() == 0, "the NoC alignment is over 64 B");
    partition_of(perm, chunks);  // the chunk override
}

}  // namespace

void detail::index_list(
    const ttnn::Tensor& slots,
    std::uint32_t ring_base,
    const ttnn::Tensor* picks,
    std::uint32_t compressed_base,
    const ttnn::Tensor& perm,
    const ttnn::Tensor& list,
    std::uint32_t chunks) {
    validate(slots, picks, perm, list, chunks);
    ttnn::device_operation::launch<IndexListDeviceOperation>(
        IndexListDeviceOperation::operation_attributes_t{ring_base, compressed_base, chunks},
        IndexListDeviceOperation::tensor_args_t{
            slots, picks != nullptr ? std::optional<Tensor>(*picks) : std::nullopt, perm, list});
}

void index_list(
    const ttnn::Tensor& slots,
    std::uint32_t ring_base,
    const ttnn::Tensor* picks,
    std::uint32_t compressed_base,
    const ttnn::Tensor& perm,
    const ttnn::Tensor& list) {
    detail::index_list(slots, ring_base, picks, compressed_base, perm, list, 0);
}

}  // namespace ttiom::ops
