// SPDX-License-Identifier: Apache-2.0
//
// ttiom candidate mask with a per-row range, in place: row r of the scores works on table row q = row_offset + r,
// (start s, length l), over the prefix of its region, P = min(ceil32(l), Wq) columns from s (Wq: the region's width W
// clipped to T). The units (row r, chunk c of C columns of the region), u = c * B + r, are dealt round-robin over the
// cores as kernels/block_maxima.cpp; a unit whose chunk starts at or past its own row's P has no work, but the core's
// later units may. A unit reads its row's table entry, its chunk and its row of candidates (absolute block ids), sets
// the columns of the blocks not among them to -inf and writes the chunk back.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t neg_inf2 = 0xFF80FF80;  // two bf16 -inf
constexpr uint32_t num_ids = 2048;

// As kernels/mask_blocks.cpp: two bf16 values as ttnn::add(x, 0) leaves them.
inline uint32_t kept(uint32_t w) {
    const uint32_t lo = (w & 0x7F80) == 0 ? 0 : (w & 0xFFFF);
    const uint32_t hi = (w & 0x7F800000) == 0 ? 0 : (w >> 16);
    return lo | (hi << 16);
}

}  // namespace

void kernel_main() {
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    const uint32_t row_offset = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);     // the largest NoC alignment, a power of 2
    constexpr uint32_t num_rows = get_compile_time_arg_val(2);  // B
    constexpr uint32_t width = get_compile_time_arg_val(3);     // T, a multiple of 32
    constexpr uint32_t region = get_compile_time_arg_val(4);    // W, a multiple of 32, <= T
    constexpr uint32_t chunk = get_compile_time_arg_val(5);     // C, a multiple of 256
    constexpr uint32_t num_cores = get_compile_time_arg_val(6);
    constexpr uint32_t num_units = get_compile_time_arg_val(7);  // B * ceil(W / C)
    constexpr auto table_args = TensorAccessorArgs<8>();
    constexpr auto ids_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    constexpr uint32_t blocks_per_chunk = chunk / 8;

    // Scratch, never pushed: a table row (align bytes), a row of candidates, a chunk of scores, each part aligned.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t range_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t ids_l1 = range_l1 + align;
    const uint32_t chunk_l1 = ids_l1 + num_ids * 4;
    const auto* range = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(range_l1);
    const auto* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1);

    uint32_t marks[blocks_per_chunk / 32];
    for (uint32_t u = core; u < num_units; u += num_cores) {
        const uint32_t c = u / num_rows;
        const uint32_t r = u - c * num_rows;
        const uint32_t c0 = c * chunk;
        noc_async_writes_flushed();  // the last unit's chunk has left chunk_l1
        noc_async_read(table.get_noc_addr(row_offset + r), range_l1, 8);
        noc_async_read(ids.get_noc_addr(row_offset + r), ids_l1, num_ids * 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t s = range[0], l = range[1];
        const uint32_t wq = s < width ? (width - s < region ? width - s : region) : 0;  // a multiple of 32
        const uint32_t prefix = l >= wq ? wq : (l + 31) & ~31U;                         // P <= Wq
        if (c0 >= prefix) {
            continue;
        }
        const uint32_t len = prefix - c0 < chunk ? prefix - c0 : chunk;
        noc_async_read(scores.get_noc_addr(r, (s + c0) * 2), chunk_l1, len * 2);  // 128 B aligned
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t nb = len / 8;
        const uint32_t b0 = (s / 8) + (c * blocks_per_chunk);  // the unit's first block, absolute
        for (uint32_t i = 0; i < blocks_per_chunk / 32; ++i) {
            marks[i] = 0;
        }
        for (uint32_t k = 0; k < num_ids; ++k) {
            const uint32_t b = id[k] - b0;  // ids of other chunks or regions, kSentinel wrap past nb
            if (b < nb) {
                marks[b >> 5] |= 1U << (b & 31);
            }
        }
        for (uint32_t j = 0; j < nb; ++j) {
            const bool keep = ((marks[j >> 5] >> (j & 31)) & 1) != 0;
            for (uint32_t q = 4 * j; q < 4 * j + 4; ++q) {
                data[q] = keep ? kept(data[q]) : neg_inf2;
            }
        }
        noc_async_write(chunk_l1, scores.get_noc_addr(r, (s + c0) * 2), len * 2);
    }
    noc_async_write_barrier();
}
