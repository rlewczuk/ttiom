// SPDX-License-Identifier: Apache-2.0
//
// ttiom candidate mask, in place: the units (row r, chunk c) of C columns, u = c * B + r, dealt round-robin over the
// cores as kernels/block_maxima.cpp. A unit whose chunk starts at or past P = min(ceil32(valid_len), T) has no work,
// and neither has any later one of the core. A unit reads its chunk and its row of candidates, marks the chunk's
// blocks among the 2,048 ids in a bitmap, sets the columns of the other blocks to -inf and writes the chunk back.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t neg_inf2 = 0xFF80FF80;  // two bf16 -inf
constexpr uint32_t num_ids = 2048;

// Two bf16 values as ttnn::add(x, 0) leaves them: -0 and denormals (of either sign) become +0.
inline uint32_t kept(uint32_t w) {
    const uint32_t lo = (w & 0x7F80) == 0 ? 0 : (w & 0xFFFF);
    const uint32_t hi = (w & 0x7F800000) == 0 ? 0 : (w >> 16);
    return lo | (hi << 16);
}

}  // namespace

void kernel_main() {
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t valid_addr = get_arg_val<uint32_t>(1);
    const uint32_t ids_addr = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    const uint32_t row_offset = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);     // the largest NoC alignment, a power of 2
    constexpr uint32_t num_rows = get_compile_time_arg_val(2);  // B
    constexpr uint32_t width = get_compile_time_arg_val(3);     // T, a multiple of 32
    constexpr uint32_t chunk = get_compile_time_arg_val(4);     // C, a multiple of 256
    constexpr uint32_t num_cores = get_compile_time_arg_val(5);
    constexpr uint32_t num_units = get_compile_time_arg_val(6);  // B * ceil(T / C)
    constexpr auto valid_args = TensorAccessorArgs<7>();
    constexpr auto ids_args = TensorAccessorArgs<valid_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    const auto valid = TensorAccessor(valid_args, valid_addr);
    const auto ids = TensorAccessor(ids_args, ids_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    constexpr uint32_t blocks_per_chunk = chunk / 8;

    // Scratch, never pushed: valid_len (align bytes), a row of candidates, a chunk of scores, each part aligned.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t valid_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t ids_l1 = valid_l1 + align;
    const uint32_t chunk_l1 = ids_l1 + num_ids * 4;
    const auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_l1);
    const auto* id = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    auto* data = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1);

    // The step's valid_len, at a fixed DRAM address a replay refreshes: the load after a cache invalidation.
    noc_async_read(valid.get_noc_addr(0), valid_l1, 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t v = word[0] < width ? word[0] : width;
    const uint32_t prefix = (v + 31) & ~31U;  // P <= T

    uint32_t marks[blocks_per_chunk / 32];
    for (uint32_t u = core; u < num_units; u += num_cores) {
        const uint32_t c = u / num_rows;
        const uint32_t r = u - c * num_rows;
        const uint32_t c0 = c * chunk;
        if (c0 >= prefix) {
            break;
        }
        const uint32_t len = prefix - c0 < chunk ? prefix - c0 : chunk;
        noc_async_writes_flushed();  // the last unit's chunk has left chunk_l1
        noc_async_read(ids.get_noc_addr(row_offset + r), ids_l1, num_ids * 4);
        noc_async_read(scores.get_noc_addr(r, c0 * 2), chunk_l1, len * 2);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t nb = len / 8;
        const uint32_t b0 = c * blocks_per_chunk;
        for (uint32_t i = 0; i < blocks_per_chunk / 32; ++i) {
            marks[i] = 0;
        }
        for (uint32_t k = 0; k < num_ids; ++k) {
            const uint32_t b = id[k] - b0;  // ids of other chunks, past T / 8 or kSentinel wrap past nb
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
        noc_async_write(chunk_l1, scores.get_noc_addr(r, c0 * 2), len * 2);
    }
    noc_async_write_barrier();
}
