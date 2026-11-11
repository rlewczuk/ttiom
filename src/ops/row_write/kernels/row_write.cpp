// SPDX-License-Identifier: Apache-2.0
//
// ttiom row write: copies the src rows [start, start + count) to the dst rows that `rows` names, plus
// row_offset. A target t writes iff row_offset < T and t < T - row_offset, which also skips 0xFFFFFFFF
// (T < 2^32) and needs no 64-bit arithmetic. Each row is one aligned page, copied in pieces of piece_bytes
// (the last one shorter), one piece when the row fits a slot. The core reads its row ids in one read, then
// copies in batches of `slots` pieces: reads, a read barrier, writes, and a flush before the slots are reused.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t start = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t row_offset = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_ids = get_compile_time_arg_val(0);    // the read below + align bytes: the row ids
    constexpr uint32_t cb_slots = get_compile_time_arg_val(1);  // slots * piece_bytes + align bytes
    constexpr uint32_t slots = get_compile_time_arg_val(2);
    constexpr uint32_t align = get_compile_time_arg_val(3);      // the largest NoC alignment, a power of 2
    constexpr uint32_t ids_align = get_compile_time_arg_val(4);  // the alignment of `rows`, a power of 2
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(5);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(6);    // a multiple of the DRAM alignment
    constexpr uint32_t piece_bytes = get_compile_time_arg_val(7);  // <= row_bytes, a multiple of align
    constexpr auto rows_args = TensorAccessorArgs<8>();
    constexpr auto src_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);

    // Scratch pages, never pushed. An L1 address must match its DRAM peer modulo the NoC alignment, and
    // every DRAM page and the start of the row-id read below are aligned, so the L1 ends are aligned up here.
    CircularBuffer ids_cb(cb_ids);
    CircularBuffer slots_cb(cb_slots);
    ids_cb.reserve_back(1);
    slots_cb.reserve_back(1);
    const uint32_t ids_l1 = (ids_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t slots_l1 = (slots_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);

    const uint32_t limit = row_offset < num_dst_rows ? num_dst_rows - row_offset : 0;
    // The dst NoC address and size of each slot's piece.
    uint64_t targets[slots];
    uint32_t sizes[slots];
    uint32_t n = 0;
    const auto flush = [&] {
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write(slots_l1 + i * piece_bytes, targets[i], sizes[i]);
        }
        noc_async_writes_flushed();
        n = 0;
    };

    // Row ids [first, end), first aligned down; the read is rounded up to the alignment of `rows`, which keeps
    // it inside its aligned page.
    const uint32_t end = start + count;
    const uint32_t first = start & ~(ids_align / 4 - 1);
    noc_async_read(rows.get_noc_addr(0, first * 4), ids_l1, ((end - first) * 4 + ids_align - 1) & ~(ids_align - 1));
    noc_async_read_barrier();
    for (uint32_t r = start; r < end; ++r) {
        const uint32_t t = ids[r - first];
        if (t >= limit) {
            continue;
        }
        for (uint32_t off = 0; off < row_bytes; off += piece_bytes) {
            const uint32_t size = row_bytes - off < piece_bytes ? row_bytes - off : piece_bytes;
            noc_async_read(src.get_noc_addr(r, off), slots_l1 + n * piece_bytes, size);
            targets[n] = dst.get_noc_addr(t + row_offset, off);
            sizes[n++] = size;
            if (n == slots) {
                flush();
            }
        }
    }
    flush();
    noc_async_write_barrier();
}
