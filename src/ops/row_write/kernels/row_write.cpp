// SPDX-License-Identifier: Apache-2.0
//
// ttiom row write: copies the src rows [start, start + count) to the dst rows that `rows` names, plus
// row_offset. A target t writes iff row_offset < T and t < T - row_offset, which also skips 0xFFFFFFFF
// (T < 2^32) and needs no 64-bit arithmetic. Each row is one aligned page. The core reads its row ids in
// one read, then copies in batches of `slots` rows: reads, a read barrier, writes, and a flush before the
// slots are reused.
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
    constexpr uint32_t cb_slots = get_compile_time_arg_val(1);  // slots * row_bytes + align bytes
    constexpr uint32_t slots = get_compile_time_arg_val(2);
    constexpr uint32_t align = get_compile_time_arg_val(3);      // the largest NoC alignment, a power of 2
    constexpr uint32_t ids_align = get_compile_time_arg_val(4);  // the alignment of `rows`, a power of 2
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(5);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(6);
    constexpr auto rows_args = TensorAccessorArgs<7>();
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
    uint32_t targets[slots];
    uint32_t n = 0;
    const auto flush = [&] {
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; ++i) {
            noc_async_write_page(targets[i], dst, slots_l1 + i * row_bytes);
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
        noc_async_read_page(r, src, slots_l1 + n * row_bytes);
        targets[n++] = t + row_offset;
        if (n == slots) {
            flush();
        }
    }
    flush();
    noc_async_write_barrier();
}
