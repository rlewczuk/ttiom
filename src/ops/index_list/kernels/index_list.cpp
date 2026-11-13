// SPDX-License-Identifier: Apache-2.0
//
// ttiom index list: the units [first, first + count) of partition.hpp, u = r * C + c, each list columns
// [16 * g0, 16 * g1) of row r. Per unit the core reads the perm chunk, the slots row and (with picks) the picks row
// into one of two L1 slots, forms each entry from the formula in place of its perm entry and writes the chunk to the
// list. Unit k + 1's reads are in flight while unit k is formed; a slot is refilled only after its last write has
// left L1.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t window = 128;
constexpr uint32_t width = 640;
constexpr uint32_t sentinel = 0xFFFFFFFF;
constexpr uint32_t granule = 16;  // u32 entries, 64 B
constexpr uint32_t granules = width / granule;

}  // namespace

void kernel_main() {
    const uint32_t slots_addr = get_arg_val<uint32_t>(0);
    const uint32_t picks_addr = get_arg_val<uint32_t>(1);
    const uint32_t perm_addr = get_arg_val<uint32_t>(2);
    const uint32_t list_addr = get_arg_val<uint32_t>(3);
    const uint32_t ring_base = get_arg_val<uint32_t>(4);
    const uint32_t compressed_base = get_arg_val<uint32_t>(5);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t count = get_arg_val<uint32_t>(7);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);  // 2 * slot_bytes + align bytes
    constexpr uint32_t align = get_compile_time_arg_val(1);       // the largest NoC alignment, a power of 2, <= 64
    constexpr uint32_t chunks = get_compile_time_arg_val(2);      // C
    constexpr bool has_picks = get_compile_time_arg_val(3) != 0;
    constexpr auto slots_args = TensorAccessorArgs<4>();
    constexpr auto perm_args = TensorAccessorArgs<slots_args.next_compile_time_args_offset()>();
    constexpr auto list_args = TensorAccessorArgs<perm_args.next_compile_time_args_offset()>();
    constexpr auto picks_args = TensorAccessorArgs<list_args.next_compile_time_args_offset()>();  // perm's without
    const auto slots = TensorAccessor(slots_args, slots_addr);
    const auto perm = TensorAccessor(perm_args, perm_addr);
    const auto list = TensorAccessor(list_args, list_addr);
    const auto picks = TensorAccessor(picks_args, picks_addr);

    // A chunk's granules: the first width % C chunks get one more.
    constexpr uint32_t q = granules / chunks;
    constexpr uint32_t extra = granules % chunks;
    constexpr uint32_t chunk_bytes = (q + (extra != 0 ? 1 : 0)) * granule * 4;
    // A slot: the perm chunk (formed in place), the slots row, the picks row; every part a multiple of 64 B.
    constexpr uint32_t picks_off = chunk_bytes;
    constexpr uint32_t slots_off = picks_off + (has_picks ? (width - window) * 4 : 0);
    constexpr uint32_t slot_bytes = slots_off + window * 4;

    // Scratch, never pushed. An L1 address must match its DRAM peer modulo the NoC alignment, and every DRAM page
    // and offset here is a multiple of 64 B, so the slots start aligned up.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t base_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);

    struct Unit {
        uint32_t row, offset, bytes;
    };
    const auto unit = [&](uint32_t u) {
        const uint32_t r = u / chunks;
        const uint32_t c = u - r * chunks;
        const uint32_t g0 = c * q + (c < extra ? c : extra);
        const uint32_t n = q + (c < extra ? 1 : 0);
        return Unit{r, g0 * granule * 4, n * granule * 4};
    };
    const auto issue_reads = [&](uint32_t u, uint32_t slot_l1) {
        const Unit w = unit(u);
        noc_async_read(perm.get_noc_addr(w.row, w.offset), slot_l1, w.bytes);
        noc_async_read(slots.get_noc_addr(w.row), slot_l1 + slots_off, window * 4);
        if constexpr (has_picks) {
            noc_async_read(picks.get_noc_addr(w.row), slot_l1 + picks_off, (width - window) * 4);
        }
    };

    if (count > 0) {
        issue_reads(first, base_l1);
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t slot_l1 = base_l1 + (k & 1) * slot_bytes;
        noc_async_read_barrier();  // unit k's reads (and k + 1's are not yet issued)
        if (k + 1 < count) {
            noc_async_writes_flushed();  // unit k - 1's write has left the other slot
            issue_reads(first + k + 1, base_l1 + ((k + 1) & 1) * slot_bytes);
        }
        const Unit w = unit(first + k);
        // Plain pointers, so that the loop's loads overlap (volatile ones bound the call: ~17 ns an entry); the
        // compiler barriers keep them after the read barrier and the stores before the write.
        asm volatile("" ::: "memory");
        auto* e = reinterpret_cast<tt_l1_ptr uint32_t*>(slot_l1);
        const auto* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(slot_l1 + slots_off);
        const auto* p = reinterpret_cast<const tt_l1_ptr uint32_t*>(slot_l1 + picks_off - window * 4);
#pragma GCC unroll 8
        for (uint32_t j = 0; j < w.bytes / 4; ++j) {
            const uint32_t x = e[j];
            uint32_t v = sentinel;
            if (x < window) {
                v = s[x] + ring_base;
            } else if (has_picks && x < width) {
                v = p[x] + compressed_base;  // p[x] = picks[x - 128]
            }
            e[j] = v;
        }
        asm volatile("" ::: "memory");
        noc_async_write(slot_l1, list.get_noc_addr(w.row, w.offset), w.bytes);
    }
    noc_async_write_barrier();
}
