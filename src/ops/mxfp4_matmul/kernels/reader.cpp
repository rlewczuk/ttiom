// SPDX-License-Identifier: Apache-2.0

// mxfp4_matmul's reader (BRISC, NOC 0): x blocks by multicast, W as Coded Form pages (004-IQUANTS/MXFP4-MATMUL's A1).
//
// The units come from select on the device: the active slots in ascending order (scan, bf16 mask) or the n groups
// (grouped, uint16 slot indices), so one program serves any picks. The reader hands their count to compute through
// cb_count (scan only: grouped mode's count is n). Item g = u · nt + c (unit u, output column c) is core g mod
// cores's (partition.hpp mirrors these formulas on the host; the writer has its own copy).
//
// Per unit, per K block b (kb tiles, nb blocks):
//   x block  mt x kb bf16 tiles into cb_x, the same L1 address on every core: the sender core reads them from DRAM
//            and multicasts them (with itself) once every core has a free cb_x half; a two-half ring, so the next
//            block's multicast overlaps this block's compute.
//   W        per item of this core, the block's kb Coded Form tiles: kb / 2 pages of 1,088 B, a group of pages per
//            read barrier, each page read to a pair of 576-B bfp4_b tiles in cb_in (64 B in) and its two exponent
//            sections written by this RISC-V (MXFP4-PROBE's reader).
// The first item's W goes before the x block (decode needs no x), so the decode starts while the multicast is
// pending. In shared scan mode (one x row for every slot, nb == 1) the units after the first take no x block.
//
// Runtime args: w, x and select addresses, this core's index, sender (1 on the one sender core), the sender's NoC
// x, y, the multicast rectangle's NoC start x, y and end x, y.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_in = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_count = get_compile_time_arg_val(2);
constexpr uint32_t cb_sel = get_compile_time_arg_val(3);
constexpr uint32_t kb = get_compile_time_arg_val(4);             // K tiles per block, even
constexpr uint32_t nb = get_compile_time_arg_val(5);             // K blocks
constexpr uint32_t mt = get_compile_time_arg_val(6);             // x tile rows of a unit
constexpr uint32_t kt = get_compile_time_arg_val(7);             // K tiles
constexpr uint32_t nt = get_compile_time_arg_val(8);             // output tile columns
constexpr uint32_t slot_pages = get_compile_time_arg_val(9);     // Coded Form pages of one slot
constexpr uint32_t select_len = get_compile_time_arg_val(10);    // S (scan) or n (grouped)
constexpr uint32_t grouped = get_compile_time_arg_val(11);       // 0 scan, 1 grouped
constexpr uint32_t x_shared = get_compile_time_arg_val(12);      // scan: one x row for every slot
constexpr uint32_t select_bytes = get_compile_time_arg_val(13);  // select's aligned page
constexpr uint32_t num_cores = get_compile_time_arg_val(14);
constexpr uint32_t sem_ready = get_compile_time_arg_val(15);
constexpr uint32_t sem_valid = get_compile_time_arg_val(16);
constexpr uint32_t sem_one = get_compile_time_arg_val(17);
constexpr auto w_args = TensorAccessorArgs<18>();
constexpr auto x_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
constexpr auto sel_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

constexpr uint32_t page_bytes = 1088;
constexpr uint32_t pair_bytes = 1152;
constexpr uint32_t x_tile = 2048;
constexpr uint32_t group_pages = (kb / 2) % 4 == 0 ? 4 : ((kb / 2) % 2 == 0 ? 2 : 1);  // pages per read barrier
constexpr bool shared = grouped == 0 && x_shared != 0 && nb == 1;

// The units into the 64-B-aligned scratch as uint16 slots, unit u at [u]; returns their count. Scan: the active
// slots in ascending order, compacted in place over the mask (slot s active iff bits & 0x7FFF != 0). Grouped: the
// indices as read. (Copied verbatim in the writer.)
template <typename A>
inline uint32_t load_units(const A& sel, uint32_t scratch) {
    noc_async_read(sel.get_noc_addr(0), scratch, select_bytes);
    noc_async_read_barrier();
    if constexpr (grouped != 0) {
        return select_len;
    }
    volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    uint32_t a = 0;
    for (uint32_t s = 0; s < select_len; ++s) {
        if ((v[s] & 0x7FFFU) != 0) {
            v[a++] = static_cast<uint16_t>(s);
        }
    }
    return a;
}

// The first of unit u's columns on this core, then every num_cores-th below nt (partition.hpp mxfp4_items).
inline uint32_t first_item(uint32_t u, uint32_t core) {
    return (core + num_cores - ((u * nt) % num_cores)) % num_cores;
}
inline uint32_t item_count(uint32_t first) { return first < nt ? ((nt - 1 - first) / num_cores) + 1 : 0; }

// The two exponent sections of a pair at L1 address a, from the 64 e bytes at a + 576 (MXFP4-PROBE's reader).
inline void exponent_sections(uint32_t a) {
    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a);
    uint32_t e[16];
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        e[i] = w[144 + i];
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        w[i] = e[i];
        w[4 + i] = e[i];
        w[8 + i] = e[4 + i];
        w[12 + i] = e[4 + i];
        w[144 + i] = e[8 + i];
        w[148 + i] = e[8 + i];
        w[152 + i] = e[12 + i];
        w[156 + i] = e[12 + i];
    }
}

// One item's kb tiles of one K block, from page first_page on.
template <typename A>
inline void read_w(const A& w, CircularBuffer& in, uint32_t first_page) {
    for (uint32_t p = 0; p < kb / 2; p += group_pages) {
        in.reserve_back(2 * group_pages);
        const uint32_t base = in.get_write_ptr();
        for (uint32_t j = 0; j < group_pages; ++j) {
            noc_async_read(w.get_noc_addr(first_page + p + j), base + (j * pair_bytes) + 64, page_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < group_pages; ++j) {
            exponent_sections(base + (j * pair_bytes));
        }
        in.push_back(2 * group_pages);
    }
}

void kernel_main() {
    uint32_t arg = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sel_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t core = get_arg_val<uint32_t>(arg++);
    const uint32_t sender = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_x = get_arg_val<uint32_t>(arg++);
    const uint32_t sender_y = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(arg++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(arg++);

    const auto w = TensorAccessor(w_args, w_addr, page_bytes);
    const auto x = TensorAccessor(x_args, x_addr, x_tile);
    const auto sel = TensorAccessor(sel_args, sel_addr, select_bytes);
    CircularBuffer in(cb_in);
    CircularBuffer xb(cb_x);

    const uint32_t scratch = (get_write_ptr(cb_sel) + 63) & ~63U;
    const uint32_t units = load_units(sel, scratch);
    volatile tt_l1_ptr uint16_t* slot_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    if constexpr (grouped == 0) {
        cb_reserve_back(cb_count, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_count)) = units;
        cb_push_back(cb_count, 1);
    }

    const uint32_t ready_addr = get_semaphore(sem_ready);
    const uint32_t valid_addr = get_semaphore(sem_valid);
    const uint32_t one_addr = get_semaphore(sem_one);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr);
    *one = 1;
    const uint64_t sender_ready = get_noc_addr(sender_x, sender_y, ready_addr);
    const uint64_t mc_valid = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr);
    constexpr uint32_t block_tiles = mt * kb;

    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t slot = slot_of[u];
        const uint32_t xr = grouped != 0 ? u * mt : (x_shared != 0 ? 0 : slot);  // first x tile row
        const bool new_x = !shared || u == 0;
        const uint32_t first = first_item(u, core);
        const uint32_t n_items = item_count(first);
        const uint32_t page0 = (slot * slot_pages) + (first * (kt / 2));  // the first item's first page
        constexpr uint32_t item_step = num_cores * (kt / 2);              // pages between this core's items
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t block_page = page0 + (b * (kb / 2));
            if (!new_x) {  // the x block of the previous unit
                for (uint32_t i = 0; i < n_items; ++i) {
                    read_w(w, in, block_page + (i * item_step));
                }
                continue;
            }
            uint32_t i0 = 0;
            if (n_items > 0) {
                read_w(w, in, block_page);
                i0 = 1;
            }
            // the x block: every core frees a cb_x half and says so; the sender fills it everywhere
            xb.reserve_back(block_tiles);
            const uint32_t dst = xb.get_write_ptr();
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(sender_ready, 1);
            if (sender != 0) {
                noc_semaphore_wait(ready, num_cores);
                noc_semaphore_set(ready, 0);
                for (uint32_t m = 0; m < mt; ++m) {
                    for (uint32_t k = 0; k < kb; ++k) {
                        noc_async_read(
                            x.get_noc_addr(((xr + m) * kt) + (b * kb) + k), dst + (((m * kb) + k) * x_tile), x_tile);
                    }
                }
                noc_async_read_barrier();
                const uint64_t mc_dst = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, dst);
                noc_async_write_multicast_loopback_src(dst, mc_dst, block_tiles * x_tile, num_cores, true);
                noc_semaphore_set_multicast_loopback_src(one_addr, mc_valid, num_cores);
                noc_async_write_barrier();
            }
            noc_semaphore_wait(valid, 1);
            xb.push_back(block_tiles);
            for (uint32_t i = i0; i < n_items; ++i) {
                read_w(w, in, block_page + (i * item_step));
            }
        }
    }
}
