// SPDX-License-Identifier: Apache-2.0

// mxfp4_matmul's writer (NCRISC). The units come from select as in the reader (load_units, its scan path copied
// verbatim; grouped mode reads no select here: every group is a unit).
// Scan: first +0 tiles from a zeroed L1 tile over the inactive slots' places, tile (q-th inactive slot, column c)
// split over the cores as the items are (partition.hpp); then, per unit, per item of this core: its mt output tiles
// from cb_out to tiles (out_row + m) · nt + c of out (out_row: the slot in scan mode, g · mt in grouped mode).
// Runtime args: out and select addresses, this core's index.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cb_sel = get_compile_time_arg_val(1);
constexpr uint32_t cb_zero = get_compile_time_arg_val(2);
constexpr uint32_t mt = get_compile_time_arg_val(3);
constexpr uint32_t nt = get_compile_time_arg_val(4);
constexpr uint32_t select_len = get_compile_time_arg_val(5);    // S (scan) or n (grouped)
constexpr uint32_t grouped = get_compile_time_arg_val(6);       // 0 scan, 1 grouped
constexpr uint32_t select_bytes = get_compile_time_arg_val(7);  // select's aligned page
constexpr uint32_t num_cores = get_compile_time_arg_val(8);
constexpr uint32_t out_tile = get_compile_time_arg_val(9);  // bytes of an out tile
constexpr auto out_args = TensorAccessorArgs<10>();
constexpr auto sel_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

template <typename A>
inline uint32_t load_units(const A& sel, uint32_t scratch) {
    if constexpr (grouped != 0) {
        return select_len;  // out_row is g · mt: the indices are the reader's, not needed here
    }
    noc_async_read(sel.get_noc_addr(0), scratch, select_bytes);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* v = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    uint32_t a = 0;
    for (uint32_t s = 0; s < select_len; ++s) {
        if ((v[s] & 0x7FFFU) != 0) {
            v[a++] = static_cast<uint16_t>(s);
        }
    }
    return a;
}

inline uint32_t first_item(uint32_t u, uint32_t core) {
    return (core + num_cores - ((u * nt) % num_cores)) % num_cores;
}
inline uint32_t item_count(uint32_t first) { return first < nt ? ((nt - 1 - first) / num_cores) + 1 : 0; }

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t sel_addr = get_arg_val<uint32_t>(1);
    const uint32_t core = get_arg_val<uint32_t>(2);
    const auto dst = TensorAccessor(out_args, out_addr, out_tile);
    const auto sel = TensorAccessor(sel_args, sel_addr, select_bytes);
    CircularBuffer out(cb_out);

    const uint32_t scratch = (get_write_ptr(cb_sel) + 63) & ~63U;
    const uint32_t units = load_units(sel, scratch);
    volatile tt_l1_ptr uint16_t* slot_of = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);

    if constexpr (grouped == 0) {
        if (units < select_len) {
            const uint32_t zero = get_write_ptr(cb_zero);
            volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero);
            for (uint32_t i = 0; i < out_tile / 4; ++i) {
                z[i] = 0;
            }
            uint32_t next = 0;  // the next active unit; the units are ascending
            uint32_t q = 0;     // inactive slots so far
            for (uint32_t s = 0; s < select_len; ++s) {
                if (next < units && slot_of[next] == s) {
                    ++next;
                    continue;
                }
                const uint32_t first = first_item(q, core);
                const uint32_t count = item_count(first);
                for (uint32_t i = 0; i < count; ++i) {
                    noc_async_write_page((s * nt) + first + (i * num_cores), dst, zero);
                }
                ++q;
            }
            noc_async_writes_flushed();
        }
    }

    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t out_row = grouped != 0 ? u * mt : slot_of[u];
        const uint32_t first = first_item(u, core);
        const uint32_t n_items = item_count(first);
        for (uint32_t i = 0; i < n_items; ++i) {
            const uint32_t c = first + (i * num_cores);
            out.wait_front(mt);
            const uint32_t src = out.get_read_ptr();
            for (uint32_t m = 0; m < mt; ++m) {
                noc_async_write_page(((out_row + m) * nt) + c, dst, src + (m * out_tile));
            }
            noc_async_writes_flushed();
            out.pop_front(mt);
        }
    }
    noc_async_write_barrier();
}
