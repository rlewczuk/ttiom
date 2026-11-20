// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_mixes: reader. Per unit u = t·C + c of this core (partition.hpp; t local to the launch, x pages from the
// launch's first row tile): the Kc fp32 x tiles of row tile t at K tiles [c·Kc, (c + 1)·Kc) and the same K tiles of
// fn_hi and fn_lo (one tile per K tile: [20480, 32] kn). On a reducer core (partition.hpp), after its own units: wait
// until every write it receives has landed in the receive slots (one semaphore increment each, `waits` in all), set the
// semaphore back to 0 for the next launch or replay, and hand the slots to compute. A split projection reducer hands
// over its C projection slots first, then, once the square reducer's scale has landed (its own semaphore), the other
// C, so that its adds overlap the square reducer's.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t fn_hi_addr = get_arg_val<uint32_t>(1);
    const uint32_t fn_lo_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const uint32_t count = get_arg_val<uint32_t>(4);
    const uint32_t waits = get_arg_val<uint32_t>(5);      // 0: not a reducer
    const uint32_t role = get_arg_val<uint32_t>(6);       // partition.hpp: 1 projection, 2 Σ x², 3 both
    const uint32_t row_tile0 = get_arg_val<uint32_t>(7);  // the launch's first row tile
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_fn_hi = get_compile_time_arg_val(1);
    constexpr uint32_t cb_fn_lo = get_compile_time_arg_val(2);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(3);
    constexpr uint32_t chunks = get_compile_time_arg_val(4);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t sem_id = get_compile_time_arg_val(6);
    constexpr uint32_t scale_sem_id = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto fn_hi_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto fn_lo_args = TensorAccessorArgs<fn_hi_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, x_addr);
    const auto fn_hi = TensorAccessor(fn_hi_args, fn_hi_addr);
    const auto fn_lo = TensorAccessor(fn_lo_args, fn_lo_addr);
    constexpr uint32_t k_tiles = 640;
    constexpr uint32_t fp32_tile = 4096;
    constexpr uint32_t bf16_tile = 2048;
    // x tiles per read barrier: a divisor of Kc, so that each chunk stays contiguous in its CB of 2 Kc pages.
    constexpr uint32_t x_group = chunk_tiles % 4 == 0 ? 4 : (chunk_tiles % 2 == 0 ? 2 : 1);

    CircularBuffer xs(cb_x);
    CircularBuffer his(cb_fn_hi);
    CircularBuffer los(cb_fn_lo);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t t = row_tile0 + (u / chunks);
        const uint32_t k0 = (u % chunks) * chunk_tiles;
        // x in groups, so that compute's split starts after the first; fn after x, while compute splits.
        for (uint32_t g = 0; g < chunk_tiles; g += x_group) {
            xs.reserve_back(x_group);
            const uint32_t xw = xs.get_write_ptr();
            for (uint32_t k = 0; k < x_group; ++k) {
                noc_async_read_page((t * k_tiles) + k0 + g + k, x, xw + (k * fp32_tile));
            }
            noc_async_read_barrier();
            xs.push_back(x_group);
        }
        his.reserve_back(chunk_tiles);
        los.reserve_back(chunk_tiles);
        const uint32_t hw = his.get_write_ptr();
        const uint32_t lw = los.get_write_ptr();
        for (uint32_t k = 0; k < chunk_tiles; ++k) {
            noc_async_read_page(k0 + k, fn_hi, hw + (k * bf16_tile));
            noc_async_read_page(k0 + k, fn_lo, lw + (k * bf16_tile));
        }
        noc_async_read_barrier();
        his.push_back(chunk_tiles);
        los.push_back(chunk_tiles);
    }

    if (waits != 0) {
        CircularBuffer recv(cb_recv);
        recv.reserve_back(2 * chunks);  // the slots the writers fill by NoC; empty, so this does not wait
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
        noc_semaphore_wait(sem, waits);
        noc_semaphore_set(sem, 0);
        if (role == 1) {
            recv.push_back(chunks);
            auto* scale = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(scale_sem_id));
            noc_semaphore_wait(scale, 1);
            noc_semaphore_set(scale, 0);
            recv.push_back(chunks);
        } else {
            recv.push_back(2 * chunks);
        }
    }
}
