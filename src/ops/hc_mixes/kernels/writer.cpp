// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_mixes: writer. Per unit u = t·C + c of this core (t local to the launch): its two fp32 partials, Σ x² per
// element to receive slot C + c of row tile t's square reducer and the projection to slot c of its projection reducer
// (partition.hpp), then one semaphore increment at each destination once both writes have landed (two on one core when
// they are the same). The receive CB has the same address on every core of the program, so this core's own base names
// the reducers'. On a split square reducer: the scale tile to slot C of the projection reducer, and one increment of
// its scale semaphore. On a projection reducer: mixes page row_tile0 + t.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t mixes_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t role = get_arg_val<uint32_t>(3);  // partition.hpp: 1 projection, 2 Σ x², 3 both
    const uint32_t own_tile = get_arg_val<uint32_t>(4);
    const uint32_t row_tiles = get_arg_val<uint32_t>(5);  // the launch's
    const uint32_t row_tile0 = get_arg_val<uint32_t>(6);  // the launch's first row tile
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(2);
    constexpr uint32_t chunks = get_compile_time_arg_val(3);
    constexpr uint32_t sem_id = get_compile_time_arg_val(4);
    constexpr uint32_t scale_sem_id = get_compile_time_arg_val(5);
    constexpr auto mixes_args = TensorAccessorArgs<6>();
    const auto mixes = TensorAccessor(mixes_args, mixes_addr);
    constexpr uint32_t fp32_tile = 4096;

    CircularBuffer part(cb_part);
    const uint32_t slots = CircularBuffer(cb_recv).get_write_ptr();
    const uint32_t sem = get_semaphore(sem_id);
    // Common args t and T + t: row tile t's projection and square reducers as (NoC x << 16) | NoC y.
    const auto noc_of = [](uint32_t arg, uint32_t addr) {
        const uint32_t xy = get_common_arg_val<uint32_t>(arg);
        return get_noc_addr(xy >> 16, xy & 0xFFFFU, addr);
    };
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t t = u / chunks;
        const uint32_t c = u % chunks;
        part.wait_front(2);
        const uint32_t src = part.get_read_ptr();
        noc_async_write(src, noc_of(row_tiles + t, slots + ((chunks + c) * fp32_tile)), fp32_tile);
        noc_async_write(src + fp32_tile, noc_of(t, slots + (c * fp32_tile)), fp32_tile);
        noc_async_write_barrier();
        noc_semaphore_inc(noc_of(row_tiles + t, sem), 1);
        noc_semaphore_inc(noc_of(t, sem), 1);
        part.pop_front(2);
    }

    if (role == 2) {
        CircularBuffer out(cb_out);
        out.wait_front(1);
        noc_async_write(out.get_read_ptr(), noc_of(own_tile, slots + (chunks * fp32_tile)), fp32_tile);
        noc_async_write_barrier();
        noc_semaphore_inc(noc_of(own_tile, get_semaphore(scale_sem_id)), 1);
        out.pop_front(1);
    } else if (role != 0) {
        CircularBuffer out(cb_out);
        out.wait_front(1);
        noc_async_write_page(row_tile0 + own_tile, mixes, out.get_read_ptr());
        noc_async_write_barrier();
        out.pop_front(1);
    }
    noc_async_atomic_barrier();
}
