// SPDX-License-Identifier: Apache-2.0
//
// ttiom block_norm: writer. Phase 1, per unit u = t·C + c of this core (t local to the launch): its fp32 partial to
// receive slot c of row tile t's reducer, then one semaphore increment there once the write has landed. On the reducer
// (core t): the row tile's scale s to the scale slot of each of the row's C units, then one increment on each unit's
// core. Phase 2: the out pages, from the launch's page offset. The receive and scale CBs have the same address on every
// core of the program, so this core's own bases name the remote ones.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t reduces = get_arg_val<uint32_t>(3);
    const uint32_t page_offset = get_arg_val<uint32_t>(4);  // the launch's first out page: row_tile0 · Wt
    // Then on a reducer, per chunk c: arg 5 + 2c the core of unit t·C + c as (NoC x << 16) | NoC y, 6 + 2c its slot.
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(4);
    constexpr uint32_t chunks = get_compile_time_arg_val(5);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t width_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t group = get_compile_time_arg_val(8);
    constexpr uint32_t sem_partials = get_compile_time_arg_val(9);
    constexpr uint32_t sem_scales = get_compile_time_arg_val(10);
    constexpr auto out_args = TensorAccessorArgs<11>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr uint32_t fp32_tile = 4096;

    const uint32_t recv_base = CircularBuffer(cb_recv).get_write_ptr();
    const uint32_t scale_base = CircularBuffer(cb_scale).get_write_ptr();
    CircularBuffer part(cb_part);
    for (uint32_t u = first; u < first + count; ++u) {
        // Common arg t: the reducer of row tile t as (NoC x << 16) | NoC y.
        const uint32_t xy = get_common_arg_val<uint32_t>(u / chunks);
        const uint32_t rx = xy >> 16;
        const uint32_t ry = xy & 0xFFFFU;
        part.wait_front(1);
        noc_async_write(part.get_read_ptr(), get_noc_addr(rx, ry, recv_base + ((u % chunks) * fp32_tile)), fp32_tile);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(sem_partials)), 1);
        part.pop_front(1);
    }

    if (reduces != 0) {
        CircularBuffer s(cb_s);
        s.wait_front(1);
        const uint32_t src = s.get_read_ptr();
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(5 + (2 * c));
            const uint32_t slot = get_arg_val<uint32_t>(6 + (2 * c));
            noc_async_write(src, get_noc_addr(xy >> 16, xy & 0xFFFFU, scale_base + (slot * fp32_tile)), fp32_tile);
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < chunks; ++c) {
            const uint32_t xy = get_arg_val<uint32_t>(5 + (2 * c));
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFU, get_semaphore(sem_scales)), 1);
        }
        s.pop_front(1);
    }

    CircularBuffer outs(cb_out);
    constexpr uint32_t bf16_tile = 2048;
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t page0 = page_offset + ((u / chunks) * width_tiles) + ((u % chunks) * chunk_tiles);
        for (uint32_t g = 0; g < chunk_tiles; g += group) {
            outs.wait_front(group);
            const uint32_t src = outs.get_read_ptr();
            for (uint32_t k = 0; k < group; ++k) {
                noc_async_write_page(page0 + g + k, out, src + (k * bf16_tile));
            }
            noc_async_write_barrier();
            outs.pop_front(group);
        }
    }
    noc_async_atomic_barrier();
}
