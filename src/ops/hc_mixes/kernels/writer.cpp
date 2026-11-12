// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_mixes: writer. Per unit u = t·C + c of this core: its two fp32 partials (Σ x² per element, then the
// projection) to receive slots C + c and c of row tile t's reducer, then one semaphore increment there once both
// writes have landed. The receive CB has the same address on every core of the program, so this core's own base
// names the reducer's. On the reducer core: mixes page t.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t mixes_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t reduces = get_arg_val<uint32_t>(3);
    const uint32_t own_tile = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(2);
    constexpr uint32_t chunks = get_compile_time_arg_val(3);
    constexpr uint32_t sem_id = get_compile_time_arg_val(4);
    constexpr auto mixes_args = TensorAccessorArgs<5>();
    const auto mixes = TensorAccessor(mixes_args, mixes_addr);
    constexpr uint32_t fp32_tile = 4096;

    CircularBuffer part(cb_part);
    const uint32_t slots = CircularBuffer(cb_recv).get_write_ptr();
    const uint32_t sem = get_semaphore(sem_id);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t t = u / chunks;
        const uint32_t c = u % chunks;
        // Common arg t: the reducer of row tile t as (NoC x << 16) | NoC y.
        const uint32_t xy = get_common_arg_val<uint32_t>(t);
        const uint32_t rx = xy >> 16;
        const uint32_t ry = xy & 0xFFFFU;
        part.wait_front(2);
        const uint32_t src = part.get_read_ptr();
        noc_async_write(src, get_noc_addr(rx, ry, slots + ((chunks + c) * fp32_tile)), fp32_tile);
        noc_async_write(src + fp32_tile, get_noc_addr(rx, ry, slots + (c * fp32_tile)), fp32_tile);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, sem), 1);
        part.pop_front(2);
    }

    if (reduces != 0) {
        CircularBuffer out(cb_out);
        out.wait_front(1);
        noc_async_write_page(own_tile, mixes, out.get_read_ptr());
        noc_async_write_barrier();
        out.pop_front(1);
    }
    noc_async_atomic_barrier();
}
