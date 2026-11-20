// SPDX-License-Identifier: Apache-2.0
//
// ttiom block_norm: reader. Phase 1, per unit u = t·C + c of this core (partition.hpp; t local to the launch, x pages
// from the launch's page offset): the Kc fp32 x tiles of row tile t at W tiles [c·Kc, (c + 1)·Kc), in groups. On row
// tile t's reducer (core t), after its own units: wait until all C units' partials have landed in the receive slots
// (one semaphore increment each), set the semaphore back to 0 for the next launch or replay, and hand the C slots to
// compute. Phase 2: wait the same way for this core's `count` scales (one slot per unit, from the units' reducers),
// then per unit the x tiles again (not at count = 1: compute kept them) and the weight tiles, row 0 of each widened
// from bf16 to fp32 (<< 16, exact) into the same positions of an fp32 tile; rows 1-31 of that tile are not written
// (sfpu_mul_bcast_row reads row 0 only).
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t reduces = get_arg_val<uint32_t>(4);
    const uint32_t page_offset = get_arg_val<uint32_t>(5);  // the launch's first x page: row_tile0 · Wt
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wraw = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(3);
    constexpr uint32_t cb_scale = get_compile_time_arg_val(4);
    constexpr uint32_t chunks = get_compile_time_arg_val(5);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(6);
    constexpr uint32_t width_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t group = get_compile_time_arg_val(8);  // a divisor of Kc
    constexpr uint32_t sem_partials = get_compile_time_arg_val(9);
    constexpr uint32_t sem_scales = get_compile_time_arg_val(10);
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, x_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    constexpr uint32_t fp32_tile = 4096;
    constexpr uint32_t bf16_tile = 2048;

    CircularBuffer xs(cb_x);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t page0 = page_offset + ((u / chunks) * width_tiles) + ((u % chunks) * chunk_tiles);
        for (uint32_t g = 0; g < chunk_tiles; g += group) {
            xs.reserve_back(group);
            const uint32_t xw = xs.get_write_ptr();
            for (uint32_t k = 0; k < group; ++k) {
                noc_async_read_page(page0 + g + k, x, xw + (k * fp32_tile));
            }
            noc_async_read_barrier();
            xs.push_back(group);
        }
    }

    if (reduces != 0) {
        CircularBuffer recv(cb_recv);
        recv.reserve_back(chunks);  // the slots the writers fill by NoC; empty, so this does not wait
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_partials));
        noc_semaphore_wait(sem, chunks);
        noc_semaphore_set(sem, 0);
        recv.push_back(chunks);
    }

    CircularBuffer scales(cb_scale);
    scales.reserve_back(count);  // filled by the reducers by NoC; empty, so this does not wait
    auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_scales));
    noc_semaphore_wait(sem, count);
    noc_semaphore_set(sem, 0);
    scales.push_back(count);

    CircularBuffer ws(cb_w);
    const uint32_t raw = CircularBuffer(cb_wraw).get_write_ptr();  // scratch, never pushed
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t k0 = (u % chunks) * chunk_tiles;
        const uint32_t page0 = page_offset + ((u / chunks) * width_tiles) + k0;
        for (uint32_t g = 0; g < chunk_tiles; g += group) {
            uint32_t xw = 0;
            if (count > 1) {
                xs.reserve_back(group);
                xw = xs.get_write_ptr();
                for (uint32_t k = 0; k < group; ++k) {
                    noc_async_read_page(page0 + g + k, x, xw + (k * fp32_tile));
                }
            }
            for (uint32_t k = 0; k < group; ++k) {
                noc_async_read_page(k0 + g + k, w, raw + (k * bf16_tile));
            }
            ws.reserve_back(group);
            noc_async_read_barrier();
            const uint32_t ww = ws.get_write_ptr();
            for (uint32_t k = 0; k < group; ++k) {
                // Row 0 is the first row of faces 0 and 1 (16 values each, 256 values per face).
                const auto* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw + (k * bf16_tile));
                auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ww + (k * fp32_tile));
                for (uint32_t i = 0; i < 16; ++i) {
                    dst[i] = static_cast<uint32_t>(src[i]) << 16;
                    dst[256 + i] = static_cast<uint32_t>(src[256 + i]) << 16;
                }
            }
            ws.push_back(group);
            if (count > 1) {
                xs.push_back(group);
            }
        }
    }
}
