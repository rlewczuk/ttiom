// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_post: reader. Work unit u = (tile row t, column tile c), u = t·Wt + c, the core's units contiguous
// (hc_post.cpp). Per unit: x's tile t·Wt + c and residual's tiles t·4Wt + i·Wt + c for i = 0..3; at the first unit
// of each tile row before them, the row's 20 mix tiles in compute's order, group j = post_j, comb_j, comb_{4+j},
// comb_{8+j}, comb_{12+j}. Of a mix tile only faces 0 and 2 are read: they hold column 0, the only one compute uses
// (every core reads every mix tile of its rows, so the mix reads are most of the op's NoC traffic at R = 32). All of
// a unit's reads are in flight at once, behind one barrier.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_mix = get_compile_time_arg_val(2);
constexpr uint32_t Wt = get_compile_time_arg_val(3);  // tiles per row of x

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_arg_val<uint32_t>(1);
    const uint32_t post_addr = get_arg_val<uint32_t>(2);
    const uint32_t comb_addr = get_arg_val<uint32_t>(3);
    const uint32_t start = get_arg_val<uint32_t>(4);
    const uint32_t count = get_arg_val<uint32_t>(5);
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto res_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, x_addr);
    const auto res = TensorAccessor(res_args, res_addr);
    const auto post = TensorAccessor(post_args, post_addr);
    const auto comb = TensorAccessor(comb_args, comb_addr);

    CircularBuffer cx(cb_x);
    CircularBuffer cres(cb_res);
    CircularBuffer cmix(cb_mix);
    const uint32_t page = cres.get_tile_size();  // an fp32 tile
    const auto read_mix = [&](const auto& mix, uint32_t id, uint32_t l1) {
        noc_async_read(mix.get_noc_addr(id, 0), l1, page / 4);
        noc_async_read(mix.get_noc_addr(id, page / 2), l1 + page / 2, page / 4);
    };

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t t = u / Wt;
        const uint32_t c = u % Wt;
        const bool new_row = u == start || c == 0;
        if (new_row) {
            cmix.reserve_back(20);
            const uint32_t base = cmix.get_write_ptr();
            for (uint32_t j = 0; j < 4; ++j) {
                const uint32_t g = base + 5 * j * page;
                read_mix(post, 4 * t + j, g);
                for (uint32_t i = 0; i < 4; ++i) {
                    read_mix(comb, 16 * t + 4 * i + j, g + (1 + i) * page);
                }
            }
        }
        cx.reserve_back(1);
        noc_async_read_page(t * Wt + c, x, cx.get_write_ptr());
        cres.reserve_back(4);
        const uint32_t r = cres.get_write_ptr();
        for (uint32_t i = 0; i < 4; ++i) {
            noc_async_read_page(t * 4 * Wt + i * Wt + c, res, r + i * page);
        }
        noc_async_read_barrier();
        if (new_row) {
            cmix.push_back(20);
        }
        cx.push_back(1);
        cres.push_back(4);
    }
}
