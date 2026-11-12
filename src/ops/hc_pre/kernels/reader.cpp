// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_pre: reader. Work unit u = output tile (tile row t, column tile c), u = t·Wt + c, the core's units
// contiguous (hc_pre.cpp). Per unit: the stream tiles t·4Wt + s·Wt + c for s = 0..3; at the first unit of each tile
// row before them, the row's 4 mix tiles 4t + s. Of a mix tile only faces 0 and 2 are read: they hold column 0, the
// only one compute uses. All of a unit's reads are in flight at once, behind one barrier.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_streams = get_compile_time_arg_val(0);
constexpr uint32_t cb_mix = get_compile_time_arg_val(1);
constexpr uint32_t Wt = get_compile_time_arg_val(2);  // tiles per row of out

void kernel_main() {
    const uint32_t streams_addr = get_arg_val<uint32_t>(0);
    const uint32_t mix_addr = get_arg_val<uint32_t>(1);
    const uint32_t start = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    constexpr auto streams_args = TensorAccessorArgs<3>();
    constexpr auto mix_args = TensorAccessorArgs<streams_args.next_compile_time_args_offset()>();
    const auto streams = TensorAccessor(streams_args, streams_addr);
    const auto mix = TensorAccessor(mix_args, mix_addr);

    CircularBuffer cs(cb_streams);
    CircularBuffer cmix(cb_mix);
    const uint32_t page = cs.get_tile_size();  // an fp32 tile

    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t t = u / Wt;
        const uint32_t c = u % Wt;
        const bool new_row = u == start || c == 0;
        if (new_row) {
            cmix.reserve_back(4);
            const uint32_t base = cmix.get_write_ptr();
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t l1 = base + s * page;
                noc_async_read(mix.get_noc_addr(4 * t + s, 0), l1, page / 4);
                noc_async_read(mix.get_noc_addr(4 * t + s, page / 2), l1 + page / 2, page / 4);
            }
        }
        cs.reserve_back(4);
        const uint32_t r = cs.get_write_ptr();
        for (uint32_t s = 0; s < 4; ++s) {
            noc_async_read_page(t * 4 * Wt + s * Wt + c, streams, r + s * page);
        }
        noc_async_read_barrier();
        if (new_row) {
            cmix.push_back(4);
        }
        cs.push_back(4);
    }
}
