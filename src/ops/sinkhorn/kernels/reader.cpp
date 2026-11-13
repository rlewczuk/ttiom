// SPDX-License-Identifier: Apache-2.0
//
// ttiom sinkhorn: reader. Per tile of mixes (32 rows), on the RISC with 32-bit word moves: element (r, c) of
// the core's columns [column_begin, column_end) to the plane-layout position plane(c, r), so that the compute
// kernel finds column c of all 32 rows in dst_reg[c], row r in lane r (sinkhorn.cpp). The other planes are left
// as they are: the compute kernel uses only the planes of its part, and planes 24-31 as scratch.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

// Element (r, c) of a 32 x 32 tile (faces 0 1 / 2 3 of 16 x 16, each row-major) is word row_at(r) + column_at(c).
constexpr uint32_t row_at(uint32_t r) { return (r / 16) * 512 + (r % 16) * 16; }
constexpr uint32_t column_at(uint32_t c) { return (c / 16) * 256 + c % 16; }
// The tile element that lane l of dst_reg[d] holds in an fp32 DST (SFPLOAD's lane layout) is plane_at(d) + lane_at(l).
constexpr uint32_t plane_at(uint32_t d) { return 64 * (d / 2) + d % 2; }
constexpr uint32_t lane_at(uint32_t l) { return 16 * (l / 8) + 2 * (l % 8); }

// One column's 32 rows to one plane: compile-time offsets, 8 loads ahead of their 8 stores.
inline void move_column(tt_l1_ptr uint32_t* __restrict out, const tt_l1_ptr uint32_t* __restrict in) {
#pragma GCC unroll 4
    for (uint32_t g = 0; g < 32; g += 8) {
        uint32_t v[8];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            v[i] = in[row_at(g + i)];
        }
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            out[lane_at(g + i)] = v[i];
        }
    }
}

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    const uint32_t column_begin = get_arg_val<uint32_t>(3);
    const uint32_t column_end = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(0);  // one fp32 page, the reader's own
    constexpr uint32_t cb_planes = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    const auto src = TensorAccessor(src_args, src_addr);

    CircularBuffer raw(cb_raw);
    CircularBuffer planes(cb_planes);
    raw.reserve_back(1);  // never pushed: a scratch page
    const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(raw.get_write_ptr());

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        noc_async_read_page(t, src, raw.get_write_ptr());
        noc_async_read_barrier();
        planes.reserve_back(1);
        auto* out = reinterpret_cast<tt_l1_ptr uint32_t*>(planes.get_write_ptr());
        for (uint32_t c = column_begin; c < column_end; ++c) {
            move_column(out + plane_at(c), in + column_at(c));
        }
        planes.push_back(1);
    }
}
