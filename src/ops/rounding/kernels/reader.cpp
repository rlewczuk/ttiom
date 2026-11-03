// SPDX-License-Identifier: Apache-2.0
//
// ttiom rounding: reader. Per bf16 tile, on the RISC, so that no FPU or packer conversion touches a value:
// x widened to fp32 (exact) into cb_x, and the amax of each block, by integer comparison of the magnitude
// bits, written as fp32 to every element of the block in cb_amax. A block is a tile row (two face rows) or,
// with BLOCK16, one face row.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(0);  // one bf16 page, the reader's own
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_amax = get_compile_time_arg_val(2);
    constexpr bool block16 = get_compile_time_arg_val(3) != 0;
    constexpr auto src_args = TensorAccessorArgs<4>();
    const auto src = TensorAccessor(src_args, src_addr);

    CircularBuffer raw(cb_raw);
    CircularBuffer x(cb_x);
    CircularBuffer amax(cb_amax);
    raw.reserve_back(1);  // never pushed: a scratch page
    const auto* in = reinterpret_cast<const tt_l1_ptr uint16_t*>(raw.get_write_ptr());

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        noc_async_read_page(t, src, raw.get_write_ptr());
        noc_async_read_barrier();
        x.reserve_back(1);
        amax.reserve_back(1);
        auto* xo = reinterpret_cast<tt_l1_ptr uint32_t*>(x.get_write_ptr());
        auto* ao = reinterpret_cast<tt_l1_ptr uint32_t*>(amax.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            xo[i] = uint32_t{in[i]} << 16;
        }
        // Tile layout: faces 0 1 / 2 3 of 16 x 16, each row-major; row r of face f starts at f * 256 + r * 16.
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t left = (2 * half) * 256 + r * 16;
                const uint32_t right = left + 256;
                uint32_t m_left = 0;
                uint32_t m_right = 0;
                for (uint32_t c = 0; c < 16; ++c) {
                    const uint32_t a = in[left + c] & 0x7FFF;
                    const uint32_t b = in[right + c] & 0x7FFF;
                    m_left = a > m_left ? a : m_left;
                    m_right = b > m_right ? b : m_right;
                }
                if constexpr (!block16) {
                    m_left = m_right = m_left > m_right ? m_left : m_right;
                }
                for (uint32_t c = 0; c < 16; ++c) {
                    ao[left + c] = m_left << 16;
                    ao[right + c] = m_right << 16;
                }
            }
        }
        x.push_back(1);
        amax.push_back(1);
    }
}
