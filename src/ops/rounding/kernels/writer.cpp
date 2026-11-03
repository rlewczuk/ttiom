// SPDX-License-Identifier: Apache-2.0
//
// ttiom rounding: writer. Per fp32 tile of results, which are bf16 values, takes the high 16 bits of each
// element on the RISC (the packer's fp32 -> bf16 conversion would turn -0 into +0) and writes the bf16 page.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(1);  // one bf16 page, the writer's own
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto dst = TensorAccessor(dst_args, dst_addr);

    CircularBuffer y(cb_y);
    CircularBuffer raw(cb_raw);
    raw.reserve_back(1);  // never pushed: a scratch page
    auto* out = reinterpret_cast<tt_l1_ptr uint16_t*>(raw.get_write_ptr());

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        y.wait_front(1);
        const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(y.get_read_ptr());
        noc_async_write_barrier();  // the previous page has left the scratch page
        for (uint32_t i = 0; i < 1024; ++i) {
            out[i] = static_cast<uint16_t>(in[i] >> 16);
        }
        y.pop_front(1);
        noc_async_write_page(t, dst, raw.get_write_ptr());
    }
    noc_async_write_barrier();
}
