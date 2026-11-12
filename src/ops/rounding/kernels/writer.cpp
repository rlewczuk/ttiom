// SPDX-License-Identifier: Apache-2.0
//
// ttiom rounding: writer. Each result tile of cb_out (UInt16 pages holding the bf16 bits) to the bf16 output page.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();
    const auto dst = TensorAccessor(dst_args, dst_addr);

    CircularBuffer out(cb_out);
    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        out.wait_front(1);
        noc_async_write_page(t, dst, out.get_read_ptr());
        noc_async_writes_flushed();
        out.pop_front(1);
    }
    noc_async_write_barrier();
}
