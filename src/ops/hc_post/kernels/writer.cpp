// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_post: writer. Per work unit u = t·Wt + c (reader.cpp), compute's 4 output tiles j = 0..3 to out's tiles
// t·4Wt + j·Wt + c.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t Wt = get_compile_time_arg_val(1);

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<2>();
    const auto out = TensorAccessor(out_args, out_addr);

    CircularBuffer co(cb_out);
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t t = u / Wt;
        const uint32_t c = u % Wt;
        for (uint32_t j = 0; j < 4; ++j) {
            co.wait_front(1);
            noc_async_write_page(t * 4 * Wt + j * Wt + c, out, co.get_read_ptr());
            noc_async_writes_flushed();
            co.pop_front(1);
        }
    }
    noc_async_write_barrier();
}
