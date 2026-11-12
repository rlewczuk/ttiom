// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_pre: writer. Per work unit u (reader.cpp), compute's output tile to out's tile u.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto out = TensorAccessor(out_args, out_addr);

    CircularBuffer co(cb_out);
    for (uint32_t u = start; u < start + count; ++u) {
        co.wait_front(1);
        noc_async_write_page(u, out, co.get_read_ptr());
        noc_async_writes_flushed();
        co.pop_front(1);
    }
    noc_async_write_barrier();
}
