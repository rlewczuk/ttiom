// SPDX-License-Identifier: Apache-2.0
//
// ttiom rounding: reader. Each bf16 tile of x, as it is, into cb_in; compute widens it and finds the block amax.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t start_id = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    const auto src = TensorAccessor(src_args, src_addr);

    CircularBuffer in(cb_in);
    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        in.reserve_back(1);
        noc_async_read_page(t, src, in.get_write_ptr());
        noc_async_read_barrier();
        in.push_back(1);
    }
}
