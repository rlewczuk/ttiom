// SPDX-License-Identifier: Apache-2.0
//
// ttiom sinkhorn: writer. Per tile of results in the plane layout (sinkhorn.cpp): plane p to column 0 of
// scratch page p by 32-bit word moves on the RISC, then pages 0-3 to pre's tiles 4t..4t+3, 4-7 to post's and
// 8-23 to comb's tiles 16t..16t+15 (the column pitch of 32, sinkhorn.hpp). Every other word stays 0.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

// As in reader.cpp.
constexpr uint32_t tile_at(uint32_t r, uint32_t c) { return (r / 16) * 512 + (c / 16) * 256 + (r % 16) * 16 + c % 16; }
constexpr uint32_t plane_at(uint32_t d, uint32_t l) { return 64 * (d / 2) + 16 * (l / 8) + 2 * (l % 8) + d % 2; }

void kernel_main() {
    const uint32_t pre_addr = get_arg_val<uint32_t>(0);
    const uint32_t post_addr = get_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t start_id = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);  // 24 fp32 pages, the writer's own
    constexpr auto pre_args = TensorAccessorArgs<2>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto pre = TensorAccessor(pre_args, pre_addr);
    const auto post = TensorAccessor(post_args, post_addr);
    const auto comb = TensorAccessor(comb_args, comb_addr);

    CircularBuffer out(cb_out);
    CircularBuffer scratch(cb_scratch);
    constexpr uint32_t planes = 24;
    scratch.reserve_back(planes);  // never pushed: scratch pages
    constexpr uint32_t page_words = 1024;
    auto* pages = reinterpret_cast<tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    // Zeroed once by NoC reads of the core's zero region: word stores on the RISC took ~40 us for the 96 KiB.
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < planes * page_words * 4; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, scratch.get_write_ptr() + offset, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        out.wait_front(1);
        const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(out.get_read_ptr());
        noc_async_write_barrier();  // the previous tile row's pages have left the scratch pages
        for (uint32_t p = 0; p < planes; ++p) {
            tt_l1_ptr uint32_t* const page = pages + p * page_words;
            for (uint32_t r = 0; r < 32; ++r) {
                page[tile_at(r, 0)] = in[plane_at(p, r)];
            }
        }
        out.pop_front(1);
        for (uint32_t c = 0; c < 4; ++c) {
            noc_async_write_page(4 * t + c, pre, reinterpret_cast<uint32_t>(pages + c * page_words));
            noc_async_write_page(4 * t + c, post, reinterpret_cast<uint32_t>(pages + (4 + c) * page_words));
        }
        for (uint32_t c = 0; c < 16; ++c) {
            noc_async_write_page(16 * t + c, comb, reinterpret_cast<uint32_t>(pages + (8 + c) * page_words));
        }
    }
    noc_async_write_barrier();
}
