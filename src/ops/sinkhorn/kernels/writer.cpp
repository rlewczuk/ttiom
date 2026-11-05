// SPDX-License-Identifier: Apache-2.0
//
// ttiom sinkhorn: writer. Per tile of results in the plane layout (sinkhorn.cpp): planes 0-3 to pre's
// columns 0-3, planes 4-7 to post's, planes 8-23 to comb's columns 0-15, by 32-bit word moves on the RISC,
// then the three tile pages. The pad columns stay 0.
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
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);  // three fp32 pages, the writer's own
    constexpr auto pre_args = TensorAccessorArgs<2>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto pre = TensorAccessor(pre_args, pre_addr);
    const auto post = TensorAccessor(post_args, post_addr);
    const auto comb = TensorAccessor(comb_args, comb_addr);

    CircularBuffer out(cb_out);
    CircularBuffer scratch(cb_scratch);
    scratch.reserve_back(3);  // never pushed: scratch pages
    constexpr uint32_t page_words = 1024;
    auto* pages = reinterpret_cast<tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    tt_l1_ptr uint32_t* const pre_page = pages;
    tt_l1_ptr uint32_t* const post_page = pages + page_words;
    tt_l1_ptr uint32_t* const comb_page = pages + 2 * page_words;
    for (uint32_t i = 0; i < 3 * page_words; ++i) {
        pages[i] = 0;
    }

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        out.wait_front(1);
        const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(out.get_read_ptr());
        noc_async_write_barrier();  // the previous tile's pages have left the scratch pages
        for (uint32_t r = 0; r < 32; ++r) {
            for (uint32_t j = 0; j < 4; ++j) {
                pre_page[tile_at(r, j)] = in[plane_at(j, r)];
                post_page[tile_at(r, j)] = in[plane_at(4 + j, r)];
            }
            for (uint32_t j = 0; j < 16; ++j) {
                comb_page[tile_at(r, j)] = in[plane_at(8 + j, r)];
            }
        }
        out.pop_front(1);
        noc_async_write_page(t, pre, reinterpret_cast<uint32_t>(pre_page));
        noc_async_write_page(t, post, reinterpret_cast<uint32_t>(post_page));
        noc_async_write_page(t, comb, reinterpret_cast<uint32_t>(comb_page));
    }
    noc_async_write_barrier();
}
