// SPDX-License-Identifier: Apache-2.0
//
// ttiom sinkhorn: writer. Per tile of results in the plane layout (sinkhorn.cpp), for the core's planes
// [plane_begin, plane_end): plane p to column 0 of scratch page p - plane_begin by 32-bit word moves on the RISC,
// then plane p < 4 to pre's tile 4t + p, 4 + j to post's 4t + j and 8 + c to comb's 16t + c (the column pitch of 32,
// sinkhorn.hpp). Every other word stays 0.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

// As in reader.cpp.
constexpr uint32_t row_at(uint32_t r) { return (r / 16) * 512 + (r % 16) * 16; }
constexpr uint32_t plane_at(uint32_t d) { return 64 * (d / 2) + d % 2; }
constexpr uint32_t lane_at(uint32_t l) { return 16 * (l / 8) + 2 * (l % 8); }

// One plane's 32 lanes to column 0 of a tile page: compile-time offsets, 8 loads ahead of their 8 stores.
inline void move_plane(tt_l1_ptr uint32_t* __restrict page, const tt_l1_ptr uint32_t* __restrict in) {
#pragma GCC unroll 4
    for (uint32_t g = 0; g < 32; g += 8) {
        uint32_t v[8];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            v[i] = in[lane_at(g + i)];
        }
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            page[row_at(g + i)] = v[i];
        }
    }
}

void kernel_main() {
    const uint32_t pre_addr = get_arg_val<uint32_t>(0);
    const uint32_t post_addr = get_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles = get_arg_val<uint32_t>(3);
    const uint32_t start_id = get_arg_val<uint32_t>(4);
    const uint32_t plane_begin = get_arg_val<uint32_t>(5);
    const uint32_t plane_end = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(1);  // a page a plane, the writer's own
    constexpr auto pre_args = TensorAccessorArgs<2>();
    constexpr auto post_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto pre = TensorAccessor(pre_args, pre_addr);
    const auto post = TensorAccessor(post_args, post_addr);
    const auto comb = TensorAccessor(comb_args, comb_addr);

    CircularBuffer out(cb_out);
    CircularBuffer scratch(cb_scratch);
    const uint32_t planes = plane_end - plane_begin;
    scratch.reserve_back(planes);  // never pushed: scratch pages
    constexpr uint32_t page_words = 1024;
    auto* pages = reinterpret_cast<tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    // Zeroed once by NoC reads of the core's zero region: word stores on the RISC took ~40 us for 96 KiB.
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t offset = 0; offset < planes * page_words * 4; offset += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, scratch.get_write_ptr() + offset, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    for (uint32_t t = start_id; t < start_id + num_tiles; ++t) {
        out.wait_front(1);
        const auto* in = reinterpret_cast<const tt_l1_ptr uint32_t*>(out.get_read_ptr());
        noc_async_write_barrier();  // the previous tile row's pages have left the scratch pages
        for (uint32_t p = plane_begin; p < plane_end; ++p) {
            move_plane(pages + (p - plane_begin) * page_words, in + plane_at(p));
        }
        out.pop_front(1);
        for (uint32_t p = plane_begin; p < plane_end; ++p) {
            const uint32_t page = reinterpret_cast<uint32_t>(pages + (p - plane_begin) * page_words);
            if (p < 4) {
                noc_async_write_page(4 * t + p, pre, page);
            } else if (p < 8) {
                noc_async_write_page(4 * t + p - 4, post, page);
            } else {
                noc_async_write_page(16 * t + p - 8, comb, page);
            }
        }
    }
    noc_async_write_barrier();
}
