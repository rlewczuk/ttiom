// SPDX-License-Identifier: Apache-2.0
//
// ttiom candidate block maxima with a per-row range: row r of the scores works on table row q = row_offset + r,
// (start s, length l), over its region of columns [s, s + W) clipped to T, Wq wide, with the prefix
// P = min(ceil32(l), Wq). The units (row r, chunk c of C columns of the region), u = c * B + r, are dealt round-robin
// over the cores as kernels/block_maxima.cpp. A unit reads its row's table entry, the region's columns of its chunk
// below P, and writes the region's blocks s/8 + c*C/8 .. of its chunk: the maxima of 8 columns below P, -inf after,
// +inf at the row's pin (an absolute block). Blocks outside the region are not written.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t neg_inf = 0xFF80;
constexpr uint32_t pos_inf = 0x7F80;

// As kernels/block_maxima.cpp: bf16 bits as an unsigned key in the order of their values, -0 and denormals as +0.
inline uint32_t order_key(uint32_t x) {
    if ((x & 0x7F80) == 0) {
        return 0x8000;
    }
    return (x & 0x8000) != 0 ? (~x & 0xFFFF) : (x | 0x8000);
}
inline uint32_t key_bits(uint32_t k) { return (k & 0x8000) != 0 ? (k & 0x7FFF) : (~k & 0xFFFF); }

}  // namespace

void kernel_main() {
    const uint32_t scores_addr = get_arg_val<uint32_t>(0);
    const uint32_t table_addr = get_arg_val<uint32_t>(1);
    const uint32_t pin_addr = get_arg_val<uint32_t>(2);
    const uint32_t maxima_addr = get_arg_val<uint32_t>(3);
    const uint32_t core = get_arg_val<uint32_t>(4);
    const uint32_t row_offset = get_arg_val<uint32_t>(5);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);       // the largest NoC alignment, a power of 2
    constexpr uint32_t pin_align = get_compile_time_arg_val(2);   // the alignment of `pin`, a power of 2
    constexpr uint32_t pins_bytes = get_compile_time_arg_val(3);  // a multiple of align
    constexpr uint32_t num_rows = get_compile_time_arg_val(4);    // B
    constexpr uint32_t width = get_compile_time_arg_val(5);       // T, a multiple of 32
    constexpr uint32_t region = get_compile_time_arg_val(6);      // W, a multiple of 32, <= T
    constexpr uint32_t chunk = get_compile_time_arg_val(7);       // C, a multiple of 256
    constexpr uint32_t num_cores = get_compile_time_arg_val(8);
    constexpr uint32_t num_units = get_compile_time_arg_val(9);  // B * ceil(W / C)
    constexpr auto table_args = TensorAccessorArgs<10>();
    constexpr auto pin_args = TensorAccessorArgs<table_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<pin_args.next_compile_time_args_offset()>();
    constexpr auto maxima_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    const auto table = TensorAccessor(table_args, table_addr);
    const auto pins = TensorAccessor(pin_args, pin_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto maxima = TensorAccessor(maxima_args, maxima_addr);
    constexpr uint32_t blocks_per_chunk = chunk / 8;

    // Scratch, never pushed: a table row (align bytes), the pins, a chunk of scores, its maxima (align bytes more:
    // the source of a write sits at its DRAM destination's offset modulo align, which is only 16 B aligned when s is
    // not a multiple of 256).
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t range_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t pins_l1 = range_l1 + align;
    const uint32_t chunk_l1 = pins_l1 + pins_bytes;
    const uint32_t out_l1 = chunk_l1 + chunk * 2;
    const auto* range = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(range_l1);
    const auto* pin = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pins_l1);
    const auto* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1);

    // The pins of rows row_offset .. row_offset + B, as kernels/block_maxima.cpp reads them.
    const uint32_t first = row_offset & ~(pin_align / 4 - 1);
    noc_async_read(
        pins.get_noc_addr(0, first * 4),
        pins_l1,
        ((row_offset + num_rows - first) * 4 + pin_align - 1) & ~(pin_align - 1));
    noc_async_read_barrier();

    for (uint32_t u = core; u < num_units; u += num_cores) {
        const uint32_t c = u / num_rows;
        const uint32_t r = u - c * num_rows;
        const uint32_t c0 = c * chunk;
        noc_async_read(table.get_noc_addr(row_offset + r), range_l1, 8);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t s = range[0], l = range[1];
        const uint32_t wq = s < width ? (width - s < region ? width - s : region) : 0;  // a multiple of 32
        if (c0 >= wq) {
            continue;
        }
        const uint32_t prefix = l >= wq ? wq : (l + 31) & ~31U;  // P <= Wq
        const uint32_t len = prefix > c0 ? (prefix - c0 < chunk ? prefix - c0 : chunk) : 0;
        const uint32_t nw = (wq - c0) / 8 < blocks_per_chunk ? (wq - c0) / 8 : blocks_per_chunk;
        const uint32_t b0 = (s / 8) + (c * blocks_per_chunk);  // the unit's first block, absolute
        if (len != 0) {
            noc_async_read(scores.get_noc_addr(r, (s + c0) * 2), chunk_l1, len * 2);  // 128 B aligned
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        noc_async_writes_flushed();  // the last unit's maxima have left out_l1
        const uint32_t src = out_l1 + ((b0 * 2) & (align - 1));
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);

        const uint32_t nb = len / 8;
        for (uint32_t j = 0; j < nb; ++j) {
            uint32_t best = 0;
            for (uint32_t q = 0; q < 4; ++q) {
                const uint32_t w = in[(4 * j) + q];
                const uint32_t lo = order_key(w & 0xFFFF), hi = order_key(w >> 16);
                best = lo > best ? lo : best;
                best = hi > best ? hi : best;
            }
            out[j] = static_cast<uint16_t>(key_bits(best));
        }
        for (uint32_t j = nb; j < nw; ++j) {
            out[j] = neg_inf;
        }
        const uint32_t p = pin[row_offset - first + r] - b0;  // pins outside the unit's blocks wrap past nw
        if (p < nw) {
            out[p] = pos_inf;
        }
        noc_async_write(src, maxima.get_noc_addr(r, b0 * 2), nw * 2);  // 16 B aligned, a multiple of 8 bytes
    }
    noc_async_write_barrier();
}
