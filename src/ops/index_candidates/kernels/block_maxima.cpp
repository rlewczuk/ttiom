// SPDX-License-Identifier: Apache-2.0
//
// ttiom candidate block maxima: the units (row r, chunk c) of C / 8 blocks (C columns), u = c * B + r, dealt
// round-robin over the cores (core, core + num_cores, ...), covering all nbp blocks of a row. A unit reads the columns
// of its chunk below P = min(ceil32(valid_len), T) (none past P), writes the maxima of its blocks of 8 columns there,
// -inf for its other blocks, and +inf at the row's pin. So reads scale with P, and only the -inf writes with nbp.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t neg_inf = 0xFF80;
constexpr uint32_t pos_inf = 0x7F80;

// bf16 bits as an unsigned key in the order of their values (no NaN in the scores), -0 and denormals first flushed
// to +0, as the FPU reads them.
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
    const uint32_t valid_addr = get_arg_val<uint32_t>(1);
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
    constexpr uint32_t num_blocks = get_compile_time_arg_val(6);  // nbp, a multiple of 32
    constexpr uint32_t chunk = get_compile_time_arg_val(7);       // C, a multiple of 256
    constexpr uint32_t num_cores = get_compile_time_arg_val(8);
    constexpr uint32_t num_units = get_compile_time_arg_val(9);  // B * ceil(nbp / (C / 8))
    constexpr auto valid_args = TensorAccessorArgs<10>();
    constexpr auto pin_args = TensorAccessorArgs<valid_args.next_compile_time_args_offset()>();
    constexpr auto scores_args = TensorAccessorArgs<pin_args.next_compile_time_args_offset()>();
    constexpr auto maxima_args = TensorAccessorArgs<scores_args.next_compile_time_args_offset()>();
    const auto valid = TensorAccessor(valid_args, valid_addr);
    const auto pins = TensorAccessor(pin_args, pin_addr);
    const auto scores = TensorAccessor(scores_args, scores_addr);
    const auto maxima = TensorAccessor(maxima_args, maxima_addr);
    constexpr uint32_t blocks_per_chunk = chunk / 8;

    // Scratch, never pushed: valid_len (align bytes), the pins, a chunk of scores, its maxima. Each part starts
    // aligned, since an L1 address must match its DRAM peer modulo the NoC alignment and every DRAM page is aligned.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t valid_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t pins_l1 = valid_l1 + align;
    const uint32_t chunk_l1 = pins_l1 + pins_bytes;
    const uint32_t out_l1 = chunk_l1 + chunk * 2;
    const auto* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_l1);
    const auto* pin = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pins_l1);
    const auto* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_l1);
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);

    // The step's valid_len, at a fixed DRAM address a replay refreshes (the load after a cache invalidation); the pins
    // of rows row_offset .. row_offset + B, read from an entry index aligned down to pin_align, rounded up to it, which
    // keeps the read inside the aligned page.
    const uint32_t first = row_offset & ~(pin_align / 4 - 1);
    noc_async_read(valid.get_noc_addr(0), valid_l1, 4);
    noc_async_read(
        pins.get_noc_addr(0, first * 4),
        pins_l1,
        ((row_offset + num_rows - first) * 4 + pin_align - 1) & ~(pin_align - 1));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t v = word[0] < width ? word[0] : width;
    const uint32_t prefix = (v + 31) & ~31U;  // P <= T

    for (uint32_t u = core; u < num_units; u += num_cores) {
        const uint32_t c = u / num_rows;
        const uint32_t r = u - c * num_rows;
        const uint32_t c0 = c * chunk;
        const uint32_t len = prefix > c0 ? (prefix - c0 < chunk ? prefix - c0 : chunk) : 0;
        const uint32_t b0 = c * blocks_per_chunk;
        const uint32_t nw = num_blocks - b0 < blocks_per_chunk ? num_blocks - b0 : blocks_per_chunk;
        if (len != 0) {
            noc_async_read(scores.get_noc_addr(r, c0 * 2), chunk_l1, len * 2);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        noc_async_writes_flushed();  // the last unit's maxima have left out_l1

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
        const uint32_t p = pin[row_offset - first + r] - b0;  // kSentinel and other chunks' pins wrap past nw
        if (p < nw) {
            out[p] = pos_inf;
        }
        noc_async_write(out_l1, maxima.get_noc_addr(r, b0 * 2), nw * 2);  // a multiple of 64 bytes
    }
    noc_async_write_barrier();
}
