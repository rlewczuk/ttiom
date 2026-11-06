// SPDX-License-Identifier: Apache-2.0
//
// ttiom TILE row write: src row r into dst row rows[r] for every rows[r] < T whose tile row t / 32 this core owns
// ((t / 32) % num_cores == core), so no two cores touch one tile. The core reads all row ids in one read, then walks
// them in order: on a new tile row it writes the previous one back, waits for that write (a later entry may name
// it again), and reads the W / 32 tiles of the new one; it reads the src row and patches it into the tiles.
//
// Row i of a tile is face row i % 16 of faces 2 (i / 16) and 2 (i / 16) + 1, 16 values each. bf16 tiles: 4 faces
// of 256 values. bfp8_b tiles: 64 exponent bytes (one per face row, in face order), then 4 faces of 256 mantissa
// bytes. A face row's exponent and mantissas depend on its own 16 values only.
#include <cstdint>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {

constexpr uint32_t face_values = 256;

// One face row of 16 bf16 values as bfp8_b, by convert_u32_to_bfp<Bfp8_b, false> (tt-metal blockfloat_common.cpp)
// on the bf16 values widened to fp32.
inline void pack_bfp8_face_row(
    const volatile tt_l1_ptr uint16_t* in, volatile tt_l1_ptr uint8_t* exponent, volatile tt_l1_ptr uint8_t* out) {
    uint16_t v[16];
    uint32_t shared = 0;
    for (uint32_t j = 0; j < 16; ++j) {
        v[j] = in[j];
        const uint32_t e = (v[j] >> 7) & 0xFF;
        shared = e > shared ? e : shared;
    }
    *exponent = static_cast<uint8_t>(shared);
    for (uint32_t j = 0; j < 16; ++j) {
        const uint32_t e = (v[j] >> 7) & 0xFF;
        if (e == 0) {  // zero or denormal
            out[j] = 0;
            continue;
        }
        const uint32_t diff = shared - e;
        uint32_t m = (1U << 23) | ((v[j] & 0x7FU) << 16);
        m = diff < 32 ? m >> diff : 0;
        const uint32_t round = m & 0x1FFFF;  // below the 7 kept bits
        m >>= 17;
        if (round > 0x10000 || (round == 0x10000 && (m & 1) != 0)) {
            ++m;
        }
        m = m > 127 ? 127 : m;
        const uint32_t sign = m == 0 ? 0 : (v[j] >> 15) & 1;
        out[j] = static_cast<uint8_t>((sign << 7) | m);
    }
}

}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t rows_addr = get_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_arg_val<uint32_t>(2);
    const uint32_t core = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(0);
    constexpr uint32_t align = get_compile_time_arg_val(1);         // the largest NoC alignment, a power of 2
    constexpr uint32_t ids_bytes = get_compile_time_arg_val(2);     // a multiple of align
    constexpr uint32_t tiles_bytes = get_compile_time_arg_val(3);   // a multiple of align
    constexpr uint32_t ids_align = get_compile_time_arg_val(4);     // the alignment of `rows`, a power of 2
    constexpr uint32_t num_ids = get_compile_time_arg_val(5);       // R
    constexpr uint32_t num_dst_rows = get_compile_time_arg_val(6);  // T
    constexpr uint32_t row_tiles = get_compile_time_arg_val(7);     // W / 32
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(8);
    constexpr bool bfp8 = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t num_cores = get_compile_time_arg_val(10);
    constexpr auto rows_args = TensorAccessorArgs<11>();
    constexpr auto src_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(rows_args, rows_addr);
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);

    // Scratch, never pushed. An L1 address must match its DRAM peer modulo the NoC alignment, and every DRAM page
    // is aligned, so each part starts aligned.
    CircularBuffer scratch_cb(cb_scratch);
    scratch_cb.reserve_back(1);
    const uint32_t ids_l1 = (scratch_cb.get_write_ptr() + align - 1) & ~(align - 1);
    const uint32_t tiles_l1 = ids_l1 + ids_bytes;
    const uint32_t src_l1 = tiles_l1 + tiles_bytes;
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
    const auto* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src_l1);

    // The read is rounded up to the alignment of `rows`, which keeps it inside its aligned page.
    noc_async_read(rows.get_noc_addr(0), ids_l1, (num_ids * 4 + ids_align - 1) & ~(ids_align - 1));
    noc_async_read_barrier();
    invalidate_l1_cache();

    constexpr uint32_t none = 0xFFFF'FFFF;
    uint32_t held = none;  // the tile row in L1
    const auto write_back = [&] {
        for (uint32_t c = 0; c < row_tiles; ++c) {
            noc_async_write_page(held * row_tiles + c, dst, tiles_l1 + c * tile_bytes);
        }
        noc_async_write_barrier();
    };
    for (uint32_t r = 0; r < num_ids; ++r) {
        const uint32_t t = ids[r];
        if (t >= num_dst_rows || (t >> 5) % num_cores != core) {
            continue;
        }
        if ((t >> 5) != held) {
            if (held != none) {
                write_back();
            }
            held = t >> 5;
            for (uint32_t c = 0; c < row_tiles; ++c) {
                noc_async_read_page(held * row_tiles + c, dst, tiles_l1 + c * tile_bytes);
            }
        }
        noc_async_read_page(r, src, src_l1);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t i = t & 31;
        for (uint32_t c = 0; c < row_tiles; ++c) {
            const uint32_t tile = tiles_l1 + c * tile_bytes;
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t face = (i >> 4) * 2 + h;
                const uint32_t at = face * face_values + (i & 15) * 16;  // the face row's first value
                const volatile tt_l1_ptr uint16_t* in = row + c * 32 + h * 16;
                if constexpr (bfp8) {
                    pack_bfp8_face_row(
                        in,
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + face * 16 + (i & 15)),
                        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tile + 64 + at));
                } else {
                    auto* out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile + at * 2);
                    for (uint32_t j = 0; j < 16; ++j) {
                        out[j] = in[j];
                    }
                }
            }
        }
    }
    if (held != none) {
        write_back();
    }
}
