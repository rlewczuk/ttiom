// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_mixes: compute, fp32 Dest (hc_mixes.cpp has every value's path). Per unit, over its Kc K tiles:
//   1. split: x unpacked straight to Dest twice; hi = typecast fp32 → bf16 (round to nearest even, low bits masked:
//      the composite split's LLK), lo = typecast(x − hi) with the subtraction on the SFPU; both packed to bf16 CBs,
//      exactly;
//   2. Σ x²: x² per element on the SFPU, added in ascending k into one fp32 Dest tile, packed as partial 0;
//   3. the projection: hi·fn_hi + hi·fn_lo + lo·fn_hi per K tile, ascending k, at HiFi4 into one fp32 Dest tile (x in
//      in0/srcB, the weight in in1/srcA, as ttnn::matmul), packed as partial 1.
// On the reducers (partition.hpp): the C projection slots and the C Σ x² slots, each added on the SFPU in ascending
// c; Σ x² row-reduced (row_sum: one tree for every row), then · (1/20480), + eps, rsqrt (hc::rms_scale's ops in its
// order) into the scale column, and the projection times that column. A split square reducer packs the scale tile
// (fp32, an identity) for its writer to send; the projection reducer unpacks it from slot C. A flat reducer (role 3)
// does both in Dest.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_fn_hi = get_compile_time_arg_val(1);
constexpr uint32_t cb_fn_lo = get_compile_time_arg_val(2);
constexpr uint32_t cb_hi = get_compile_time_arg_val(3);
constexpr uint32_t cb_lo = get_compile_time_arg_val(4);
constexpr uint32_t cb_recv = get_compile_time_arg_val(5);
constexpr uint32_t cb_part = get_compile_time_arg_val(6);
constexpr uint32_t cb_out = get_compile_time_arg_val(7);
constexpr uint32_t chunks = get_compile_time_arg_val(8);
constexpr uint32_t chunk_tiles = get_compile_time_arg_val(9);
constexpr uint32_t eps_bits = get_compile_time_arg_val(10);
constexpr uint32_t inv_k_bits = get_compile_time_arg_val(11);  // fp32(1 / 20480)

constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_hc_mixes {

using sfpi::dst_reg;
using sfpi::vFloat;

// Each row's sum of its 32 values into column 0 of that row, for the whole tile (VectorMode::None), in one fp32 tree
// for every row. tt-metal's sfpu_reduce<SUM, Float32, REDUCE_ROW> adds rows 0-3, 4-7, 8-11 and 12-15 of a face pair
// in different trees (its merged butterfly), so a row's last bits would depend on where it sits in the tile. A
// dst_reg row loads 4 Dest rows' even (or odd) columns of one face, one Dest row per 8 lanes: the 4 loads of a 4-row
// group give each lane the 4 values of its columns 2c, 2c + 1, 16 + 2c, 17 + 2c, added in pairs, then an 8-lane
// butterfly. The other columns keep partial sums, finite and unread. Twin: src/ops/block_norm/kernels/compute.cpp.
// Unrolled: dst_reg's row is an immediate of the load.
inline void row_sum() {
#pragma GCC unroll 2
    for (int pair = 0; pair < 32; pair += 16) {
#pragma GCC unroll 4
        for (int g = 0; g < 8; g += 2) {
            const int left = pair + g;
            const int right = pair + 8 + g;
            vFloat s = (vFloat(dst_reg[left]) + vFloat(dst_reg[left + 1])) +
                       (vFloat(dst_reg[right]) + vFloat(dst_reg[right + 1]));
            vFloat t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            t = sfpi::subvec_shflror1(s);
            t = sfpi::subvec_shflror1(t);
            s = s + t;
            dst_reg[left] = s + sfpi::subvec_shflror1(s);
        }
    }
}

}  // namespace ttiom_hc_mixes
#endif

// x's K tiles of one unit into hi and lo, each x tile as it arrives.
inline void split() {
    reconfig_data_format_srca(cb_x);
    copy_init(cb_x);
    pack_reconfig_data_format(cb_hi);
    CircularBuffer hi(cb_hi);
    CircularBuffer lo(cb_lo);
    hi.reserve_back(chunk_tiles);
    lo.reserve_back(chunk_tiles);
    CircularBuffer xs(cb_x);
    for (uint32_t k = 0; k < chunk_tiles; ++k) {
        xs.wait_front(k + 1);
        tile_regs_acquire();
        copy_tile(cb_x, k, 0);
        copy_tile(cb_x, k, 1);
        typecast_tile_init<f32, bf16>();
        typecast_tile<f32, bf16>(0);  // hi
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);  // x − hi, exact in fp32
        typecast_tile_init<f32, bf16>();
        typecast_tile<f32, bf16>(1);  // lo
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_hi);
        pack_tile(1, cb_lo);
        tile_regs_release();
    }
    hi.push_back(chunk_tiles);
    lo.push_back(chunk_tiles);
}

// Σ_k x_k² per element into partial 0 (reserved by the caller); x stays in its CB.
inline void sum_squares() {
    reconfig_data_format_srca(cb_x);
    copy_init(cb_x);
    pack_reconfig_data_format(cb_part);
    tile_regs_acquire();
    copy_tile(cb_x, 0, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    for (uint32_t k = 1; k < chunk_tiles; ++k) {
        copy_tile(cb_x, k, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_part);
    tile_regs_release();
}

// The three products over the unit's K tiles into partial 1.
inline void project() {
    CircularBuffer hi(cb_hi);
    CircularBuffer lo(cb_lo);
    CircularBuffer fn_hi(cb_fn_hi);
    CircularBuffer fn_lo(cb_fn_lo);
    hi.wait_front(chunk_tiles);
    lo.wait_front(chunk_tiles);
    fn_hi.wait_front(chunk_tiles);
    fn_lo.wait_front(chunk_tiles);
    reconfig_data_format<SrcOrder::Reverse>(cb_hi, cb_fn_hi);
    matmul_init(cb_hi, cb_fn_hi);
    tile_regs_acquire();
    for (uint32_t k = 0; k < chunk_tiles; ++k) {
        matmul_tiles(cb_hi, cb_fn_hi, k, k, 0);
        matmul_tiles(cb_hi, cb_fn_lo, k, k, 0);
        matmul_tiles(cb_lo, cb_fn_hi, k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_part);
    tile_regs_release();
    hi.pop_front(chunk_tiles);
    lo.pop_front(chunk_tiles);
}

// Slots [first, first + C) added in ascending order into Dest tile dst; Dest tile 1 is the scratch.
inline void add_slots(uint32_t first, uint32_t dst) {
    copy_tile(cb_recv, first, dst);
    for (uint32_t c = 1; c < chunks; ++c) {
        copy_tile(cb_recv, first + c, 1);
        add_binary_tile_init();
        add_binary_tile(dst, 1, dst);
    }
}

// role (partition.hpp): 1 the projection with the scale from slot C, 2 the scale alone (packed from Dest tile 2),
// 3 both.
inline void reduce(uint32_t role) {
    CircularBuffer recv(cb_recv);
    CircularBuffer out(cb_out);
    recv.wait_front(role == 1 ? chunks : 2 * chunks);  // role 1: the scale comes later (reader.cpp)
    out.reserve_back(1);
    reconfig_data_format_srca(cb_recv);
    copy_init(cb_recv);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    if (role != 2) {
        add_slots(0, 0);  // the projection
    }
    if (role == 1) {
        recv.wait_front(2 * chunks);
        copy_tile(cb_recv, chunks, 2);  // the scale
    } else {
        add_slots(chunks, 2);  // Σ x² per element
        MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_hc_mixes::row_sum, 2, VectorMode::None)));
        binop_with_scalar_tile_init();
        mul_unary_tile(2, inv_k_bits);
        add_unary_tile(2, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(2);
    }
    if (role != 2) {
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 2);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(role == 2 ? 2 : 0, cb_out);
    tile_regs_release();
    out.push_back(1);
    recv.pop_front(2 * chunks);
}

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t role = get_arg_val<uint32_t>(1);
    CircularBuffer xs(cb_x);
    CircularBuffer his(cb_fn_hi);
    CircularBuffer los(cb_fn_lo);
    CircularBuffer part(cb_part);

    compute_kernel_hw_startup(cb_x, cb_part);
    for (uint32_t u = 0; u < count; ++u) {
        split();  // waits for x tile by tile; project() waits for fn
        part.reserve_back(2);
        sum_squares();
        xs.pop_front(chunk_tiles);
        project();
        part.push_back(2);
        his.pop_front(chunk_tiles);
        los.pop_front(chunk_tiles);
    }
    if (role != 0) {
        reduce(role);
    }
}
