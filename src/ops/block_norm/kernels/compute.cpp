// SPDX-License-Identifier: Apache-2.0
//
// ttiom block_norm: compute, fp32 Dest, every fp32 input CB unpacked straight to Dest (block_norm.cpp has every
// value's path).
//   Phase 1, per unit: x² per element added in ascending k in one fp32 Dest tile, row-reduced (row_sum: the row sums
//   in column 0, one tree for every row), packed as the unit's partial. At count = 1 the unit's x tiles stay in their
//   CB for phase 2.
//   On the reducer: the C slots added in ascending c, · fp32(1/W), + eps, rsqrt (hc::rms_scale's ops in its order),
//   packed as the row tile's scale s.
//   Phase 2, per unit and x tile: x · s (column broadcast), · the weight's row 0 (row broadcast), typecast fp32 → bf16
//   to nearest even (the LLK ttnn::typecast uses), packed bf16 (exact).
// The inits run before every copy and SFPU call, as the stock kernels run them with an fp32 Dest.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_recv = get_compile_time_arg_val(2);
constexpr uint32_t cb_scale = get_compile_time_arg_val(3);
constexpr uint32_t cb_part = get_compile_time_arg_val(4);
constexpr uint32_t cb_s = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t chunks = get_compile_time_arg_val(7);
constexpr uint32_t chunk_tiles = get_compile_time_arg_val(8);
constexpr uint32_t eps_bits = get_compile_time_arg_val(9);
constexpr uint32_t inv_w_bits = get_compile_time_arg_val(10);  // fp32(1 / W)

constexpr uint32_t f32 = static_cast<uint32_t>(DataFormat::Float32);
constexpr uint32_t bf16 = static_cast<uint32_t>(DataFormat::Float16_b);

#ifdef TRISC_MATH
namespace ttiom_block_norm {

using sfpi::dst_reg;
using sfpi::vFloat;

// Each row's sum of its 32 values into column 0 of that row, for the whole tile (VectorMode::None), in one fp32 tree
// for every row. tt-metal's sfpu_reduce<SUM, Float32, REDUCE_ROW> adds rows 0-3, 4-7, 8-11 and 12-15 of a face pair
// in different trees (its merged butterfly), so a row's last bits would depend on where it sits in the tile. A
// dst_reg row loads 4 Dest rows' even (or odd) columns of one face, one Dest row per 8 lanes: the 4 loads of a 4-row
// group give each lane the 4 values of its columns 2c, 2c + 1, 16 + 2c, 17 + 2c, added in pairs, then an 8-lane
// butterfly. The other columns keep partial sums, finite and unread. Twin: src/ops/hc_mixes/kernels/compute.cpp.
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

}  // namespace ttiom_block_norm
#endif

namespace {

uint32_t srca = cb_x;  // the CB that srcA's unpacker is configured for

// One tile to Dest, as the stock kernels do it: srcA reconfigured, then the copy init.
inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(srca, cb);
    srca = cb;
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

// Σ_k x_k² per element of one unit, row-reduced, into a partial; x stays in its CB.
inline void sum_squares() {
    CircularBuffer xs(cb_x);
    CircularBuffer part(cb_part);
    part.reserve_back(1);
    tile_regs_acquire();
    xs.wait_front(1);
    copy(cb_x, 0, 0);
    mul_binary_tile_init();
    mul_binary_tile(0, 0, 0);
    for (uint32_t k = 1; k < chunk_tiles; ++k) {
        xs.wait_front(k + 1);
        copy(cb_x, k, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 1, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_block_norm::row_sum, 0, VectorMode::None)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_part);
    tile_regs_release();
    part.push_back(1);
}

// The C slots added in ascending c, then the scale of hc::rms_scale.
inline void reduce() {
    CircularBuffer recv(cb_recv);
    CircularBuffer s(cb_s);
    recv.wait_front(chunks);
    s.reserve_back(1);
    tile_regs_acquire();
    copy(cb_recv, 0, 0);
    for (uint32_t c = 1; c < chunks; ++c) {
        copy(cb_recv, c, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_w_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s);
    tile_regs_release();
    s.push_back(1);
    recv.pop_front(chunks);
}

// The unit's Kc out tiles from its x tiles, its scale in slot j and the widened weight tiles as they arrive.
inline void normalize(uint32_t j) {
    CircularBuffer xs(cb_x);
    CircularBuffer ws(cb_w);
    CircularBuffer out(cb_out);
    for (uint32_t k = 0; k < chunk_tiles; ++k) {
        xs.wait_front(k + 1);
        ws.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        copy(cb_x, k, 0);
        copy(cb_scale, j, 1);
        copy(cb_w, 0, 2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(0, 2);
        typecast_tile_init<f32, bf16>();
        typecast_tile<f32, bf16>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        ws.pop_front(1);
    }
    xs.pop_front(chunk_tiles);
}

}  // namespace

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t reduces = get_arg_val<uint32_t>(1);
    CircularBuffer xs(cb_x);
    CircularBuffer scales(cb_scale);

    compute_kernel_hw_startup(cb_x, cb_part);
    pack_reconfig_data_format(cb_part);
    for (uint32_t u = 0; u < count; ++u) {
        sum_squares();
        if (count > 1) {
            xs.pop_front(chunk_tiles);  // read again in phase 2
        }
    }
    if (reduces != 0) {
        pack_reconfig_data_format(cb_s);
        reduce();
    }
    scales.wait_front(count);
    pack_reconfig_data_format(cb_out);
    for (uint32_t j = 0; j < count; ++j) {
        normalize(j);
    }
    scales.pop_front(count);
}
