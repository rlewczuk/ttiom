// SPDX-License-Identifier: Apache-2.0
//
// ttiom rounding: compute. Per tile, with fp32 DST: x (fp32, from the reader) -> DST 0 and the block amax
// broadcast over the block -> DST 1, both unpacked straight to DST; the SFPU derives each block's scale from
// amax and rounds x in place; DST 0 is packed as fp32 (an identity conversion) for the writer.
// The scale and the rounding use integer operations on the fp32 bits and exact comparisons only, so the
// result does not depend on how the SFPU rounds (see rounding.cpp for the derivation of the constants).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

// Variants, as rounding.cpp numbers them.
constexpr uint32_t FP8_E8M0_32 = 0;
constexpr uint32_t FP4_E8M0_32 = 1;
constexpr uint32_t FP4_E4M3_16 = 2;

constexpr uint32_t variant = get_compile_time_arg_val(0);
constexpr uint32_t floor_bits = get_compile_time_arg_val(1);  // fp32 bits of the amax floor
// Power-of-two scales: the biased scale exponent is exp(amax) + base + (mantissa(amax) >= j_mant), or kfloor
// when amax < floor. Unused by FP4_E4M3_16.
constexpr int32_t base = static_cast<int32_t>(get_compile_time_arg_val(2));
constexpr int32_t j_mant = static_cast<int32_t>(get_compile_time_arg_val(3));
constexpr int32_t kfloor = static_cast<int32_t>(get_compile_time_arg_val(4));
constexpr uint32_t cb_x = get_compile_time_arg_val(5);
constexpr uint32_t cb_amax = get_compile_time_arg_val(6);
constexpr uint32_t cb_y = get_compile_time_arg_val(7);

#ifdef TRISC_MATH
namespace ttiom_rounding {

using sfpi::dst_reg;
using sfpi::vFloat;
using sfpi::vInt;

constexpr int tile = 32;  // dst_reg rows per tile

// Rounds |x| (fp32 bits a, exponent field ex) to nearest even at quantum 2^max(e_x - MBITS, k + QMIN), where
// s = 2^k has the biased exponent ks, then clamps at GRID_MAX * s. That is round(x / s) * s on the grid
// (E4M3: MBITS 3, QMIN -9; E2M1: MBITS 1, QMIN -1). Returns the magnitude bits.
template <int MBITS, int QMIN, int EMAX, int MAX_MANT>
sfpi_inline vInt round_pow2(vInt a, vInt ks) {
    vInt ex = a >> 23;
    // r: the low bits of the 24-bit significand m below the quantum, at most 25 (then m rounds to 0)
    vInt r = ks + (QMIN + 23) - ex;
    v_if(r < 23 - MBITS) { r = 23 - MBITS; }
    v_endif;
    v_if(r > 25) { r = 25; }
    v_endif;
    vInt m = (a & 0x7FFFFF) | 0x800000;
    vInt half = sfpi::shft(vInt(1), r - 1);
    vInt lsb = sfpi::shft(m, vInt(0) - r, sfpi::ShiftMode::Logical) & 1;
    vInt mr = sfpi::shft(m + half - 1 + lsb, vInt(0) - r, sfpi::ShiftMode::Logical);
    // mr << r is the rounded significand: 2^23 to 2^24 (a carry), or 0
    vInt y = ((ex - 1) << 23) + sfpi::shft(mr, r);
    v_if(mr == 0) { y = 0; }
    v_endif;
    vInt y_max = ((ks + EMAX) << 23) | MAX_MANT;
    v_if(y > y_max) { y = y_max; }
    v_endif;
    return y;
}

// The biased exponent of the power-of-two scale of a block with amax bits ab.
sfpi_inline vInt pow2_scale(vInt ab) {
    vInt ks = (ab >> 23) + base;
    v_if((ab & 0x7FFFFF) >= j_mant) { ks = ks + 1; }
    v_endif;
    v_if(ab < static_cast<int32_t>(floor_bits)) { ks = kfloor; }
    v_endif;
    return ks;
}

// The E4M3 scale e4m3(amax / 6), round to nearest even, saturating at 448, for amax >= the floor: an
// approximation of amax / 6 is truncated to the E4M3 grid (lo), and amax is compared exactly with 6 times the
// midpoint of lo and the next grid value (hi). amax / 6 is either exactly that midpoint or far from it, so
// the comparison decides as an IEEE fp32 division followed by the cast would.
sfpi_inline vFloat e4m3_scale(vInt ab) {
    v_if(ab < static_cast<int32_t>(floor_bits)) { ab = static_cast<int32_t>(floor_bits); }
    v_endif;
    vFloat approx = sfpi::as<vFloat>(ab) * vFloat(1.0f / 6.0f);
    vInt sb = sfpi::as<vInt>(approx);
    // E4M3 keeps 3 mantissa bits from 2^-6 up, fewer below (quantum 2^-9)
    vInt keep = (sb >> 23) - (127 - 9);
    v_if(keep < 0) { keep = 0; }
    v_endif;
    v_if(keep > 3) { keep = 3; }
    v_endif;
    vInt drop = 23 - keep;
    vInt step = sfpi::shft(vInt(1), drop);
    vInt lo = sb - (sb & (step - 1));
    vInt mid = lo + sfpi::shft(vInt(1), drop - 1);
    vInt six_mid = sfpi::as<vInt>(sfpi::as<vFloat>(mid) * vFloat(6.0f));  // exact: at most 7 significant bits
    vInt s = lo;
    v_if(ab > six_mid) { s = lo + step; }
    v_elseif(ab == six_mid) {
        // a tie goes to the even code: bit `drop` of lo's significand (the implicit one when keep is 0)
        vInt odd = sfpi::shft((lo & 0x7FFFFF) | 0x800000, vInt(0) - drop, sfpi::ShiftMode::Logical) & 1;
        v_if(odd != 0) { s = lo + step; }
        v_endif;
    }
    v_endif;
    constexpr int32_t e4m3_max = 0x43E00000;  // 448
    v_if(s > e4m3_max) { s = e4m3_max; }
    v_endif;
    return sfpi::as<vFloat>(s);
}

// E2M1 rounding of |x| (bits a) at an E4M3 scale s, by exact comparisons with the grid midpoints times s
// (both have at most 4 significant bits, so the products are exact); ties go to the even code.
sfpi_inline vInt round_e2m1(vInt a, vFloat s) {
    vFloat y = vFloat(0.0f);
    v_if(a > sfpi::as<vInt>(s * vFloat(0.25f))) { y = s * vFloat(0.5f); }
    v_endif;
    v_if(a >= sfpi::as<vInt>(s * vFloat(0.75f))) { y = s; }
    v_endif;
    v_if(a > sfpi::as<vInt>(s * vFloat(1.25f))) { y = s * vFloat(1.5f); }
    v_endif;
    v_if(a >= sfpi::as<vInt>(s * vFloat(1.75f))) { y = s * vFloat(2.0f); }
    v_endif;
    v_if(a > sfpi::as<vInt>(s * vFloat(2.5f))) { y = s * vFloat(3.0f); }
    v_endif;
    v_if(a >= sfpi::as<vInt>(s * vFloat(3.5f))) { y = s * vFloat(4.0f); }
    v_endif;
    v_if(a > sfpi::as<vInt>(s * vFloat(5.0f))) { y = s * vFloat(6.0f); }
    v_endif;
    return sfpi::as<vInt>(y);
}

// DST 0 = rounded x, for one face; the block amax of each element is in DST 1.
inline void round_face() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        vInt xb = sfpi::as<vInt>(vFloat(dst_reg[0]));
        vInt ab = sfpi::as<vInt>(vFloat(dst_reg[tile]));
        vInt a = xb & 0x7FFFFFFF;
        vInt y;
        if constexpr (variant == FP8_E8M0_32) {
            y = round_pow2<3, -9, 8, 0x600000>(a, pow2_scale(ab));
        } else if constexpr (variant == FP4_E8M0_32) {
            y = round_pow2<1, -1, 2, 0x400000>(a, pow2_scale(ab));
        } else {
            y = round_e2m1(a, e4m3_scale(ab));
        }
        dst_reg[0] = sfpi::as<vFloat>(y | (xb & static_cast<int32_t>(0x80000000)));
        dst_reg++;
    }
}

}  // namespace ttiom_rounding
#endif

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    CircularBuffer x(cb_x);
    CircularBuffer amax(cb_amax);
    CircularBuffer y(cb_y);

    compute_kernel_hw_startup(cb_x, cb_amax, cb_y);
    copy_init(cb_x);
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t t = 0; t < num_tiles; ++t) {
        x.wait_front(1);
        amax.wait_front(1);
        y.reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_x, 0, 0);
        copy_tile(cb_amax, 0, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ttiom_rounding::round_face, 0, VectorMode::RC)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
        y.push_back(1);
        amax.pop_front(1);
        x.pop_front(1);
    }
}
