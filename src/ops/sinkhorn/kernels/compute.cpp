// SPDX-License-Identifier: Apache-2.0
//
// ttiom sinkhorn: compute. Per tile, with fp32 DST: the planes (reader.cpp) are unpacked straight to DST 0,
// the SFPU computes kernel.py's hc_split_sinkhorn in place, lane = row, and DST 0 is packed as fp32 (an
// identity conversion) for the writer. Plane j < 4 becomes pre[j], plane 4 + j post[j], plane 8 + 4i + k
// comb[i][k]; planes 24-31 are scratch. Runtime args: the tile count, then whether this core computes pre and post
// (planes 0-7) and comb (planes 8-23); the parts share no plane, so either alone gives the same bits as both.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_planes = get_compile_time_arg_val(0);
constexpr uint32_t cb_out = get_compile_time_arg_val(1);
constexpr uint32_t iters = get_compile_time_arg_val(2);
constexpr uint32_t eps_bits = get_compile_time_arg_val(3);

#ifdef TRISC_MATH
#include "ckernel_sfpu_sigmoid.h"
#include "sfpu/ckernel_sfpu_converter.h"

namespace ttiom_sinkhorn {

using ckernel::sfpu::Converter;
using sfpi::dst_reg;
using sfpi::vFloat;

// Common runtime args: scale[0..2], then base[0..23].
sfpi_inline vFloat scale(int i) { return Converter::as_float(get_common_arg_val<uint32_t>(i)); }
sfpi_inline vFloat base(int j) { return Converter::as_float(get_common_arg_val<uint32_t>(3 + j)); }
sfpi_inline vFloat eps() { return Converter::as_float(eps_bits); }

// pre[j] = sigmoid(m * scale[0] + base[j]) + eps, post[j] = 2 sigmoid(m * scale[1] + base[4 + j]).
inline void pre_post() {
    const vFloat s0 = scale(0);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const vFloat x = vFloat(dst_reg[j]) * s0 + base(j);
        dst_reg[j] = ckernel::sfpu::_sfpu_sigmoid_<true>(x) + eps();
    }
    const vFloat s1 = scale(1);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        const vFloat x = vFloat(dst_reg[4 + j]) * s1 + base(4 + j);
        dst_reg[4 + j] = ckernel::sfpu::_sfpu_sigmoid_<true>(x) * 2.0f;
    }
}

// Plane of comb[i][k]; scratch plane of row i's max.
constexpr int comb_at(int i, int k) { return 8 + 4 * i + k; }
constexpr int max_at(int i) { return 24 + i; }

// c[i][k] = mixes * scale[2] + base, then the row softmax with the row max subtracted, + eps.
inline void softmax() {
    const vFloat s2 = scale(2);
#pragma GCC unroll 16
    for (int j = 0; j < 16; ++j) {
        dst_reg[8 + j] = vFloat(dst_reg[8 + j]) * s2 + base(8 + j);
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        vFloat m = dst_reg[comb_at(i, 0)];
#pragma GCC unroll 3
        for (int k = 1; k < 4; ++k) {
            const vFloat x = dst_reg[comb_at(i, k)];
            v_if(x > m) { m = x; }
            v_endif;
        }
        dst_reg[max_at(i)] = m;
    }
    // Each exp on its own, so that its temporaries alone take the LRegs.
#pragma GCC unroll 16
    for (int j = 0; j < 16; ++j) {
        dst_reg[8 + j] =
            ckernel::sfpu::_sfpu_exp_fp32_accurate_(vFloat(dst_reg[8 + j]) - vFloat(dst_reg[max_at(j / 4)]));
    }
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
        const vFloat sum =
            vFloat(dst_reg[comb_at(i, 0)]) + dst_reg[comb_at(i, 1)] + dst_reg[comb_at(i, 2)] + dst_reg[comb_at(i, 3)];
        const vFloat r = ckernel::sfpu::sfpu_reciprocal_iter<2>(sum);
        const vFloat e = eps();
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            dst_reg[comb_at(i, k)] = vFloat(dst_reg[comb_at(i, k)]) * r + e;
        }
    }
}

// c /= (row sum + eps) for ROWS, else c /= (column sum + eps), as c * (1 / (sum + eps)).
template <bool ROWS>
inline void normalize() {
    const auto at = [](int g, int e) { return ROWS ? comb_at(g, e) : comb_at(e, g); };
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const vFloat sum = vFloat(dst_reg[at(g, 0)]) + dst_reg[at(g, 1)] + dst_reg[at(g, 2)] + dst_reg[at(g, 3)];
        const vFloat r = ckernel::sfpu::sfpu_reciprocal_iter<2>(sum + eps());
#pragma GCC unroll 4
        for (int e = 0; e < 4; ++e) {
            dst_reg[at(g, e)] = vFloat(dst_reg[at(g, e)]) * r;
        }
    }
}

inline void split(uint32_t with_pre_post, uint32_t with_comb) {
    if (with_pre_post != 0) {
        pre_post();
    }
    if (with_comb == 0) {
        return;
    }
    softmax();
    normalize<false>();
#pragma GCC unroll 0
    for (uint32_t it = 1; it < iters; ++it) {
        normalize<true>();
        normalize<false>();
    }
}

}  // namespace ttiom_sinkhorn
#endif

void kernel_main() {
    const uint32_t num_tiles = get_arg_val<uint32_t>(0);
    [[maybe_unused]] const uint32_t with_pre_post = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t with_comb = get_arg_val<uint32_t>(2);
    CircularBuffer planes(cb_planes);
    CircularBuffer out(cb_out);

    compute_kernel_hw_startup(cb_planes, cb_out);
    copy_init(cb_planes);
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));  // vConstFloatPrgm0 = 2 for the reciprocals
    for (uint32_t t = 0; t < num_tiles; ++t) {
        planes.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        copy_tile(cb_planes, 0, 0);
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            ttiom_sinkhorn::split, 0, VectorMode::None, with_pre_post, with_comb)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        planes.pop_front(1);
    }
}
