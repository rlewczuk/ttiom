// SPDX-License-Identifier: Apache-2.0

// mxfp4_matmul's compute, fp32 Dest (4 tiles per acquire), LoFi (004-IQUANTS/MXFP4-MATMUL's A1).
// Per unit (mt x tile rows), per K block b, per item of this core (one output column of one unit):
//   decode   the block's kb W tiles, `batch` per acquire: unpacked from cb_in as bfp4_b to Dest, MXFP4-PROBE's
//            routine (mxfp4::carrier_tile, exact), packed to cb_w as bfp8_b (exact: a face row is one scale block);
//   matmul   Dest m (m < mt) = [partial m from cb_part, unpacked to Dest in fp32] + sum over k of x[m, k] W[n, k]^T
//            (matmul_tiles with B transposed: the slot holds W [N, K], nk), K in ascending order; packed to
//            cb_part (fp32) between blocks, to cb_out (bf16 or fp32) after the last.
// The unit count comes from the reader through cb_count (scan) or is n (grouped); the items follow from it as in
// the reader (partition.hpp). cb_x: a unit with a new x block waits for it (at its first item's matmul); its last
// user frees it after its last block. Shared scan mode: one x block for all units; otherwise one per unit and block.
// Runtime args: this core's index.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"

// The SFPU decode of a bfp4_b-carried E2M1 tile (MXFP4-PROBE's kernels/mxfp4_carrier_sfpu.h, carrier_tile; copied
// because embedded kernels cannot include a sibling file). The unpacker reads a Coded Form tile as bfp4_b: stored
// nibble = sign + 3-bit q, face-row exponent e = s + 1, so a Dest element holds v = ±q · 2^(s-128), q = 0..7, where
// the stored q is the E2M1 code with magnitudes 5 and 6 swapped. With S = 2^(s-127) the FP4 value is ±E2M1(c) · S:
//   q = 0..4, 6 (mantissa bit 21 clear): v already is the value (0, 0.5, 1, 1.5, 2, 3 times S);
//   q = 5, 7 (v = 1.25 or 1.75 times 2S, bit 21 set): the value is 4S or 6S = v's bits + 0x600000.
// So v += 3 * (v & 2^21) on the integer bits: exact, sign and zeros untouched, while the scale byte is in 3..252.
namespace mxfp4 {
sfpi_inline void carrier_tile() {
    const sfpi::vInt bit = 0x200000;
#pragma GCC unroll 32
    for (int d = 0; d < 32; ++d) {
        sfpi::vInt v = sfpi::as<sfpi::vInt>(sfpi::vFloat(sfpi::dst_reg[d]));
        sfpi::vInt b = v & bit;
        v = v + b + (b << 1);
        sfpi::dst_reg[d] = sfpi::as<sfpi::vFloat>(v);
    }
}
}  // namespace mxfp4
#endif

constexpr uint32_t cb_in = get_compile_time_arg_val(0);
constexpr uint32_t cb_w = get_compile_time_arg_val(1);
constexpr uint32_t cb_x = get_compile_time_arg_val(2);
constexpr uint32_t cb_part = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr uint32_t cb_count = get_compile_time_arg_val(5);
constexpr uint32_t kb = get_compile_time_arg_val(6);
constexpr uint32_t nb = get_compile_time_arg_val(7);
constexpr uint32_t mt = get_compile_time_arg_val(8);
constexpr uint32_t nt = get_compile_time_arg_val(9);
constexpr uint32_t num_cores = get_compile_time_arg_val(10);
constexpr uint32_t grouped_units = get_compile_time_arg_val(11);  // n (grouped); 0: scan, the count from cb_count
constexpr uint32_t shared = get_compile_time_arg_val(12);         // one x block for all units
constexpr uint32_t batch = kb % 4 == 0 ? 4 : 2;                   // decoded tiles per acquire

inline uint32_t first_item(uint32_t u, uint32_t core) {
    return (core + num_cores - ((u * nt) % num_cores)) % num_cores;
}
inline uint32_t item_count(uint32_t first) { return first < nt ? ((nt - 1 - first) / num_cores) + 1 : 0; }

inline void decode_block() {
    reconfig_data_format_srca(cb_in);
    pack_reconfig_data_format(cb_w);
    copy_init(cb_in);
    MATH((ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>()));
    for (uint32_t t = 0; t < kb; t += batch) {
        cb_wait_front(cb_in, batch);
        cb_reserve_back(cb_w, batch);
        tile_regs_acquire();
        for (uint32_t i = 0; i < batch; ++i) {
            copy_tile(cb_in, i, i);
        }
        for (uint32_t i = 0; i < batch; ++i) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(mxfp4::carrier_tile, i, VectorMode::None)));
        }
        tile_regs_commit();
        cb_pop_front(cb_in, batch);
        tile_regs_wait();
        for (uint32_t i = 0; i < batch; ++i) {
            pack_tile(i, cb_w);
        }
        tile_regs_release();
        cb_push_back(cb_w, batch);
    }
}

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    uint32_t units = grouped_units;
    if constexpr (grouped_units == 0) {
        cb_wait_front(cb_count, 1);
        units = read_tile_value(cb_count, 0, 0);
        cb_pop_front(cb_count, 1);
    }
    constexpr uint32_t block_tiles = mt * kb;
    compute_kernel_hw_startup(cb_in, cb_w);
    bool need_x = false;  // the current x block not yet waited for (carried over units that share it)
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t n_items = item_count(first_item(u, core));
        const bool new_x = shared == 0 || u == 0;
        const bool last_x = shared == 0 || u + 1 == units;
        if (new_x) {
            need_x = true;
        }
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t i = 0; i < n_items; ++i) {
                decode_block();
                if (need_x) {
                    cb_wait_front(cb_x, block_tiles);
                    need_x = false;
                }
                cb_wait_front(cb_w, kb);
                tile_regs_acquire();
                if (b > 0) {
                    reconfig_data_format_srca(cb_part);
                    copy_init(cb_part);
                    cb_wait_front(cb_part, mt);
                    for (uint32_t m = 0; m < mt; ++m) {
                        copy_tile(cb_part, m, m);
                    }
                    cb_pop_front(cb_part, mt);
                }
                reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
                matmul_init(cb_x, cb_w, 1);
                for (uint32_t k = 0; k < kb; ++k) {
                    for (uint32_t m = 0; m < mt; ++m) {
                        matmul_tiles(cb_x, cb_w, (m * kb) + k, k, m);
                    }
                }
                tile_regs_commit();
                cb_pop_front(cb_w, kb);
                const uint32_t out = b + 1 == nb ? cb_out : cb_part;
                cb_reserve_back(out, mt);
                tile_regs_wait();
                pack_reconfig_data_format(out);
                for (uint32_t m = 0; m < mt; ++m) {
                    pack_tile(m, out);
                }
                tile_regs_release();
                cb_push_back(out, mt);
            }
            if (nb > 1 || last_x) {
                if (need_x) {
                    cb_wait_front(cb_x, block_tiles);
                }
                cb_pop_front(cb_x, block_tiles);
                need_x = b + 1 < nb;
            }
        }
    }
}
