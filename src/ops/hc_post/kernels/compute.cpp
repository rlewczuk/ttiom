// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_post: compute, fp32 DST, every input CB unpacked straight to DST (UnpackToDestFp32; a bf16 x is widened
// exactly). Per work unit (reader.cpp) and output stream j = 0..3, the SFPU calls of hc::post's composite on the same
// operands in the same order (binary_ng's SFPU multiply, the ternary addcmul with column broadcast):
//   DST1 = x, DST2 = post_j's tile, mul_binary_tile(1, 2, 0);
//   for i = 0..3: DST1 = residual_i, DST2 = comb_{4i+j}'s tile, addcmul_tile<Float32>(0, 1, 2, 0, 1.0f);
//   pack DST0 (an identity conversion).
// Those mix tiles are the composite's broadcast columns: all 20 made at a tile row's first unit, 4 at a time in
// DST (copied raw, then each replaced in place by its column 0 broadcast, packed to cb_filled). The broadcast is
// sfpu_mul_bcast_col's instruction sequence with 1.0 as the data, so its bits are those of DST0 = 1.0,
// DST0 *= column 0 of the raw tile (exact). The inits run before every copy and SFPU call, as the stock kernels
// run them with an fp32 DST.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_binary_bcast.h"
#endif

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_mix = get_compile_time_arg_val(2);  // raw mix tiles, from the reader
constexpr uint32_t cb_filled = get_compile_time_arg_val(3);
constexpr uint32_t cb_out = get_compile_time_arg_val(4);
constexpr uint32_t Wt = get_compile_time_arg_val(5);
constexpr uint32_t one = 0x3F800000;  // 1.0f, addcmul's value

namespace {

uint32_t srca = cb_x;  // the CB that srcA's unpacker is configured for

// One tile to DST, as the stock kernels do it: srcA reconfigured, then the copy init.
inline void copy(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(srca, cb);
    srca = cb;
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

constexpr uint32_t batch = 4;  // mix tiles broadcast per DST round
static_assert(batch <= get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>());

#ifdef TRISC_MATH
// DST tiles 0..batch-1 replaced by the broadcast of their column 0: per 4-row band, _process_col_bcast_row_band_<MUL>
// with the data 1.0 (LCONST_1), its one product stored to the band's 4 slots. sfpu_bcast_col_init() must have run.
inline void broadcast_col0(uint32_t, uint32_t, uint32_t) {
    using namespace ckernel::sfpu;
    constexpr auto IM = InstrModLoadStore::DEFAULT;
    for (uint32_t k = 0; k < batch; ++k) {
        for (const uint32_t left : {FACE0_BASE, FACE2_BASE}) {
            for (uint32_t band = 0; band < NUM_ROW_BANDS_PER_FACE_HALF; ++band) {
                const uint32_t l = k * DEST_TILE_SIZE_RAW + left + band * ROW_BAND_STRIDE;
                const uint32_t r = l + FACE1_BASE;
                TT_SFPLOAD(LREG_BCAST, IM, ADDR_MOD_7, l);
                lltt::replay(REPLAY_SLOT_BROADCAST, REPLAY_LEN_BROADCAST);
                _broadcast_stage3_preserve_data_();
                TTI_SFPMUL(p_sfpu::LCONST_1, LREG_BCAST, p_sfpu::LCONST_0, LREG_DATA0, 0);
                TTI_SFPNOP;
                TT_SFPSTORE(LREG_DATA0, IM, ADDR_MOD_7, l);
                TT_SFPSTORE(LREG_DATA0, IM, ADDR_MOD_7, l + ODD_COLS_OFFSET);
                TT_SFPSTORE(LREG_DATA0, IM, ADDR_MOD_7, r);
                TT_SFPSTORE(LREG_DATA0, IM, ADDR_MOD_7, r + ODD_COLS_OFFSET);
            }
        }
    }
}
#endif

// The row's 20 raw mix tiles (cb_mix) to full tiles in cb_filled, in the same order.
inline void materialize_row() {
    CircularBuffer mix(cb_mix);
    CircularBuffer filled(cb_filled);
    mix.wait_front(20);
    for (uint32_t b = 0; b < 20; b += batch) {
        filled.reserve_back(batch);
        tile_regs_acquire();
        copy(cb_mix, b, 0);
        for (uint32_t k = 1; k < batch; ++k) {
            copy_tile(cb_mix, b + k, k);
        }
        sfpu_bcast_col_init();
        MATH((_llk_math_eltwise_binary_sfpu_params_(broadcast_col0, 0, batch - 1, 0, VectorMode::None)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < batch; ++k) {
            pack_tile(k, cb_filled);
        }
        tile_regs_release();
        filled.push_back(batch);
    }
    mix.pop_front(20);
}

}  // namespace

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    CircularBuffer cx(cb_x);
    CircularBuffer cres(cb_res);
    CircularBuffer filled(cb_filled);
    CircularBuffer co(cb_out);

    compute_kernel_hw_startup(cb_x, cb_out);
    copy_init(cb_x);
    for (uint32_t u = start; u < start + count; ++u) {
        if (u == start || u % Wt == 0) {
            if (u != start) {
                filled.pop_front(20);
            }
            materialize_row();
            filled.wait_front(20);
        }
        cx.wait_front(1);
        cres.wait_front(4);
        for (uint32_t j = 0; j < 4; ++j) {
            co.reserve_back(1);
            tile_regs_acquire();
            copy(cb_x, 0, 1);
            copy(cb_filled, 5 * j, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 0);
            for (uint32_t i = 0; i < 4; ++i) {
                copy(cb_res, i, 1);
                copy(cb_filled, 5 * j + 1 + i, 2);
                addcmul_tile_init();
                addcmul_tile<DataFormat::Float32>(0, 1, 2, 0, one);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        cx.pop_front(1);
        cres.pop_front(4);
    }
    if (count > 0) {
        filled.pop_front(20);
    }
}
