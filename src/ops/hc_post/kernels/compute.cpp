// SPDX-License-Identifier: Apache-2.0
//
// ttiom hc_post: compute, fp32 DST, every input CB unpacked straight to DST (UnpackToDestFp32; a bf16 x is widened
// exactly). Per work unit (reader.cpp) and output stream j = 0..3, the SFPU calls of hc::post's composite on the same
// operands in the same order (binary_ng's SFPU multiply, the ternary addcmul with column broadcast):
//   DST1 = x, DST2 = post_j's tile, mul_binary_tile(1, 2, 0);
//   for i = 0..3: DST1 = residual_i, DST2 = comb_{4i+j}'s tile, addcmul_tile<Float32>(0, 1, 2, 0, 1.0f);
//   pack DST0 (an identity conversion).
// Those mix tiles are the composite's broadcast columns: made once per tile row, as group j is first needed, from the
// raw tiles as DST0 = 1.0, DST1 = the raw tile, DST0 *= column 0 of DST1 (exact), packed to cb_filled. The inits
// run before every copy and SFPU call, as the stock kernels run them with an fp32 DST.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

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

// Group j's 5 raw mix tiles (the front of cb_mix) to full tiles at the back of cb_filled.
inline void materialize_group() {
    CircularBuffer mix(cb_mix);
    CircularBuffer filled(cb_filled);
    mix.wait_front(5);
    for (uint32_t k = 0; k < 5; ++k) {
        filled.reserve_back(1);
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 1.0f);
        copy(cb_mix, k, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_filled);
        tile_regs_release();
        filled.push_back(1);
    }
    mix.pop_front(5);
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
    uint32_t ready = 0;  // the full mix tiles of the current row in cb_filled
    for (uint32_t u = start; u < start + count; ++u) {
        if (u != start && u % Wt == 0) {
            filled.pop_front(20);
            ready = 0;
        }
        cx.wait_front(1);
        cres.wait_front(4);
        for (uint32_t j = 0; j < 4; ++j) {
            if (ready < 5 * (j + 1)) {
                materialize_group();
                ready = 5 * (j + 1);
                filled.wait_front(ready);
            }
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
