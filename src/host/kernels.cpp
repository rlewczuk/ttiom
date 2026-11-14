// SPDX-License-Identifier: Apache-2.0

// Compiled with AVX-512 (src/host/CMakeLists.txt). No std:: templates here: their
// COMDAT copies would carry AVX-512 code into baseline callers.

#include "host/kernels.hpp"

#include <cstdio>
#include <cstdlib>

#include "host/ggml/iq_vec_dot.h"
#include "host/iq_avx512.hpp"
#include "host/ggml/tiled.h"

namespace ttiom::host::detail {

static_assert(type_iq2_xxs == TILED_TYPE_IQ2_XXS && type_iq2_xs == TILED_TYPE_IQ2_XS);
static_assert(type_iq2_s == TILED_TYPE_IQ2_S && type_iq3_xxs == TILED_TYPE_IQ3_XXS);

namespace {

bool ggml_vec_dots_forced = false;
Path forced_path = Path::by_rows;

[[noreturn]] void unknown_type(int type) {
    std::fprintf(stderr, "ttiom::host::detail::matmul_rows: unsupported ggml type %d\n", type);
    std::abort();
}

using VecDot = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*, std::size_t, int);

VecDot vec_dot_of(int type) {
    switch (type) {
        case type_iq2_xxs: return ggml_vec_dot_iq2_xxs_q8_K;
        case type_iq2_xs: return ggml_vec_dot_iq2_xs_q8_K;
        case type_iq2_s: return ggml_vec_dot_iq2_s_q8_K;
        case type_iq3_xxs: return ggml_vec_dot_iq3_xxs_q8_K;
        default: return nullptr;
    }
}

void matmul_vec_dot(const MatmulRows& m, VecDot dot) {
    const int k = m.k_blocks * qk_k;
    const auto* w = static_cast<const unsigned char*>(m.weights);
    for (int c = m.c0; c < m.c1; ++c) {
        const unsigned char* row = w + static_cast<std::size_t>(c) * m.row_bytes;
        for (int r = 0; r < m.n_rows; ++r) {
            float s = 0.0F;
            dot(k, &s, 0, row, 0, m.x[r], 0, 1);
            float& out = m.y[r][c - m.c0];
            out = m.accumulate ? out + s : s;
        }
    }
}

}  // namespace

std::size_t matmul_workspace_bytes() { return tiled_ws_size(); }

void force_ggml_vec_dots(bool on) { ggml_vec_dots_forced = on; }

void force_path(Path p) { forced_path = p; }

bool path_tiled(int expert_rows) {
    switch (forced_path) {
        case Path::vec_dot: return false;
        case Path::tiled: return true;
        default: return tiled_for(expert_rows);
    }
}

void matmul_rows(const MatmulRows& m) {
    if (m.n_rows <= 0 || m.c1 <= m.c0) {
        return;
    }
    if (!m.tiled) {
        if (!ggml_vec_dots_forced) {
            if (!iq512_rows(m)) {
                unknown_type(m.type);
            }
            return;
        }
        const VecDot dot = vec_dot_of(m.type);
        if (dot == nullptr) {
            unknown_type(m.type);
        }
        matmul_vec_dot(m, dot);
        return;
    }
    for (int r0 = 0; r0 < m.n_rows; r0 += tiled_max_rows) {
        const int n = m.n_rows - r0 < tiled_max_rows ? m.n_rows - r0 : tiled_max_rows;
        if (!tiled_mmid_window(
                m.type,
                m.weights,
                m.row_bytes,
                m.k_blocks,
                m.c0,
                m.c1,
                n,
                m.x + r0,
                m.y + r0,
                m.accumulate,
                m.workspace)) {
            unknown_type(m.type);
        }
    }
}

void quantize_q8k(const float* x, void* y, std::int64_t k) { quantize_row_q8_K_ref(x, y, k); }

}  // namespace ttiom::host::detail
