// SPDX-License-Identifier: MIT
//
// The declarations of iq_vec_dot.c, as in llama.cpp ggml/src/ggml-cpu/quants.h and
// ggml/src/ggml-quants.h at commit 8642541b255bfb5dc39cd351a178be09013a55d6,
// Copyright (c) 2023-2026 The ggml authors. Changed: only these five, with C linkage
// and ggml's block types as void pointers. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void ggml_vec_dot_iq2_xxs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq2_xs_q8_K (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq2_s_q8_K  (int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_iq3_xxs_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

// y: k / 256 block_q8_K
void quantize_row_q8_K_ref(const float * x, void * y, int64_t k);

#ifdef __cplusplus
}
#endif
