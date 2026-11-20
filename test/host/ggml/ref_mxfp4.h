// SPDX-License-Identifier: MIT
//
// The declarations of ref_mxfp4.c (llama.cpp ggml/src/ggml-quants.h and
// ggml/src/ggml-cpu/quants.h at commit 8642541b255bfb5dc39cd351a178be09013a55d6,
// Copyright (c) 2023-2026 The ggml authors), with C linkage and the block types as void
// pointers. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void quantize_row_q8_0_ref(const float * x, void * y, int64_t k);
void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
