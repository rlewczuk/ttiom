// SPDX-License-Identifier: MIT
//
// ttiom's stand-in for the parts of ggml.h, ggml-impl.h and ggml-cpu/simd-mappings.h
// (llama.cpp at commit 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c)
// 2023-2026 The ggml authors) that the copied files in this directory use:
// GGML_RESTRICT, GGML_UNUSED, GGML_ASSERT (prints and aborts), MIN, and the FP16 to
// FP32 conversion (F16C when compiled with it, else exact bit manipulation, so the
// baseline-compiled test oracle can use it too). See THIRD_PARTY_NOTICES.md.

#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__F16C__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
#define GGML_RESTRICT __restrict__
#else
#define GGML_RESTRICT restrict
#endif

#define GGML_UNUSED(x) (void)(x)

#define GGML_ASSERT(x)                                                                    \
    do {                                                                                  \
        if (!(x)) {                                                                       \
            fprintf(stderr, "%s:%d: GGML_ASSERT(%s) failed\n", __FILE__, __LINE__, #x); \
            abort();                                                                      \
        }                                                                                 \
    } while (0)

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

static inline float ggml_shim_fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (man << 13);  // inf, nan
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;  // +-0
    } else {
        // subnormal: normalize
        exp = 113u;
        while ((man & 0x400u) == 0) {
            man <<= 1;
            --exp;
        }
        bits = sign | (exp << 23) | ((man & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);  // NOLINT(clang-analyzer-security.insecureAPI.DeprecatedOrUnsafeBufferHandling): 4 bytes
    return f;
#endif
}

#define GGML_CPU_FP16_TO_FP32(x) ggml_shim_fp16_to_fp32(x)
#define GGML_FP16_TO_FP32(x) ggml_shim_fp16_to_fp32(x)
#define ggml_fp16_to_fp32(x) ggml_shim_fp16_to_fp32(x)
