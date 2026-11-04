// SPDX-License-Identifier: MIT
//
// The entry point of tiled.cpp. Replaces llama.cpp ggml/src/ggml-cpu/tiled/tiled.h
// at commit 8642541b255bfb5dc39cd351a178be09013a55d6 (Copyright (c) 2023-2026 The
// ggml authors), whose entries take ggml tensors. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <stddef.h>
#include <stdint.h>

// ggml type ids
#define TILED_TYPE_IQ2_XXS 16
#define TILED_TYPE_IQ2_XS  17
#define TILED_TYPE_IQ3_XXS 18
#define TILED_TYPE_IQ2_S   22

// bytes of the per-thread workspace (a tiled_ws, 64-byte aligned)
size_t tiled_ws_size(void);

// One expert window: output columns [c0, c1) of the weights (row 0 at weights, row
// stride row_bytes, k_blocks blocks of 256 per row) for n_rows (1..256) activation
// rows. rows[j] points at row j's k_blocks block_q8_K; out[j][c - c0] receives its
// column c, stored, or added to with accumulate. Returns false for another type.
bool tiled_mmid_window(int type, const void * weights, size_t row_bytes, int k_blocks, int c0, int c1, int n_rows,
                       const void * const * rows, float * const * out, bool accumulate, void * ws);
