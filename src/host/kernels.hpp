// SPDX-License-Identifier: Apache-2.0

#pragma once

// The seam between the Cold Expert FFN and the copied ggml kernels. kernels.cpp is
// compiled with AVX-512, so this interface holds only PODs and raw pointers (no
// inline std:: templates whose AVX-512 copy could win at link time). Call it only
// after require_cpu_features().

#include <cstddef>
#include <cstdint>

namespace ttiom::host::detail {

// ggml type ids of the Host Variant matrices
inline constexpr int type_iq2_xxs = 16;
inline constexpr int type_iq2_xs = 17;
inline constexpr int type_iq3_xxs = 18;
inline constexpr int type_iq2_s = 22;

inline constexpr int qk_k = 256;                     // values per block
inline constexpr std::size_t q8k_block_bytes = 292;  // block_q8_K
inline constexpr int tiled_max_rows = 256;           // rows per tiled window
// Experts with fewer rows take the vec_dots. The own vec_dot rows (iq_avx512.hpp) beat the
// tiled kernel at every hostexp_bench case up to 256 rows per expert (docs/PERF.md § Host
// kernels), so no expert reaches it: the tiled path runs only when forced (force_path), for
// the bench and the tests.
inline constexpr int tiled_min_rows = 1 << 30;

// The path of an expert with expert_rows rows. It is chosen once per expert, as
// upstream's mul_mat_id does, so a short last window of a long expert stays tiled.
constexpr bool tiled_for(int expert_rows) { return expert_rows >= tiled_min_rows; }

// The path of every expert: by its rows (tiled_for), or forced to one path.
enum class Path : std::uint8_t { by_rows, vec_dot, tiled };

// The path the FFN takes for an expert of expert_rows rows: tiled_for, unless force_path
// forced one.
bool path_tiled(int expert_rows);

// Tests and hostexp_bench only: force every expert onto one path (Path::by_rows ends it).
// Set it only while no matmul_rows runs, as force_ggml_vec_dots.
void force_path(Path p);

struct MatmulRows {
    int type;               // one of the type_* ids
    const void* weights;    // row 0 of the [N, K] slab
    std::size_t row_bytes;  // weight row stride
    int k_blocks;           // K / 256
    int c0, c1;             // output columns (weight rows) [c0, c1)
    int n_rows;             // activation rows
    const void* const* x;   // x[r]: row r as k_blocks block_q8_K
    float* const* y;        // y[r][c - c0]: row r's output for column c
    bool accumulate;        // add to y instead of storing
    bool tiled;             // the tiled kernel, else the vec_dots: path_tiled(the expert's rows)
    void* workspace;        // matmul_workspace_bytes(), 64-byte aligned, one per worker
};

std::size_t matmul_workspace_bytes();

// y = W[c0:c1] · x for every row: ggml's vec_dot per (row, column) (computed by
// iq512_rows, bit for bit), or with tiled ggml's tiled kernel in windows of
// tiled_max_rows rows. Each output element is computed
// whole, over K in a fixed order, so a row's result depends only on the path.
// Aborts on a type other than the type_* ids.
void matmul_rows(const MatmulRows& m);

// Tests and hostexp_bench only: with true, the vec_dot path runs ggml's AVX2 vec_dots
// instead of ttiom's AVX-512 rows (iq_avx512.hpp), which give the same bits faster.
// Set it only while no matmul_rows runs (the pool's run() orders it for its workers).
void force_ggml_vec_dots(bool on);

// quantize_row_q8_K_ref: k floats (a multiple of 256) to k / 256 block_q8_K at y.
void quantize_q8k(const float* x, void* y, std::int64_t k);

}  // namespace ttiom::host::detail
