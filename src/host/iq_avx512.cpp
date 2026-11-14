// SPDX-License-Identifier: MIT
//
// Adapted from Strata (/home/rlew/tt/src/ttiom.ref/Strata, commit 46c152a1, MIT),
// src/kernels/cpu/iq_avx512.cpp: the decoders Fmt<16|17|18|22> (L53-160), the popcount
// sign masks and FmtX (L296-350), and the exact rows fold256, hsum8_ggml and row_dot_x
// (L353-420). See THIRD_PARTY_NOTICES.md.
// Changed: ttiom's names, types and style; only IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS
// (no IQ3_S); the choice of gather or scalar grid lookups and the prefetch distance
// are constants (no STRATA_IQ_* environment switches); the per-row loops are unrolled;
// no non-exact rows (row_dot, dot_rows_wide); the entry point is matmul_rows'
// MatmulRows, with up to 8 rows a pass, columns outer, and accumulate as out + s.
//
// Compiled with AVX-512 and AVX512_VPOPCNTDQ (src/host/CMakeLists.txt); call it only
// after require_cpu_features(). No std:: templates here (kernels.cpp says why).
//
// Exactness: every output equals ggml_vec_dot_<type>_q8_K's AVX2 branch
// (src/host/ggml/iq_vec_dot.c) bit for bit. Per block, ggml sums integer products
// into 8 int32 lanes (lane j: positions 4j..4j+3 of each 32-value group, times the
// group's scale). Here a 64-value chunk is two such groups in the two 256-bit halves of
// a 512-bit vector, folded at the end of the block (fold256), so each lane gets the same
// integer: integer sums are exact in any order. maddubs' int16 saturation never
// triggers: grid magnitudes are ≤ 62 and |q8| ≤ 127 (quantize_row_q8_K_ref), so a pair
// sums to at most 2 · 62 · 127 = 15748 < 32767. The float part is ggml's, in its order:
// d = fp16(x.d) * y.d, acc = fmadd(d, cvt(lanes), acc) per block in block order,
// hsum_float_8's tree, then the type's constant (0.125, IQ3_XXS 0.25).

#include "host/iq_avx512.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "host/ggml/ggml-common.h"

namespace ttiom::host::detail {

namespace {

constexpr int max_group_rows = 8;             // activation rows per pass over the weights
constexpr std::size_t prefetch_ahead = 2048;  // bytes; 0 = off

inline float h2f(std::uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline std::uint32_t u32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}
inline std::uint16_t u16(const std::uint8_t* p) {
    std::uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}
inline std::uint64_t u64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

// int16 lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (the pairs of a maddubs
// result, 16 values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(
        3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const std::uint64_t packed = static_cast<std::uint64_t>(static_cast<std::uint16_t>(s0)) |
                                 (static_cast<std::uint64_t>(static_cast<std::uint16_t>(s1)) << 16) |
                                 (static_cast<std::uint64_t>(static_cast<std::uint16_t>(s2)) << 32) |
                                 (static_cast<std::uint64_t>(static_cast<std::uint16_t>(s3)) << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64(static_cast<long long>(packed)));
}

inline long long grid64(const std::uint64_t* grid, unsigned i) { return static_cast<long long>(grid[i]); }

// Grid lookups: scalar loads, except IQ2_S's one gather of eight entries (Zen 5,
// cache-resident, one core: IQ2_S 16.7 -> 11.1 ns a block for 1 row, 19.2 -> 13.8 for 4;
// the gathers of the other types were slower or even).
inline __m512i gather64(__m256i idx, const std::uint64_t* grid) { return _mm512_i32gather_epi64(idx, grid, 8); }

// The sign masks of IQ2_XXS, IQ2_XS and IQ3_XXS: a 7-bit index whose 8th sign is the
// parity of the other seven (ksigns_iq2xs[i] = i | parity(i) << 7), for 8 groups of 8
// values at once.
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64(
        static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par)))));
}

// four 7-bit fields of each of two words -> eight dwords
inline __m256i sign_idx_xxs(std::uint32_t lo4, std::uint32_t hi4) {
    const __m256i w = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi32(static_cast<int>(lo4))), _mm_set1_epi32(static_cast<int>(hi4)), 1);
    return _mm256_and_si256(
        _mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

// Per type: chunk j (64 values) of a 256-value block -> grid magnitudes g (unsigned
// bytes), the sign mask m (bit set: negative) and the int16 scales sc.
template <int Type>
struct Fmt;

template <>
struct Fmt<type_iq2_xxs> {  // d, qs[32] u16
    static constexpr std::size_t bytes = 66;
    static constexpr float k = 0.125F;
    static void decode(const std::uint8_t* b, std::size_t j, __m512i& g, __mmask64& m, __m512i& sc) {
        const std::uint8_t* q = b + 2 + 16 * j;
        const std::uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = _mm512_set_epi64(
            grid64(iq2xxs_grid, b0 >> 24),
            grid64(iq2xxs_grid, (b0 >> 16) & 255),
            grid64(iq2xxs_grid, (b0 >> 8) & 255),
            grid64(iq2xxs_grid, b0 & 255),
            grid64(iq2xxs_grid, a0 >> 24),
            grid64(iq2xxs_grid, (a0 >> 16) & 255),
            grid64(iq2xxs_grid, (a0 >> 8) & 255),
            grid64(iq2xxs_grid, a0 & 255));
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * static_cast<int>(a1 >> 28) + 1;
        const int sb = 2 * static_cast<int>(b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <>
struct Fmt<type_iq2_xs> {  // d, qs[32] u16 (9-bit grid index, 7-bit sign index), scales[8]
    static constexpr std::size_t bytes = 74;
    static constexpr float k = 0.125F;
    static void decode(const std::uint8_t* b, std::size_t j, __m512i& g, __mmask64& m, __m512i& sc) {
        const std::uint8_t* q = b + 2 + 16 * j;
        std::uint16_t v[8];
        std::memcpy(v, q, 16);
        g = _mm512_set_epi64(
            grid64(iq2xs_grid, v[7] & 511U),
            grid64(iq2xs_grid, v[6] & 511U),
            grid64(iq2xs_grid, v[5] & 511U),
            grid64(iq2xs_grid, v[4] & 511U),
            grid64(iq2xs_grid, v[3] & 511U),
            grid64(iq2xs_grid, v[2] & 511U),
            grid64(iq2xs_grid, v[1] & 511U),
            grid64(iq2xs_grid, v[0] & 511U));
        m = sign_mask_from_idx(
            _mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q))), 9));
        const std::uint8_t s0 = b[66 + 2 * j];
        const std::uint8_t s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <>
struct Fmt<type_iq2_s> {  // d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr std::size_t bytes = 82;
    static constexpr float k = 0.125F;
    static void decode(const std::uint8_t* b, std::size_t j, __m512i& g, __mmask64& m, __m512i& sc) {
        const std::uint8_t* qs = b + 2 + 8 * j;
        const int h0 = b[66 + 2 * j];
        const int h1 = b[66 + 2 * j + 1];
        const __m256i hi = _mm256_and_si256(
            _mm256_sllv_epi32(
                _mm256_setr_epi32(h0, h0, h0, h0, h1, h1, h1, h1), _mm256_setr_epi32(8, 6, 4, 2, 8, 6, 4, 2)),
            _mm256_set1_epi32(0x300));
        g = gather64(
            _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs))), hi),
            iq2s_grid);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const std::uint8_t s0 = b[74 + 2 * j];
        const std::uint8_t s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <>
struct Fmt<type_iq3_xxs> {  // d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr std::size_t bytes = 98;
    static constexpr float k = 0.25F;
    static void decode(const std::uint8_t* b, std::size_t j, __m512i& g, __mmask64& m, __m512i& sc) {
        const std::uint8_t* q = b + 2 + 16 * j;
        const auto grid = [&](int i) { return static_cast<int>(iq3xxs_grid[q[i]]); };
        g = _mm512_set_epi32(
            grid(15),
            grid(14),
            grid(13),
            grid(12),
            grid(11),
            grid(10),
            grid(9),
            grid(8),
            grid(7),
            grid(6),
            grid(5),
            grid(4),
            grid(3),
            grid(2),
            grid(1),
            grid(0));
        const std::uint32_t a = u32(b + 2 + 64 + 8 * j);
        const std::uint32_t c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * static_cast<int>(a >> 28) + 1;
        const int sb = 2 * static_cast<int>(c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

// ggml's 8 lanes of a block: the even 32-value group's lanes plus the odd one's.
inline __m256i fold256(__m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

// hsum_float_8 of iq_vec_dot.c, the same tree.
inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// One weight row against nt Q8_K rows: res[t] = ggml_vec_dot(row, y[t]).
template <int Type, int Nt>
inline void row_dot(const std::uint8_t* row, int n_blocks, const block_q8_K* const* y, float* res) {
    __m256 accf[Nt];
#pragma GCC unroll 8
    for (int t = 0; t < Nt; ++t) {
        accf[t] = _mm256_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < n_blocks; ++i) {
        const std::uint8_t* blk = row + static_cast<std::size_t>(i) * Fmt<Type>::bytes;
        if constexpr (prefetch_ahead > 0) {
            _mm_prefetch(reinterpret_cast<const char*>(blk + prefetch_ahead), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(blk + prefetch_ahead + 64), _MM_HINT_T0);
        }
        __m512i acci[Nt];
#pragma GCC unroll 8
        for (int t = 0; t < Nt; ++t) {
            acci[t] = _mm512_setzero_si512();
        }
#pragma GCC unroll 8
        for (std::size_t j = 0; j < 4; ++j) {
            __m512i g;
            __m512i sc;
            __mmask64 m;
            Fmt<Type>::decode(blk, j, g, m, sc);
#pragma GCC unroll 8
            for (int t = 0; t < Nt; ++t) {
                const __m512i yv = _mm512_loadu_si512(y[t][i].qs + 64 * j);
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
#pragma GCC unroll 8
        for (int t = 0; t < Nt; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
        }
    }
#pragma GCC unroll 8
    for (int t = 0; t < Nt; ++t) {
        res[t] = Fmt<Type>::k * hsum8_ggml(accf[t]);
    }
}

// Rows [r0, r0 + Nt) of m, every column.
template <int Type, int Nt>
void rows_group(const MatmulRows& m, int r0) {
    const block_q8_K* y[Nt];
    float* out[Nt];
    for (int t = 0; t < Nt; ++t) {
        y[t] = static_cast<const block_q8_K*>(m.x[r0 + t]);
        out[t] = m.y[r0 + t];
    }
    const auto* w = static_cast<const std::uint8_t*>(m.weights);
    float res[Nt];
    for (int c = m.c0; c < m.c1; ++c) {
        row_dot<Type, Nt>(w + static_cast<std::size_t>(c) * m.row_bytes, m.k_blocks, y, res);
        for (int t = 0; t < Nt; ++t) {
            float& o = out[t][c - m.c0];
            o = m.accumulate ? o + res[t] : res[t];
        }
    }
}

template <int Type>
void rows_of_type(const MatmulRows& m) {
    for (int r0 = 0; r0 < m.n_rows; r0 += max_group_rows) {
        const int nt = m.n_rows - r0 < max_group_rows ? m.n_rows - r0 : max_group_rows;
        switch (nt) {
            case 1: rows_group<Type, 1>(m, r0); break;
            case 2: rows_group<Type, 2>(m, r0); break;
            case 3: rows_group<Type, 3>(m, r0); break;
            case 4: rows_group<Type, 4>(m, r0); break;
            case 5: rows_group<Type, 5>(m, r0); break;
            case 6: rows_group<Type, 6>(m, r0); break;
            case 7: rows_group<Type, 7>(m, r0); break;
            default: rows_group<Type, 8>(m, r0); break;
        }
    }
}

}  // namespace

bool iq512_rows(const MatmulRows& m) {
    switch (m.type) {
        case type_iq2_xxs: rows_of_type<type_iq2_xxs>(m); return true;
        case type_iq2_xs: rows_of_type<type_iq2_xs>(m); return true;
        case type_iq2_s: rows_of_type<type_iq2_s>(m); return true;
        case type_iq3_xxs: rows_of_type<type_iq3_xxs>(m); return true;
        default: return false;
    }
}

}  // namespace ttiom::host::detail
