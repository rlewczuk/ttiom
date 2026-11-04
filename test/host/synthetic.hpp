// SPDX-License-Identifier: Apache-2.0

#pragma once

// Synthetic Host Variant weights and activations for the test_hostexp suites.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "host/kernels.hpp"

namespace ttiom::test::host {

// splitmix64: fast, and the same stream on every run.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // [0, 1)
    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
    double normal() {  // Box-Muller
        const double u1 = uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(1.0 - u1)) * std::cos(6.283185307179586 * u2);
    }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }

private:
    std::uint64_t state_;
};

inline std::size_t block_bytes(int type) {
    switch (type) {
        case ttiom::host::detail::type_iq2_xxs: return 66;
        case ttiom::host::detail::type_iq2_xs: return 74;
        case ttiom::host::detail::type_iq2_s: return 82;
        case ttiom::host::detail::type_iq3_xxs: return 98;
        default: throw std::invalid_argument("block_bytes: unknown type");
    }
}

inline const char* type_name(int type) {
    switch (type) {
        case ttiom::host::detail::type_iq2_xxs: return "IQ2_XXS";
        case ttiom::host::detail::type_iq2_xs: return "IQ2_XS";
        case ttiom::host::detail::type_iq2_s: return "IQ2_S";
        case ttiom::host::detail::type_iq3_xxs: return "IQ3_XXS";
        default: return "?";
    }
}

// fp16 bits of a normal value, mantissa truncated.
inline std::uint16_t to_fp16(float f) {
    const auto bits = std::bit_cast<std::uint32_t>(f);
    const auto exp = static_cast<int>((bits >> 23) & 0xffU) - 127 + 15;
    return static_cast<std::uint16_t>(
        ((bits >> 16) & 0x8000U) | (static_cast<std::uint32_t>(exp) << 10) | ((bits >> 13) & 0x3ffU));
}

// n_blocks random blocks of type: random bytes, then each block's leading fp16 scale
// (the d of all four types) drawn from [0.002, 0.02].
inline void fill_random_blocks(int type, std::byte* out, std::size_t n_blocks, Rng& rng) {
    const std::size_t bytes = block_bytes(type);
    const std::size_t total = n_blocks * bytes;
    std::size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        const std::uint64_t v = rng.next();
        std::memcpy(out + i, &v, 8);
    }
    for (; i < total; ++i) {
        out[i] = static_cast<std::byte>(rng.next());
    }
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::uint16_t d = to_fp16(static_cast<float>(rng.uniform(0.002, 0.02)));
        std::memcpy(out + b * bytes, &d, 2);
    }
}

// Q8_K rows of n_rows × k random normal values times scale.
inline std::vector<std::byte> random_q8k_rows(int n_rows, int k, double scale, Rng& rng) {
    std::vector<float> x(static_cast<std::size_t>(k));
    const std::size_t row_bytes =
        static_cast<std::size_t>(k / ttiom::host::detail::qk_k) * ttiom::host::detail::q8k_block_bytes;
    std::vector<std::byte> q(static_cast<std::size_t>(n_rows) * row_bytes);
    for (int r = 0; r < n_rows; ++r) {
        for (auto& v : x) {
            v = static_cast<float>(scale * rng.normal());
        }
        ttiom::host::detail::quantize_q8k(x.data(), q.data() + static_cast<std::size_t>(r) * row_bytes, k);
    }
    return q;
}

}  // namespace ttiom::test::host
