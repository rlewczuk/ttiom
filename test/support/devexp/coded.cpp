// SPDX-License-Identifier: Apache-2.0

#include "coded.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::test::devexp {
namespace {

constexpr std::size_t kPage = 1088;

// The page count of W [rows, cols]; throws unless the shape is whole tile pairs.
std::size_t page_count(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || rows % 32 != 0 || cols % 64 != 0) {
        throw std::invalid_argument(
            "Coded Form shape " + std::to_string(rows) + " x " + std::to_string(cols) +
            ": rows must be a positive multiple of 32, cols of 64");
    }
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) / 2048;
}

// splitmix64: the same stream on every standard library, unlike std::uniform_int_distribution.
std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

}  // namespace

Matrix decode_coded(std::span<const std::byte> pages, int rows, int cols) {
    const std::size_t npages = page_count(rows, cols);
    if (pages.size() != npages * kPage) {
        throw std::invalid_argument(
            "Coded Form pages of " + std::to_string(rows) + " x " + std::to_string(cols) + ": " +
            std::to_string(pages.size()) + " bytes, expected " + std::to_string(npages * kPage));
    }
    // The FP4 magnitude of a stored magnitude: 3.0 and 4.0 are swapped (docs/formats.md § Codes).
    static constexpr std::array<float, 8> kMag = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 4.0F, 3.0F, 6.0F};
    const auto k = static_cast<std::size_t>(cols);
    const std::size_t ct = k / 32;
    auto w = std::make_shared<std::vector<float>>(static_cast<std::size_t>(rows) * k);
    for (std::size_t p = 0; p < npages; ++p) {
        const std::byte* page = pages.data() + p * kPage;
        for (std::size_t half = 0; half < 2; ++half) {  // tiles A and B
            const std::size_t tile = 2 * p + half;
            const std::size_t tr = tile / ct, tc = tile % ct;
            const std::byte* codes = page + (half != 0 ? 576 : 0);
            const std::byte* e = page + (half != 0 ? 544 : 512);
            for (std::size_t m = 0; m < 1024; ++m) {
                const std::size_t f = m / 256, fr = (m % 256) / 16, fc = m % 16;
                const std::size_t i = 16 * (f / 2) + fr, j = 16 * (f % 2) + fc;
                const auto byte = std::to_integer<unsigned>(codes[128 * f + 8 * fr + fc / 2]);
                const unsigned q = fc % 2 != 0 ? byte >> 4U : byte & 15U;
                // e = s + 1, and the value is v(c) · 2^(s - 127)
                float v = std::ldexp(kMag[q & 7U], std::to_integer<int>(e[i]) - 128);
                if ((q & 8U) != 0 && v != 0) {
                    v = -v;  // a stored +0 stays +0
                }
                (*w)[(32 * tr + i) * k + 32 * tc + j] = v;
            }
        }
    }
    return Matrix{std::move(w), rows, cols};
}

std::vector<std::byte> make_coded_pages(int rows, int cols, std::uint64_t seed) {
    const std::size_t npages = page_count(rows, cols);
    static constexpr std::array<unsigned, 15> kStored = {0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
    std::vector<std::byte> out(npages * kPage);
    std::uint64_t state = seed;
    const auto nibble = [&] { return kStored[splitmix64(state) % kStored.size()]; };
    for (std::size_t p = 0; p < npages; ++p) {
        std::byte* page = out.data() + p * kPage;
        for (std::size_t b = 0; b < kPage; ++b) {
            if (b >= 512 && b < 576) {
                page[b] = static_cast<std::byte>(117 + splitmix64(state) % 11 + 1);  // e = s + 1
            } else {
                const unsigned lo = nibble();
                page[b] = static_cast<std::byte>(lo | (nibble() << 4U));
            }
        }
    }
    return out;
}

}  // namespace ttiom::test::devexp
