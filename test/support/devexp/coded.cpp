// SPDX-License-Identifier: Apache-2.0

#include "coded.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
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

// round_fp4_per16's scale rule: the power of two that brings the block's amax to <= 6.
float block_scale(float amax) { return std::exp2(std::ceil(std::log2(amax / 6.0F))); }

// E2M1 to nearest with ties to even of q = |w| / scale <= 6.
float e2m1(float q) {
    const float v = q < 2.0F   ? std::nearbyint(q * 2.0F) / 2.0F
                    : q < 4.0F ? std::nearbyint(q)
                               : std::nearbyint(q / 2.0F) * 2.0F;
    return std::min(v, 6.0F);
}

}  // namespace

void round_fp4_per32(std::span<float> w) {
    if (w.size() % 32 != 0) {
        throw std::invalid_argument("devexp::round_fp4_per32: the size is not a multiple of 32");
    }
    for (std::size_t i = 0; i < w.size(); i += 32) {
        float amax = 0.0F;
        for (std::size_t j = i; j < i + 32; ++j) {
            amax = std::max(amax, std::fabs(w[j]));
        }
        if (amax == 0.0F) {
            continue;
        }
        const float scale = block_scale(amax);
        for (std::size_t j = i; j < i + 32; ++j) {
            w[j] = std::copysign(e2m1(std::fabs(w[j]) / scale) * scale, w[j]);
        }
    }
}

std::vector<std::byte> pack_coded(std::span<const float> w, int rows, int cols) {
    const std::size_t npages = page_count(rows, cols);
    const auto k = static_cast<std::size_t>(cols);
    if (w.size() != static_cast<std::size_t>(rows) * k) {
        throw std::invalid_argument("pack_coded: w is not [rows, cols]");
    }
    const std::size_t ct = k / 32;
    std::vector<std::byte> out(npages * kPage);
    for (std::size_t tr = 0; tr < static_cast<std::size_t>(rows) / 32; ++tr) {
        for (std::size_t tc = 0; tc < ct; ++tc) {
            const std::size_t tile = tr * ct + tc;
            std::byte* page = out.data() + tile / 2 * kPage;
            std::byte* codes = page + (tile % 2 != 0 ? 576 : 0);
            std::byte* e = page + (tile % 2 != 0 ? 544 : 512);
            for (std::size_t i = 0; i < 32; ++i) {
                const float* block = w.data() + (32 * tr + i) * k + 32 * tc;
                float amax = 0.0F;
                for (std::size_t j = 0; j < 32; ++j) {
                    if (!std::isfinite(block[j])) {
                        throw std::invalid_argument(
                            "pack_coded: W[" + std::to_string(32 * tr + i) + ", " + std::to_string(32 * tc + j) +
                            "] is not finite");
                    }
                    amax = std::max(amax, std::fabs(block[j]));
                }
                int exponent = 0;  // log2 of the scale
                if (amax != 0.0F) {
                    (void)std::frexp(block_scale(amax), &exponent);
                    --exponent;  // frexp's mantissa is in [0.5, 1)
                }
                const int s = exponent + 127;
                if (s < 3 || s > 252) {
                    throw std::invalid_argument(
                        "pack_coded: row " + std::to_string(32 * tr + i) + ", block " + std::to_string(tc) +
                        ": scale byte " + std::to_string(s) + " outside 3-252");
                }
                e[i] = static_cast<std::byte>(s + 1);
                for (std::size_t j = 0; j < 32; ++j) {
                    const float q = std::ldexp(std::fabs(block[j]), -exponent);
                    // The checkpoint code's magnitude index: 0, 0.5, 1, 1.5, 2, 3, 4, 6 -> 0-7; stored with 3.0 and
                    // 4.0 swapped (docs/formats.md § Codes).
                    static constexpr std::array<float, 8> kStoredMag = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 4.0F, 3.0F, 6.0F};
                    const auto* at = std::find(kStoredMag.begin(), kStoredMag.end(), q);
                    if (at == kStoredMag.end()) {
                        throw std::invalid_argument(
                            "pack_coded: W[" + std::to_string(32 * tr + i) + ", " + std::to_string(32 * tc + j) +
                            "] = " + std::to_string(block[j]) + " is off its block's FP4 grid");
                    }
                    unsigned nibble = static_cast<unsigned>(at - kStoredMag.begin());
                    if (nibble != 0 && std::signbit(block[j])) {
                        nibble |= 8U;  // -0 is stored as +0
                    }
                    // Element (i, j) of the tile: face f, face row fr, face column fc.
                    const std::size_t f = 2 * (i / 16) + j / 16, fr = i % 16, fc = j % 16;
                    std::byte& byte = codes[128 * f + 8 * fr + fc / 2];
                    byte |= static_cast<std::byte>(fc % 2 != 0 ? nibble << 4U : nibble);
                }
            }
        }
    }
    return out;
}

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

std::map<int, Expert> decode_coded_experts(const CodedPack& pack, int layer, std::span<const int> experts) {
    std::vector<Expert> decoded(experts.size());
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < std::min<std::size_t>(16, experts.size()); ++t) {
        threads.emplace_back([&] {
            for (std::size_t i = next++; i < experts.size(); i = next++) {
                const CodedExpert& e = pack.expert(layer, experts[i]);
                for (int m = 0; m < 3; ++m) {
                    const CodedMatrix& t = e.matrices[m];
                    io::AlignedBuffer buf;
                    Matrix w = decode_coded(pack.read(t.bytes, buf), static_cast<int>(t.n), static_cast<int>(t.k));
                    (m == 0 ? decoded[i].gate : m == 1 ? decoded[i].up : decoded[i].down) = std::move(w);
                }
            }
        });
    }
    for (std::thread& t : threads) {
        t.join();
    }
    std::map<int, Expert> out;
    for (std::size_t i = 0; i < experts.size(); ++i) {
        out.emplace(experts[i], std::move(decoded[i]));
    }
    return out;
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
