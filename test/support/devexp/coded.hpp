// SPDX-License-Identifier: Apache-2.0

// The host decode, packer and random writer of Coded Form pages (docs/formats.md § Coded Pack, Page layout): the
// reference values of mxfp4_matmul's tests, the synthetic Coded Form slots of HotExpertFfn's, and the Coded
// Pack's experts for DEVEXP's and MOE's emulations. Host code that reads a CodedPack; no tt-metal packer, no cluster.

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "emulation.hpp"
#include "ttiom/loader/coded_pack.hpp"

namespace ttiom::test::devexp {

// W [rows, cols] = [N, K] in fp32 from one matrix's Coded Form pages, the exact FP4 values, -0 as +0. Throws
// std::invalid_argument unless rows % 32 == 0, cols % 64 == 0 (both > 0) and pages.size() == rows · cols / 2048 · 1088.
Matrix decode_coded(std::span<const std::byte> pages, int rows, int cols);

// The listed experts of one layer, each matrix decode_coded from its pages in `pack`, keyed by expert id. On up to 16
// threads: one-threaded, decode_coded held devexp_full_a at one core (199 s).
std::map<int, Expert> decode_coded_experts(const CodedPack& pack, int layer, std::span<const int> experts);

// Deterministic random Coded Form pages of W [rows, cols]: stored codes uniform over the 15 nibbles other than 8,
// scale bytes s uniform in 117-127 (exponent bytes e = s + 1), one per scale block. Throws as decode_coded.
std::vector<std::byte> make_coded_pages(int rows, int cols, std::uint64_t seed);

// Rounds row-major W [rows, cols] in place to FP4 values as the Coded Pack holds them: per 32 consecutive columns
// (one scale block along K in nk), scale s = 2^ceil(log2(amax / 6)), w = s * E2M1(w / s), E2M1 to nearest with ties
// to even.
void round_fp4_per32(std::span<float> w);

// The Coded Form pages of W [rows, cols] (fp32, row-major), whose every scale block of 32 along K holds E2M1 values
// times one power of two: per block the scale s = 2^ceil(log2(amax / 6)) (round_fp4_per32's), stored as the E8M0
// byte log2(s) + 127; -0 as +0; an all-zero block gets the scale byte 127. Throws std::invalid_argument for a shape
// as decode_coded, a value off its block's grid, or a scale byte outside 3-252 (docs/formats.md § Range).
std::vector<std::byte> pack_coded(std::span<const float> w, int rows, int cols);

}  // namespace ttiom::test::devexp
