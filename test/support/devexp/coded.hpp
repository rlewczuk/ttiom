// SPDX-License-Identifier: Apache-2.0

// The host decode and writer of Coded Form pages (docs/formats.md § Coded Pack, Page layout): the reference values
// of mxfp4_matmul's tests. Pure host code: no tt-metal packer, no cluster.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "emulation.hpp"

namespace ttiom::test::devexp {

// W [rows, cols] = [N, K] in fp32 from one matrix's Coded Form pages, the exact FP4 values, -0 as +0. Throws
// std::invalid_argument unless rows % 32 == 0, cols % 64 == 0 (both > 0) and pages.size() == rows · cols / 2048 · 1088.
Matrix decode_coded(std::span<const std::byte> pages, int rows, int cols);

// Deterministic random Coded Form pages of W [rows, cols]: stored codes uniform over the 15 nibbles other than 8,
// scale bytes s uniform in 117-127 (exponent bytes e = s + 1), one per scale block. Throws as decode_coded.
std::vector<std::byte> make_coded_pages(int rows, int cols, std::uint64_t seed);

}  // namespace ttiom::test::devexp
