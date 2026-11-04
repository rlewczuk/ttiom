// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::dense {

// The bf16 row-major embedding table [vocab, width], read into RAM once.
class EmbeddingTable {
public:
    // Throws std::invalid_argument unless the tensor is bf16 and row-major.
    EmbeddingTable(const DevicePack&, const PackTensor&);

    int vocab() const { return vocab_; }
    int width() const { return width_; }
    std::size_t row_bytes() const { return static_cast<std::size_t>(width_) * 2; }
    // Row i of out = the row of tokens[i]. Throws std::out_of_range for a token outside the table or an out
    // other than tokens.size() rows.
    void gather(std::span<const std::int32_t> tokens, std::span<std::byte> out) const;

private:
    io::AlignedBuffer buf_;
    std::span<const std::byte> rows_;
    int vocab_ = 0, width_ = 0;
};

// One region write of E0: rows [first_row, first_row + rows) take the step's rows, or zeros.
struct E0Region {
    int first_row, rows;
    bool zero;
    bool operator==(const E0Region&) const = default;
};

// The writes of a step of `rows` valid rows after one of `prev_rows` on the same shape: the data rows, then
// the rows that turned into padding (docs/architecture.md § 3.7).
std::vector<E0Region> e0_regions(int prev_rows, int rows);

// The head of segment A_0: embed_rows [1,1,R,W] bf16 ROW_MAJOR, tilized, in fp32, as the 4 streams of
// streams [1,1,R,4W] fp32 TILE (model.py 1261).
void expand_embedding(const ttnn::Tensor& embed_rows, ttnn::Tensor& streams);

}  // namespace ttiom::dense
