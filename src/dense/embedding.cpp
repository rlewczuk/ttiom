// SPDX-License-Identifier: Apache-2.0

#include "dense/embedding.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>

namespace ttiom::dense {

EmbeddingTable::EmbeddingTable(const DevicePack& pack, const PackTensor& t) {
    if (t.format != TensixFormat::bf16 || !t.layout.row_major() || t.shape.size() != 3 || t.shape[0] != 1) {
        throw std::invalid_argument("embedding: " + t.name + " is not a bf16 row-major [1, vocab, width] tensor");
    }
    vocab_ = static_cast<int>(t.shape[1]);
    width_ = static_cast<int>(t.shape[2]);
    if (t.bytes.size != static_cast<std::uint64_t>(vocab_) * row_bytes()) {
        throw std::invalid_argument("embedding: " + t.name + " has a payload of another size than its shape");
    }
    rows_ = pack.read(t.bytes, buf_);
}

void EmbeddingTable::gather(std::span<const std::int32_t> tokens, std::span<std::byte> out) const {
    const std::size_t row = row_bytes();
    if (out.size() != tokens.size() * row) {
        throw std::out_of_range("embedding: the output holds another number of rows than the tokens");
    }
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int32_t token = tokens[i];
        if (token < 0 || token >= vocab_) {
            throw std::out_of_range("embedding: token " + std::to_string(token) + " outside the table");
        }
        std::memcpy(out.data() + i * row, rows_.data() + static_cast<std::size_t>(token) * row, row);
    }
}

std::vector<E0Region> e0_regions(int prev_rows, int rows) {
    std::vector<E0Region> regions{{.first_row = 0, .rows = rows, .zero = false}};
    if (prev_rows > rows) {
        regions.push_back({.first_row = rows, .rows = prev_rows - rows, .zero = true});
    }
    return regions;
}

void expand_embedding(const ttnn::Tensor& embed_rows, ttnn::Tensor& streams) {
    const ttnn::Tensor x = ttnn::typecast(ttnn::tilize_with_zero_padding(embed_rows), ttnn::DataType::FLOAT32);
    ttnn::copy(ttnn::concat({x, x, x, x}, -1), streams);  // concat takes no output tensor
}

}  // namespace ttiom::dense
