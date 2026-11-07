// SPDX-License-Identifier: Apache-2.0

#include "golden_source.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::test::engram {

void GoldenSource::use(const ttiom::test::dense::Golden& golden) { golden_ = &golden; }

void GoldenSource::begin(const ttiom::dense::Step& step) {
    if (golden_ == nullptr) {
        throw std::logic_error("GoldenSource: begin before use()");
    }
    start_ = step.start_pos;
    rows_ = static_cast<int>(step.tokens.size());
    rows_of_.clear();
}

std::span<const bfloat16> GoldenSource::wait(int layer) {
    if (golden_ == nullptr) {
        throw std::logic_error("GoldenSource: wait before use()");
    }
    const auto it = rows_of_.find(layer);
    if (it != rows_of_.end()) {
        return it->second;
    }
    // engram.rows is BF16 [n, 24, 256], widened exactly: its upper 16 bits are the bf16.
    const auto golden = golden_->rows(layer, "engram.rows", start_, rows_);
    if (golden.row_size() != 6144) {
        throw std::runtime_error(golden_->set() + " L" + std::to_string(layer) + ": engram.rows is not [n, 24, 256]");
    }
    std::vector<bfloat16> out(golden.data.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] =
            std::bit_cast<bfloat16>(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(golden.data[i]) >> 16));
    }
    return rows_of_.emplace(layer, std::move(out)).first->second;
}

}  // namespace ttiom::test::engram
