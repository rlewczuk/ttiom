// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/engram/engram.hpp"

namespace ttiom::test::engram {

// One Engram row per layer (set()) in every row of a step.
class RepeatSource : public ttiom::engram::RowSource {
public:
    void set(int layer, std::vector<bfloat16> row) {
        if (row.size() != kRowWidth) {
            throw std::invalid_argument("RepeatSource: a row of " + std::to_string(row.size()) + " values");
        }
        row_[layer] = std::move(row);
    }
    void begin(const ttiom::dense::Step& step) override { rows_ = step.tokens.size(); }
    std::span<const bfloat16> wait(int layer) override {
        const std::vector<bfloat16>& row = row_.at(layer);
        out_.clear();
        for (std::size_t r = 0; r < rows_; ++r) {
            out_.insert(out_.end(), row.begin(), row.end());
        }
        return out_;
    }

private:
    static constexpr std::size_t kRowWidth = 6144;
    std::map<int, std::vector<bfloat16>> row_;
    std::size_t rows_ = 0;
    std::vector<bfloat16> out_;
};

}  // namespace ttiom::test::engram
