// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "golden.hpp"
#include "ttiom/engram/engram.hpp"

namespace ttiom::test::engram {

// The golden engram.rows of a set in place of the SSD reads: wait(layer) returns the rows of the step's positions.
// Needs use() before the first begin (std::logic_error otherwise).
class GoldenSource : public ttiom::engram::RowSource {
public:
    void use(const ttiom::test::dense::Golden&);
    void begin(const ttiom::dense::Step&) override;
    std::span<const bfloat16> wait(int layer) override;

    std::int64_t start() const { return start_; }  // the last begin's step
    int rows() const { return rows_; }

private:
    const ttiom::test::dense::Golden* golden_ = nullptr;
    std::int64_t start_ = 0;
    int rows_ = 0;
    std::map<int, std::vector<bfloat16>> rows_of_;  // by layer, valid until the next begin
};

}  // namespace ttiom::test::engram
