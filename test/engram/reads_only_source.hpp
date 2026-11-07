// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"

namespace ttiom::test::engram {

// Real reads, zero rows (PATH plan Decision 1): begin and wait go to the inner source, wait checks that it gave
// rows × 6144 values and returns as many zeros. The synthetic Engram File's rows hold NaN codes, which on the shared
// stack would reach KV caches that reset() does not clear.
class ReadsOnlySource : public ttiom::engram::RowSource {
public:
    explicit ReadsOnlySource(ttiom::engram::RowSource& inner) : inner_(inner) {}
    void begin(const ttiom::dense::Step& step) override {
        rows_ = step.tokens.size();
        waits_.clear();
        inner_.begin(step);
    }
    std::span<const bfloat16> wait(int layer) override {
        const std::span<const bfloat16> got = inner_.wait(layer);
        const std::size_t n = rows_ * ttiom::engram::kTokenValues;
        if (got.size() != n) {
            throw std::logic_error(
                "ReadsOnlySource: layer " + std::to_string(layer) + " gave " + std::to_string(got.size()) +
                " values, not " + std::to_string(n));
        }
        ++waits_[layer];
        std::vector<bfloat16>& z = zeros_[layer];  // per layer: valid until the next begin, as RowSource says
        z.assign(n, bfloat16(0.0f));
        return z;
    }
    // wait calls per layer since the last begin.
    const std::map<int, int>& waits() const { return waits_; }

private:
    ttiom::engram::RowSource& inner_;
    std::size_t rows_ = 0;
    std::map<int, int> waits_;
    std::map<int, std::vector<bfloat16>> zeros_;
};

}  // namespace ttiom::test::engram
