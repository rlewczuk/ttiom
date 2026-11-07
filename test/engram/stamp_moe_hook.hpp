// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::engram {

// Forwards every phase to the inner MoE hook and keeps the steady_clock time of its last begin (PATH's timestamp
// case: the Engram reads are issued before the MoE hook's begin) and that step's first position and rows.
class StampMoeHook : public ttiom::dense::MoeHook {
public:
    explicit StampMoeHook(ttiom::dense::MoeHook& inner) : inner_(inner) {}
    void prepare(const ttiom::dense::Context& ctx) override { inner_.prepare(ctx); }
    void begin(const ttiom::dense::Step& step) override {
        last_begin_ = std::chrono::steady_clock::now();
        last_start_ = step.start_pos;
        last_rows_ = static_cast<int>(step.tokens.size());
        inner_.begin(step);
    }
    void end(const ttiom::dense::Step& step) override { inner_.end(step); }
    void route(const ttiom::dense::MoeInput& in) override { inner_.route(in); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { inner_.hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { inner_.cold(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { inner_.combine(in, out); }

    std::chrono::steady_clock::time_point last_begin() const { return last_begin_; }
    std::int64_t last_start() const { return last_start_; }
    int last_rows() const { return last_rows_; }

private:
    ttiom::dense::MoeHook& inner_;
    std::chrono::steady_clock::time_point last_begin_{};
    std::int64_t last_start_ = 0;
    int last_rows_ = 0;
};

}  // namespace ttiom::test::engram
