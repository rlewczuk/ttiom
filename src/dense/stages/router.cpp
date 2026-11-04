// SPDX-License-Identifier: Apache-2.0

// Identity: x_fp8 = x; staging = x ‖ the zero scores of allocation; picks 0..k-1, each weighted route_scale / k
// (FFN fills in the FP8 rounding, the scores and the top-k).

#include <algorithm>
#include <cstdint>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

class Identity : public RouterStage {
public:
    explicit Identity(StageEnv& env) : env_(env) {}

    void run(int /*layer*/) override {
        Buffers& b = env_.buffers;
        ttnn::copy(b.x, b.x_fp8);
        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(env_.args.dim);
        ttnn::experimental::slice_write(
            ttnn::untilize(ttnn::typecast(b.x, ttnn::DataType::FLOAT32)),
            b.staging,
            {0, 0, 0, 0},
            {1, 1, R, W},
            {1, 1, 1, 1});
    }

    void pick(
        int /*layer*/,
        std::span<const float> /*staging_rows*/,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights) override {
        const int k = env_.args.n_activated_experts;
        const auto weight = static_cast<float>(env_.args.route_scale / k);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < k; ++j) {
                picks[(i * k) + j] = j;
            }
        }
        std::fill_n(weights.begin(), static_cast<std::ptrdiff_t>(rows) * k, weight);
    }

private:
    StageEnv& env_;
};

}  // namespace

std::unique_ptr<RouterStage> make_router(StageEnv& env) { return std::make_unique<Identity>(env); }

}  // namespace ttiom::dense
