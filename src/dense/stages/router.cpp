// SPDX-License-Identifier: Apache-2.0

// The router, at the end of A_L (model.py 812-829; FFN spec § Router): x_fp8 = round_fp8_e4m3(x), the scores
// sqrt(softplus(x · gate)) in fp32, and the staging copy x ‖ scores; pick is the host top-k (routing.hpp).

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/routing.hpp"
#include "dense/stages/compute_config.hpp"
#include "dense/stages/stage.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::dense {

namespace {

constexpr float kSoftplusBeta = 1.0f;  // torch's defaults; model.py's gate_temp is 1, so no division
constexpr float kSoftplusThreshold = 20.0f;

class Router : public RouterStage {
public:
    explicit Router(StageEnv& env) :
        env_(env),
        scores_(ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), kRouterScores}),
            ttnn::DataType::FLOAT32,
            ttnn::Layout::TILE,
            std::ref(env.device),
            tt::tt_metal::MemoryConfig{})),
        gate_(static_cast<std::size_t>(env.args.n_layers), nullptr),
        bias_(static_cast<std::size_t>(env.args.n_layers)),
        params_{.k = env.args.n_activated_experts, .route_scale = static_cast<float>(env.args.route_scale)} {
        for (int L = 0; L < env.args.n_layers; ++L) {
            if (env.real.layer(L)) {
                gate_[static_cast<std::size_t>(L)] = &env.weights.at(L, "ffn.gate.weight");
                bias_[static_cast<std::size_t>(L)] = env.weights.at(L, "ffn.gate.bias").to_vector<float>();
            }
        }
    }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        env_.point("ffn.x", layer, b.x);
        ttiom::ops::round_fp8_e4m3(b.x, b.x_fp8);
        ttnn::linear(
            b.x,
            *gate_.at(static_cast<std::size_t>(layer)),
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::FLOAT32,
            std::nullopt,
            std::nullopt,
            matmul_config(tt::tt_metal::MathFidelity::HiFi4),
            std::nullopt,
            std::nullopt,
            scores_);
        ttnn::softplus(scores_, kSoftplusBeta, kSoftplusThreshold, std::nullopt, scores_);
        ttnn::sqrt(scores_, false, std::nullopt, scores_);
        env_.point("router.scores", layer, scores_);

        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(env_.args.dim);
        ttnn::experimental::slice_write(
            ttnn::untilize(ttnn::typecast(b.x, ttnn::DataType::FLOAT32)),
            b.staging,
            {0, 0, 0, 0},
            {1, 1, R, W},
            {1, 1, 1, 1});
        ttnn::experimental::slice_write(
            ttnn::untilize(scores_), b.staging, {0, 0, 0, W}, {1, 1, R, W + kRouterScores}, {1, 1, 1, 1});
    }

    void pick(
        int layer,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights) override {
        route_rows(staging_rows, rows, bias_.at(static_cast<std::size_t>(layer)), params_, picks, weights);
    }

private:
    StageEnv& env_;
    ttnn::Tensor scores_;                    // [1,1,R,384] fp32 TILE
    std::vector<const ttnn::Tensor*> gate_;  // by layer: [5120, 384] bf16, kn; null at identity layers
    std::vector<std::vector<float>> bias_;   // by layer: ffn.gate.bias, 384 values; empty at identity layers
    RouterParams params_;
};

}  // namespace

std::unique_ptr<RouterStage> make_router(StageEnv& env) {
    if (env.args.n_routed_experts != kRouterScores) {
        throw std::invalid_argument(
            "router: n_routed_experts " + std::to_string(env.args.n_routed_experts) + ", the staging holds " +
            std::to_string(kRouterScores) + " scores");
    }
    return std::make_unique<Router>(env);
}

}  // namespace ttiom::dense
