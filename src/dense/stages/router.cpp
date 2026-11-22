// SPDX-License-Identifier: Apache-2.0

// The router, at the end of A_L (model.py 812-829; FFN spec § Router): x_fp8 = round_fp8_e4m3(x), the scores
// sqrt(softplus(x · gate)) in fp32, and the staging copy x ‖ scores; pick is the host top-k (routing.hpp).

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/hc.hpp"
#include "dense/routing.hpp"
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
        gate_(static_cast<std::size_t>(env.args.n_layers), nullptr),
        bias_(static_cast<std::size_t>(env.args.n_layers)),
        params_{.k = env.args.n_activated_experts, .route_scale = static_cast<float>(env.args.route_scale)} {
        const auto R = static_cast<std::uint32_t>(env.R);
        for (int L = 0; L < env.args.n_layers; ++L) {
            if (env.real.layer(L)) {
                gate_[static_cast<std::size_t>(L)] = &env.weights.at(L, "ffn.gate.weight");
                bias_[static_cast<std::size_t>(L)] = env.weights.at(L, "ffn.gate.bias").to_vector<float>();
                if (!matmul_) {
                    matmul_.emplace(ds::Linear::of(
                        env.device,
                        "ffn.gate.weight",
                        *gate_[static_cast<std::size_t>(L)],
                        R,
                        tt::tt_metal::MathFidelity::HiFi4));
                }
            }
        }
        // The gate's N is padded (ds): the matmul writes [R, padded] and the scores are its first 384 columns; at
        // R = 32 its first 12 pages, a view (the padding sits at the end of N).
        const std::uint32_t padded = matmul_ ? matmul_->plan().chunk_tiles * 32 : kRouterScores;
        const auto fp32_tile = [&](std::uint32_t width) {
            return ttnn::zeros(
                ttnn::Shape({1, 1, R, width}),
                ttnn::DataType::FLOAT32,
                ttnn::Layout::TILE,
                std::ref(env.device),
                tt::tt_metal::MemoryConfig{});
        };
        padded_ = fp32_tile(padded);
        scores_ = R == 32 ? hc::page_view(padded_, ttnn::Shape({1, 1, R, kRouterScores})) : fp32_tile(kRouterScores);
    }

    void run(int layer) override {
        if (!matmul_) {
            throw std::logic_error("router: run at layer " + std::to_string(layer) + ", not a real layer");
        }
        Buffers& b = env_.buffers;
        env_.point("ffn.x", layer, b.x);
        ttiom::ops::round_fp8_e4m3(b.x, b.x_fp8);
        matmul_->run(b.x, *gate_.at(static_cast<std::size_t>(layer)), padded_);
        const auto R = static_cast<std::uint32_t>(env_.R);
        if (R != 32) {
            ttnn::copy(
                ttnn::slice(
                    padded_,
                    ttsl::SmallVector<std::uint32_t>{0, 0, 0, 0},
                    ttsl::SmallVector<std::uint32_t>{1, 1, R, kRouterScores},
                    ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1}),
                scores_);
        }
        ttnn::softplus(scores_, kSoftplusBeta, kSoftplusThreshold, std::nullopt, scores_);
        ttnn::sqrt(scores_, false, std::nullopt, scores_);
        env_.point("router.scores", layer, scores_);

        const auto W = static_cast<std::uint32_t>(env_.args.dim);
        const auto staging_w = static_cast<std::uint32_t>(staging_width(static_cast<int>(W)));
        ttnn::experimental::slice_write(ttnn::untilize(b.x), b.staging_x, {0, 0, 0, 0}, {1, 1, R, W}, {1, 1, 1, 1});
        ttnn::experimental::slice_write(
            ttnn::untilize(scores_), b.staging, {0, 0, 0, W / 2}, {1, 1, R, staging_w}, {1, 1, 1, 1});
    }

    void pick(
        int layer,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) override {
        route_rows(
            staging_rows,
            rows,
            bias_.at(static_cast<std::size_t>(layer)),
            params_,
            picks,
            weights,
            alternates,
            alternate_weights);
    }

private:
    StageEnv& env_;
    std::optional<ds::Linear> matmul_;       // unset without a real layer
    ttnn::Tensor padded_;                    // [1,1,R,512] fp32 TILE: the matmul's output
    ttnn::Tensor scores_;                    // [1,1,R,384] fp32 TILE: padded_'s first 12 pages at R = 32
    std::vector<const ttnn::Tensor*> gate_;  // by layer: [5120, 512] bf16, kn, N padded; null at identity layers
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
