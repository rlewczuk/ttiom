// SPDX-License-Identifier: Apache-2.0

// The Shared Expert, first in B_L (model.py 832-853; FFN spec § Shared Expert): w1 and w3 on x_fp8 at LoFi (one plan,
// x resharded once), the clamped SiLU-GLU, FP8 rounding of h, w2 at LoFi into shared_out (allocated by ffn_add). The
// weights are bf16 holding the FP8 values exactly, so LoFi forms the products exactly (docs/architecture.md § 3.9).

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary_composite.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/stages/stage.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::dense {

namespace {

struct LayerWeights {
    const ttnn::Tensor* w1 = nullptr;  // [5120, 2304] kn
    const ttnn::Tensor* w2 = nullptr;  // [2304, 5120] kn
    const ttnn::Tensor* w3 = nullptr;  // [5120, 2304] kn
};

class SharedExpert : public Stage {
public:
    explicit SharedExpert(StageEnv& env) :
        env_(env),
        shared_out_(env.buffers.get("shared_out")),
        gate_(zeros(env)),
        up_(zeros(env)),
        limit_(static_cast<float>(env.args.swiglu_limit)),
        weights_(static_cast<std::size_t>(env.args.n_layers)) {
        for (int L = 0; L < env.args.n_layers; ++L) {
            if (env.real.layer(L)) {
                weights_[static_cast<std::size_t>(L)] = {
                    .w1 = &env.weights.at(L, "ffn.shared_experts.w1.weight"),
                    .w2 = &env.weights.at(L, "ffn.shared_experts.w2.weight"),
                    .w3 = &env.weights.at(L, "ffn.shared_experts.w3.weight")};
                const LayerWeights& w = weights_[static_cast<std::size_t>(L)];
                // w13_ runs w3 on w1's plan, which needs w3 laid out as w1.
                if (w.w3->logical_shape() != w.w1->logical_shape() || w.w3->memory_config() != w.w1->memory_config()) {
                    throw std::logic_error(
                        "SharedExpert: layer " + std::to_string(L) + ": w3's shape or memory config differs from w1's");
                }
                if (!w13_) {
                    const auto R = static_cast<std::uint32_t>(env.R);
                    const auto lofi = tt::tt_metal::MathFidelity::LoFi;
                    w13_.emplace(ds::Linear::of(env.device, "ffn.shared_experts.w1.weight", *w.w1, R, lofi));
                    w2_.emplace(ds::Linear::of(env.device, "ffn.shared_experts.w2.weight", *w.w2, R, lofi));
                }
            }
        }
    }

    void run(int layer) override {
        if (!w13_ || !w2_) {
            throw std::logic_error("shared_expert: run at layer " + std::to_string(layer) + ", not a real layer");
        }
        const LayerWeights& w = weights_.at(static_cast<std::size_t>(layer));
        const ttnn::Tensor& x = env_.buffers.x_fp8;
        w13_->run(x, std::array{*w.w1, *w.w3}, std::array{gate_, up_});
        const ttnn::Tensor h = ttnn::clamped_silu_glu(gate_, up_, limit_);
        ttiom::ops::round_fp8_e4m3(h, h);
        w2_->run(h, *w.w2, shared_out_);
        env_.point("shared.out", layer, shared_out_);
    }

private:
    static ttnn::Tensor zeros(StageEnv& env) {
        return ttnn::zeros(
            ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(env.args.moe_inter_dim)}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(env.device),
            tt::tt_metal::MemoryConfig{});
    }

    StageEnv& env_;
    ttnn::Tensor& shared_out_;  // [1,1,R,5120] bf16 TILE
    ttnn::Tensor gate_, up_;    // [1,1,R,2304] bf16 TILE
    float limit_;
    std::vector<LayerWeights> weights_;  // by layer; null at identity layers
    // FP8 dense class: LoFi, bf16 out; unset without a real layer. w13_ runs w1 and w3.
    std::optional<ds::Linear> w13_, w2_;
};

}  // namespace

std::unique_ptr<Stage> make_shared_expert(StageEnv& env) { return std::make_unique<SharedExpert>(env); }

}  // namespace ttiom::dense
