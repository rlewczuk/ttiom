// SPDX-License-Identifier: Apache-2.0

// Shared + routed, at the head of A_{L+1} (H for layer 39): ffn_out = bf16(moe_out + shared_out), the add in fp32
// (model.py 905-906: y += shared; y.type_as(x)). shared_out, the Shared Expert's output, is allocated here: real_stages
// builds this stage before make_shared_expert, which takes it with Buffers::get.

#include <cstdint>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

class FfnAdd : public Stage {
public:
    explicit FfnAdd(StageEnv& env) : env_(env) {
        env.buffers.add(
            "shared_out",
            ttnn::zeros(
                ttnn::Shape({1, 1, static_cast<std::uint32_t>(env.R), static_cast<std::uint32_t>(env.args.dim)}),
                ttnn::DataType::BFLOAT16,
                ttnn::Layout::TILE,
                std::ref(env.device),
                tt::tt_metal::MemoryConfig{}));
        shared_out_ = &env.buffers.get("shared_out");
    }

    void run(int layer) override {
        Buffers& b = env_.buffers;
        // Mixed fp32 + bf16 inputs: binary_ng's SFPU path, so the add itself is fp32.
        ttnn::add(b.moe_out, *shared_out_, ttnn::DataType::BFLOAT16, std::nullopt, b.ffn_out);
        env_.point("ffn.out", layer, b.ffn_out);
    }

private:
    StageEnv& env_;
    ttnn::Tensor* shared_out_;
};

}  // namespace

std::unique_ptr<Stage> make_ffn_add(StageEnv& env) { return std::make_unique<FfnAdd>(env); }

}  // namespace ttiom::dense
