// SPDX-License-Identifier: Apache-2.0

// Identity: x = stream 0 of streams, in bf16 (HC fills in the attention hc_post, hc_pre and ffn_norm).

#include <cstdint>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

class Identity : public Stage {
public:
    explicit Identity(StageEnv& env) : env_(env) {}

    void run(int /*layer*/) override {
        Buffers& b = env_.buffers;
        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(env_.args.dim);
        const ttsl::SmallVector<std::uint32_t> begins{0, 0, 0, 0}, ends{1, 1, R, W}, step{1, 1, 1, 1};
        ttnn::typecast(ttnn::slice(b.streams, begins, ends, step), ttnn::DataType::BFLOAT16, std::nullopt, b.x);
    }

private:
    StageEnv& env_;
};

}  // namespace

std::unique_ptr<Stage> make_hc_ffn(StageEnv& env) { return std::make_unique<Identity>(env); }

}  // namespace ttiom::dense
