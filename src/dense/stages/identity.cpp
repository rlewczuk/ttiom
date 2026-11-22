// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/identity.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>

namespace ttiom::dense {

namespace {

// ffn_add: ffn_out stays as it is. ffn_hc_post: streams unchanged. hc_attn, attention, shared_expert: nothing.
struct Nothing : Stage {
    void run(int /*layer*/) override {}
};

// hc_ffn: x = stream 0 of streams, in bf16.
class HcFfn : public Stage {
public:
    explicit HcFfn(StageEnv& env) : env_(env) {}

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

// router: x_fp8 = x; staging = x ‖ the zero scores of allocation; picks 0..k-1, each weighted route_scale / k;
// alternates k, k+1, ... at weight 0.
class Router : public RouterStage {
public:
    explicit Router(StageEnv& env) : env_(env) {}

    void run(int /*layer*/) override {
        Buffers& b = env_.buffers;
        ttnn::copy(b.x, b.x_fp8);
        const auto R = static_cast<std::uint32_t>(env_.R);
        const auto W = static_cast<std::uint32_t>(env_.args.dim);
        ttnn::experimental::slice_write(ttnn::untilize(b.x), b.staging_x, {0, 0, 0, 0}, {1, 1, R, W}, {1, 1, 1, 1});
    }

    void pick(
        int /*layer*/,
        std::span<const float> /*staging_rows*/,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) override {
        const int k = env_.args.n_activated_experts;
        const auto weight = static_cast<float>(env_.args.route_scale / k);
        const int a = rows > 0 ? static_cast<int>(alternates.size()) / rows : 0;
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < k; ++j) {
                picks[(i * k) + j] = j;
            }
            for (int j = 0; j < a; ++j) {
                alternates[(i * a) + j] = k + j;
            }
        }
        std::fill_n(weights.begin(), static_cast<std::ptrdiff_t>(rows) * k, weight);
        std::fill(alternate_weights.begin(), alternate_weights.end(), 0.0f);
    }

private:
    StageEnv& env_;
};

// head: no device work; zero logits and token 0.
class Head : public HeadStage {
public:
    // Logits::All only at R = 32; prefill reads the last row only.
    explicit Head(StageEnv& env) :
        vocab_(env.args.vocab_size),
        zeros_(static_cast<std::size_t>(env.R == 32 ? env.R : 1) * env.args.vocab_size, 0.0f) {}

    void run(int /*layer*/) override {}

    std::span<const float> logits(const Step& step) override {
        const std::span<const float> all(zeros_);
        switch (step.logits) {
            case Logits::None: return {};
            case Logits::Last: return all.first(vocab_);
            case Logits::All:
                return all.first(
                    (step.logit_rows.empty() ? step.tokens.size()
                                             : static_cast<std::size_t>(std::count_if(
                                                   step.logit_rows.begin(),
                                                   step.logit_rows.end(),
                                                   [](std::uint8_t m) { return m != 0; }))) *
                    vocab_);
        }
        return {};
    }

    void sample(
        std::span<const RowSample> /*entries*/, const SampleReads& /*reads*/, std::span<std::int32_t> out) override {
        std::fill(out.begin(), out.end(), 0);
    }

private:
    std::size_t vocab_;
    std::vector<float> zeros_;
};

}  // namespace

std::unique_ptr<Stage> make_identity_ffn_add(StageEnv& /*env*/) { return std::make_unique<Nothing>(); }
std::unique_ptr<Stage> make_identity_ffn_hc_post(StageEnv& /*env*/) { return std::make_unique<Nothing>(); }
std::unique_ptr<Stage> make_identity_hc_attn(StageEnv& /*env*/) { return std::make_unique<Nothing>(); }
std::unique_ptr<Stage> make_identity_attention(StageEnv& /*env*/) { return std::make_unique<Nothing>(); }
std::unique_ptr<Stage> make_identity_hc_ffn(StageEnv& env) { return std::make_unique<HcFfn>(env); }
std::unique_ptr<RouterStage> make_identity_router(StageEnv& env) { return std::make_unique<Router>(env); }
std::unique_ptr<Stage> make_identity_shared_expert(StageEnv& /*env*/) { return std::make_unique<Nothing>(); }
std::unique_ptr<HeadStage> make_identity_head(StageEnv& env) { return std::make_unique<Head>(env); }

}  // namespace ttiom::dense
