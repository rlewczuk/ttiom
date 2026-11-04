// SPDX-License-Identifier: Apache-2.0

// Identity: no device work; zero logits and token 0 (HEAD fills in the final hc_pre, norm, head and sampling).

#include <vector>

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

class Identity : public HeadStage {
public:
    // Logits::All only at R = 32; prefill reads the last row only.
    explicit Identity(StageEnv& env) :
        vocab_(env.args.vocab_size),
        zeros_(static_cast<std::size_t>(env.R == 32 ? env.R : 1) * env.args.vocab_size, 0.0f) {}

    void run(int /*layer*/) override {}

    std::span<const float> logits(const Step& step) override {
        const std::span<const float> all(zeros_);
        switch (step.logits) {
            case Logits::None: return {};
            case Logits::Last: return all.first(vocab_);
            case Logits::All: return all.first(step.tokens.size() * vocab_);
        }
        return {};
    }

    std::int32_t sample(const Sampling& /*sampling*/, std::int64_t /*position*/) override { return 0; }

private:
    std::size_t vocab_;
    std::vector<float> zeros_;
};

}  // namespace

std::unique_ptr<HeadStage> make_head(StageEnv& env) { return std::make_unique<Identity>(env); }

}  // namespace ttiom::dense
