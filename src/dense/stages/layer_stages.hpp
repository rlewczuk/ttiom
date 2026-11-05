// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <memory>
#include <utility>

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

// One object per stage, built by the make_<stage> or the make_identity_<stage> factories.
struct StageSet {
    std::unique_ptr<Stage> ffn_add, ffn_hc_post, hc_attn, attention, hc_ffn;
    std::unique_ptr<RouterStage> router;
    std::unique_ptr<Stage> shared_expert;
    std::unique_ptr<HeadStage> head;
};

// A layer real where has_layer(L) holds, the head where has_top does; nothing real under identity_stages.
inline StageChoice choose_stages(
    int n_layers, const std::function<bool(int)>& has_layer, bool has_top, bool identity_stages) {
    StageChoice choice{.layers = std::vector<bool>(static_cast<std::size_t>(n_layers)), .head = has_top};
    for (int L = 0; L < n_layers; ++L) {
        choice.layers[static_cast<std::size_t>(L)] = has_layer(L);
    }
    if (identity_stages) {
        choice.layers.assign(choice.layers.size(), false);
        choice.head = false;
    }
    return choice;
}

// A shape's stages: each accessor returns the real object at a real layer (StageChoice), the identity one elsewhere.
// choice is the one StageEnv::real refers to (the Runtime's), so a real stage runs only where it built its data; it
// outlives this object.
class LayerStages {
public:
    LayerStages(StageSet real, StageSet identity, const StageChoice& choice) :
        real_(std::move(real)), identity_(std::move(identity)), choice_(choice) {}

    Stage& ffn_add(int L) { return *of(L).ffn_add; }
    Stage& ffn_hc_post(int L) { return *of(L).ffn_hc_post; }
    Stage& hc_attn(int L) { return *of(L).hc_attn; }
    Stage& attention(int L) { return *of(L).attention; }
    Stage& hc_ffn(int L) { return *of(L).hc_ffn; }
    RouterStage& router(int L) { return *of(L).router; }
    Stage& shared_expert(int L) { return *of(L).shared_expert; }
    HeadStage& head() { return choice_.head ? *real_.head : *identity_.head; }

private:
    StageSet& of(int L) { return choice_.layer(L) ? real_ : identity_; }

    StageSet real_, identity_;
    const StageChoice& choice_;
};

}  // namespace ttiom::dense
