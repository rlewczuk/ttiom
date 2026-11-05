// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "dense/stages/stage.hpp"

// RUNTIME's identity stages (its spec § Stage seam): what a layer without weights runs, and every layer under
// OpenOptions::identity_stages. With them the embedding reaches x_host() and `out` of every layer bit-exact.
namespace ttiom::dense {

std::unique_ptr<Stage> make_identity_ffn_add(StageEnv&);
std::unique_ptr<Stage> make_identity_ffn_hc_post(StageEnv&);
std::unique_ptr<Stage> make_identity_hc_attn(StageEnv&);
std::unique_ptr<Stage> make_identity_attention(StageEnv&);
std::unique_ptr<Stage> make_identity_hc_ffn(StageEnv&);
std::unique_ptr<RouterStage> make_identity_router(StageEnv&);
std::unique_ptr<Stage> make_identity_shared_expert(StageEnv&);
std::unique_ptr<HeadStage> make_identity_head(StageEnv&);

}  // namespace ttiom::dense
