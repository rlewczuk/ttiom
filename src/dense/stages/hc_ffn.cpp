// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until HC fills in the attention hc_post, hc_pre and ffn_norm.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_hc_ffn(StageEnv& env) { return make_identity_hc_ffn(env); }

}  // namespace ttiom::dense
