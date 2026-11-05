// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until HC fills in hc_pre and attn_norm.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_hc_attn(StageEnv& env) { return make_identity_hc_attn(env); }

}  // namespace ttiom::dense
