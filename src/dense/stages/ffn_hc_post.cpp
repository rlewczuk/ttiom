// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until HC fills in the FFN hc_post.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_ffn_hc_post(StageEnv& env) { return make_identity_ffn_hc_post(env); }

}  // namespace ttiom::dense
