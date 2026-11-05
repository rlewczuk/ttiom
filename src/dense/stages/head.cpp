// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until HEAD fills in the final hc_pre, norm, head and sampling.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<HeadStage> make_head(StageEnv& env) { return make_identity_head(env); }

}  // namespace ttiom::dense
