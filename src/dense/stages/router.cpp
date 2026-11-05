// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until FFN fills in the FP8 rounding, the scores and the top-k.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<RouterStage> make_router(StageEnv& env) { return make_identity_router(env); }

}  // namespace ttiom::dense
