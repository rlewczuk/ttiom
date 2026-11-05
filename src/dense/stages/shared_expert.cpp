// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until FFN fills in the Shared Expert.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_shared_expert(StageEnv& env) { return make_identity_shared_expert(env); }

}  // namespace ttiom::dense
