// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until FFN fills ffn_out with Shared + routed.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_ffn_add(StageEnv& env) { return make_identity_ffn_add(env); }

}  // namespace ttiom::dense
