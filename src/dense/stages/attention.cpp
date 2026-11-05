// SPDX-License-Identifier: Apache-2.0

// Identity (identity.hpp) until ATTN, COMPRESS and INDEXER fill in attention after attn_norm.

#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

std::unique_ptr<Stage> make_attention(StageEnv& env) { return make_identity_attention(env); }

}  // namespace ttiom::dense
