// SPDX-License-Identifier: Apache-2.0

// Identity: nothing (ATTN, COMPRESS and INDEXER fill in attention after attn_norm).

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

struct Identity : Stage {
    void run(int /*layer*/) override {}
};

}  // namespace

std::unique_ptr<Stage> make_attention(StageEnv& /*env*/) { return std::make_unique<Identity>(); }

}  // namespace ttiom::dense
