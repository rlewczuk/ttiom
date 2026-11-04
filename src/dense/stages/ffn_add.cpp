// SPDX-License-Identifier: Apache-2.0

// Identity: ffn_out stays as it is (FFN fills it with Shared + routed).

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

struct Identity : Stage {
    void run(int /*layer*/) override {}
};

}  // namespace

std::unique_ptr<Stage> make_ffn_add(StageEnv& /*env*/) { return std::make_unique<Identity>(); }

}  // namespace ttiom::dense
