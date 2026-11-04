// SPDX-License-Identifier: Apache-2.0

// Identity: nothing (FFN fills in the Shared Expert).

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

struct Identity : Stage {
    void run(int /*layer*/) override {}
};

}  // namespace

std::unique_ptr<Stage> make_shared_expert(StageEnv& /*env*/) { return std::make_unique<Identity>(); }

}  // namespace ttiom::dense
