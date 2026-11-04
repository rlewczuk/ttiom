// SPDX-License-Identifier: Apache-2.0

// Identity: streams unchanged (HC fills in the FFN hc_post).

#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

struct Identity : Stage {
    void run(int /*layer*/) override {}
};

}  // namespace

std::unique_ptr<Stage> make_ffn_hc_post(StageEnv& /*env*/) { return std::make_unique<Identity>(); }

}  // namespace ttiom::dense
