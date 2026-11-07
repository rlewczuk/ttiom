// SPDX-License-Identifier: Apache-2.0

#include <memory>

#include "moe/testing.hpp"
#include "ttiom/placement/strata_policy.hpp"

namespace ttiom::moe {

std::unique_ptr<placement::Policy> make_policy(const placement::Config& config, const MoeOptions& options) {
    if (options.reproducible || options.forced) {
        return std::make_unique<placement::StaticPolicy>(config.strata);
    }
    return placement::make_policy(config);
}

}  // namespace ttiom::moe
