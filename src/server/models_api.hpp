// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "server/config.hpp"
#include "server/router.hpp"

// GET /v1/models and GET /v1/models/{id} (003-SERVER/CHAT-COMPLETIONS spec § Models): model.id, then
// model.aliases, as owned_by "ttiom" with the server's start time.
namespace ttiom::server::models_api {

void add_routes(Router& router, const Config& config, std::int64_t created);

}  // namespace ttiom::server::models_api
