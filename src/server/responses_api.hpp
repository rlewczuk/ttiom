// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "server/config.hpp"
#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/router.hpp"

// POST /v1/responses and /v1/responses/input_tokens (003-SERVER/RESPONSES spec) over GENERATION's neutral core,
// stateless: the routes of stored responses answer 404.
namespace ttiom::server::responses {

// The Generation must outlive the router's server; model.id and responses.dialect are read here, once.
void add_routes(Router& router, generation::Generation& generation, const Config& config, Log& log);

}  // namespace ttiom::server::responses
