// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <variant>

#include <doctest/doctest.h>

#include "server/chat_completions.hpp"
#include "server/config.hpp"
#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/scheduler.hpp"
#include "server/supervisor.hpp"
#include "ttiom/chat/template.hpp"

namespace ttiom::test::server {

// The render Generation::prepare makes of a Chat Completions body at the default config, without an engine.
inline std::shared_ptr<const ttiom::chat::Rendered> server_render(const nlohmann::json& body) {
    namespace srv = ttiom::server;
    namespace gen = ttiom::server::generation;
    srv::ConfigOptions o;
    o.server_dir = "/opt/ttiom-test/bin";
    srv::Config cfg(o);
    cfg.finish();
    std::ostringstream os;
    srv::Log log(os, srv::Level::info);
    srv::Supervisor sup(srv::SupervisorOptions{}, log, {});
    srv::Scheduler sched(srv::SchedulerOptions{}, sup, log);
    const gen::Generation g(cfg, sched, log);
    auto wire = srv::chat_completions::parse_request(body.dump());
    REQUIRE(std::holds_alternative<srv::chat_completions::WireRequest>(wire));
    auto prepared = g.prepare(std::get<srv::chat_completions::WireRequest>(wire).request);
    REQUIRE(std::holds_alternative<gen::Prepared>(prepared));
    return std::get<gen::Prepared>(prepared).render;
}

}  // namespace ttiom::test::server
