// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <optional>

#include "server/config.hpp"
#include "server/http_server.hpp"
#include "server/log.hpp"
#include "server/router.hpp"
#include "server/scheduler.hpp"
#include "server/supervisor.hpp"

// The server's run loop (SCHEDULER spec § Run and shutdown): HTTP listeners, Supervisor and Scheduler wired from the
// Config, then the SIGTERM/SIGINT shutdown sequence (003-SERVER plan Decision 3).
namespace ttiom::server {

// Where the stop signals come from: production takes the blocked SIGTERM and SIGINT, tests raise them in process.
class SignalSource {
public:
    virtual ~SignalSource() = default;
    virtual std::optional<int> wait(ms timeout) = 0;  // a signal number, or none within the timeout
};

struct RunHooks {                                       // tests only
    std::function<void(Router&, Scheduler&)> routes;    // extra routes
    std::function<void(Server&, Supervisor&)> started;  // after both started (ports, the engine's pid)
};

// Blocks SIGTERM and SIGINT (call it before any thread starts), then runs on them. Exit codes: 0 after a signal, 1
// on a fatal error (bind_failed, the engine failed), 2 bad_config.
int run(const Config& config, Log& log);
int run(const Config& config, Log& log, SignalSource& signals, const RunHooks& hooks = {});

}  // namespace ttiom::server
