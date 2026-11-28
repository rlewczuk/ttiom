// SPDX-License-Identifier: Apache-2.0

#include "server/run.hpp"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <ctime>
#include <string>
#include <utility>

#include "server/cache_api.hpp"
#include "server/chat_completions.hpp"
#include "server/generation.hpp"
#include "server/http_settings.hpp"
#include "server/models_api.hpp"
#include "server/responses_api.hpp"
#include "server/tls.hpp"
#include "server/transport.hpp"

namespace ttiom::server {

namespace {

using Clock = std::chrono::steady_clock;

constexpr ms signal_poll{100};  // how often the signal thread also looks at the engine's `failed`

class BlockedSignals : public SignalSource {
public:
    explicit BlockedSignals(const sigset_t& set) : set_(set) {}
    std::optional<int> wait(ms timeout) override {
        timespec ts{};
        ts.tv_sec = static_cast<time_t>(timeout.count() / 1000);
        ts.tv_nsec = static_cast<long>((timeout.count() % 1000) * 1'000'000);
        const int s = sigtimedwait(&set_, nullptr, &ts);
        if (s < 0) {
            return std::nullopt;  // EAGAIN (timeout) or EINTR
        }
        return s;
    }

private:
    sigset_t set_;
};

std::string signal_name(int s) {
    if (s == SIGTERM) {
        return "SIGTERM";
    }
    if (s == SIGINT) {
        return "SIGINT";
    }
    return std::to_string(s);
}

}  // namespace

int run(const Config& config, Log& log) {
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGTERM);
    sigaddset(&stop_signals, SIGINT);
    // Blocked before any thread exists, so every thread inherits the mask and only the signal thread takes them.
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    BlockedSignals signals(stop_signals);
    return run(config, log, signals);
}

int run(const Config& config, Log& log, SignalSource& signals, const RunHooks& hooks) {
    const std::int64_t created = std::time(nullptr);  // the Models' created
    HttpSettings settings;
    std::optional<TlsContext> tls;  // outlives the Server
    try {
        settings = http_settings(config);
        if (!config.get_string("listen.https").empty()) {
            tls.emplace(TlsContext::load(config.get_string("tls.cert"), config.get_string("tls.key")));
        }
    } catch (const ConfigError& e) {
        log.error("bad_config", e.what(), {{"key", e.key()}});
        return 2;
    }

    std::atomic<bool> failed{false};
    std::optional<Scheduler> scheduler;  // before the Supervisor, whose listener it is: destroyed after it
    Supervisor supervisor(SupervisorOptions::from(config), log, [&](EngineState s, const EngineInfo* info) {
        scheduler->on_engine_state(s, info);
        if (s == EngineState::failed) {
            failed = true;
        }
    });
    scheduler.emplace(SchedulerOptions::from(config), supervisor, log);
    const ms grace = SchedulerOptions::from(config).shutdown_grace;

    generation::Generation generation(config, *scheduler, log);  // before the Server: outlives its threads

    Router router;
    scheduler->add_routes(router);
    chat_completions::add_routes(router, generation, log);
    responses::add_routes(router, generation, config, log);
    models_api::add_routes(router, config, created);
    if (config.get_bool("prompt_cache.api")) {
        cache::add_routes(router, *scheduler, log);
    }
    if (hooks.routes) {
        hooks.routes(router, *scheduler);
    }
    std::optional<Server> server;
    try {
        auto listeners = http_listeners(config);
        if (tls) {
            for (auto& l : https_listeners(config, *tls, log)) {
                listeners.push_back(std::move(l));
            }
        }
        server.emplace(log, std::move(settings), std::move(router), std::move(listeners));
    } catch (const BindError& e) {
        log.error("bind_failed", e.what(), {{"address", e.address()}});
        return 1;
    }
    server->start();
    supervisor.start();
    if (hooks.started) {
        hooks.started(*server, supervisor);
    }

    const auto log_signal = [&](int s) {
        const auto a = scheduler->active();
        log.write(
            Level::info,
            {{"type", "shutdown"},
             {"phase", "signal"},
             {"signal", signal_name(s)},
             {"running", a.running},
             {"queued", a.queued}});
    };
    std::optional<int> first;
    while (!failed) {
        first = signals.wait(signal_poll);
        if (first) {
            break;
        }
    }
    if (first) {
        log_signal(*first);
    }
    server->stop_accepting();
    scheduler->begin_shutdown();
    if (first) {  // the grace: until idle, the grace passes, a second signal or the engine fails
        const auto deadline = Clock::now() + grace;
        for (;;) {
            const auto a = scheduler->active();
            const auto now = Clock::now();
            if ((a.running == 0 && a.queued == 0) || now >= deadline || failed) {
                break;
            }
            const auto left = std::chrono::ceil<ms>(deadline - now);
            if (const auto s = signals.wait(std::min(signal_poll, left))) {
                log_signal(*s);
                break;
            }
        }
    }
    const std::size_t cancelled = scheduler->fail_all();
    log.write(Level::info, {{"type", "shutdown"}, {"phase", "cancel"}, {"cancelled", cancelled}});
    supervisor.stop();
    server->close_all();
    while (const auto s = signals.wait(ms{0})) {  // later signals: logged only
        log_signal(*s);
    }
    return first ? 0 : 1;
}

}  // namespace ttiom::server
