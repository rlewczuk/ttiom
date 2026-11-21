// SPDX-License-Identifier: Apache-2.0

// build/ttiom-server, the OpenAI-compatible server (003-SERVER): the command line, the config and the exit codes
// (0 normal end, 1 a fatal error, 2 bad_config); its log is JSONL on stdout.

#include <pthread.h>

#include <csignal>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

#include "engine/build_info.hpp"
#include "server/command_line.hpp"
#include "server/config.hpp"
#include "server/http_server.hpp"
#include "server/log.hpp"
#include "server/tls.hpp"

namespace {

using ttiom::server::Level;
using ttiom::server::Log;

void print_help() {
    std::cout << "Usage: ttiom-server [--config FILE] [--set KEY=VALUE]... [--print-config] [--version] [--help]\n"
                 "\n"
                 "The OpenAI-compatible server over the ttiom engine; its log is JSON lines on stdout.\n"
                 "\n"
                 "  --config FILE      a JSON object of config keys (prefixes as nested objects)\n"
                 "  --set KEY=VALUE    one config key; VALUE is JSON, else a string; applied in order\n"
                 "  --print-config     write the config line to stdout and exit\n"
                 "  --version          the version and build commit\n"
                 "  --help             this text\n"
                 "\n"
                 "Config keys: ttiom-server --print-config.\n";
}

void print_version() {
    const auto b = ttiom::engine::detail::build_info();
    std::cout << "ttiom-server " << b.version << " " << b.ttiom_commit << (b.ttiom_dirty ? " dirty" : "") << "\n";
}

Level log_level(const std::string& name) {
    if (name == "warning") {
        return Level::warning;
    }
    return name == "debug" ? Level::debug : Level::info;
}

int run(int argc, char** argv, Log& fatal) {
    ttiom::server::CommandLine command_line;
    try {
        command_line = ttiom::server::parse_command_line(argc, argv);
    } catch (const ttiom::server::CommandLineError& e) {
        fatal.error("bad_config", e.what());
        return 2;
    }
    if (command_line.help) {
        print_help();
        return 0;
    }
    if (command_line.version) {
        print_version();
        return 0;
    }
    std::optional<ttiom::server::Config> config;
    try {
        config.emplace(ttiom::server::build_config(command_line));
    } catch (const ttiom::server::ConfigError& e) {
        if (e.key().empty()) {
            fatal.error("bad_config", std::string("--config: ") + e.what());
        } else {
            fatal.error("bad_config", e.what(), {{"key", e.key()}});
        }
        return 2;
    }
    Log log(std::cout, log_level(config->get_string("log.level")));
    log.always(config->config_event());
    if (command_line.print_config) {
        return 0;
    }
    ttiom::server::HttpSettings settings;
    try {
        settings = ttiom::server::http_settings(*config);
    } catch (const ttiom::server::ConfigError& e) {
        fatal.error("bad_config", e.what(), {{"key", e.key()}});
        return 2;
    }
    std::optional<ttiom::server::TlsContext> tls;  // outlives the Server
    if (!config->get_string("listen.https").empty()) {
        try {
            tls.emplace(ttiom::server::TlsContext::load(config->get_string("tls.cert"), config->get_string("tls.key")));
        } catch (const ttiom::server::ConfigError& e) {
            fatal.error("bad_config", e.what(), {{"key", e.key()}});
            return 2;
        }
    }
    // Blocked before any thread exists, so every thread inherits the mask and only sigwait below takes them.
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGTERM);
    sigaddset(&stop_signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    std::optional<ttiom::server::Server> server;
    try {
        auto listeners = ttiom::server::http_listeners(*config);
        if (tls) {
            for (auto& l : ttiom::server::https_listeners(*config, *tls, log)) {
                listeners.push_back(std::move(l));
            }
        }
        server.emplace(log, std::move(settings), ttiom::server::Router{}, std::move(listeners));
    } catch (const ttiom::server::BindError& e) {
        log.error("bind_failed", e.what(), {{"address", e.address()}});
        return 1;
    }
    server->start();
    // Interim: 003-SERVER/SCHEDULER replaces this wait with the shutdown sequence.
    int signal = 0;
    sigwait(&stop_signals, &signal);
    server->stop_accepting();
    server->close_all();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    // Before any thread starts: socket and pipe writes then fail with EPIPE instead of ending the process.
    std::signal(SIGPIPE, SIG_IGN);  // NOLINT(cert-err33-c): cannot fail for SIGPIPE
    Log fatal(std::cout, Level::warning);
    try {
        return run(argc, argv, fatal);
    } catch (const std::exception& e) {
        fatal.error("startup_failed", e.what());
        return 1;
    } catch (...) {
        fatal.error("startup_failed", "an unknown exception");
        return 1;
    }
}
