// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>

#include "config.hpp"
#include "script.hpp"

// The engine model of ttiom-fake-engine: the output writer, the stdin reader, the step loop and the failure path
// (the threads of app/main.cpp and src/engine/engine.cpp in shape). script.hpp has the behaviour it models.
namespace ttiom::fake {

using Clock = std::chrono::steady_clock;

// fake.transcript: appended JSON lines, each written whole with write(2).
class Transcript {
public:
    Transcript(const std::string& path, std::int64_t boot, Clock::time_point start);  // throws ConfigError
    ~Transcript();
    Transcript(const Transcript&) = delete;
    Transcript& operator=(const Transcript&) = delete;
    void write(json entry);  // adds t, boot and pid unless set

private:
    int fd_ = -1;
    std::int64_t boot_;
    Clock::time_point start_;
    std::mutex mutex_;
};

struct Options {
    Config config{};
    Script script{};
    Transcript* transcript = nullptr;
    Clock::time_point start{};
};

// fatal bad_config, then _Exit(2).
[[noreturn]] void exit_bad_config(Clock::time_point start, const std::string& message);
// Runs startup and serving; ends the process with _Exit. SIGTERM and SIGINT must be blocked in every thread.
[[noreturn]] void serve(Options options);

}  // namespace ttiom::fake
