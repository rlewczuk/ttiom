// SPDX-License-Identifier: Apache-2.0

// ttiom-fake-engine: a scripted stand-in for `ttiom --fake-backend` that speaks engine JSONL protocol 4, so the
// server's tests run on the host (003-SERVER/FAKE-ENGINE). script.hpp is the reference of its keys and script.

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <csignal>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "model.hpp"
#include "script.hpp"

namespace {

using ttiom::fake::Clock;
using ttiom::fake::ConfigError;
using ttiom::fake::json;

// fake.boot_file: n read and n + 1 written under flock; a missing or empty file is 0.
std::int64_t next_boot(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0 || ::flock(fd, LOCK_EX) != 0) {
        throw ConfigError("fake.boot_file " + path + ": cannot be opened");
    }
    std::string text;
    char buf[64];
    ssize_t n = 0;
    while ((n = ::read(fd, buf, sizeof buf)) > 0) {
        text.append(buf, static_cast<std::size_t>(n));
    }
    std::int64_t boot = 0;
    try {
        boot = text.empty() ? 0 : std::stoll(text);
    } catch (const std::exception&) {
        ::close(fd);
        throw ConfigError("fake.boot_file " + path + ": not a number");
    }
    const std::string next = std::to_string(boot + 1) + "\n";
    const bool ok =
        ::ftruncate(fd, 0) == 0 && ::pwrite(fd, next.data(), next.size(), 0) == static_cast<ssize_t>(next.size());
    ::close(fd);
    if (!ok) {
        throw ConfigError("fake.boot_file " + path + ": cannot be written");
    }
    return boot;
}

std::string string_key(const ttiom::fake::Config& c, const std::string& key) {
    const json& v = c.values.at(key);
    if (!v.is_string()) {
        throw ConfigError(key + ": not a string");
    }
    return v.get<std::string>();
}

ttiom::fake::Script load_script(const ttiom::fake::Config& c, std::int64_t boot) {
    if (!c.has("fake.script")) {
        return {};
    }
    json j = c.values.at("fake.script");
    if (j.is_string()) {
        std::ifstream in(j.get<std::string>());
        if (!in) {
            throw ConfigError("fake.script " + j.get<std::string>() + ": cannot be read");
        }
        std::stringstream text;
        text << in.rdbuf();
        j = json::parse(text.str(), nullptr, false);
        if (j.is_discarded()) {
            throw ConfigError("fake.script: not JSON");
        }
    }
    try {
        return ttiom::fake::parse_script(ttiom::fake::boot_script(j, boot));
    } catch (const std::invalid_argument& e) {
        throw ConfigError(std::string("fake.script: ") + e.what());
    }
}

}  // namespace

// NOLINTNEXTLINE(bugprone-exception-escape): another exception is a bug in the fake: std::terminate shows it
int main(int argc, char** argv) {
    const auto start = Clock::now();
    // Before any thread: every thread inherits the blocked mask, and the signal thread takes them in sigwait.
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGTERM);
    sigaddset(&stop_signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    (void)std::signal(SIGPIPE, SIG_IGN);

    const std::vector<std::string> args(argv, argv + argc);
    try {
        ttiom::fake::Options o;
        o.start = start;
        o.config = ttiom::fake::parse_command_line(args);
        const std::int64_t boot =
            o.config.has("fake.boot_file") ? next_boot(string_key(o.config, "fake.boot_file")) : 0;
        if (o.config.has("fake.transcript")) {
            // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): lives until _Exit
            o.transcript = new ttiom::fake::Transcript(string_key(o.config, "fake.transcript"), boot, start);
            o.transcript->write({{"t", 0}, {"argv", args}});
        }
        o.script = load_script(o.config, boot);
        ttiom::fake::serve(std::move(o));
    } catch (const ConfigError& e) {
        ttiom::fake::exit_bad_config(start, e.what());
    }
}
