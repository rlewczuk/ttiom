// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <istream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <ostream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "ttiom/engine/backend.hpp"

// The request loop (002-ENGINE/ENGINE/REQUESTS spec § Interfaces): the stdin reader, the queue, the Step Thread's
// serve loop, the stdout and stderr events and the failure path.
namespace ttiom::prompt_cache {
class Store;  // ttiom/prompt_cache/store.hpp
}

namespace ttiom::engine {

class Config;
class Codec;
class Watchdog;

namespace detail {
struct EngineState;
struct Resident;  // engine/cache_lookup.hpp
}  // namespace detail

class Engine final : public Notices {
public:
    using Clock = std::chrono::steady_clock;
    // Starts nothing; `t` counts from `start`. The config is read here only. `in` (and its streambuf) must stay
    // valid until it reaches EOF or the process ends: a reader still blocked on it outlives the engine.
    Engine(
        const Config&, std::istream& in, std::ostream& out, std::ostream& err, Clock::time_point start = Clock::now());
    ~Engine() override;  // never waits for input: a reader still blocked on `in` is detached
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void start_input();  // startup step 1: the reader starts, requests queue; idempotent
    // start_input(), ready/cache_loaded, serve until EOF or request_stop(); returns 0, or the fail() code. From before
    // `ready` until it returns, the reader answers `count` lines with the Codec; it waits out a count's encode before
    // returning, so the Codec may be destroyed after it.
    int run(Backend&, const Codec&);
    void request_stop() noexcept;  // any thread
    // The Prompt Cache's store (tests): null while it is off; set before `ready`, valid until the Engine is gone.
    const prompt_cache::Store* prompt_cache() const;
    prompt_cache::Store* prompt_cache();
    // A Session's resident chain as the Prompt Cache records it (tests, after run() returned): null while it is off.
    const detail::Resident* prompt_cache_chain(std::int32_t session) const;
    // Tests: the reads FakeBackend's SSD read interface made, in order (file, offset); nullopt when none was built.
    std::optional<std::vector<std::pair<std::filesystem::path, std::uint64_t>>> prompt_cache_reads() const;
    // Any thread; the first call wins. Finals `error` for the running and queued requests, then `fatal`; the
    // engine writes nothing afterwards and run() makes no Backend call and returns exit_code.
    void fail(int exit_code, std::string_view code, std::string_view message) noexcept;
    // Off by default: from then on, the first fail() first starts a thread that ends the process with std::_Exit
    // (exit_code) after `deadline`, whether or not its lines got written (docs/ENGINE-JSONL.md § Exit codes).
    void arm_exit_deadline(std::chrono::milliseconds deadline) noexcept;
    // Before run(): step_progress() restarts this watchdog's clock. It must outlive run().
    void attach_watchdog(Watchdog& watchdog) noexcept { watchdog_ = &watchdog; }

    void warning(std::string_view code, std::string_view message) override;
    void cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) override;
    void host_cache_loaded(const HostCacheLoadReport&) override;
    void diag(const nlohmann::json& fields) override;
    void memory_ledger(const nlohmann::json& fields) override;
    // Watchdog::progress(), then `busy` when stdout has been silent for min(step_timeout_ms / 2, 10 s).
    void step_progress() override;

private:
    Watchdog* watchdog_ = nullptr;
    std::shared_ptr<detail::EngineState> state_;  // shared with the reader, which may outlive the engine
    std::thread reader_;
};

}  // namespace ttiom::engine
