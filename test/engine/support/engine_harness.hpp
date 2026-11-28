// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <initializer_list>
#include <istream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <ostream>
#include <streambuf>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "engine/hardware_defaults.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/engine.hpp"
#include "strict.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/protocol/event.hpp"

// In-process Engine tests (REQUESTS, SCORE): stdin as a blocking pipe, stdout and stderr as parsed JSON lines,
// run() on its own thread against FakeBackend.
namespace ttiom::test::engine {

using nlohmann::json;
using Seconds = std::chrono::duration<double>;

// A blocking stdin: write() appends, close() is EOF.
class PipeBuf final : public std::streambuf {
public:
    void write(std::string_view text) {
        {
            const std::lock_guard lock(mutex_);
            bytes_.insert(bytes_.end(), text.begin(), text.end());
        }
        cv_.notify_all();
    }
    void close() {
        {
            const std::lock_guard lock(mutex_);
            closed_ = true;
        }
        cv_.notify_all();
    }

protected:
    int_type underflow() override {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [this] { return !bytes_.empty() || closed_; });
        if (bytes_.empty()) {
            return traits_type::eof();
        }
        const std::size_t n = std::min(bytes_.size(), buffer_.size());
        std::copy_n(bytes_.begin(), n, buffer_.begin());
        bytes_.erase(bytes_.begin(), bytes_.begin() + static_cast<std::ptrdiff_t>(n));
        setg(buffer_.data(), buffer_.data(), buffer_.data() + n);
        return traits_type::to_int_type(buffer_[0]);
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<char> bytes_;
    bool closed_ = false;
    std::array<char, 4096> buffer_{};
};

// A thread-safe output collecting lines; with fail_after = N, every write after the N-th line fails. With a stream,
// each line read through raw(), lines() or wait_for is checked once with check_strict.
class LineSink final : public std::streambuf {
public:
    explicit LineSink(
        std::optional<std::size_t> fail_after = std::nullopt,
        std::optional<ttiom::protocol::Stream> stream = std::nullopt) :
        stream_(stream), fail_after_(fail_after) {}

    // The next line's first character is written only after `delay`, in the writer's thread.
    // With `skip`, the line after the next `skip` lines instead.
    void slow_next_line(std::chrono::milliseconds delay, std::size_t skip = 0) {
        const std::lock_guard lock(mutex_);
        slow_ = delay;
        slow_at_ = lines_.size() + skip;
        slow_started_ = false;
    }
    // Waits until a writer is inside the slow line; false after the timeout.
    bool wait_slow_started(Seconds timeout = Seconds(5)) {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, timeout, [this] { return slow_started_; });
    }

    std::vector<std::string> raw() const {
        const std::lock_guard lock(mutex_);
        check_locked();
        return lines_;
    }
    std::vector<json> lines() const {
        std::vector<json> out;
        for (const std::string& l : raw()) {
            out.push_back(json::parse(l));
        }
        return out;
    }
    // Waits until at least n lines are complete, without parsing them; false after the timeout.
    bool wait_count(std::size_t n, Seconds timeout = Seconds(5)) {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, timeout, [&] { return lines_.size() >= n; });
    }
    std::size_t count() const {
        const std::lock_guard lock(mutex_);
        return lines_.size();
    }
    // When line i's newline was written.
    std::chrono::steady_clock::time_point arrival(std::size_t i) const {
        const std::lock_guard lock(mutex_);
        return arrivals_.at(i);
    }
    // Waits until pred(lines()) holds; false after the timeout.
    bool wait_for(const std::function<bool(const std::vector<json>&)>& pred, Seconds timeout = Seconds(5)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        std::unique_lock lock(mutex_);
        for (;;) {
            check_locked();
            std::vector<json> parsed;
            parsed.reserve(lines_.size());
            for (const std::string& l : lines_) {
                parsed.push_back(json::parse(l));
            }
            if (pred(parsed)) {
                return true;
            }
            if (cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                return false;
            }
        }
    }

protected:
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) {
            return traits_type::not_eof(c);
        }
        std::chrono::milliseconds delay{0};
        {
            const std::lock_guard lock(mutex_);
            if (slow_ && current_.empty() && lines_.size() == slow_at_) {
                delay = *slow_;
                slow_.reset();
                slow_started_ = true;
            }
        }
        if (delay.count() > 0) {
            cv_.notify_all();
            std::this_thread::sleep_for(delay);
        }
        {
            const std::lock_guard lock(mutex_);
            if (fail_after_ && lines_.size() >= *fail_after_) {
                failed_ = true;
                return traits_type::eof();
            }
            if (traits_type::to_char_type(c) == '\n') {
                lines_.push_back(std::move(current_));
                arrivals_.push_back(std::chrono::steady_clock::now());
                current_.clear();
            } else {
                current_ += traits_type::to_char_type(c);
                return c;
            }
        }
        cv_.notify_all();
        return c;
    }
    int sync() override {
        const std::lock_guard lock(mutex_);
        return failed_ ? -1 : 0;
    }

private:
    void check_locked() const {
        for (; stream_ && checked_ < lines_.size(); ++checked_) {
            check_strict(lines_[checked_], stream_);
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<std::string> lines_;
    std::vector<std::chrono::steady_clock::time_point> arrivals_;  // per line
    std::optional<ttiom::protocol::Stream> stream_;
    mutable std::size_t checked_ = 0;
    std::string current_;
    std::optional<std::size_t> fail_after_;
    bool failed_ = false;
    std::optional<std::chrono::milliseconds> slow_;
    std::size_t slow_at_ = 0;  // the index of the slow line
    bool slow_started_ = false;
};

// A finished fake-mode Config on 8 plain cores at the built-in defaults (no hardware row, whose row would follow this
// machine's memory), after the given --set values.
inline ttiom::engine::Config fake_config(const std::vector<std::string>& sets = {}) {
    static const std::vector<ttiom::engine::HardwareRow> no_rows;
    ttiom::engine::ConfigOptions o;
    o.hardware_rows = &no_rows;
    o.fake = true;
    o.topology.emplace();
    for (int c = 0; c < 8; ++c) {
        o.topology->cores.push_back({c});
    }
    o.model_dir_env = "";
    ttiom::engine::Config c(o);
    for (const std::string& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// An Engine over a pipe and two LineSinks, with a FakeBackend whose Notices is the engine.
class EngineHarness {
public:
    struct Options {
        std::optional<std::size_t> out_fails_after;
    };

    explicit EngineHarness(const std::vector<std::string>& sets = {}, Options options = {}) :
        pipe_(std::make_unique<PipeBuf>()),
        in_(std::make_unique<std::istream>(pipe_.get())),
        out_sink_(options.out_fails_after, ttiom::protocol::Stream::out),
        err_sink_(std::nullopt, ttiom::protocol::Stream::err),
        out_(&out_sink_),
        err_(&err_sink_),
        config_(fake_config(sets)),
        engine_(std::make_unique<ttiom::engine::Engine>(config_, *in_, out_, err_)),
        fake_(std::make_unique<ttiom::engine::FakeBackend>(config_, *engine_)) {}

    ~EngineHarness() {
        engine_->request_stop();  // a case that failed early must not wait for its queued requests to run out
        pipe_->close();
        if (runner_.joinable()) {
            runner_.join();
        }
        fake_.reset();
        engine_.reset();
        // A reader detached by ~Engine may still be inside getline on the stream: keep it for the process.
        // NOLINTNEXTLINE(bugprone-unhandled-exception-at-new): never freed on purpose; a test may die on bad_alloc
        static auto* graveyard = new std::vector<std::pair<std::unique_ptr<PipeBuf>, std::unique_ptr<std::istream>>>;
        static std::mutex graveyard_mutex;
        const std::lock_guard lock(graveyard_mutex);
        graveyard->emplace_back(std::move(pipe_), std::move(in_));
    }

    EngineHarness(const EngineHarness&) = delete;
    EngineHarness& operator=(const EngineHarness&) = delete;

    // run(backend, backend.codec()) on its own thread; the FakeBackend unless another is given.
    void start(ttiom::engine::Backend* backend = nullptr) {
        ttiom::engine::Backend* b = backend ? backend : fake_.get();
        runner_ = std::thread([this, b] {
            code_ = engine_->run(*b, b->codec());
            returned_ = true;
        });
    }
    void send(const std::string& text) { pipe_->write(text); }
    void send(const json& line) { pipe_->write(line.dump() + "\n"); }
    void close() { pipe_->close(); }
    // Starts the reader alone and sends `lines` plus a sentinel cancel; true once its unknown_cancel warning shows
    // the reader has read (queued) every line before it. Call before start(); callers REQUIRE the result.
    bool queue(const std::vector<json>& lines) {
        engine_->start_input();
        std::string all;
        for (const json& l : lines) {
            all += l.dump() + "\n";
        }
        send(all + json{{"type", "cancel"}, {"id", "sentinel"}}.dump() + "\n");
        return err_sink_.wait_for([](const std::vector<json>& err) {
            return std::any_of(err.begin(), err.end(), [](const json& e) {
                return e.at("type") == "warning" && e.at("code") == "unknown_cancel";
            });
        });
    }
    bool returned() const { return returned_; }  // run() has returned
    int join() {
        runner_.join();
        return code_;
    }

    ttiom::engine::Engine& engine() { return *engine_; }
    ttiom::engine::FakeBackend& fake() { return *fake_; }
    const ttiom::engine::Config& config() const { return config_; }
    LineSink& out() { return out_sink_; }
    LineSink& err() { return err_sink_; }

private:
    std::unique_ptr<PipeBuf> pipe_;
    std::unique_ptr<std::istream> in_;
    LineSink out_sink_, err_sink_;
    std::ostream out_, err_;
    ttiom::engine::Config config_;
    std::unique_ptr<ttiom::engine::Engine> engine_;
    std::unique_ptr<ttiom::engine::FakeBackend> fake_;  // after the engine: its loader threads call the Notices
    std::thread runner_;
    int code_ = -1;
    std::atomic<bool> returned_{false};
};

}  // namespace ttiom::test::engine
