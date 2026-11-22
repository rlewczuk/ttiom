// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// A child process with stdin, stdout and stderr on pipes (the engine, protocol and server tests).
// One thread drives each Subprocess. Every wait has a deadline, and finish() kills the child at its deadline,
// so no case can hang.
namespace ttiom::test {

class Subprocess {
public:
    using Clock = std::chrono::steady_clock;
    enum class Stream : std::uint8_t { out, err };
    struct Line {
        std::string text;
        Clock::time_point at;  // when the parent read its newline
    };
    struct Finished {
        int exit_code = 0;    // -signal when a signal ended it
        bool killed = false;  // by finish()'s deadline
        std::vector<Line> out, err;
        Clock::time_point exited;  // when the parent reaped it
        double seconds = 0;        // spawn to reap
    };

    // 20 s, times TTIOM_TEST_TIMEOUT_FACTOR when set (sanitizer builds).
    static Clock::duration default_timeout() {
        double factor = 1;
        if (const char* f = std::getenv("TTIOM_TEST_TIMEOUT_FACTOR")) {  // NOLINT(concurrency-mt-unsafe): read only
            factor = std::max(1.0, std::atof(f));  // NOLINT(cert-err34-c): a bad value is the factor 1
        }
        return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(20 * factor));
    }

    // argv[0] is the executable's path; env: "K=V" entries, the test's environment when unset.
    explicit Subprocess(const std::vector<std::string>& argv, std::optional<std::vector<std::string>> env = {}) {
        // A write to a child that has exited must be an EPIPE, not the test's death.
        std::signal(SIGPIPE, SIG_IGN);  // NOLINT(cert-err33-c): idempotent; cannot fail for SIGPIPE
        int in[2], out[2], err[2];
        // O_CLOEXEC on every end: children spawned at once must not inherit each other's pipes, or a sibling
        // holding a stdin write end would hide that child's EOF.
        if (pipe2(in, O_CLOEXEC) != 0 || pipe2(out, O_CLOEXEC) != 0 || pipe2(err, O_CLOEXEC) != 0) {
            throw std::system_error(errno, std::generic_category(), "pipe2");
        }
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_adddup2(&actions, in[0], 0);
        posix_spawn_file_actions_adddup2(&actions, out[1], 1);
        posix_spawn_file_actions_adddup2(&actions, err[1], 2);
        posix_spawnattr_t attr;
        posix_spawnattr_init(&attr);
        // The child gets neither the test's mask nor its ignored SIGPIPE.
        sigset_t none, defaults;
        sigemptyset(&none);
        sigemptyset(&defaults);
        sigaddset(&defaults, SIGPIPE);
        sigaddset(&defaults, SIGTERM);
        sigaddset(&defaults, SIGINT);
        posix_spawnattr_setsigmask(&attr, &none);
        posix_spawnattr_setsigdefault(&attr, &defaults);
        posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);

        std::vector<char*> args;
        args.reserve(argv.size() + 1);
        for (const auto& a : argv) {
            args.push_back(const_cast<char*>(a.c_str()));  // NOLINT(cppcoreguidelines-pro-type-const-cast): posix
        }
        args.push_back(nullptr);
        std::vector<char*> envp;
        if (env) {
            envp.reserve(env->size() + 1);
            for (const auto& e : *env) {
                envp.push_back(const_cast<char*>(e.c_str()));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
            }
            envp.push_back(nullptr);
        }
        started_ = Clock::now();
        const int rc =
            posix_spawn(&pid_, argv.at(0).c_str(), &actions, &attr, args.data(), env ? envp.data() : ::environ);
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attr);
        ::close(in[0]);
        ::close(out[1]);
        ::close(err[1]);
        in_ = in[1];
        fds_[0] = out[0];
        fds_[1] = err[0];
        if (rc != 0) {
            pid_ = -1;
            close_all();
            throw std::system_error(rc, std::generic_category(), "posix_spawn " + argv.at(0));
        }
    }

    ~Subprocess() {
        if (pid_ > 0 && !reaped_) {
            ::kill(pid_, SIGKILL);
            int status = 0;
            ::waitpid(pid_, &status, 0);
        }
        close_all();
    }

    Subprocess(const Subprocess&) = delete;
    Subprocess& operator=(const Subprocess&) = delete;

    pid_t pid() const { return pid_; }

    // False when the child no longer reads (EPIPE).
    bool write(std::string_view text) {
        while (!text.empty() && in_ >= 0) {
            const ssize_t n = ::write(in_, text.data(), text.size());
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            text.remove_prefix(static_cast<std::size_t>(n));
        }
        return text.empty();
    }
    void close_stdin() { close_fd(in_); }
    // Closes the parent's read end of the child's stdout: its next write fails.
    void close_stdout() { close_fd(fds_[0]); }
    // Stops reading the child's stdout but keeps the pipe open: its writes block once the pipe is full. finish()
    // reads what the pipe holds only after the reap, so those lines are stamped after `exited`.
    void hold_stdout() {
        held_ = ::fcntl(fds_[0], F_DUPFD_CLOEXEC, 0);
        close_fd(fds_[0]);
    }
    void signal(int sig) const { ::kill(pid_, sig); }

    // The first line of `stream` so far or until `deadline` for which pred holds (every line when pred is empty).
    std::optional<Line> wait_line(
        Stream stream, const std::function<bool(const std::string&)>& pred, Clock::time_point deadline) {
        std::size_t seen = 0;
        for (;;) {
            const auto& lines = stream == Stream::out ? out_ : err_;
            for (; seen < lines.size(); ++seen) {
                if (!pred || pred(lines[seen].text)) {
                    return lines[seen];
                }
            }
            if (Clock::now() >= deadline || !pump(deadline)) {
                return std::nullopt;
            }
        }
    }

    // Reads both streams to their end and reaps the child; SIGKILL at the deadline.
    Finished finish(Clock::time_point deadline) {
        Finished f;
        int status = 0;
        for (;;) {
            if (fds_[0] < 0 && fds_[1] < 0) {
                const pid_t r = ::waitpid(pid_, &status, WNOHANG);
                if (r == pid_) {
                    break;
                }
                if (Clock::now() >= deadline) {
                    ::kill(pid_, SIGKILL);
                    ::waitpid(pid_, &status, 0);
                    f.killed = true;
                    break;
                }
                ::poll(nullptr, 0, 2);
                continue;
            }
            if (Clock::now() >= deadline) {
                ::kill(pid_, SIGKILL);
                ::waitpid(pid_, &status, 0);
                f.killed = true;
                break;
            }
            pump(deadline);
        }
        reaped_ = true;
        f.exited = Clock::now();
        f.seconds = std::chrono::duration<double>(f.exited - started_).count();
        f.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? -WTERMSIG(status) : -1000;
        if (held_ >= 0) {  // the child is gone, so the held pipe ends at what it holds
            fds_[0] = std::exchange(held_, -1);
            while (fds_[0] >= 0) {
                read_some(0);
            }
        }
        close_all();
        flush_partial();
        f.out = out_;
        f.err = err_;
        return f;
    }

private:
    // One poll of the open output pipes until `deadline`; false when none is open.
    bool pump(Clock::time_point deadline) {
        pollfd p[2];
        nfds_t n = 0;
        int which[2];
        for (int i = 0; i < 2; ++i) {
            if (fds_[i] >= 0) {
                p[n] = {.fd = fds_[i], .events = POLLIN, .revents = 0};
                which[n++] = i;
            }
        }
        if (n == 0) {
            return false;
        }
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        const int rc = ::poll(p, n, static_cast<int>(std::clamp<long long>(left, 0, 100)));
        if (rc <= 0) {
            return true;
        }
        for (nfds_t k = 0; k < n; ++k) {
            if ((p[k].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                read_some(which[k]);
            }
        }
        return true;
    }

    void read_some(int i) {
        char buf[65536];
        const ssize_t got = ::read(fds_[i], buf, sizeof buf);
        if (got < 0 && errno == EINTR) {
            return;
        }
        if (got <= 0) {
            close_fd(fds_[i]);
            return;
        }
        const auto now = Clock::now();
        std::string& partial = partial_[i];
        auto& lines = i == 0 ? out_ : err_;
        for (ssize_t k = 0; k < got; ++k) {
            if (buf[k] == '\n') {
                lines.push_back({std::move(partial), now});
                partial.clear();
            } else {
                partial += buf[k];
            }
        }
    }

    void flush_partial() {
        for (int i = 0; i < 2; ++i) {
            if (!partial_[i].empty()) {
                (i == 0 ? out_ : err_).push_back({std::move(partial_[i]), Clock::now()});
                partial_[i].clear();
            }
        }
    }

    static void close_fd(int& fd) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    void close_all() {
        close_fd(held_);
        close_fd(in_);
        close_fd(fds_[0]);
        close_fd(fds_[1]);
    }

    pid_t pid_ = -1;
    bool reaped_ = false;
    Clock::time_point started_;
    int in_ = -1;
    int fds_[2] = {-1, -1};  // stdout, stderr
    int held_ = -1;          // hold_stdout()'s
    std::string partial_[2];
    std::vector<Line> out_, err_;
};

}  // namespace ttiom::test
