// SPDX-License-Identifier: Apache-2.0

#include "engine/foreign_output.hpp"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <system_error>
#include <utility>

#include "ttiom/protocol/event.hpp"

namespace ttiom::engine {

namespace {

constexpr std::size_t kMaxLine = 65536;  // a longer piece without a newline is handed over in parts

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

}  // namespace

ForeignOutput::ForeignOutput(std::vector<Stream> streams, Sink sink) : sink_(std::move(sink)) {
    const auto undo = [this] {
        for (Pipe& p : streams_) {
            if (p.saved >= 0) {
                ::dup2(p.saved, p.fd);
                close_fd(p.saved);
            }
            close_fd(p.read);
        }
        close_fd(wake_[0]);
        close_fd(wake_[1]);
    };
    if (pipe2(wake_, O_CLOEXEC) != 0) {
        throw std::system_error(errno, std::generic_category(), "ForeignOutput: pipe2");
    }
    for (Stream& s : streams) {
        streams_.push_back({.fd = s.fd, .source = std::move(s.source)});
    }
    for (Pipe& p : streams_) {
        int fds[2];
        p.saved = ::fcntl(p.fd, F_DUPFD_CLOEXEC, 3);
        if (p.saved < 0 || pipe2(fds, O_CLOEXEC) != 0) {
            const int e = errno;
            undo();
            throw std::system_error(
                e, std::generic_category(), "ForeignOutput: dup or pipe2 of fd " + std::to_string(p.fd));
        }
        p.read = fds[0];
        const int rc = ::dup2(fds[1], p.fd);
        const int e = errno;
        ::close(fds[1]);
        if (rc < 0) {
            undo();
            throw std::system_error(e, std::generic_category(), "ForeignOutput: dup2 onto fd " + std::to_string(p.fd));
        }
    }
    reader_ = std::thread([this] { run(); });
}

ForeignOutput::~ForeignOutput() { drain(); }

void ForeignOutput::take(Pipe& p, const char* data, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (data[i] == '\n') {
            sink_(nlohmann::json{{"source", p.source}, {"text", std::move(p.partial)}});
            p.partial.clear();
        } else {
            p.partial += data[i];
            if (p.partial.size() >= kMaxLine) {
                sink_(nlohmann::json{{"source", p.source}, {"text", std::move(p.partial)}});
                p.partial.clear();
            }
        }
    }
}

void ForeignOutput::finish(Pipe& p) {
    if (!p.partial.empty()) {
        sink_(nlohmann::json{{"source", p.source}, {"text", std::move(p.partial)}});
        p.partial.clear();
    }
    close_fd(p.read);
}

void ForeignOutput::run() {
    std::vector<pollfd> fds;
    bool woken = false;
    for (;;) {
        fds.clear();
        for (const Pipe& p : streams_) {
            fds.push_back({.fd = p.read, .events = POLLIN, .revents = 0});  // a negative fd is ignored
        }
        fds.push_back({.fd = wake_[0], .events = POLLIN, .revents = 0});
        bool open = false;
        for (const Pipe& p : streams_) {
            open = open || p.read >= 0;
        }
        if (!open) {
            break;
        }
        // Once woken, only what is already in the pipes.
        const int rc = ::poll(fds.data(), fds.size(), woken ? 0 : -1);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc <= 0) {
            break;  // woken and nothing more to read
        }
        woken = woken || fds.back().revents != 0;
        for (std::size_t i = 0; i < streams_.size(); ++i) {
            Pipe& p = streams_[i];
            if (p.read < 0 || (fds[i].revents & (POLLIN | POLLHUP | POLLERR)) == 0) {
                continue;
            }
            char buf[65536];
            const ssize_t n = ::read(p.read, buf, sizeof buf);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                finish(p);
            } else {
                take(p, buf, static_cast<std::size_t>(n));
            }
        }
    }
    for (Pipe& p : streams_) {
        finish(p);
    }
    const std::lock_guard lock(mutex_);
    done_ = true;
    done_cv_.notify_all();
}

void ForeignOutput::drain() {
    if (drained_) {
        return;
    }
    drained_ = true;
    (void)std::fflush(nullptr);
    std::cout.flush();
    std::clog.flush();
    std::cerr.flush();
    for (const Pipe& p : streams_) {
        ::dup2(p.saved, p.fd);  // closes this process's last write end of the pipe
    }
    {
        std::unique_lock lock(mutex_);
        if (!done_cv_.wait_for(lock, std::chrono::seconds(1), [this] { return done_; })) {
            const char c = 0;
            [[maybe_unused]] const ssize_t n = ::write(wake_[1], &c, 1);  // the pipe is empty: cannot block
        }
    }
    reader_.join();
    close_fd(wake_[0]);
    close_fd(wake_[1]);
}

void write_diag_line(int fd, nlohmann::json fields, double t) {
    const std::string line = protocol::serialize(protocol::DiagEvent{.t = t, .body = std::move(fields)});
    for (std::size_t at = 0; at < line.size();) {  // one write in practice: a line under PIPE_BUF is atomic
        const ssize_t n = ::write(fd, line.data() + at, line.size() - at);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return;
        }
        at += static_cast<std::size_t>(n);
    }
}

}  // namespace ttiom::engine
