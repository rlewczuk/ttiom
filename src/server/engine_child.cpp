// SPDX-License-Identifier: Apache-2.0

#include "server/engine_child.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <system_error>

namespace ttiom::server::child {

namespace {

[[noreturn]] void fail(const char* what) { throw std::system_error(errno, std::generic_category(), what); }

int above_stdio(int fd) {
    if (fd >= 3) {
        return fd;
    }
    const int moved = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (moved < 0) {
        fail("fcntl F_DUPFD_CLOEXEC");
    }
    ::close(fd);
    return moved;
}

// In the child: async-signal-safe calls only.
void onto(int from, int to) {
    if (from == to) {
        (void)::fcntl(to, F_SETFD, 0);  // dup2 would leave its FD_CLOEXEC
    } else {
        (void)::dup2(from, to);
    }
}

}  // namespace

Pipe make_pipe() {
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        fail("pipe2");
    }
    return {above_stdio(fds[0]), above_stdio(fds[1])};
}

void close_fd(int& fd) {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

Spawned spawn(const std::vector<std::string>& argv, int in, int out, int err) {
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const auto& a : argv) {
        args.push_back(const_cast<char*>(a.c_str()));  // NOLINT(cppcoreguidelines-pro-type-const-cast): execvp
    }
    args.push_back(nullptr);
    Pipe status = make_pipe();
    const pid_t parent = ::getpid();
    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        close_fd(status.read);
        close_fd(status.write);
        throw std::system_error(e, std::generic_category(), "fork");
    }
    if (pid == 0) {
        (void)::setpgid(0, 0);
        if (::prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || ::getppid() != parent) {
            ::_exit(1);
        }
        sigset_t none;
        sigemptyset(&none);
        (void)::sigprocmask(SIG_SETMASK, &none, nullptr);
        struct sigaction dfl{};
        dfl.sa_handler = SIG_DFL;
        for (const int s : {SIGPIPE, SIGTERM, SIGINT}) {
            (void)::sigaction(s, &dfl, nullptr);
        }
        onto(in, 0);
        onto(out, 1);
        onto(err, 2);
        if (status.write != 3) {
            (void)::dup3(status.write, 3, O_CLOEXEC);
        }
        (void)::close_range(4, ~0U, 0);
        ::execvp(args[0], args.data());
        const int e = errno;
        (void)!::write(3, &e, sizeof e);
        ::_exit(127);
    }
    close_fd(status.write);
    Spawned s;
    s.pid = pid;
    int e = 0;
    ssize_t got = 0;
    do {
        got = ::read(status.read, &e, sizeof e);
    } while (got < 0 && errno == EINTR);
    close_fd(status.read);
    if (got == static_cast<ssize_t>(sizeof e)) {
        s.exec_errno = e;
        int ignored = 0;
        while (::waitpid(pid, &ignored, 0) < 0 && errno == EINTR) {
        }
        return s;
    }
    s.pidfd = static_cast<int>(::syscall(SYS_pidfd_open, pid, 0));  // glibc 2.39 declares it without extern "C"
    if (s.pidfd < 0) {
        const int pe = errno;
        ::kill(pid, SIGKILL);
        int ignored = 0;
        ::waitpid(pid, &ignored, 0);
        throw std::system_error(pe, std::generic_category(), "pidfd_open");
    }
    return s;
}

bool wait_exit(int pidfd, std::chrono::milliseconds timeout) {
    pollfd p{.fd = pidfd, .events = POLLIN, .revents = 0};
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        const auto left =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
        const int rc = ::poll(&p, 1, static_cast<int>(std::max<long long>(left.count(), 0)));
        if (rc > 0) {
            return true;
        }
        if (rc == 0) {
            return false;
        }
        if (errno != EINTR) {
            return true;  // let reap() report it
        }
    }
}

Status reap(int pidfd) {
    siginfo_t info{};
    while (::waitid(P_PIDFD, static_cast<id_t>(pidfd), &info, WEXITED) < 0 && errno == EINTR) {
    }
    ::close(pidfd);
    Status s;
    if (info.si_code == CLD_EXITED) {
        s.code = info.si_status;
    } else {
        s.signal = info.si_status;
    }
    return s;
}

std::string signal_name(int signal) {
    const char* abbrev = ::sigabbrev_np(signal);
    return abbrev != nullptr ? std::string("SIG") + abbrev : std::to_string(signal);
}

}  // namespace ttiom::server::child
