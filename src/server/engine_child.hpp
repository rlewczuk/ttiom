// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sys/types.h>

#include <chrono>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The Supervisor's process calls (SUPERVISOR spec § Child): fork and exec with fds 0-2 given, a pidfd, the reap.
namespace ttiom::server::child {

struct Spawned {
    pid_t pid = 0;
    int pidfd = -1;      // -1 when exec_errno is set (the child is already reaped then)
    int exec_errno = 0;  // execvp's errno, through the O_CLOEXEC status pipe
};

// Forks; the child gets its own process group, PR_SET_PDEATHSIG(SIGTERM) (so the calling thread must outlive it), an
// empty signal mask, SIGPIPE, SIGTERM and SIGINT at their defaults, in/out/err on fds 0-2 and no other fd, then
// execvp(argv). The caller keeps its fds. Throws std::system_error when fork or pidfd_open fails.
Spawned spawn(const std::vector<std::string>& argv, int in, int out, int err);

struct Status {
    int code = 0;    // exit code, when !signaled
    int signal = 0;  // the signal that ended it
    bool signaled() const { return signal != 0; }
};
Status reap(int pidfd);  // blocking; closes the pidfd
// Waits for the pidfd to be readable for at most `timeout`: false on timeout.
bool wait_exit(int pidfd, std::chrono::milliseconds timeout);
std::string signal_name(int signal);  // "SIGKILL"

// pipe2(O_CLOEXEC) with both ends at fds >= 3, so the child's dup2 onto 0-2 never clobbers one. Throws.
struct Pipe {
    int read = -1, write = -1;
};
Pipe make_pipe();
void close_fd(int& fd);

}  // namespace ttiom::server::child
