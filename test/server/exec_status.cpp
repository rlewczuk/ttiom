// SPDX-License-Identifier: Apache-2.0

// ttiom_exec_status FILE CMD...: copies /proc/self/status into FILE, then execs CMD (test_supervisor.cpp, Child
// setup). The engine's state just before its exec, as the Supervisor's child setup left it; a shell would not do,
// since dash clears the signal mask, and the fake engine blocks SIGTERM and SIGINT itself.

#include <unistd.h>

#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 3) {
        return 64;
    }
    {
        std::ifstream in("/proc/self/status");
        std::stringstream s;
        s << in.rdbuf();
        std::ofstream(argv[1]) << s.str();
    }
    ::execv(argv[2], argv + 2);
    return 127;
}
