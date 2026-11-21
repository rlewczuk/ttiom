// SPDX-License-Identifier: Apache-2.0

// ttiom_supervisor_parent ENGINE ARGS...: a Supervisor on that engine; on ready, prints the child's pid and waits to be
// killed (test_supervisor.cpp, Parent death).

#include <unistd.h>

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "server/log.hpp"
#include "server/supervisor.hpp"

int main(int argc, char** argv) {
    using namespace ttiom::server;
    SupervisorOptions o;
    o.argv.assign(argv + 1, argv + argc);
    Log log(std::cerr, Level::warning);
    Supervisor* s = nullptr;
    Supervisor supervisor(std::move(o), log, [&](EngineState state, const EngineInfo*) {
        if (state == EngineState::ready) {
            std::printf("%d\n", static_cast<int>(s->pid()));
            std::fflush(stdout);
        }
    });
    s = &supervisor;
    supervisor.start();
    for (;;) {
        ::pause();
    }
}
