// SPDX-License-Identifier: Apache-2.0

// Watchdog's progress mark (STEP-WATCHDOG-FILL-JOINS): a mark restarts the clock of the call under way, so only time
// without progress counts; outside a call a mark does nothing. Its thread is named and on its cpus once constructed.

#include <doctest/doctest.h>
#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "support/thread_masks.hpp"
#include "ttiom/engine/watchdog.hpp"

using namespace std::chrono_literals;
using ttiom::engine::Watchdog;
using Clock = std::chrono::steady_clock;

namespace {

struct Fire {
    std::string call;
    std::int64_t ms = 0;
    Clock::time_point at;
};

struct Fired {
    std::mutex mutex;
    std::optional<Fire> fire;
    int count = 0;

    Watchdog::OnTimeout callback() {
        return [this](std::string_view call, std::int64_t ms) {
            const std::lock_guard lock(mutex);
            ++count;
            fire = Fire{.call = std::string(call), .ms = ms, .at = Clock::now()};
        };
    }
};

}  // namespace

TEST_SUITE("watchdog") {
    TEST_CASE("watchdog: marks every 200 ms keep a 3 s call alive under a 1,000 ms timeout") {
        Fired fired;
        {
            Watchdog wd(1000ms, fired.callback());
            wd.begin("prefill");
            const auto start = Clock::now();
            while (Clock::now() - start < 3s) {
                std::this_thread::sleep_for(200ms);
                wd.progress();
            }
            wd.end();
        }
        CHECK(fired.count == 0);
    }

    TEST_CASE("watchdog: after the last mark it fires once, within the timeout plus its period") {
        Fired fired;
        Clock::time_point last;
        {
            Watchdog wd(1000ms, fired.callback());
            wd.begin("prefill");
            for (int i = 0; i < 3; ++i) {
                std::this_thread::sleep_for(200ms);
                wd.progress();
                last = Clock::now();
            }
            std::this_thread::sleep_for(1500ms);  // no mark: it fires about 1,000 ms after the last one
            wd.end();
        }
        REQUIRE(fired.count == 1);
        REQUIRE(fired.fire.has_value());
        const Fire& fire = *fired.fire;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(fire.call == "prefill");
        CHECK(fire.ms >= 1000);
        const auto after_last = std::chrono::duration_cast<std::chrono::milliseconds>(fire.at - last);
        CHECK(after_last >= 1000ms);
        CHECK(after_last <= 1000ms + 100ms + 300ms);  // the period (100 ms) and slack
    }

    TEST_CASE("watchdog: a mark outside a call does nothing; the next call times from its own begin") {
        Fired fired;
        Clock::time_point began;
        {
            Watchdog wd(300ms, fired.callback());
            wd.progress();  // no call: must not start one
            std::this_thread::sleep_for(500ms);
            CHECK(fired.count == 0);
            wd.begin("window");
            began = Clock::now();
            std::this_thread::sleep_for(600ms);
            wd.end();
        }
        REQUIRE(fired.count == 1);
        REQUIRE(fired.fire.has_value());
        const Fire& fire = *fired.fire;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(fire.call == "window");
        CHECK(fire.at - began >= 300ms);
    }

    TEST_CASE("watchdog: its thread is named watchdog and on the given cpus once constructed") {
        // The engine constructs it on the Step Thread: pinned from the constructor, not inside the thread, it never
        // waits on threads.step_cpu for its first run (006-CACHE/FLAKY-ENGINE-PROCESS-THREAD-MASKS).
        cpu_set_t own;
        REQUIRE(sched_getaffinity(0, sizeof own, &own) == 0);
        if (CPU_COUNT(&own) < 2) {
            MESSAGE("one allowed CPU: the thread's mask cannot differ from the creator's");
            return;
        }
        int last = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &own)) {
                last = c;
            }
        }
        Fired fired;
        const Watchdog wd(10s, fired.callback(), {last});
        int named = 0;
        for (const auto& m : ttiom::test::engine::thread_masks(getpid())) {
            if (m.name == "watchdog") {
                ++named;
                CHECK(m.cpus == std::vector<int>{last});
            }
        }
        CHECK(named == 1);
    }
}
