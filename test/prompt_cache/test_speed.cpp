// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <chrono>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

// The bound holds in the RelWithDebInfo build; under sanitizers it may not (docs/TESTING_MANUAL.md § manual checks).
TEST_CASE("speed: the Chain of 131,072 tokens and a lookup finding 256 Blocks take at most 50 ms") {
    constexpr std::int32_t block = 512, n = 256 * block;
    Clock clock;
    Store s(test_ns(), {.host_bytes = 1u << 30, .block_tokens = block, .now = clock.fn(), .sweeper = false});
    const auto tokens = ids(n, 7);
    {
        const Chain c(test_ns(), tokens);
        Turn t{.id = "a", .chain = &c, .prompt_tokens = n, .kv_tokens = n};
        for (std::int32_t p = block; p <= n; p += block) {
            t.objects.push_back({.kind = ObjectKind::block, .position = p, .payload = buffer(s)});
        }
        t.points.push_back({.position = n - 1});
        t.objects.push_back({.kind = ObjectKind::point, .position = n - 1, .payload = buffer(s)});
        s.commit(std::move(t));
    }
    std::vector<double> ms;
    for (int run = 0; run < 5; ++run) {
        const auto start = std::chrono::steady_clock::now();
        const Chain c(test_ns(), tokens);
        const Match m = s.lookup(c);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        REQUIRE(m.blocks == 256);
        REQUIRE(m.cached_tokens == n - 1);
        REQUIRE(m.hold.objects().size() == 256);  // Blocks 1..255 and the point
    }
    std::sort(ms.begin(), ms.end());
    MESSAGE("chain + lookup median " << ms[2] << " ms");
    CHECK(ms[2] <= 50.0);
}
