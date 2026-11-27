// SPDX-License-Identifier: Apache-2.0

#include <cstring>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

TEST_CASE("pool: a Buffer is page aligned, charged by the page, zero past its size") {
    Clock clock;
    Store s(test_ns(), config(clock, 4 * charge));
    Buffer b = buffer(s, 5000);
    CHECK(b.size() == 5000);
    CHECK(b.charge() == 2 * charge);
    CHECK(reinterpret_cast<std::uintptr_t>(b.span().data()) % 4096 == 0);
    const auto* tail = b.span().data() + b.size();
    CHECK(std::all_of(tail, tail + (b.charge() - b.size()), [](std::byte x) { return x == std::byte{0}; }));
    CHECK(s.stats().used_bytes[0] == 2 * charge);
    CHECK(s.stats().host_capacity == 4 * charge);
}

TEST_CASE("pool: allocate fails when live Buffers fill it, and succeeds once one is released") {
    Clock clock;
    Store s(test_ns(), config(clock, 3 * charge));
    std::vector<Buffer> live;
    for (int i = 0; i < 3; ++i) {
        live.push_back(buffer(s));
    }
    CHECK_FALSE(s.allocate(1).has_value());
    live.pop_back();
    CHECK(s.stats().used_bytes[0] == 2 * charge);
    CHECK(s.allocate(1).has_value());
    CHECK(s.stats().used_bytes[0] == 2 * charge);  // the temporary went again
}

TEST_CASE("pool: a charge over the capacity, or over 64 bits, fails and evicts nothing") {
    Clock clock;
    Store s(test_ns(), config(clock, 4 * charge));
    const Chain c(test_ns(), ids(16));
    save(s, c, "a", {});
    CHECK_FALSE(s.allocate(4 * charge + 1).has_value());
    CHECK_FALSE(s.allocate(std::numeric_limits<std::uint64_t>::max()).has_value());
    CHECK_FALSE(s.allocate(std::numeric_limits<std::uint64_t>::max() - 4095).has_value());
    CHECK(s.stats().evictions == 0);
    CHECK(s.stats().used_bytes[0] == 2 * charge);
}

TEST_CASE("pool: a Payload keeps its charge until its last reference, also past the Store") {
    Clock clock;
    Payload kept;
    {
        Store s(test_ns(), config(clock, 2 * charge));
        Buffer b = buffer(s);
        std::memset(b.span().data(), 7, b.size());
        kept = std::make_shared<const Buffer>(std::move(b));
        CHECK(s.stats().used_bytes[0] == charge);
        Payload second = kept;
        kept.reset();
        CHECK(s.stats().used_bytes[0] == charge);
        kept = second;
    }
    CHECK(kept->span()[63] == std::byte{7});
    kept.reset();
}
