// SPDX-License-Identifier: Apache-2.0

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ttiom/ttiom.hpp"

namespace {

// Small integers are exact in BFLOAT16, so results can be compared exactly.
void check_add(ttiom::Device& device, std::uint32_t rows, std::uint32_t cols) {
    std::vector<float> a(rows * cols);
    std::vector<float> b(rows * cols);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 17);
        b[i] = static_cast<float>(i % 5) - 2.0f;
    }

    const auto c = ttiom::add(device, a, b, rows, cols);

    REQUIRE(c.size() == a.size());
    for (std::size_t i = 0; i < c.size(); ++i) {
        CHECK(c[i] == a[i] + b[i]);
    }
}

}  // namespace

TEST_CASE("add of tile-aligned tensors") {
    ttiom::Device device{0};
    check_add(device, 32, 64);
}

TEST_CASE("add of non-tile-aligned tensors") {
    ttiom::Device device{0};
    check_add(device, 3, 5);
}

TEST_CASE("add rejects mismatched sizes") {
    ttiom::Device device{0};
    const std::vector<float> a(6, 1.0f);
    const std::vector<float> b(5, 1.0f);
    CHECK_THROWS_AS(ttiom::add(device, a, b, 2, 3), std::invalid_argument);
}
