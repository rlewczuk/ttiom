// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <exception>
#include <iostream>
#include <vector>

#include "ttiom/ttiom.hpp"

int main() {
    try {
        constexpr std::uint32_t rows = 32;
        constexpr std::uint32_t cols = 64;

        std::vector<float> a(std::size_t{rows} * cols);
        std::vector<float> b(std::size_t{rows} * cols, 1.0f);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = static_cast<float>(i % 16);
        }

        ttiom::Device device{0};
        const auto c = ttiom::add(device, a, b, rows, cols);

        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            if (c[i] != a[i] + b[i]) {
                ++mismatches;
            }
        }

        std::cout << "c[0..7] =";
        for (std::size_t i = 0; i < 8; ++i) {
            std::cout << ' ' << c[i];
        }
        std::cout << '\n';

        if (mismatches != 0) {
            std::cerr << "FAILED: " << mismatches << " mismatches\n";
            return 1;
        }
        std::cout << "OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
