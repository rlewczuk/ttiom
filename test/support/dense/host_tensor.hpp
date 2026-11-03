// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::test::dense {

// A host copy of a tensor, row-major; shape[0] counts the rows.
template <class T>
struct HostTensor {
    std::vector<std::int64_t> shape;
    std::vector<T> data;

    std::int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
    std::int64_t row_size() const {
        return shape.empty() ? 1
                             : std::accumulate(shape.begin() + 1, shape.end(), std::int64_t{1}, std::multiplies<>());
    }
    std::span<const T> row(std::int64_t r) const {
        if (r < 0 || r >= rows()) {
            throw std::out_of_range("HostTensor::row: row " + std::to_string(r) + " of " + std::to_string(rows()));
        }
        const auto n = static_cast<std::size_t>(row_size());
        return std::span<const T>(data).subspan(static_cast<std::size_t>(r) * n, n);
    }
};

}  // namespace ttiom::test::dense
