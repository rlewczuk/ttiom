// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "engram/stage.hpp"

// EngramStage's buffers for ENGRAM's tests only: in eager mode, or after a replay.
namespace ttiom::engram::testing {

struct Buffers {
    // The last add's key ‖ value, bf16 TILE, its columns in parts: one [1,1,32,25600] at R = 32, two [1,1,R,12800]
    // at R > 32.
    const std::vector<ttnn::Tensor>& kv;
    const std::vector<ttnn::Tensor>& gate;  // its gates by tile row b: [1,4,32,1] fp32 TILE, tile j stream j's
};
inline Buffers buffers(const EngramStage& stage, int R) {
    const detail::Shape& s = detail::Access::state(stage).shape(R);
    return {s.kv, s.gate};
}

// The last add's first `rows` rows at shape R, read back to host fp32, row-major.
struct Readout {
    int rows = 0;
    std::vector<float> key{};    // [rows, 4 · 5120]
    std::vector<float> value{};  // [rows, 5120]
    std::vector<float> gate{};   // [rows, 4]
};

namespace detail_read {

// Rows [0, rows) of a [1,1,R,W] TILE tensor of element T: its first tile rows are the first pages (W the padded
// width; `rows` may also count the tile rows of a tensor's outer dims, as for the gates).
template <class T>
std::vector<T> first_rows(const ttnn::Tensor& t, int rows) {
    const std::uint32_t W = t.padded_shape()[-1];
    const std::uint32_t n = (static_cast<std::uint32_t>(rows) + 31) / 32 * 32;
    std::vector<T> tiled(static_cast<std::size_t>(n) * W);
    ttnn::copy_to_host(
        t.device()->mesh_command_queue(0),
        t,
        reinterpret_cast<std::byte*>(tiled.data()),
        tt::tt_metal::BufferRegion(0, tiled.size() * sizeof(T)));
    std::vector<T> flat = convert_layout<T>(
        ttsl::Span<const T>(tiled.data(), tiled.size()),
        PhysicalSize{n, W},
        TensorLayoutType::TILED_NFACES,
        TensorLayoutType::LIN_ROW_MAJOR);
    flat.resize(static_cast<std::size_t>(rows) * W);
    return flat;
}

}  // namespace detail_read

inline Readout read(const EngramStage& stage, int R, int rows) {
    const Buffers b = buffers(stage, R);
    if (rows < 0 || rows > R) {
        throw std::out_of_range("engram::testing::read: rows outside [0, R]");
    }
    constexpr std::size_t kKey = std::size_t{4} * 5120, kKv = std::size_t{5} * 5120;
    std::vector<std::vector<bfloat16>> parts;
    parts.reserve(b.kv.size());
    for (const ttnn::Tensor& part : b.kv) {
        parts.push_back(detail_read::first_rows<bfloat16>(part, rows));
    }
    const std::size_t part_width = kKv / parts.size();
    // By tile row: its 4 tiles' pages are those of a [128, 32] tensor whose tile j is rows 32j .. 32j + 31.
    std::vector<std::vector<float>> gate;
    for (int r = 0; r < rows; r += 32) {
        gate.push_back(detail_read::first_rows<float>(b.gate.at(static_cast<std::size_t>(r / 32)), 4 * 32));
    }
    Readout out{.rows = rows};
    out.key.reserve(rows * kKey);
    out.value.reserve(rows * (kKv - kKey));
    out.gate.reserve(static_cast<std::size_t>(rows) * 4);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        for (std::size_t c = 0; c < kKv; ++c) {
            const float x = static_cast<float>(parts[c / part_width][(r * part_width) + (c % part_width)]);
            (c < kKey ? out.key : out.value).push_back(x);
        }
        for (std::size_t j = 0; j < 4; ++j) {
            out.gate.push_back(gate[r / 32][((j * 32) + (r % 32)) * 32]);  // tile j, element (r % 32, 0)
        }
    }
    return out;
}

// Called at the end of each add with its layer and R (empty: none). add throws std::logic_error while it is set and
// a trace is being captured.
inline void on_add(EngramStage& stage, std::function<void(int layer, int R)> f) {
    detail::Access::state(stage).on_add = std::move(f);
}

}  // namespace ttiom::engram::testing
