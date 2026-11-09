// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/engram/engram.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engram::detail {

// One step shape's buffers (R = decode_rows or chunk_tokens), allocated in prepare.
struct Shape {
    int R = 0;
    std::map<int, ttnn::Tensor> staging;  // by layer: [1,1,R,6144] bf16 ROW_MAJOR, zero-filled; valid rows of the step
    std::map<int, int> staged_rows;       // by layer: the rows the last upload wrote, so rows turned padding are zeroed
    ttnn::Tensor kv;                      // [1,1,R,25600] bf16 TILE: wkv's output, key (4 × 5120) ‖ value (5120)
    ttnn::Tensor gate;                    // [1,1,R,4] fp32 TILE
    // add's fp32 [1,1,R,5120] TILE scratch, reused by every stream and both layers: a key block, then the value
    // (`kv`'s columns cast to fp32), and the product whose row sum is taken.
    ttnn::Tensor k32, product;
};

struct Weights {
    ttnn::Tensor wkv;  // [6144, 25600] bf16 TILE
    ttnn::Tensor qk;   // [1,1,4,5120] fp32 TILE: q_weight · k_weight
};

struct State {
    ttnn::MeshDevice* device = nullptr;
    int chunk_tokens = 0;
    float eps = 0;
    std::map<int, Weights> layers;
    std::vector<std::unique_ptr<Shape>> shapes;
    std::vector<std::byte> zeros;                  // one chunk of staging rows of zeros, the source of padding writes
    std::function<void(int layer, int R)> on_add;  // testing::on_add
    perf::Breakdown* breakdown = nullptr;          // Config::breakdown

    Shape& shape(int R);  // std::out_of_range for a shape prepare did not allocate
    const Shape& shape(int R) const;
};

struct Access {
    static State& state(EngramStage& s) { return *s.state_; }
    static const State& state(const EngramStage& s) { return *s.state_; }
};

}  // namespace ttiom::engram::detail
