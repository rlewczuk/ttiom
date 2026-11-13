// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/dram_sharded.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engram::detail {

// One step shape's buffers (R = decode_rows or chunk_tokens), allocated in prepare.
struct Shape {
    int R = 0;
    std::map<int, ttnn::Tensor> staging;  // by layer: [1,1,R,6144] bf16 ROW_MAJOR, zero-filled; valid rows of the step
    std::map<int, int> staged_rows;       // by layer: the rows the last upload wrote, so rows turned padding are zeroed
    // wkv's output, key (4 × 5120) ‖ value (5120), bf16 TILE: at R = 32 one [1,1,32,25600], whose two halves are
    // page views (wkv_out); at R > 32 a page view cannot cut columns over several tile rows, so two [1,1,R,12800]
    // parts, wkv's chunks' outputs themselves.
    std::vector<ttnn::Tensor> kv;
    std::vector<ttnn::Tensor> wkv_out;  // by chunk of wkv: [1,1,R,12800]
    std::optional<ttiom::dense::ds::Linear> wkv;
    // By tile row b (R/32 of them): [1,4,32,1] fp32 TILE, tile j stream j's gates of rows 32b .. 32b + 31. One
    // tensor per block, not one [1,4,R,1], since a page view's first page must be bank-aligned and 4b is not.
    std::vector<ttnn::Tensor> gate;
};

struct Weights {
    std::vector<ttnn::Tensor> wkv;  // ds's 2 chunks of [6144, 25600] bf16 TILE: [6144, 12800] width-sharded each
    ttnn::Tensor qk;                // [1,4,1,5120] fp32 TILE: q_weight · k_weight, row j stream j's
};

struct State {
    ttnn::MeshDevice* device = nullptr;
    int chunk_tokens = 0;
    float eps = 0;
    std::map<int, Weights> layers;
    std::vector<std::unique_ptr<Shape>> shapes;
    // add's fp32 TILE scratch for one 32-row block, shared by both shapes and layers: kv32 [1,1,32,25600] the
    // block's key ‖ value cast to fp32 (at R = 32 only its value columns are used); P [1,12,32,5120] the products h·h,
    // k·k and h·k·qk of the 4 streams, whose row sums are taken in one reduce.
    ttnn::Tensor kv32, P;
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
