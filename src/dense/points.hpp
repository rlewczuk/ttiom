// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/step.hpp"

namespace ttiom::dense {

struct PointMap;  // defined by PROBES

// The seam PROBES implements; RUNTIME only calls it.
class PointSink {
public:
    virtual ~PointSink() = default;
    virtual void step_begin(const Step&) = 0;
    virtual bool runs_layer(int layer) const = 0;  // false: skip that layer's stages; hooks still run
    virtual void at_point(std::string_view name, int layer, ttnn::Tensor&, int rows, const PointMap*) = 0;
    // A Prefill Sweep's chunk is bound (docs/architecture.md § 3.2): the points until the next call hold the Step's
    // rows first_row .. first_row + rows − 1. Never called outside a sweep.
    virtual void chunk_begin(int /*first_row*/) {}
    virtual void step_end() = 0;  // after segment H
};

}  // namespace ttiom::dense
