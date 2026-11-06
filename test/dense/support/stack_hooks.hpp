// SPDX-License-Identifier: Apache-2.0
//
// A MoE hook for runs that need no Routed Experts' values (dense_128k; ENGINE and MOE may reuse it): device phases
// only, combine copies a preallocated zero tensor into `out`; host phases do nothing.

#pragma once

#include <cstdint>
#include <map>
#include <optional>

#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "golden.hpp"
#include "ref_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

class ZeroMoeHook : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context& ctx) override { zeros_ = per_shape(ctx, kDim); }
    void route(const ttiom::dense::MoeInput&) override {}
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    void cold(const ttiom::dense::MoeInput&) override {}
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override {
        ttnn::copy(zeros_.at(out.logical_shape()[-2]).tensor, out);
    }

private:
    std::map<std::uint32_t, HostRows> zeros_;  // fp32 TILE [1,1,R,5120] zeros, R = decode_rows and chunk_tokens
};

}  // namespace ttiom::test::dense
