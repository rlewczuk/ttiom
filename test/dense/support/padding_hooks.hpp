// SPDX-License-Identifier: Apache-2.0
//
// Hooks that write junk into the padding rows of their device outputs, as RUNTIME's hook contract allows ("hooks may
// leave any finite values in them"), over an inner hook; a stage that reads padding rows into valid ones shows up.
// Each is a Recording hook over the inner one: every phase is recorded, then forwarded.

#pragma once

#include <cstdint>
#include <functional>
#include <map>

#include <ttnn/tensor/tensor.hpp>

#include "ref_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

class PaddingMoeHook : public RecordingMoeHook {
public:
    PaddingMoeHook(CallLog&, ttiom::dense::MoeHook& inner);
    // Also a zero-filled fp32 TILE [1,1,R,5120] junk per shape (R = decode_rows, chunk_tokens).
    void prepare(const ttiom::dense::Context&) override;
    void route(const ttiom::dense::MoeInput&) override;  // on_route's function, then recorded and inner's
    // inner.combine, then ttnn::add(out, junk(R), output = out): the same op at every call.
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

    ttnn::Tensor& junk(int R);  // std::out_of_range before prepare or for a shape the stack lacks
    void on_route(std::function<void(const ttiom::dense::MoeInput&)>);  // empty: none
    void clear();                                                       // junk zeroed in place, on_route dropped

private:
    std::map<std::uint32_t, HostRows> junk_;
    std::function<void(const ttiom::dense::MoeInput&)> on_route_;
};

class PaddingEngramHook : public RecordingEngramHook {
public:
    PaddingEngramHook(CallLog&, ttiom::dense::EngramHook& inner);
    void prepare(const ttiom::dense::Context&) override;  // also a zero fp32 TILE [1,1,R,4*5120] junk per shape
    void add(int layer, ttnn::Tensor& streams) override;  // inner.add, then streams += junk(R), in place

    ttnn::Tensor& junk(int R);
    void clear();

private:
    std::map<std::uint32_t, HostRows> junk_;
};

}  // namespace ttiom::test::dense
