// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <span>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::engram {

class RowSource {  // dequantized Engram rows of one step
public:
    virtual ~RowSource() = default;
    virtual void begin(const ttiom::dense::Step&) = 0;  // a new step: start producing both layers' rows
    // [step.tokens.size(), 6144], token order, valid until the next begin
    virtual std::span<const bfloat16> wait(int layer) = 0;
};

namespace detail {
struct State;
struct Access;  // src/engram/testing.hpp
}  // namespace detail

// The device Engram add before blocks 1 and 14 (docs/architecture.md §§ 1.5, 3.5): the rows through `wkv`, a gate
// per (row, stream), streams += gate · value.
class EngramStage final : public ttiom::dense::EngramHook {
public:
    explicit EngramStage(RowSource&);  // not owned; outlives the stage
    ~EngramStage() override;
    EngramStage(const EngramStage&) = delete;
    EngramStage& operator=(const EngramStage&) = delete;

    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;              // source.begin(step)
    void upload(const ttiom::dense::Step&, int layer) override;  // source.wait(layer) → the layer's staging
    void add(int layer, ttnn::Tensor& streams) override;

private:
    friend struct detail::Access;
    RowSource& source_;
    std::unique_ptr<detail::State> state_;
};

}  // namespace ttiom::engram
