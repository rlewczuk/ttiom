// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/engram_file.hpp"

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
    // Over its own Lookup of the file (borrowed: it must outlive the stage); ENGINE's constructor.
    EngramStage(const EngramFile&, const Config&);
    ~EngramStage() override;
    EngramStage(const EngramStage&) = delete;
    EngramStage& operator=(const EngramStage&) = delete;

    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;              // source.begin(step)
    void upload(const ttiom::dense::Step&, int layer) override;  // source.wait(layer) → the layer's staging
    using EngramHook::upload;
    void add(int layer, ttnn::Tensor& streams) override;

    // The last step's Lookup timings; all zeros for a stage over a plain RowSource.
    const Timings& timings() const;
    // Lookup::reset(session) over its own Lookup (between steps only); nothing over a plain RowSource, which keeps
    // no hashing state.
    void reset(int session);
    // Lookup::seed(session, R, tail) over its own Lookup (between steps only); nothing over a plain RowSource.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);

private:
    friend struct detail::Access;
    std::unique_ptr<RowSource> owned_;  // before source_, which may refer to it
    RowSource& source_;
    Lookup* lookup_ = nullptr;  // owned_'s, for timings() and reset()
    std::unique_ptr<detail::State> state_;

protected:
    // Rows first_row .. first_row + rows − 1 of source.wait(layer) into the staging's rows 0 .. rows − 1 of the
    // Step's shape (a Prefill Sweep's chunk, docs/architecture.md § 3.2); the rows the last upload wrote past them
    // zeroed. std::invalid_argument for a range outside the Step or over the shape's rows.
    void upload_rows(const ttiom::dense::Step&, int layer, int first_row, int rows) override;
};

}  // namespace ttiom::engram
