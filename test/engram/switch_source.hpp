// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>

#include "ttiom/engram/engram.hpp"

namespace ttiom::test::engram {

// A RowSource that forwards to a settable target, so that cases on the shared stack can swap the rows' source.
class SwitchSource : public ttiom::engram::RowSource {
public:
    explicit SwitchSource(ttiom::engram::RowSource& target) : target_(&target) {}
    void set(ttiom::engram::RowSource& target) { target_ = &target; }
    void begin(const ttiom::dense::Step& step) override { target_->begin(step); }
    std::span<const bfloat16> wait(int layer) override { return target_->wait(layer); }

private:
    ttiom::engram::RowSource* target_;
};

}  // namespace ttiom::test::engram
