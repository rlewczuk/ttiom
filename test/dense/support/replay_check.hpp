// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::dense {
class EagerMode;
}

namespace ttiom::test::dense {

using Snapshot = std::vector<std::pair<std::string, std::vector<std::byte>>>;  // (name, raw bytes)

// Runs steps (steps[0].start_pos == 0) twice: with testing::set_replay(stack, false), then true. After each
// 32-row step it reads every role buffer of testing::buffers(stack, 32) and extra(); after a longer (eager in
// both runs) step nothing; logits() of every step that asks; after the last step the KV state (kv_group,
// index_keys, their TILE copies, compressor_state). CHECKs byte equality, naming step, buffer and first differing
// element. Leaves replay on. Block parts add their stages' own buffers through extra.
void expect_replay_equals_eager(
    ttiom::dense::LayerStack&, std::span<const ttiom::dense::Step> steps, const std::function<Snapshot()>& extra = {});

// One entry that differs between the runs: the step's index, the entry's name ("extra <name>" for extra's), and
// where its bytes first differ.
struct ReplayMismatch {
    std::size_t step;
    std::string name;
    std::string where;
};
// expect_replay_equals_eager's runs, returning the entries that differ instead of CHECKing them (a check shared by
// several cases). REQUIREs the same entries in both runs. Leaves replay on. With `untraced`, the untraced run runs
// under it as the stack's eager mode (testing::set_eager, unset after it); after_step(replay, i) runs after step i of
// each run, before its buffers are read; before_step(replay, i) before step i of each run (e.g. a reset(session)).
std::vector<ReplayMismatch> replay_mismatches(
    ttiom::dense::LayerStack&,
    std::span<const ttiom::dense::Step> steps,
    const std::function<Snapshot()>& extra = {},
    ttiom::dense::EagerMode* untraced = nullptr,
    const std::function<void(bool replay, std::size_t i)>& after_step = {},
    const std::function<void(bool replay, std::size_t i)>& before_step = {});

// The device tensor's pages, read back raw on CQ0 (bytes as stored, TILE or ROW_MAJOR).
std::vector<std::byte> raw_bytes(const ttnn::Tensor&);

}  // namespace ttiom::test::dense
