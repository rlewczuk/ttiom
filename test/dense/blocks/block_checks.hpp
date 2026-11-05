// SPDX-License-Identifier: Apache-2.0
//
// What the block parts' device checks share, linked by dense_blocks and every dense_<part>_full binary: the golden
// runs' bucketing by Schedule::shape_at and their row helpers, the steps from a golden set's tokens, and the trace
// contract's runs (replay = eager, no allocation), which every part's named case checks from one run per binary.

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "drivers.hpp"
#include "fixture.hpp"
#include "selection.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::test::dense {

const char* shape_name(Shape);

// The schedules of dense_fast()'s run on `set`; std::invalid_argument if it has none.
std::vector<Schedule> schedules_of(const std::string& set);

// The positions of a probe from schedule.compare_from on, by Schedule::shape_at: each position and its row index in
// the probe.
struct Bucket {
    std::vector<std::int64_t> positions;
    std::vector<std::size_t> idx;
};
std::map<Shape, Bucket> shape_buckets(const Schedule&, const Probe&);

// The rows of `t` at `positions` (rows of t are positions 0 ..).
template <class T>
HostTensor<T> at_positions(const HostTensor<T>& t, std::span<const std::int64_t> positions) {
    HostTensor<T> out{{static_cast<std::int64_t>(positions.size()), t.row_size()}, {}};
    for (const std::int64_t p : positions) {
        const auto r = t.row(p);
        out.data.insert(out.data.end(), r.begin(), r.end());
    }
    return out;
}

// The rows of a probe (positions in run order) at `idx`.
HostTensor<float> probe_rows(const Probe&, std::span<const std::size_t> idx);

// A step on g's tokens [start, start + rows), no logits.
ttiom::dense::Step golden_step(const Golden& g, ttiom::dense::Mode, std::int64_t start, std::size_t rows);

// A [1,1,rows,width] fp32 TILE DRAM tensor of `values` (row-major) on the device.
ttnn::Tensor fp32_tile(std::vector<float> values, std::uint32_t rows, std::uint32_t width, ttnn::MeshDevice&);

// Prints the case's time on scope exit.
class Timed {
public:
    explicit Timed(const char* what);
    ~Timed();
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;

private:
    const char* what_;
    std::chrono::steady_clock::time_point start_;
};

// The trace contract (TRACE) of every merged block stage, which all run on the fixture's stack. Each run below
// happens once per binary, in the first case that asks for it, and each part's named case CHECKs its result, so a
// part adds its buffers here instead of running the same steps again.

// "<PART>: replay equals eager": expect_replay_equals_eager's runs over s2's 20-row Prefill from 0, 4 Decode steps
// and a 16-row Score Window, with every part's own buffers in its extra, named "<part> <name>": "hc" the mixes and
// pre_mix; "ffn" shared_out and each real layer's last host picks and weights. CHECKs that the role buffers, the
// logits, the KV state and `part`'s extra are equal.
void check_replay(Blocks&, std::string_view part);

// "<PART>: no allocation": a decode step, a Score Window and s2's 200-row chunk, each run once as a warm-up. CHECKs
// that DRAM and L1 total_allocated_bytes are equal around each, and that under ttnn::graph capture decode and the
// Score Window allocate no buffer and the chunk's DRAM peak stays below transient_reserve_bytes. The run prints the
// peaks.
void check_no_allocation(Blocks&);

}  // namespace ttiom::test::dense
