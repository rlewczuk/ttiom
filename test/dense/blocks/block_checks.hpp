// SPDX-License-Identifier: Apache-2.0
//
// What the block parts' device checks share, linked by dense_blocks and every dense_<part>_full binary: the golden
// runs' bucketing by Schedule::shape_at and their row helpers, the steps from a golden set's tokens, and the trace
// contract's runs (replay = eager, no allocation), which every part's named case checks from one run per binary.

#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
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

// The golden run at one layer that HC's (check_hc_golden), FFN's (check_golden) and ATTN's (attn_golden.hpp) golden
// checks share (in dense_blocks at layer 0, ~4.5 s quiet at load 3-5, FFN's case pays it; at layer 1 ATTN's): PerLayer
// at `layer` on each schedule, golden attn.x (ATTN's runs), attn.out, ffn.x and ffn.out overriding, the probes of the
// parts and on_route watched at `layer`, and the layer's window ring after each schedule. A probe keeps the value read
// before its point's override, so HC's attn.x and ffn.x, ATTN's attn.out and FFN's ffn.out probes see what the block
// computed, and each part's checked path reads the golden values its own run had: ATTN's golden attn.x, FFN's router
// golden ffn.x, HC's out golden ffn.out.
struct GoldenRun {
    // What on_route saw at the layer, by position: picks, weights and x_host's bf16 bits; and each step's rows.
    struct Routes {
        std::map<std::int64_t, std::vector<std::int32_t>> picks;
        std::map<std::int64_t, std::vector<float>> weights;
        std::map<std::int64_t, std::vector<std::uint16_t>> x;
        std::vector<std::pair<std::int64_t, int>> steps;  // (start_pos, rows)
    };
    struct PerSchedule {
        ProbeMap probes;
        Routes routes;
        // The layer's ring after the schedule: positions [max(0, end - 128), end), rows of 512, end the stack's
        // position (testing::read_state).
        std::vector<float> ring;
        std::int64_t ring_first = 0;
    };
    std::vector<PerSchedule> schedules;  // in the order of golden_run's
};
// The run on (g, layer, schedules), kept for later calls with the same set, layer and schedules. `attn`: with ATTN's
// probes and the attn.x override, which HC's and FFN's checks do not need (their _full binaries skip them: ATTN's q
// and o probes are 32,768 values a row); a run with them also serves a call without. Two entries: in dense_blocks'
// case order ATTN asks at 1, then FFN and HC at 0 and HC at 1. The first case that asks pays for it.
const GoldenRun& golden_run(Blocks&, const Golden&, int layer, std::span<const Schedule>, bool attn = false);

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
// part adds its buffers here instead of running the same steps again. In dense_blocks (quiet, load 1-5): the replay
// run ~3.7-4.6 s (BLOCKS: smoke pays it), the allocation run ~2.7-3.1 s (ATTN's case, the first in file order).

// The Buffers names "ATTN: replay equals eager" checks: ATTN's four first. COMPRESS and INDEXER append the buffers
// their stages add.
extern const std::vector<std::string> kAttentionBuffers;

// "<PART>: replay equals eager": expect_replay_equals_eager's runs (the untraced one under an empty EagerMode) over
// s2's 20-row Prefill from 0, 4 Decode steps and a 16-row Score Window, all with Logits::All, with every part's own
// buffers in its extra, named "<part> <name>": "hc" the mixes and pre_mix; "ffn" shared_out and each real layer's last
// host picks and weights; "head" logits_rm, head_logits and argmax_out; "attn" the kAttentionBuffers. CHECKs that the
// role buffers, the logits, the KV state and `part`'s extra are equal.
void check_replay(Blocks&, std::string_view part);

// What "BLOCKS: smoke" reads of check_replay's run: its steps, and per run (0: untraced, under an empty EagerMode;
// 1: replayed) and step, the hook calls the step made and on_route's (layer, rows).
struct ReplayRecord {
    std::vector<ttiom::dense::Step> steps;
    std::array<std::vector<std::vector<HookCall>>, 2> calls;
    std::array<std::vector<std::vector<std::pair<int, int>>>, 2> routes;
};
const ReplayRecord& replay_record(Blocks&);

// "<PART>: no allocation": a decode step (Logits::Last), a Score Window (All) and s2's 200-row chunk (Last), each run
// once as a warm-up, then once under ttnn::graph capture, every run followed by logits() and sample() greedy and with
// settings. CHECKs that DRAM and L1 total_allocated_bytes are equal around each captured run, and that decode and the
// Score Window allocate no buffer and the chunk's DRAM peak stays below transient_reserve_bytes. The run prints the
// peaks.
void check_no_allocation(Blocks&);

}  // namespace ttiom::test::dense
