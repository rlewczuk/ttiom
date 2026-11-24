// SPDX-License-Identifier: Apache-2.0
//
// Fake hooks for a Prefill Sweep against the chunk steps it replaces (docs/architecture.md § 3.2): each records its
// phase calls with the chunk, and its values depend on each row's data, so a chunk bound to another chunk's tensors
// changes the logits, the KV or the recorded x rows. Values are exact in fp32, so no sum order matters.
//   SweepMoeHook: route keeps a hash of each x row by (layer, Session, position) and the row's Cold part, 0.125 · x,
//   per chunk; hot typecasts x_fp8 into the chunk's Hot sum; cold (a chunk step) or cold_sum (a sweep's chunk) writes
//   the Cold rows into the Cold sum; combine: out = Hot sum + Cold sum.
//   SweepEngramHook: upload writes a delta of each row's (layer, position) for its rows; add: streams += delta.

#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "ref_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

struct SweepCall {
    char hook;          // 'M' or 'E'
    std::string phase;  // begin, route, hot, cold, cold_sum, combine, end; upload (whole Step), upload_rows, add
    int layer = -1;
    int chunk = 0, chunks = 1, first_row = 0;
    int rows = -1;  // host phases: MoeInput::rows or the uploaded rows; -1 for device phases and begin/end
    bool operator==(const SweepCall&) const = default;
};
std::string to_string(const SweepCall&);

// The calls of one run() over n rows at shape R (docs/architecture.md § 1.5, § 3.2 Prefill Sweep): for n ≤ R
// today's chunk step, else the sweep's order. Device phases included (every step here runs eagerly).
std::vector<SweepCall> expected_sweep_calls(int n, int R);
// "" when equal, else the first difference.
std::string first_call_difference(std::span<const SweepCall> got, std::span<const SweepCall> want);

class SweepMoeHook : public ttiom::dense::MoeHook {
public:
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    void route(const ttiom::dense::MoeInput&) override;
    void hot(const ttiom::dense::MoeDeviceInput&) override;
    void cold(const ttiom::dense::MoeInput&) override;
    void cold_sum(const ttiom::dense::MoeInput&) override;
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

    std::vector<SweepCall> calls;
    // (layer, Session, position) → hash of the row's x
    std::map<std::tuple<int, int, std::int64_t>, std::uint64_t> x_hashes;
    int sweep_tokens = 0;  // Context::sweep_tokens, from prepare

private:
    void write_cold(int chunk, int rows);

    int chunk_tokens_ = 0;
    std::map<std::uint32_t, std::vector<ttnn::Tensor>> hot_;  // by R: one fp32 TILE [1,1,R,5120] per chunk
    std::map<std::uint32_t, HostRows> cold_;                  // by R: the Cold sum
    std::vector<std::vector<float>> cold_rows_;               // per chunk: rows × 5120, 0.125 · x
    std::vector<float> keep_;
    std::uint32_t R_ = 0;  // the current step's shape
};

class SweepEngramHook : public ttiom::dense::EngramHook {
public:
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    void upload(const ttiom::dense::Step&, int layer) override;
    void add(int layer, ttnn::Tensor& streams) override;

    std::vector<SweepCall>* log = nullptr;  // where the calls go (the MoE hook's, for one order); null: none

protected:
    void upload_rows(const ttiom::dense::Step&, int layer, int first_row, int rows) override;

private:
    void write(const ttiom::dense::Step&, int layer, int first_row, int rows);

    int chunk_tokens_ = 0;
    std::map<std::uint32_t, HostRows> delta_;
    std::vector<float> keep_;
};

}  // namespace ttiom::test::dense
