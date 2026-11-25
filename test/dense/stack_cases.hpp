// SPDX-License-Identifier: Apache-2.0
//
// STACK's checks (002-ENGINE/DENSE/STACK spec): the 40-layer stack's open, REF's per-layer and forced modes against
// the golden sets, and the trace, allocation, transients, hook-contract and padding runs over short step sequences.
// Shared by dense_stack (the default cases), dense_stack_full (their breadth) and the model tests; each run is
// parameterised by set and steps, so the binaries differ only in what they pass.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "drivers.hpp"
#include "fixture.hpp"
#include "selection.hpp"
#include "transients.hpp"
#include "ttiom/loader/device_pack.hpp"

namespace ttiom::test::dense {

std::vector<int> stack_layers();  // 0 .. 39

// Block `out` rel. L2 per (set, mode, phase, layer) in every per-layer check: 1.25 x the worst measured, 7.03e-2 at
// l1-inject L39 decode, rounded up to 2 digits (plan.md Decisions 9 and 12; docs/REFDATA.md § Device bounds).
inline constexpr double kBlockOutBound = 8.8e-2;

// configure_blocks({stack_layers(), Config{}}): STACK's open, from a binary's static initializer.
void configure_stack();

// RAII, at the top of every STACK case: a BlocksCase, with the AllocationLog installed on the fixture's device before
// the first blocks(), so the log sees every allocation of the open (plan.md Decision 4).
class StackCase {
public:
    StackCase();
    Blocks& operator*() { return *case_; }
    Blocks* operator->() { return &*case_; }
    AllocationLog& log() { return *log_; }

private:
    std::shared_ptr<AllocationLog> log_;
    BlocksCase case_;
};

// The Pack's bytes of the dense tensors the stack uploaded, and Σ over them of (device buffer size − Pack size): each
// buffer's aligned_size_per_bank() × the DRAM bank count, the hc_*_fn halves together (plan.md Decision 11).
struct WeightBytes {
    std::size_t pack = 0, alignment = 0;
};
WeightBytes weight_bytes(ttiom::dense::LayerStack&, const ttiom::DevicePack&);

// Σ over the KV state's tensors (KV Groups, index keys, compressor state) of (device buffer size − logical bytes):
// aligned_size_per_bank() × the DRAM bank count against volume × element size (plan.md Decision 13).
std::size_t kv_alignment(ttiom::dense::LayerStack&);

// STACK: open: the open's time (`seconds`), TraceStats per segment and in total; 81 captures, total within the region
// and the region DeviceConfig's default.
void check_open(Blocks&, double seconds);

// REF's metrics summed over rows as they arrive (metrics.hpp's rules, in double, over the entries finite in both).
struct Acc {
    double d2 = 0, g2 = 0, max_abs = 0, sa = 0, sg = 0, saa = 0, sgg = 0, sag = 0;
    std::int64_t n = 0, rows = 0, nonfinite_differ = 0;
    void add(std::span<const float> a, std::span<const float> golden, std::int64_t rows = 1);
    Metrics metrics() const;
};

struct PerLayerOptions {
    bool force_topk = true;             // false: L's own top-512 (dense_long's overlap check)
    bool check_out = true;              // false: `out` printed, not CHECKed (a run for `extra` only)
    std::vector<std::string> points{};  // more probes at L, handed to `extra` (positions >= compare_from only)
    ProbeSink extra{};
    std::function<void(const ttiom::dense::Step&)> before_step{};  // PerLayer::before_step
};

// PerLayer at `layer` over `schedules`, streamed: per (schedule, shape, phase) from compare_from, block `out` rel. L2
// <= kBlockOutBound (CHECKed; the worst printed), printed with PCC and max abs and REF's number (`ref_set`'s per-layer
// report, where it has one); the rel. L2 of attn.out, ffn.x, shared.out and the streams after the attention's hc_post
// (attn.stream), and the share of router.picks rows equal modulo ties of the device's own biased scores, printed.
void check_per_layer(
    Blocks&,
    const Golden&,
    const std::string& ref_set,
    int layer,
    std::span<const Schedule>,
    const PerLayerOptions& = {});

// Forced at 40 layers over `schedules`: from each schedule's compare_from, the logits of every step that reads them,
// pooled per phase over the schedules: mean KL <= max(0.05, 2 × REF's) and top-1 >= min(85 %, 1 − 2 × (1 − REF's)),
// REF's numbers from `ref_set`'s forced report (CHECKed); final.x and, for `out_layers`, block `out` rel. L2 printed.
// Prefill steps of up to `step_rows` (Forced's; 0: the stack's sweep_tokens).
void check_forced(
    Blocks&,
    const Golden&,
    const std::string& ref_set,
    std::span<const Schedule>,
    std::span<const int> out_layers,
    int step_rows = 0);

// A step sequence on `tokens` (positions from 0; the vector outlives the steps): a prefill chunk [0, chunk) (none if
// 0), then `prefill` rows (none if 0), a Score Window of 16 rows and `decode` Decode steps.
std::vector<ttiom::dense::Step> sequence(
    std::span<const std::int32_t> tokens, std::int64_t chunk, int prefill, int decode);

// expect_replay_equals_eager over the steps, every step reading its logits, with the greedy id and argmax_out.
void check_replay_equals_eager(Blocks&, const Golden&, std::span<const ttiom::dense::Step>);

// The allocation check of docs/architecture.md § 4.3 on [chunk, Score Window, Decode] (sequence(…, 0, 1)): each run
// once as a warm-up, then under graph_peak inside allocation_around; DRAM and L1 totals equal around each, no buffer
// allocated in the Score Window and the Decode step, the chunk's DRAM peak printed and below transient_reserve_bytes.
void check_allocation(Blocks&, const Golden&, std::span<const ttiom::dense::Step>);

// The steps run twice from reset() in eager mode: first with the Padding hooks' junk zero, CHECKing every step's
// hook calls against expected_calls; then with a finite ±1e3 pattern in the padding rows of moe.junk(R),
// engram.junk(R) and the embedding staging. The valid rows' logits and every KV Group, index-key and
// compressor-state tensor bitwise equal between the two, over the rows a run to the last step's start + R can write.
void check_hooks_and_padding(Blocks&, const Golden&, std::span<const ttiom::dense::Step>);

}  // namespace ttiom::test::dense
