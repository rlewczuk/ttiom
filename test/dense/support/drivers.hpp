// SPDX-License-Identifier: Apache-2.0
//
// The per-layer and forced drivers: the device dense path run the way REF's `per-layer` and `forced` modes run the
// model (docs/REFDATA.md § The modes), with the golden hooks of ref_hooks.hpp.

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "golden.hpp"
#include "host_tensor.hpp"
#include "metrics.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::dense {
class EagerMode;
}

namespace ttiom::test::dense {

// RAII: `mode` is the stack's eager mode for one scope (testing::set_eager), the normal path after it.
class Eager {
public:
    Eager(ttiom::dense::LayerStack&, ttiom::dense::EagerMode& mode);
    ~Eager();
    Eager(const Eager&) = delete;
    Eager& operator=(const Eager&) = delete;

private:
    ttiom::dense::LayerStack& stack_;
};

// Schedule::steps(chunk_tokens) as Steps (chunk_tokens: a Chunk segment's most rows a step), with tokens from
// golden.tokens(). Chunk and Rows32 → Prefill, Score16 → Score, Decode → Decode. Logits: All for Score; Last for any
// other step whose last position ≥ n_tokens − 1; else None. The tokens point into the Golden.
std::vector<ttiom::dense::Step> to_steps(const Golden&, const Schedule&, int chunk_tokens);
// The attn.topk override: [count, 640] int32, AttnTopk's window (absolute positions) padded with −1 to 128, then its
// compressed rows (golden order) padded with −1 to 512.
HostTensor<std::int32_t> to_override(const AttnTopk&);

// A point at a layer. Points named cache.compress_kv and cache.index_k read the layer's KV source's state after the
// last step: rows [0, n) for the n groups complete at the last position, `positions` = the row indices.
struct ProbeKey {
    int layer;
    std::string point;
};
// One step's rows of a point (or a cache key's rows): values or indices, as EagerMode returns them, [rows, width].
struct Probe {
    std::vector<std::int64_t> positions;
    HostTensor<float> values;
    HostTensor<std::int32_t> indices;
};
using ProbeSink = std::function<void(const ProbeKey&, const Probe&)>;
using LogitsSink = std::function<void(std::span<const std::int64_t> positions, std::span<const float> logits)>;

// Block `layer` on golden inputs, as REF's `per-layer` mode feeds it; the other layers' stages are skipped. Before
// each step: `in` (`engram.in` at the Engram layers) := golden; the optional `attn.pre_mix` and `attn.topk` where
// the set holds them; also_override's points; the KV source's compressed rows and index keys := golden for the
// groups complete at the step's last position, or, when the layer is its own KV source, once after the step that
// holds position n_tokens − 1. Before the run, a compressed layer that reuses picks gets its KV Group's top-512
// (attn.topk512.<g>) and a layer that applies candidates attn.candidates as at open (0 .. 511, 0 .. 2047). A probe key
// no point read throws std::logic_error. The MoE hook injects only at L and
// the layers of the routed.out probe keys, so routed.out is golden only there (plan.md Decision 15); the Engram hook
// injects at both its layers, so a probe after L sees what a perfect Engram adds.
class PerLayer {
public:
    PerLayer(ttiom::dense::LayerStack&, RefMoeHook&, RefEngramHook&, const Golden&, int layer);
    // Default true; false keeps L's own top-512 (STACK's overlap check). run throws std::logic_error for false at a
    // compressed layer that is not an index source: its picks would be whatever buffer another run left.
    void force_topk(bool);
    void also_override(std::string point);  // more golden float points at L, e.g. "attn.out" (HC); required
    // Runs before each step, after the driver's own overrides and state writes (STACK: layer 20's golden candidates
    // into a layer that applies them, which a run of L alone leaves as at open).
    void before_step(std::function<void(const ttiom::dense::Step&)>);
    void run(const Schedule&, std::span<const ProbeKey>, const ProbeSink&);

private:
    ttiom::dense::LayerStack& stack_;
    RefMoeHook& moe_;
    RefEngramHook& engram_;
    const Golden& golden_;
    int layer_;
    bool force_topk_ = true;
    std::vector<std::string> also_;
    std::function<void(const ttiom::dense::Step&)> before_step_;
};

// All 40 layers chained, the golden attn.topk forced at layers 2–39 where the set holds it (optional overrides).
// on_logits gets each step's logits whose Step::logits is not None: All with the step's positions, Last with its
// last. Prefill steps of up to `step_rows` rows (0: the stack's sweep_tokens; over R a Prefill Sweep).
class Forced {
public:
    Forced(ttiom::dense::LayerStack&, RefMoeHook&, RefEngramHook&, const Golden&, int step_rows = 0);
    void run(const Schedule&, std::span<const ProbeKey>, const ProbeSink&, const LogitsSink& on_logits);

private:
    ttiom::dense::LayerStack& stack_;
    RefMoeHook& moe_;
    RefEngramHook& engram_;
    const Golden& golden_;
    int step_rows_;
};

using ProbeMap = std::map<std::pair<int, std::string>, Probe>;  // rows concatenated in position order
ProbeSink appender(ProbeMap&);  // appends each probe's rows to its entry in the map, which must outlive the sink
ProbeMap collect(PerLayer&, const Schedule&, std::span<const ProbeKey>);
ProbeMap collect(Forced&, const Schedule&, std::span<const ProbeKey>);

}  // namespace ttiom::test::dense
