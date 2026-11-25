// SPDX-License-Identifier: Apache-2.0

#include "drivers.hpp"

#include <algorithm>
#include <functional>
#include <iterator>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/buffers.hpp"
#include "dense/eager_mode.hpp"
#include "dense/layer_table.hpp"
#include "dense/testing.hpp"

namespace ttiom::test::dense {

namespace {

using ttiom::dense::EagerMode;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

constexpr std::int64_t kWindowWidth = 128;      // the window part of the override
constexpr std::int64_t kCompressedWidth = 512;  // its compressed part: index_topk
constexpr std::int64_t kOverrideWidth = kWindowWidth + kCompressedWidth;

Mode mode_of(Shape shape) {
    switch (shape) {
        case Shape::Score16: return Mode::Score;
        case Shape::Decode: return Mode::Decode;
        default: return Mode::Prefill;
    }
}

// Columns [at, at + width) of row r from src's row r, -1 past src's width.
void place(HostTensor<std::int32_t>& out, const HostTensor<std::int64_t>& src, std::int64_t at, std::int64_t width) {
    if (src.rows() != out.rows() || src.row_size() > width) {
        throw std::invalid_argument(
            "to_override: a part of " + std::to_string(src.rows()) + " rows of width " +
            std::to_string(src.row_size()) + " for " + std::to_string(out.rows()) + " rows of width " +
            std::to_string(width));
    }
    for (std::int64_t r = 0; r < out.rows(); ++r) {
        const auto row = src.row(r);
        std::int32_t* dst = out.data.data() + (r * kOverrideWidth) + at;
        for (std::size_t j = 0; j < row.size(); ++j) {
            dst[j] = static_cast<std::int32_t>(row[j]);
        }
    }
}

bool is_cache(const std::string& point) { return point == "cache.compress_kv" || point == "cache.index_k"; }

testing::State cache_state(const std::string& point) {
    return point == "cache.compress_kv" ? testing::State::compressed : testing::State::index_key;
}

// The KV source of `layer` and its compress ratio; source -1 for a layer without one.
std::pair<int, int> kv_source(const LayerStack& stack, int layer) {
    const ttiom::dense::LayerInfo& info = testing::layer_table(stack)[layer];
    return {info.kv_source, info.kv_source < 0 ? 0 : testing::layer_table(stack)[info.kv_source].compress_ratio};
}

// Golden compressed rows and index keys [first, first + count) of `source` into the stack's state.
void write_compressed(LayerStack& stack, const Golden& golden, int source, std::int64_t first, std::int64_t count) {
    if (count <= 0) {
        return;
    }
    for (const char* point : {"cache.compress_kv", "cache.index_k"}) {
        testing::write_state(
            stack, cache_state(point), source, first, golden.compressed(source, point, first, count).data);
    }
}

// What both drivers share: the steps of a schedule under one EagerMode, the probes set once and handed to the sink
// after each step, the cache keys read after the last.
class Runner {
public:
    // Prefill steps of up to step_rows (0: the stack's sweep_tokens, the chunk without sweeps; sweeps past R).
    Runner(LayerStack& stack, RefMoeHook& moe, RefEngramHook& engram, const Golden& golden, int step_rows = 0) :
        stack_(stack), golden_(golden) {
        moe.use(golden);
        engram.use(golden);
        step_rows_ = step_rows > 0 ? step_rows : moe.sweep_tokens();
    }

    EagerMode& mode() { return mode_; }
    const Golden& golden() const { return golden_; }

    // before(step) sets its overrides and state; after(step) runs once the step's probes went to the sink.
    void run(
        const Schedule& schedule,
        std::span<const ProbeKey> keys,
        const ProbeSink& sink,
        const std::function<void(const Step&)>& before,
        const std::function<void(const Step&)>& after) {
        mode_.clear();
        for (const ProbeKey& k : keys) {
            if (!is_cache(k.point)) {
                mode_.probe(k.point, k.layer);
            }
        }
        const std::vector<Step> steps = to_steps(golden_, schedule, step_rows_);
        Eager eager(stack_, mode_);
        for (const Step& step : steps) {
            before(step);
            stack_.run(step);
            for (const ProbeKey& k : keys) {
                if (!is_cache(k.point)) {
                    sink(k, probed(k, step));
                }
            }
            after(step);
        }
        if (steps.empty()) {
            return;
        }
        const std::int64_t end = steps.back().start_pos + static_cast<std::int64_t>(steps.back().tokens.size());
        for (const ProbeKey& k : keys) {
            if (is_cache(k.point)) {
                sink(k, read_cache(k, end));
            }
        }
    }

private:
    Probe probed(const ProbeKey& k, const Step& step) const {
        const auto rows = static_cast<std::int64_t>(step.tokens.size());
        if (rows < 1) {
            throw std::logic_error("driver: probe of an empty step at " + std::to_string(step.start_pos));
        }
        Probe p;
        p.positions.resize(static_cast<std::size_t>(rows));
        for (std::int64_t r = 0; r < rows; ++r) {
            p.positions[static_cast<std::size_t>(r)] = step.start_pos + r;
        }
        // A point holds floats or indices; out_of_range means it holds the other kind, or none.
        try {
            const auto v = mode_.probed(k.point, k.layer);
            p.values = {{rows, static_cast<std::int64_t>(v.size()) / rows}, {v.begin(), v.end()}};
        } catch (const std::out_of_range&) {
            try {
                const auto v = mode_.probed_indices(k.point, k.layer);
                p.indices = {{rows, static_cast<std::int64_t>(v.size()) / rows}, {v.begin(), v.end()}};
            } catch (const std::out_of_range&) {
                throw std::logic_error(
                    "driver: no point read the probe " + k.point + " at layer " + std::to_string(k.layer) +
                    " in the step at " + std::to_string(step.start_pos));
            }
        }
        return p;
    }

    // Rows [0, n) of the key's KV source state, n the groups complete at `end` - 1.
    Probe read_cache(const ProbeKey& k, std::int64_t end) {
        const auto [source, ratio] = kv_source(stack_, k.layer);
        if (source < 0) {
            throw std::logic_error("driver: layer " + std::to_string(k.layer) + " has no KV source for " + k.point);
        }
        const std::int64_t n = end / ratio;
        Probe p;
        p.positions.resize(static_cast<std::size_t>(n));
        for (std::int64_t j = 0; j < n; ++j) {
            p.positions[static_cast<std::size_t>(j)] = j;
        }
        std::vector<float> v = testing::read_state(stack_, cache_state(k.point), k.layer, 0, n);
        p.values = {{n, n == 0 ? 0 : static_cast<std::int64_t>(v.size()) / n}, std::move(v)};
        return p;
    }

    LayerStack& stack_;
    const Golden& golden_;
    int step_rows_ = 0;
    EagerMode mode_;
};

// Every row of the u32 buffer `name` of both shapes := 0 .. width - 1, the indexer's open-time picks and candidates.
void fill_iota(LayerStack& stack, int chunk_tokens, const std::string& name) {
    for (const int R : std::set<int>{32, chunk_tokens}) {
        ttnn::Tensor& t = testing::buffers(stack, R).get(name);
        const std::size_t width = t.logical_shape()[-1];
        std::vector<std::uint32_t> v(t.logical_shape().volume());
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<std::uint32_t>(i % width);
        }
        ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), t.tensor_spec()), t);
        tt::tt_metal::distributed::Finish(t.device()->mesh_command_queue(0));
    }
}

// The optional attn.topk override at `layer` for the step, where the layer compresses and the set holds it.
void override_topk(const LayerStack& stack, EagerMode& m, const Golden& g, int layer, const Step& step) {
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    if (testing::layer_table(stack)[layer].compress_ratio == 0 || !g.holds(layer, "attn.topk", step.start_pos, rows)) {
        return;
    }
    m.override("attn.topk", layer, to_override(g.attn_topk(layer, step.start_pos, rows)).data, false);
}

}  // namespace

Eager::Eager(LayerStack& stack, EagerMode& mode) : stack_(stack) { testing::set_eager(stack, &mode); }

Eager::~Eager() { testing::set_eager(stack_, nullptr); }

std::vector<Step> to_steps(const Golden& golden, const Schedule& schedule, int chunk_tokens) {
    const std::span<const std::int32_t> tokens(golden.tokens());
    std::vector<Step> out;
    for (const PlannedStep& p : schedule.steps(chunk_tokens)) {
        if (p.start + p.rows > static_cast<std::int64_t>(tokens.size())) {
            throw std::out_of_range(
                "to_steps: positions up to " + std::to_string(p.start + p.rows) + " in the set " + golden.set() +
                " of " + std::to_string(tokens.size()));
        }
        const Mode mode = mode_of(p.shape);
        const Logits logits = mode == Mode::Score                             ? Logits::All
                              : p.start + p.rows - 1 >= golden.n_tokens() - 1 ? Logits::Last
                                                                              : Logits::None;
        out.push_back(Step{
            .mode = mode,
            .tokens = tokens.subspan(static_cast<std::size_t>(p.start), static_cast<std::size_t>(p.rows)),
            .start_pos = p.start,
            .logits = logits});
    }
    return out;
}

HostTensor<std::int32_t> to_override(const AttnTopk& topk) {
    const std::int64_t rows = topk.window.rows();
    HostTensor<std::int32_t> out{{rows, kOverrideWidth}, std::vector<std::int32_t>(rows * kOverrideWidth, -1)};
    place(out, topk.window, 0, kWindowWidth);
    place(out, topk.compressed, kWindowWidth, kCompressedWidth);
    return out;
}

PerLayer::PerLayer(LayerStack& stack, RefMoeHook& moe, RefEngramHook& engram, const Golden& golden, int layer) :
    stack_(stack), moe_(moe), engram_(engram), golden_(golden), layer_(layer) {}

void PerLayer::force_topk(bool on) { force_topk_ = on; }

void PerLayer::also_override(std::string point) { also_.push_back(std::move(point)); }

void PerLayer::before_step(std::function<void(const Step&)> f) { before_step_ = std::move(f); }

void PerLayer::run(const Schedule& schedule, std::span<const ProbeKey> keys, const ProbeSink& sink) {
    const ttiom::dense::LayerInfo& info = testing::layer_table(stack_)[layer_];
    if (!force_topk_ && info.compress_ratio != 0 && !info.computes_topk) {
        throw std::logic_error(
            "PerLayer: layer " + std::to_string(layer_) +
            " reuses its index source's top-512, which does not run here: force the golden attn.topk");
    }
    // What L reads from a writer that does not run here starts as at open, not as another run left it: a reusing
    // layer's top-512 (forced over, but stale sentinels would pass as window rows), an applies layer's candidates.
    if (info.compress_ratio != 0 && !info.computes_topk) {
        fill_iota(stack_, moe_.chunk_tokens(), "attn.topk512." + std::to_string(info.kv_group));
    }
    if (info.candidates == ttiom::dense::Candidates::applies) {
        fill_iota(stack_, moe_.chunk_tokens(), "attn.candidates");
    }
    Runner runner(stack_, moe_, engram_, golden_);
    EagerMode& m = runner.mode();
    const auto [source, ratio] = kv_source(stack_, layer_);
    const bool engram_layer = is_engram_layer(layer_);
    // Only block L and the probed routed.out read what the MoE hook injects: the other layers' stages are skipped,
    // and L's `in` is golden (plan.md Decision 15). Deriving and writing the rest cost ~1.9 s per 2,000-row chunk
    // step on c1. The Engram hook injects at both its layers: its add runs there whichever layers' stages run.
    std::set<int> injected{layer_};
    for (const ProbeKey& k : keys) {
        if (k.point == "routed.out") {
            injected.insert(k.layer);
        }
    }
    const InjectOnly inject(moe_, injected);
    std::int64_t written = 0;  // L != S: S's rows [0, written) hold golden values in this run
    const auto before = [&](const Step& step) {
        const auto rows = static_cast<std::int64_t>(step.tokens.size());
        const std::int64_t first = step.start_pos;
        m.only_layer(layer_);
        m.override(
            engram_layer ? "engram.in" : "in",
            layer_,
            golden_.rows(layer_, engram_layer ? "engram.in" : "in", first, rows).data);
        if (golden_.holds(layer_, "attn.pre_mix", first, rows)) {
            m.override("attn.pre_mix", layer_, golden_.rows(layer_, "attn.pre_mix", first, rows).data, false);
        }
        if (force_topk_) {
            override_topk(stack_, m, golden_, layer_, step);
        }
        for (const std::string& point : also_) {
            m.override(point, layer_, golden_.rows(layer_, point, first, rows).data);
        }
        if (source >= 0 && source != layer_) {
            const std::int64_t n = (first + rows) / ratio;
            write_compressed(stack_, golden_, source, written, n - written);
            written = std::max(written, n);
        }
        if (before_step_) {
            before_step_(step);
        }
    };
    const auto after = [&](const Step& step) {
        const auto rows = static_cast<std::int64_t>(step.tokens.size());
        const std::int64_t last = golden_.n_tokens() - 1;
        if (source == layer_ && step.start_pos <= last && last < step.start_pos + rows) {
            write_compressed(stack_, golden_, source, 0, golden_.n_tokens() / ratio);
        }
    };
    runner.run(schedule, keys, sink, before, after);
}

Forced::Forced(LayerStack& stack, RefMoeHook& moe, RefEngramHook& engram, const Golden& golden, int step_rows) :
    stack_(stack), moe_(moe), engram_(engram), golden_(golden), step_rows_(step_rows) {}

void Forced::run(
    const Schedule& schedule, std::span<const ProbeKey> keys, const ProbeSink& sink, const LogitsSink& on_logits) {
    Runner runner(stack_, moe_, engram_, golden_, step_rows_);
    EagerMode& m = runner.mode();
    const auto before = [&](const Step& step) {
        for (int layer = 2; layer < kLayers; ++layer) {
            override_topk(stack_, m, golden_, layer, step);
        }
    };
    std::vector<std::int64_t> positions;
    const auto after = [&](const Step& step) {
        if (step.logits == Logits::None) {
            return;
        }
        const auto rows = static_cast<std::int64_t>(step.tokens.size());
        positions.clear();
        for (std::int64_t r = step.logits == Logits::All ? 0 : rows - 1; r < rows; ++r) {
            positions.push_back(step.start_pos + r);
        }
        on_logits(positions, stack_.logits());
    };
    runner.run(schedule, keys, sink, before, after);
}

ProbeSink appender(ProbeMap& out) {
    return [&out](const ProbeKey& k, const Probe& p) {
        Probe& acc = out[{k.layer, k.point}];
        acc.positions.insert(acc.positions.end(), p.positions.begin(), p.positions.end());
        const auto append = [](auto& into, const auto& from) {
            if (from.data.empty()) {
                return;
            }
            if (into.shape.empty()) {
                into.shape = {0, from.row_size()};
            }
            into.shape[0] += from.rows();
            into.data.insert(into.data.end(), from.data.begin(), from.data.end());
        };
        append(acc.values, p.values);
        append(acc.indices, p.indices);
    };
}

ProbeMap collect(PerLayer& driver, const Schedule& schedule, std::span<const ProbeKey> keys) {
    ProbeMap out;
    driver.run(schedule, keys, appender(out));
    return out;
}

ProbeMap collect(Forced& driver, const Schedule& schedule, std::span<const ProbeKey> keys) {
    ProbeMap out;
    driver.run(schedule, keys, appender(out), [](std::span<const std::int64_t>, std::span<const float>) {});
    return out;
}

}  // namespace ttiom::test::dense
