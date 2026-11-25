// SPDX-License-Identifier: Apache-2.0

// SWEEP-DENSE: a Prefill Sweep (docs/architecture.md § 3.2, § 4.4) against the W chunk steps of the same R it
// replaces, bit for bit, on the device with the fake hooks of sweep_hooks.hpp, whose values depend on each row's
// data: the last row's logits and greedy token, every KvState tensor (compressor state included), the last chunk's
// streams and the x rows the MoE hook saw. Stacks: dense_blocks' layers (real layers for the binding, identity
// layers for the carry copies), the same under a point sink that skips layers, and identity_stages. R = 128,
// sweep_tokens 512 (W_max = 4), context 4,096. Also the store's bytes and § 1.5's phase order. Exits 77 while
// $TTIOM_MODEL_DIR holds no manifest.json. The 4-Session chunk-ring case is opt-in (test suite sweep-sessions).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/buffers.hpp"
#include "dense/eager_mode.hpp"
#include "dense/embedding.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/points.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "fixture.hpp"
#include "sweep_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::ModelDir;
using ttiom::dense::Config;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::device;
using ttiom::test::dense::SweepCall;
using ttiom::test::dense::SweepEngramHook;
using ttiom::test::dense::SweepMoeHook;
namespace testing = ttiom::dense::testing;

namespace {

constexpr int kR = 128;
constexpr int kSweep = 512;
constexpr std::size_t kRowBytes = 115'712;  // § 4.4's store table without MOE's Hot sum and DEVEXP's tables

const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

// One embedding table for every open of the binary.
std::shared_ptr<const ttiom::dense::EmbeddingTable> embedding() {
    static const auto table =
        std::make_shared<const ttiom::dense::EmbeddingTable>(model_dir().device_pack(), model_dir().embedding());
    return table;
}

struct Open {
    SweepMoeHook moe;
    SweepEngramHook engram;
    std::unique_ptr<LayerStack> stack;
};

std::unique_ptr<Open> open_stack(int sessions, testing::OpenOptions options) {
    (void)model_dir();
    auto o = std::make_unique<Open>();
    o->engram.log = &o->moe.calls;
    options.embedding = embedding();
    o->stack = testing::open(
        device(),
        model_dir(),
        Config{.context_length = 4'096, .chunk_tokens = kR, .sessions = sessions, .sweep_tokens = kSweep},
        o->moe,
        &o->engram,
        options);
    return o;
}

// dense_blocks' layers (0-3, 20, 21, 24; the rest identity), opened once on first use; the identity_stages case
// replaces it.
std::unique_ptr<Open>& blocks_slot() {
    static std::unique_ptr<Open>* slot = [] {
        auto* p = new std::unique_ptr<Open>;
        ttiom::test::dense::before_device_close([p] { p->reset(); });
        return p;
    }();
    return *slot;
}
Open& blocks() {
    std::unique_ptr<Open>& o = blocks_slot();
    if (!o) {
        o = open_stack(1, testing::OpenOptions{.weight_layers = ttiom::test::dense::kBlocksLayers});
    }
    return *o;
}

std::int32_t token(int s, std::int64_t p) {
    return static_cast<std::int32_t>(((std::int64_t{s} * 7'919) + (p * 37)) % 50'000) + 3;
}

// One run() of `rows` rows of Session s from `first`, its spans owned; per-row fields when per_row.
struct Part {
    int s = 0;
    std::int64_t first = 0;
    int rows = 0;
    Mode mode = Mode::Prefill;
};
struct OwnedStep {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<Mode> modes;
    Mode mode;
    std::int64_t first;
    Logits logits;

    OwnedStep(const Part& p, bool per_row, Logits logits_) : mode(p.mode), first(p.first), logits(logits_) {
        for (int i = 0; i < p.rows; ++i) {
            tokens.push_back(token(p.s, p.first + i));
            if (per_row) {
                sessions.push_back(p.s);
                positions.push_back(p.first + i);
                modes.push_back(p.mode);
            }
        }
    }
    Step step() const {
        return Step{
            .mode = mode,
            .tokens = tokens,
            .start_pos = first,
            .logits = logits,
            .sessions = sessions,
            .positions = positions,
            .modes = modes};
    }
};

// A part as the chunk steps of R rows that a sweep replaces: Logits::Last on the last one only.
std::vector<Part> as_chunks(const Part& p) {
    std::vector<Part> out;
    for (int f = 0; f < p.rows; f += kR) {
        out.push_back({p.s, p.first + f, std::min(kR, p.rows - f), p.mode});
    }
    return out;
}

struct Result {
    std::vector<std::vector<float>> logits;  // after each part
    std::int32_t token = -1;                 // greedy, after the last part
    std::vector<std::vector<std::byte>> kv;  // every KvState tensor, raw
    std::vector<std::string> kv_names;
    std::vector<std::size_t> kv_row_bytes;
    std::vector<std::byte> streams;             // the chunk shape's streams after the last part
    std::vector<std::vector<SweepCall>> calls;  // per part
    std::map<std::tuple<int, int, std::int64_t>, std::uint64_t> x_hashes;
    std::vector<std::size_t> allocated;  // DRAM and L1 before and after each part after the first
};

std::vector<std::byte> raw(const ttnn::Tensor& t) {
    std::vector<std::byte> bytes(t.tensor_spec().compute_packed_buffer_size_bytes());
    ttnn::copy_to_host(t.device()->mesh_command_queue(0), t, bytes.data());
    return bytes;
}

template <typename F>
void each_kv(ttiom::dense::KvState& kv, F&& f) {
    for (ttnn::Tensor& t : kv.kv_group) {
        f("kv_group", t);
    }
    for (auto* m : {&kv.index_keys, &kv.index_key_tiles, &kv.compressor_state}) {
        for (auto& [layer, t] : *m) {
            f("layer " + std::to_string(layer), t);
        }
    }
}

// Zeros in every KV tensor, then every Session reset (compressor state, positions): no run sees another's rows.
void clear(LayerStack& stack, int sessions) {
    ttiom::dense::KvState& kv = testing::kv_state(stack);
    auto& queue = device().mesh_command_queue(0);
    std::vector<std::vector<std::byte>> zeros;
    each_kv(kv, [&](const std::string&, ttnn::Tensor& t) {
        zeros.emplace_back(t.tensor_spec().compute_packed_buffer_size_bytes(), std::byte{0});
        ttnn::copy_to_device(queue, zeros.back().data(), t, tt::tt_metal::BufferRegion(0, zeros.back().size()));
    });
    tt::tt_metal::distributed::Finish(queue);
    for (int s = 0; s < sessions; ++s) {
        stack.reset(s);
    }
}

std::size_t allocated(tt::tt_metal::BufferType type) {
    return device().allocator()->get_statistics(type).total_allocated_bytes;
}

// The parts in order, each one run() (sweep) or as its chunk steps (!sweep).
Result run(Open& o, std::span<const Part> parts, bool sweep, int sessions) {
    LayerStack& stack = *o.stack;
    clear(stack, sessions);
    o.moe.x_hashes.clear();
    Result r;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        o.moe.calls.clear();
        const std::vector<Part> steps = sweep ? std::vector<Part>{parts[i]} : as_chunks(parts[i]);
        if (sweep && i > 0) {
            tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
            r.allocated.push_back(allocated(tt::tt_metal::BufferType::DRAM));
            r.allocated.push_back(allocated(tt::tt_metal::BufferType::L1));
        }
        for (std::size_t j = 0; j < steps.size(); ++j) {
            const OwnedStep step(steps[j], sessions > 1, j + 1 == steps.size() ? Logits::Last : Logits::None);
            stack.run(step.step());
        }
        const std::span<const float> logits = stack.logits();
        r.logits.emplace_back(logits.begin(), logits.end());
        if (sweep && i > 0) {
            r.allocated.push_back(allocated(tt::tt_metal::BufferType::DRAM));
            r.allocated.push_back(allocated(tt::tt_metal::BufferType::L1));
        }
        r.calls.push_back(o.moe.calls);
    }
    r.token = stack.sample(ttiom::dense::Sampling{.temperature = 0.0f});
    each_kv(testing::kv_state(stack), [&](const std::string& name, ttnn::Tensor& t) {
        r.kv.push_back(raw(t));
        r.kv_names.push_back(name);
        r.kv_row_bytes.push_back(r.kv.back().size() / t.padded_shape()[-2]);
    });
    r.streams = raw(testing::buffers(stack, kR).streams);
    r.x_hashes = o.moe.x_hashes;
    return r;
}

// The first rows (by row_bytes) where a and b differ, up to 8, for the failure message.
std::string first_rows_differing(const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t row) {
    std::string out;
    int found = 0;
    for (std::size_t r = 0; row > 0 && (r + 1) * row <= std::min(a.size(), b.size()) && found < 8; ++r) {
        if (!std::equal(
                a.begin() + static_cast<std::ptrdiff_t>(r * row),
                a.begin() + static_cast<std::ptrdiff_t>((r + 1) * row),
                b.begin() + static_cast<std::ptrdiff_t>(r * row))) {
            out += std::to_string(r) + " ";
            ++found;
        }
    }
    return out;
}

struct Compare {
    bool streams = true;
    bool x_hashes = true;
    // Per kv_group tensor, the rows left out: a Session's 160-ring slots outside its last 128 positions, which no
    // step reads. W chunk steps copy each chunk's window out into them, a sweep only the last one (§ 8.2.1).
    std::vector<std::set<std::size_t>> dead_rows{};
};

// Session s's dead 160-ring rows after its last position e - 1, per KV Group: in each of its layers' rings.
std::vector<std::set<std::size_t>> dead_ring_rows(const LayerStack& stack, int s, std::int64_t e) {
    const ttiom::dense::LayerTable& table = testing::layer_table(stack);
    std::vector<std::set<std::size_t>> out;
    for (const ttiom::dense::KvGroup& g : table.groups()) {
        std::set<std::size_t> rows;
        for (const int layer : g.layers) {
            const std::int64_t offset = table[layer].ring_base + table.session_ring_offset(s);
            std::set<std::int64_t> live;
            for (std::int64_t q = std::max<std::int64_t>(0, e - 128); q < e; ++q) {
                live.insert(q % ttiom::dense::kSessionRing);
            }
            for (std::int64_t slot = 0; slot < ttiom::dense::kSessionRing; ++slot) {
                if (!live.contains(slot)) {
                    rows.insert(static_cast<std::size_t>(offset + slot));
                }
            }
        }
        out.push_back(std::move(rows));
    }
    return out;
}

// a's bytes with the rows in `dead` zeroed.
std::vector<std::byte> masked(std::vector<std::byte> a, std::size_t row, const std::set<std::size_t>& dead) {
    for (const std::size_t r : dead) {
        if ((r + 1) * row <= a.size()) {
            std::fill_n(a.begin() + static_cast<std::ptrdiff_t>(r * row), row, std::byte{0});
        }
    }
    return a;
}

void compare(const Result& sweep, const Result& chunks, const Compare& what) {
    REQUIRE(sweep.logits.size() == chunks.logits.size());
    for (std::size_t i = 0; i < sweep.logits.size(); ++i) {
        CAPTURE(i);
        CHECK(sweep.logits[i].size() == chunks.logits[i].size());
        CHECK(sweep.logits[i] == chunks.logits[i]);
    }
    CHECK(sweep.token == chunks.token);
    REQUIRE(sweep.kv.size() == chunks.kv.size());
    for (std::size_t i = 0; i < sweep.kv.size(); ++i) {
        CAPTURE(i);
        CAPTURE(sweep.kv_names[i]);
        const bool group = sweep.kv_names[i] == "kv_group";
        const std::set<std::size_t> none;
        const std::set<std::size_t>& dead = group && i < what.dead_rows.size() ? what.dead_rows[i] : none;
        const std::vector<std::byte> a = masked(sweep.kv[i], sweep.kv_row_bytes[i], dead);
        const std::vector<std::byte> b = masked(chunks.kv[i], chunks.kv_row_bytes[i], dead);
        CAPTURE(first_rows_differing(a, b, sweep.kv_row_bytes[i]));
        CHECK(a == b);
    }
    if (what.streams) {
        CHECK(sweep.streams == chunks.streams);
    }
    if (what.x_hashes) {
        CHECK(sweep.x_hashes.size() == chunks.x_hashes.size());
        CHECK(sweep.x_hashes == chunks.x_hashes);
    }
}

void check_calls(const std::vector<SweepCall>& got, int rows) {
    const std::string diff =
        ttiom::test::dense::first_call_difference(got, ttiom::test::dense::expected_sweep_calls(rows, kR));
    CHECK_MESSAGE(diff.empty(), diff);
}

class SkipSink : public ttiom::dense::PointSink {
public:
    explicit SkipSink(std::set<int> skip) : skip_(std::move(skip)) {}
    void step_begin(const Step&) override {}
    bool runs_layer(int layer) const override { return !skip_.contains(layer); }
    void at_point(std::string_view, int, ttnn::Tensor&, int, const ttiom::dense::PointMap*) override {}
    void step_end() override {}

private:
    std::set<int> skip_;
};

}  // namespace

TEST_CASE("SWEEP: open allocates W_max - 1 chunk sets of 115,712 B a row") {
    Open& o = blocks();
    CHECK(o.moe.sweep_tokens == kSweep);
    ttiom::dense::Buffers& b = testing::buffers(*o.stack, kR);
    REQUIRE(b.chunk_sets() == kSweep / kR);
    std::size_t bytes = 0;
    std::unordered_set<std::uint64_t> seen;
    for (int c = 1; c < b.chunk_sets(); ++c) {
        for (const ttnn::Tensor& t : b.chunk_set(c)) {
            if (seen.insert(t.buffer()->address()).second) {
                bytes += t.tensor_spec().compute_packed_buffer_size_bytes();
            }
        }
    }
    const std::size_t want = std::size_t{kSweep / kR - 1} * kRowBytes * kR;  // 44,433,408
    CHECK(bytes == want);
    const std::size_t store = testing::memory_report(*o.stack).sweep_store;
    std::clog << "SWEEP: store " << store << " B, its tensors " << bytes << " B\n";
    CHECK(store >= want);
    CHECK(store <= want + (seen.size() * 8 * 1'024));  // bank rounding, per tensor
    // The 32-row shape has no chunk sets.
    CHECK(testing::buffers(*o.stack, 32).chunk_sets() == 1);
}

TEST_CASE("SWEEP: a W = 4 sweep equals 4 chunk steps") {
    Open& o = blocks();
    // From 0, then from there: 3 × 128 + 45 rows each.
    const std::vector<Part> parts{{0, 0, 3 * kR + 45}, {0, 3 * kR + 45, 3 * kR + 45}};
    const Result sweep = run(o, parts, true, 1);
    const Result chunks = run(o, parts, false, 1);
    compare(sweep, chunks, {});
    for (std::size_t i = 0; i < parts.size(); ++i) {
        CAPTURE(i);
        check_calls(sweep.calls[i], parts[i].rows);
    }
    // The reference's chunk steps call the phases as today.
    const std::vector<Part> cut = as_chunks(parts[0]);
    REQUIRE(chunks.calls[0].size() == cut.size() * ttiom::test::dense::expected_sweep_calls(kR, kR).size());
    std::size_t at = 0;
    for (const Part& p : cut) {
        const auto want = ttiom::test::dense::expected_sweep_calls(p.rows, kR);
        const std::vector<SweepCall> got(
            chunks.calls[0].begin() + static_cast<std::ptrdiff_t>(at),
            chunks.calls[0].begin() + static_cast<std::ptrdiff_t>(at + want.size()));
        const std::string diff = ttiom::test::dense::first_call_difference(got, want);
        CHECK_MESSAGE(diff.empty(), diff);
        at += want.size();
    }
    // No allocation inside the second sweep.
    REQUIRE(sweep.allocated.size() == 4);
    CHECK(sweep.allocated[0] == sweep.allocated[2]);
    CHECK(sweep.allocated[1] == sweep.allocated[3]);
    CHECK(sweep.x_hashes.size() == std::size_t{40} * 2 * (3 * kR + 45));
}

// docs/architecture.md § 4.4 Carry layers and § 10.7 Accuracy: at a layer the sink skips, the router's pick reads
// the last chunk's staging, so that layer's x rows and MOE records are not the chunk path's; logits, KV and
// compressor state are.
TEST_CASE("SWEEP: under a point sink that skips layers 1, 3 and 21") {
    Open& o = blocks();
    SkipSink sink({1, 3, 21});
    testing::set_point_sink(*o.stack, &sink);
    const std::vector<Part> parts{{0, 0, 2 * kR + 45}};
    const Result sweep = run(o, parts, true, 1);
    const Result chunks = run(o, parts, false, 1);
    testing::set_point_sink(*o.stack, nullptr);
    compare(sweep, chunks, {.streams = false, .x_hashes = false});
}

// LAYER-MAJOR-SWEEP: the eager mode in a sweep, as the golden drivers use it. A probe holds the step's rows, each
// chunk's first read in chunk order, bit for bit the chunk steps' probes; an override of the step's rows gives each
// chunk its own rows, so one at chunk 1's rows reaches only them through a row-local stage.
TEST_CASE("SWEEP: eager probes and overrides per chunk") {
    Open& o = blocks();
    const Part part{0, 0, 2 * kR + 45};
    const std::vector<std::pair<std::string, int>> points{
        {"embed", -1}, {"attn.x", 0}, {"routed.out", 2}, {"ffn.out", 2}, {"out", 2}, {"out", 21}};
    ttiom::dense::EagerMode mode;
    testing::set_eager(*o.stack, &mode);
    // Each point's rows over the steps of `steps`, after `before` sets the overrides of each.
    const auto probe = [&](const std::vector<Part>& steps, const std::function<void(int rows)>& before) {
        clear(*o.stack, 1);
        mode.clear();
        for (const auto& [name, layer] : points) {
            mode.probe(name, layer);
        }
        std::map<std::pair<std::string, int>, std::vector<float>> got;
        for (std::size_t j = 0; j < steps.size(); ++j) {
            const OwnedStep step(steps[j], false, j + 1 == steps.size() ? Logits::Last : Logits::None);
            before(steps[j].rows);
            o.stack->run(step.step());
            for (const auto& key : points) {
                const std::span<const float> v = mode.probed(key.first, key.second);
                got[key].insert(got[key].end(), v.begin(), v.end());
            }
        }
        return got;
    };
    const auto none = [](int) {};
    const auto chunks = probe(as_chunks(part), none);
    const auto sweep = probe({part}, none);
    for (const auto& key : points) {
        CAPTURE(key.first);
        CAPTURE(key.second);
        CHECK(sweep.at(key).size() == chunks.at(key).size());
        CHECK(sweep.at(key) == chunks.at(key));
    }
    // ffn.out at layer 2 overridden with its own values but 0 in chunk 1's rows; `out` is ffn_hc_post's, row by row.
    const std::pair<std::string, int> ffn_out{"ffn.out", 2}, out{"out", 2};
    const std::size_t width = chunks.at(ffn_out).size() / static_cast<std::size_t>(part.rows);
    std::vector<float> values = chunks.at(ffn_out);
    std::fill_n(values.begin() + static_cast<std::ptrdiff_t>(kR * width), kR * width, 0.0f);
    const auto overridden = probe({part}, [&](int) { mode.override("ffn.out", 2, values); });
    testing::set_eager(*o.stack, nullptr);
    CHECK(overridden.at(ffn_out) == chunks.at(ffn_out));  // the probe reads before the override writes
    const std::size_t out_width = chunks.at(out).size() / static_cast<std::size_t>(part.rows);
    const auto rows_of = [&](const std::vector<float>& v, int c) {
        const std::size_t first = static_cast<std::size_t>(c) * kR * out_width;
        const std::size_t count = static_cast<std::size_t>(std::min(kR, part.rows - (c * kR))) * out_width;
        return std::vector<float>(
            v.begin() + static_cast<std::ptrdiff_t>(first), v.begin() + static_cast<std::ptrdiff_t>(first + count));
    };
    CHECK(rows_of(overridden.at(out), 0) == rows_of(chunks.at(out), 0));
    CHECK(rows_of(overridden.at(out), 1) != rows_of(chunks.at(out), 1));
    CHECK(rows_of(overridden.at(out), 2) == rows_of(chunks.at(out), 2));
}

// The last case: it replaces the stack. No weights: every layer is a carry layer, and x (stream 0) carries the
// Engram deltas.
TEST_CASE("SWEEP: identity_stages") {
    blocks_slot().reset();
    std::unique_ptr<Open> o = open_stack(
        1, testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false, .identity_stages = true});
    const std::vector<Part> parts{{0, 0, 3 * kR + 45}};
    const Result sweep = run(*o, parts, true, 1);
    const Result chunks = run(*o, parts, false, 1);
    compare(sweep, chunks, {});
    check_calls(sweep.calls[0], parts[0].rows);
    o.reset();
}

// Opt-in (dense_sweep_sessions): the chunk ring at 4 Sessions moves Session 2's window KV in once and out once.
TEST_SUITE("sweep-sessions") {
    TEST_CASE("SWEEP: at 4 Sessions, a sweep on the chunk ring equals its chunk steps") {
        constexpr int kSessions = 4;
        std::unique_ptr<Open> o =
            open_stack(kSessions, testing::OpenOptions{.weight_layers = ttiom::test::dense::kBlocksLayers});
        // Session 2's decode step after the sweep reads its window: the 160-ring rows left out below are not in it.
        const std::vector<Part> parts{
            {2, 0, 50}, {0, 0, 1, Mode::Decode}, {2, 50, 3 * kR + 45}, {2, 50 + (3 * kR) + 45, 1, Mode::Decode}};
        const Result sweep = run(*o, parts, true, kSessions);
        const Result chunks = run(*o, parts, false, kSessions);
        const auto dead = dead_ring_rows(*o->stack, 2, 50 + (3 * kR) + 45 + 1);
        compare(sweep, chunks, {.dead_rows = dead});
        o.reset();
    }
}
