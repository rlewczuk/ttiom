// SPDX-License-Identifier: Apache-2.0

#include "ttiom/dense/layer_stack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tracy/Tracy.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/buffers.hpp"
#include "dense/embedding.hpp"
#include "dense/kv_io.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/memory_report.hpp"
#include "dense/model_args.hpp"
#include "dense/points.hpp"
#include "dense/ring_copy.hpp"
#include "dense/sampling.hpp"
#include "dense/stages/attention/compressor.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/stages/identity.hpp"
#include "dense/stages/layer_stages.hpp"
#include "dense/stages/stage.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "dense/weights.hpp"

namespace ttiom::dense {

void MoeHook::cold_sum(const MoeInput& in) {
    throw std::logic_error(
        "MoeHook::cold_sum: this hook runs no Prefill Sweep (layer " + std::to_string(in.layer) + ", chunk " +
        std::to_string(in.chunk) + " of " + std::to_string(in.chunks) + ")");
}

void EngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    if (first_row != 0 || static_cast<std::size_t>(rows) != step.tokens.size()) {
        throw std::logic_error(
            "EngramHook::upload: this hook uploads whole Steps only, not rows " + std::to_string(first_row) + " .. " +
            std::to_string(first_row + rows - 1) + " of " + std::to_string(step.tokens.size()));
    }
    upload(step, layer);
}

namespace {

constexpr std::int64_t kMaxContext = 131'072;

StageSet real_stages(StageEnv& env) {
    return {
        .ffn_add = make_ffn_add(env),
        .ffn_hc_post = make_ffn_hc_post(env),
        .hc_attn = make_hc_attn(env),
        .attention = make_attention(env),
        .hc_ffn = make_hc_ffn(env),
        .router = make_router(env),
        .shared_expert = make_shared_expert(env),
        .head = make_head(env)};
}

StageSet identity_stages(StageEnv& env) {
    return {
        .ffn_add = make_identity_ffn_add(env),
        .ffn_hc_post = make_identity_ffn_hc_post(env),
        .hc_attn = make_identity_hc_attn(env),
        .attention = make_identity_attention(env),
        .hc_ffn = make_identity_hc_ffn(env),
        .router = make_identity_router(env),
        .shared_expert = make_identity_shared_expert(env),
        .head = make_identity_head(env)};
}

}  // namespace

namespace detail {

// One shape's buffers, tables, stages (both the real and the identity ones) and host staging; the StageEnv refers
// into it, so it never moves.
struct Shape {
    Shape(
        ttnn::MeshDevice& device,
        const ModelArgs& args,
        const Weights& weights,
        const LayerTable& layers,
        KvState& kv,
        const StageChoice& choice,
        std::map<std::string, ttnn::Tensor, std::less<>>& shared,
        int R,
        int alternates_per_row) :
        R(R),
        buffers(device, R, args.dim, kv),
        tables(device, R, layers.sessions()),
        env{.device = device,
            .args = args,
            .weights = weights,
            .layers = layers,
            .buffers = buffers,
            .tables = tables,
            .kv = KvWrite{.layers = layers, .state = kv, .tables = tables},
            .R = R,
            .real = choice,
            .shared = shared},
        stages(real_stages(env), identity_stages(env), choice),
        row_bytes(static_cast<std::size_t>(args.dim) * 2),
        staging_width(static_cast<std::size_t>(dense::staging_width(args.dim))),
        e0_host(R * row_bytes),
        zero_host(R * row_bytes),
        staging_host(R * staging_width),
        x_host(static_cast<std::size_t>(R) * args.dim),
        picks(static_cast<std::size_t>(R) * args.n_activated_experts),
        weights(picks.size()),
        alternates(static_cast<std::size_t>(R) * static_cast<std::size_t>(alternates_per_row)),
        alternate_weights(alternates.size()) {}
    Shape(const Shape&) = delete;
    Shape& operator=(const Shape&) = delete;

    int R;
    Buffers buffers;
    StepTables tables;
    StageEnv env;
    LayerStages stages;

    // Host buffers that non-blocking writes read: rewritten only after the next step's blocking readbacks.
    std::size_t row_bytes, staging_width;
    HostStepTables host_tables;
    std::vector<std::byte> e0_host, zero_host;
    int e0_rows = 0;  // valid rows of the shape's last step
    std::vector<float> staging_host;
    std::vector<bfloat16> x_host;
    bool x_host_ready = false;
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
    std::vector<std::int32_t> alternates;  // rows × Config::alternates
    std::vector<float> alternate_weights;
    // A Prefill Sweep's per-chunk host tables (docs/architecture.md § 3.2): their non-blocking writes read them, so
    // they live until the next sweep rewrites them, after its blocking readbacks.
    std::vector<HostStepTables> sweep_tables;
};

struct Runtime {
    Runtime(
        ttnn::MeshDevice& device,
        const ModelDir& model_dir,
        const Config& config,
        MoeHook& moe,
        EngramHook* engram,
        const testing::OpenOptions& options);

    ttnn::MeshDevice& device;
    const ModelDir& model_dir;
    Config config;
    MoeHook& moe;
    EngramHook* engram;
    ModelArgs args;
    LayerTable layers;
    std::shared_ptr<const EmbeddingTable> embedding;
    std::shared_ptr<const Weights> weights;                   // testing::OpenOptions::weights, or this open's own
    StageChoice choice;                                       // StageEnv::real of every shape
    KvState kv;                                               // every Session's
    std::map<std::string, ttnn::Tensor, std::less<>> shared;  // StageEnv::shared; before shapes, so it outlives them
    std::vector<std::unique_ptr<Shape>> shapes;
    std::optional<Context> context;
    MemoryReport report;
    PointSink* sink = nullptr;
    std::vector<std::int64_t> positions;  // per Session
    // Per Session: write_rows since its last restore or reset, so its TILE copy of the index keys is stale.
    std::vector<bool> tile_stale;
    // The last chunk's or in-place restore's tables at sessions > 1, kept alive for their non-blocking writes.
    RingCopyTables ring_tables;
    // last_step's owned spans
    std::vector<std::int32_t> last_tokens, last_sessions;
    std::vector<std::int64_t> last_positions;
    std::vector<Mode> last_modes;
    std::vector<std::uint8_t> last_logit_rows;
    Step last_step{};
    Shape* last_shape = nullptr;
    int last_first_row = 0;     // the row of last_step where last_shape's tables start: a sweep's last chunk's
    bool last_skipped = false;  // the last step stopped after the skip source's segment A: no head ran
    int skip_source = -1;       // Config::layer_skip's S (skip_layout), else -1
    bool replay_on = true;
    // The Prefill Sweep's chunk whose tensor set is bound, of `chunks` (1 outside a sweep): the device phases' chunk
    // and the carry copies' switch.
    int chunk = 0, chunks = 1;
    Traces traces{device};  // last: its destructor releases the traces before any buffer goes

    Shape& shape(int R);
    bool runs(int layer) const { return sink == nullptr || sink->runs_layer(layer); }
    // A layer whose stages leave `streams` as it is, so `streams` carries a chunk's rows to the next layer
    // (docs/architecture.md § 4.4 Carry layers): an identity layer or one the point sink skips.
    bool carry(int layer) const { return !runs(layer) || !choice.layer(layer); }
    bool engram_layer(int layer) const {
        return engram != nullptr && std::find(args.engram_layer_ids.begin(), args.engram_layer_ids.end(), layer) !=
                                        args.engram_layer_ids.end();
    }

    void run(const Step&);
    // A Step of more than R rows (docs/architecture.md § 3.2 Prefill Sweep), after run's begins.
    void sweep(const Step&, Shape&, bool ring, int chunk_session);
    void run_segment(Shape&, SegmentId, bool replay);
    // The host routing of the `rows` staged rows into the shape's picks, weights and alternates.
    void route_rows(Shape&, int layer, int rows);
    // Layer `layer`'s MoeInput of `rows` rows from the shape's host buffers: with picks, weights, alternates and the
    // staged x rows when `picked`, else empty ones (a sweep's cold_sum); chunk, chunks and first_row as MoeInput's.
    MoeInput moe_input(
        const Step&, Shape&, int layer, int rows, bool picked = true, int chunk = 0, int chunks = 1, int first_row = 0);
    void reset(int s);
    void restore(int s, std::int64_t R, std::span<const std::byte> point, KvRingSel from);
    void write_e0(Shape&, std::span<const std::int32_t> tokens);
    void read_staging(Shape&, int rows);
    // Device work only, hook device phases included, so TRACE can wrap them in capture and replay.
    void segment_a(Shape&, int layer);
    void segment_b(Shape&, int layer);
    void segment_h(Shape&);
    void segment(Shape&, SegmentId);
    void write_ring_tables(std::int64_t p, int rows);
    void warm_kv_io();
    void capture();
    void ffn_post(Shape&, int layer);
};

struct Access {
    static Runtime& runtime(LayerStack& stack) { return *stack.runtime_; }
    static const Runtime& runtime(const LayerStack& stack) { return *stack.runtime_; }
    static std::unique_ptr<LayerStack> make(std::unique_ptr<Runtime> r) {
        return std::unique_ptr<LayerStack>(new LayerStack(std::move(r)));
    }
};

namespace {

// The allocator bytes `f` adds.
template <typename F>
std::size_t measure(ttnn::MeshDevice& device, F&& f) {
    const std::size_t before = allocated_bytes(device);
    f();
    return allocated_bytes(device) - before;
}

}  // namespace

Runtime::Runtime(
    ttnn::MeshDevice& device_,
    const ModelDir& model_dir_,
    const Config& config_,
    MoeHook& moe_,
    EngramHook* engram_,
    const testing::OpenOptions& options) :
    device(device_), model_dir(model_dir_), config(config_), moe(moe_), engram(engram_) {
    const DevicePack& pack = model_dir.device_pack();
    args = ModelArgs::parse(pack.metadata().get<std::string>("ttiom-pack.config.inference"));
    testing::check_open(config, args);
    if (config.layer_skip) {
        skip_source = skip_layout(args).source;  // the engine's T comes from the same function
    }
    layers = LayerTable::build(args, config.context_length, config.chunk_tokens, config.sessions);
    embedding =
        options.embedding ? options.embedding : std::make_shared<const EmbeddingTable>(pack, model_dir.embedding());

    report.weights = measure(device, [&] {
        weights = options.weights
                      ? options.weights
                      : std::make_shared<const Weights>(device, pack, options.weight_layers, options.top_weights);
    });
    choice = choose_stages(
        args.n_layers, [&w = *weights](int L) { return w.has_layer(L); }, weights->has_top(), options.identity_stages);
    positions.assign(static_cast<std::size_t>(config.sessions), 0);
    tile_stale.assign(static_cast<std::size_t>(config.sessions), false);
    std::size_t tile = 0;
    const std::size_t kv_all =
        measure(device, [&] { kv = allocate_kv_state(device, layers, ttnn::DataType::BFLOAT16, &tile); });
    report.kv = kv_all - tile;
    report.kv_tile = tile;
    report.kv_session = kv_session_bytes(layers);
    report.kv_shared = report.kv_all() - (static_cast<std::size_t>(config.sessions) * report.kv_session);
    report.activations = measure(device, [&] {
        for (int R : {kDecodeRows, config.chunk_tokens}) {
            if (shapes.empty() || shapes.back()->R != R) {
                shapes.push_back(
                    std::make_unique<Shape>(device, args, *weights, layers, kv, choice, shared, R, config.alternates));
            }
        }
    });
    // The Prefill Sweep's store (docs/architecture.md § 4.4): W_max − 1 more chunk sets, before the hooks' prepare so
    // that MOE's "auto" budget sees them.
    report.sweep_store = measure(device, [&] {
        shape(config.chunk_tokens).buffers.add_chunk_sets((sweep_rows(config) / config.chunk_tokens) - 1);
    });

    warm_kv_io();  // its transients are freed before the hooks' prepare sizes the Expert Cache

    context.emplace(Context{
        .device = device,
        .model_dir = model_dir,
        .decode_rows = kDecodeRows,
        .chunk_tokens = config.chunk_tokens,
        .upload =
            [&device = device, &pack](std::string_view name) {
                const PackTensor* t = pack.find(name);
                if (t == nullptr) {
                    throw std::out_of_range("upload: the Device Pack has no tensor " + std::string(name));
                }
                return upload_pack_tensor(device, pack, *t);
            },
        .upload_sharded =
            [&device = device, &pack](std::string_view name) {
                const PackTensor* t = pack.find(name);
                if (t == nullptr) {
                    throw std::out_of_range("upload_sharded: the Device Pack has no tensor " + std::string(name));
                }
                return upload_sharded(device, pack, *t);
            },
        .sweep_tokens = sweep_rows(config)});
    if (engram != nullptr) {
        report.hooks.emplace_back("engram", measure(device, [&] { engram->prepare(*context); }));
    }
    report.hooks.emplace_back("moe", measure(device, [&] { moe.prepare(*context); }));
    for (auto& s : shapes) {
        s->env.breakdown = config.breakdown;
    }
    report.trace_region = trace_region_bytes(device);
    report.free_dram = free_dram_bytes(device);
    report.print(std::clog);
    capture();
}

// docs/architecture.md § 6.3: first every other shape (the chunk) runs each segment once eagerly, hook device phases
// included, so its programs and their buffers exist before the first capture (§ 4.3 item 5); then the 32-row
// captures. Every row is padding, so no state is written, and embed_rows is still zero from its allocation.
void Runtime::capture() {
    for (auto& chunk : shapes) {
        if (chunk->R == kDecodeRows) {
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        chunk->env.rows = 0;
        chunk->env.points = nullptr;
        chunk->host_tables = compute_step_tables(layers, 0, 0, chunk->R);
        chunk->tables.write(chunk->host_tables);
        // At several Sessions the chunk path of Session 0 with 0 rows: the copies with every entry skip_row and the
        // TILE-copy view, whose shape every Session shares. The state slice's start is in its program hash, so the
        // other Sessions' slots compile here too: no Session compiles anything at its first chunk.
        const bool ring = config.sessions > 1;
        if (ring) {
            write_ring_tables(0, 0);
            chunk->env.kv.chunk_session = 0;
            copy_into_chunk_ring(layers, kv, 0);
        }
        for (const SegmentId id : segment_order()) {
            segment(*chunk, id);
        }
        if (ring) {
            copy_out_of_chunk_ring(layers, kv, 0);
            if (!kv.compressor_state.empty()) {
                for (int session = 1; session < config.sessions; ++session) {
                    attn::state_slot_rows(kv.compressor_state.begin()->second, state_slot(session));
                }
            }
        }
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
        std::clog << "dense warm-up: chunk R=" << chunk->R << " " << std::lround(ms.count()) << " ms\n";
    }
    Shape& s = shape(kDecodeRows);
    s.env.rows = 0;
    s.env.points = nullptr;
    s.host_tables = compute_step_tables(layers, 0, 0, kDecodeRows);
    s.tables.write(s.host_tables);
    traces.capture([&](SegmentId id) { segment(s, id); });
    // The rows argmax's compile, on the zero logits: sample enqueues it eagerly after a step.
    s.stages.head().warm();
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    for (int session = 0; session < config.sessions; ++session) {
        reset(session);
    }
    traces.stats().print_summary(std::clog);
}

// kv_io's programs compiled at open, so that the first restore pays none (006-CACHE/KV-ROUNDTRIP findings item 7):
// one 1-Block row read and its write-back, and a retile of Session 0's regions, at the Session's reset state. Direct
// kv_io calls, so no Session is marked stale.
void Runtime::warm_kv_io() {
    const auto start = std::chrono::steady_clock::now();
    const std::int64_t end = std::min<std::int64_t>(512, config.context_length / 2 * 2);
    std::vector<std::byte> rows(kv_io::rows_bytes(layers, 0, end));
    kv_io::read_rows(layers, kv, 0, 0, end, rows);
    kv_io::write_rows(layers, kv, 0, 0, end, rows);
    kv_io::retile_region(layers, kv, 0);
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - start;
    std::clog << "dense warm-up: kv_io " << std::lround(ms.count()) << " ms\n";
}

Shape& Runtime::shape(int R) {
    for (auto& s : shapes) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("LayerStack: no shape of " + std::to_string(R) + " rows");
}

void Runtime::write_ring_tables(std::int64_t p, int rows) {
    ring_tables = ring_copy_tables(p, rows, layers.ring_slots());
    write_ring_copy_tables(kv, ring_tables);
}

void Runtime::reset(int s) {
    reset_session_state(kv, s);
    positions[static_cast<std::size_t>(s)] = 0;
    tile_stale[static_cast<std::size_t>(s)] = false;
}

// 006-CACHE/KV-IO/KV-DENSE § Restore; the caller has checked s, R and the point's size.
void Runtime::restore(int s, std::int64_t R, std::span<const std::byte> point, KvRingSel from) {
    const auto at = static_cast<std::size_t>(s);
    last_shape = nullptr;
    if (R == 0) {
        reset(s);
        return;
    }
    const bool in_place = point.empty();
    if (in_place && from == KvRingSel::chunk && config.sessions > 1) {
        // The chunk ring's positions [R - 128, R) into the own ring of 160: the copy-out of a chunk ending at R, its
        // programs compiled by capture(). The extra position R - 128 goes to slot (R + 32) mod 160, which no row
        // reads before position R + 32 rewrites it.
        write_ring_tables(R, 0);
        copy_out_of_chunk_ring(layers, kv, s);
    }
    if (!(in_place && R % 2 == 1 && R == positions[at])) {
        reset_session_state(kv, s);
    }
    if (!in_place) {
        kv_io::write_point(layers, kv, s, R, point);
    }
    if (tile_stale[at]) {
        kv_io::retile_region(layers, kv, s);
        tile_stale[at] = false;
    }
    tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    positions[at] = R;
}

void Runtime::write_e0(Shape& s, std::span<const std::int32_t> tokens) {
    const int rows = static_cast<int>(tokens.size());
    embedding->gather(tokens, std::span(s.e0_host).first(tokens.size() * s.row_bytes));
    auto& queue = device.mesh_command_queue(0);
    const std::vector<E0Region> regions = e0_regions(s.e0_rows, rows);
    perf::count_writes(config.breakdown, perf::Write::e0, regions.size());
    for (const E0Region& r : regions) {
        const std::byte* src = r.zero ? s.zero_host.data() : s.e0_host.data();
        ttnn::copy_to_device(
            queue,
            src,
            s.buffers.embed_rows,
            tt::tt_metal::BufferRegion(r.first_row * s.row_bytes, r.rows * s.row_bytes));
    }
    s.e0_rows = rows;
}

// The whole blocking read counts as device_a: its wait for segment A and its transfer are not timed apart. An event
// recorded after A and waited on before the read split them, but cost ~130-190 µs per readback (002-ENGINE/PERF/
// BREAKDOWN runs-log); after a sync_segments Finish the read is the transfer alone.
void Runtime::read_staging(Shape& s, int rows) {
    perf::Breakdown* bd = config.breakdown;
    perf::count_readback(bd);
    const perf::Scope read(bd, bd != nullptr && bd->sync_segments() ? perf::Part::sync : perf::Part::device_a);
    const std::size_t bytes = static_cast<std::size_t>(rows) * s.staging_width * sizeof(float);
    ttnn::copy_to_host(
        device.mesh_command_queue(0),
        s.buffers.staging,
        reinterpret_cast<std::byte*>(s.staging_host.data()),
        tt::tt_metal::BufferRegion(0, bytes));
    s.x_host_ready = false;
}

// The ttiom.stage.<name> Tracy zones name the ops a stage issues (docs/PERF.md § Decode segments). The segments run
// these calls only eagerly and at capture, never on a replay, so no replay and no traced op sequence changes.
void Runtime::ffn_post(Shape& s, int layer) {
    Buffers& b = s.buffers;
    {
        ZoneScopedN("ttiom.stage.moe_combine");
        moe.combine(MoeDeviceInput{.layer = layer, .x_fp8 = b.x_fp8, .chunk = chunk}, b.moe_out);
    }
    s.env.point("routed.out", layer, b.moe_out);
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.ffn_add");
            s.stages.ffn_add(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.ffn_hc_post");
            s.stages.ffn_hc_post(layer).run(layer);
        }
    }
    if (chunks > 1 && carry(layer)) {
        ttnn::copy(b.streams_mid, b.streams);  // the chunk's rows, parked at the end of its segment A
    }
    s.env.point("out", layer, b.streams);
}

void Runtime::segment_a(Shape& s, int layer) {
    Buffers& b = s.buffers;
    if (layer == 0) {
        {
            ZoneScopedN("ttiom.stage.embed");
            expand_embedding(b.embed_rows, b.streams);
        }
    } else {
        ffn_post(s, layer - 1);
    }
    if (engram != nullptr && engram_layer(layer)) {  // engram_layer checks it too; the analyzer loses that
        s.env.point("engram.in", layer, b.streams);
        {
            ZoneScopedN("ttiom.stage.engram");
            engram->add(layer, b.streams);
        }
    }
    s.env.point("in", layer, b.streams);
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.hc_attn");
            s.stages.hc_attn(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.attention");
            s.stages.attention(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.hc_ffn");
            s.stages.hc_ffn(layer).run(layer);
        }
        {
            ZoneScopedN("ttiom.stage.router");
            s.stages.router(layer).run(layer);
        }
    }
    if (chunks > 1 && carry(layer)) {
        // The next chunk's segment A rewrites `streams`; no stage of a carry layer writes streams_mid (§ 4.4).
        ttnn::copy(b.streams, b.streams_mid);
    }
}

void Runtime::segment_b(Shape& s, int layer) {
    if (runs(layer)) {
        {
            ZoneScopedN("ttiom.stage.shared_expert");
            s.stages.shared_expert(layer).run(layer);
        }
    }
    {
        ZoneScopedN("ttiom.stage.moe_hot");
        moe.hot(MoeDeviceInput{.layer = layer, .x_fp8 = s.buffers.x_fp8, .chunk = chunk});
    }
}

void Runtime::segment_h(Shape& s) {
    const int last = args.n_layers - 1;
    ffn_post(s, last);
    if (runs(last)) {
        {
            ZoneScopedN("ttiom.stage.head");
            s.stages.head().run(last);
        }
    }
}

void Runtime::segment(Shape& s, SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: segment_a(s, id.layer); break;
        case SegmentId::Kind::B: segment_b(s, id.layer); break;
        case SegmentId::Kind::H: segment_h(s); break;
    }
}

void Runtime::run(const Step& step) {
    const int R = check_step(step, positions, config, args.vocab_size);
    const std::vector<int> restarted = restarted_sessions(step);
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        const int session = step.sessions.empty() ? 0 : step.sessions[i];
        if (tile_stale[static_cast<std::size_t>(session)] &&
            std::find(restarted.begin(), restarted.end(), session) == restarted.end()) {
            throw std::logic_error(
                "LayerStack::run: Session " + std::to_string(session) +
                "'s index keys were written (write_rows) without a restore or reset since");
        }
    }
    for (const int session : restarted) {
        reset(session);
    }
    Shape& s = shape(R);
    // At several Sessions a chunk (one Session, check_step) runs on the chunk ring with its Session's scalars; its
    // window KV moves in before segment A0 and back after H (docs/architecture.md § 8.2.1).
    const bool ring = config.sessions > 1 && R != kDecodeRows;
    const int chunk_session = !ring ? -1 : step.sessions.empty() ? 0 : step.sessions[0];
    perf::Breakdown* bd = config.breakdown;
    if (bd != nullptr) {
        bd->step();
    }
    const int rows = static_cast<int>(step.tokens.size());
    s.env.rows = rows;
    ++s.env.step;
    s.env.points = sink;
    last_shape = nullptr;
    if (sink != nullptr) {
        sink->step_begin(step);
    }
    if (engram != nullptr) {
        engram->begin(step);
    }
    moe.begin(step);

    last_first_row = 0;
    if (rows > R) {
        sweep(step, s, ring, chunk_session);
    } else {
        {
            const perf::Scope upload(bd, perf::Part::sync);
            if (ring) {
                write_ring_tables(positions[static_cast<std::size_t>(chunk_session)], rows);
            }
            s.host_tables = compute_step_tables(layers, step, R);
            perf::count_writes(bd, perf::Write::p, s.tables.write(s.host_tables));
            write_e0(s, step.tokens);
        }
        s.env.point("embed", -1, s.buffers.embed_rows);
        s.env.kv.chunk_session = chunk_session;
        if (ring) {
            copy_into_chunk_ring(layers, kv, chunk_session);
        }

        // A point sink is the eager mode: its points and runs_layer are host calls inside the segments.
        const bool replay = replays(R, replay_on, sink != nullptr);
        // prefill.layer_skip (docs/architecture.md § 3.1): a chunk before its prompt's tail stops after the source's
        // segment A, which writes its ring, compressed KV, index keys and candidates; nothing reads its FFN, the
        // later layers or H. A_S's router stage runs with the captured segment, its output unread.
        const bool skips = step.full_from != 0;
        for (int layer = 0; layer < args.n_layers; ++layer) {
            if (engram_layer(layer)) {
                engram->upload(step, layer);
            }
            run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, replay);
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            if (skips && layer == skip_source) {
                break;
            }
            read_staging(s, rows);
            perf::landed(bd, layer);
            route_rows(s, layer, rows);
            perf::mark(bd, layer, perf::Event::picks);
            const MoeInput in = moe_input(step, s, layer, rows);
            moe.route(in);
            run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer}, replay);
            perf::mark(bd, layer, perf::Event::b_enqueued);
            moe.cold(in);
        }
        if (!skips) {
            run_segment(s, {.kind = SegmentId::Kind::H, .layer = args.n_layers}, replay);
            perf::mark(bd, args.n_layers - 1, perf::Event::a_next_enqueued);
        }
        if (ring) {
            copy_out_of_chunk_ring(layers, kv, chunk_session);
        }
    }
    if (engram != nullptr) {
        engram->end(step);
    }
    moe.end(step);
    if (sink != nullptr) {
        sink->step_end();
    }
    advance_positions(step, positions);
    last_tokens.assign(step.tokens.begin(), step.tokens.end());
    last_sessions.assign(step.sessions.begin(), step.sessions.end());
    last_positions.assign(step.positions.begin(), step.positions.end());
    last_modes.assign(step.modes.begin(), step.modes.end());
    last_logit_rows.assign(step.logit_rows.begin(), step.logit_rows.end());
    last_step = Step{
        .mode = step.mode,
        .tokens = last_tokens,
        .start_pos = step.start_pos,
        .logits = step.logits,
        .sessions = last_sessions,
        .positions = last_positions,
        .modes = last_modes,
        .logit_rows = last_logit_rows};
    last_shape = &s;
    last_skipped = step.full_from != 0;
}

// Under sync_segments a Finish after every segment, its device time per kind and per layer.
void Runtime::run_segment(Shape& s, SegmentId id, bool replay) {
    perf::Breakdown* bd = config.breakdown;
    const bool sync_segments = bd != nullptr && bd->sync_segments();
    const auto t0 = sync_segments ? bd->now() : perf::Breakdown::Clock::time_point{};
    {
        const perf::Scope dispatch(bd, perf::Part::dispatch);
        if (replay) {
            traces.replay(id);
            perf::count_replay(bd);
        } else {
            segment(s, id);
        }
    }
    if (!sync_segments) {
        return;
    }
    const perf::Part kind = id.kind == SegmentId::Kind::A   ? perf::Part::device_a
                            : id.kind == SegmentId::Kind::B ? perf::Part::device_b
                                                            : perf::Part::device_h;
    {
        const perf::Scope wait(bd, kind);
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
    }
    bd->add_segment(kind, id.layer, std::chrono::duration<double, std::milli>(bd->now() - t0).count());
}

void Runtime::route_rows(Shape& s, int layer, int rows) {
    const perf::Scope routing(config.breakdown, perf::Part::routing);
    const std::size_t p = static_cast<std::size_t>(rows) * static_cast<std::size_t>(args.n_activated_experts);
    const std::size_t alts = static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates);
    s.stages.router(layer).pick(
        layer,
        std::span<const float>(s.staging_host).first(rows * s.staging_width),
        rows,
        std::span(s.picks).first(p),
        std::span(s.weights).first(p),
        std::span(s.alternates).first(alts),
        std::span(s.alternate_weights).first(alts));
}

MoeInput Runtime::moe_input(
    const Step& step, Shape& s, int layer, int rows, bool picked, int chunk_, int chunks_, int first_row) {
    const int k = args.n_activated_experts;
    const std::size_t p = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) : 0;
    const std::size_t alts = picked ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(config.alternates) : 0;
    std::function<std::span<const bfloat16>()> x_host;
    if (picked) {
        // The staged x rows, copied out of the readback on first use (valid until the next readback).
        x_host = [&s, rows, dim = static_cast<std::size_t>(args.dim)] {
            if (!s.x_host_ready) {
                for (std::size_t i = 0; i < static_cast<std::size_t>(rows); ++i) {
                    std::memcpy(&s.x_host[i * dim], &s.staging_host[i * s.staging_width], dim * sizeof(bfloat16));
                }
                s.x_host_ready = true;
            }
            return std::span<const bfloat16>(s.x_host).first(rows * dim);
        };
    }
    return MoeInput{
        .step = step,
        .layer = layer,
        .rows = rows,
        .k = k,
        .picks = std::span<const std::int32_t>(s.picks).first(p),
        .weights = std::span<const float>(s.weights).first(p),
        .x_host = std::move(x_host),
        .alternates = std::span<const std::int32_t>(s.alternates).first(alts),
        .alternate_weights = std::span<const float>(s.alternate_weights).first(alts),
        .chunk = chunk_,
        .chunks = chunks_,
        .first_row = first_row};
}

// docs/architecture.md § 3.2 Prefill Sweep, steps 1-5: per layer every chunk's tables, E0 or Cold sum, Engram rows,
// segment A, readback and route; then every chunk's segment B; then the layer's one `cold`. After layer 39 only the
// last chunk's Cold sum and segment H. Each chunk runs on its own tensor set (§ 4.4), with the host tables, E0 rows
// and Engram rows of its chunk step.
void Runtime::sweep(const Step& step, Shape& s, bool ring, int chunk_session) {
    perf::Breakdown* bd = config.breakdown;
    const int R = s.R;
    const int n = static_cast<int>(step.tokens.size());
    const std::vector<SweepChunk> cut = sweep_chunks(step, R);  // views of `step`: this call only
    const int W = static_cast<int>(cut.size());
    if (W > s.buffers.chunk_sets()) {
        throw std::logic_error(
            "LayerStack: a sweep of " + std::to_string(W) + " chunks, " + std::to_string(s.buffers.chunk_sets()) +
            " chunk sets");
    }
    {
        const perf::Scope upload(bd, perf::Part::sync);
        if (ring) {
            write_ring_tables(positions[static_cast<std::size_t>(chunk_session)], n);
        }
        s.sweep_tables.resize(static_cast<std::size_t>(W));
        for (int c = 0; c < W; ++c) {
            s.sweep_tables[static_cast<std::size_t>(c)] =
                compute_step_tables(layers, cut[static_cast<std::size_t>(c)].step, R);
        }
    }
    s.env.kv.chunk_session = chunk_session;
    if (ring) {
        copy_into_chunk_ring(layers, kv, chunk_session);
    }
    // Chunk 0's set and no carry copies again when the call ends, by an exception too.
    struct Unbind {
        Runtime& r;
        Shape& s;
        ~Unbind() {
            s.buffers.bind_chunk(0);
            r.chunk = 0;
            r.chunks = 1;
        }
    } unbind{*this, s};
    chunks = W;
    const auto bind = [&](int c) {
        s.buffers.bind_chunk(c);
        chunk = c;
        s.env.rows = cut[static_cast<std::size_t>(c)].rows;
        if (sink != nullptr) {
            sink->chunk_begin(cut[static_cast<std::size_t>(c)].first_row);
        }
    };
    // Chunk c's MoeInput: with picks only after its routing, which the next chunk's overwrites.
    const auto chunk_input = [&](int layer, int c, bool picked) {
        const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
        return moe_input(step, s, layer, ch.rows, picked, c, W, ch.first_row);
    };

    for (int layer = 0; layer < args.n_layers; ++layer) {
        for (int c = 0; c < W; ++c) {
            const SweepChunk& ch = cut[static_cast<std::size_t>(c)];
            bind(c);
            {
                const perf::Scope upload(bd, perf::Part::sync);
                perf::count_writes(bd, perf::Write::p, s.tables.write(s.sweep_tables[static_cast<std::size_t>(c)]));
                if (layer == 0) {
                    write_e0(s, ch.step.tokens);
                }
            }
            if (layer == 0) {
                s.env.point("embed", -1, s.buffers.embed_rows);
            } else {
                moe.cold_sum(chunk_input(layer - 1, c, false));
            }
            if (engram_layer(layer)) {
                engram->upload(step, layer, ch.first_row, ch.rows);
            }
            run_segment(s, {.kind = SegmentId::Kind::A, .layer = layer}, false);
            if (layer > 0) {
                perf::mark(bd, layer - 1, perf::Event::a_next_enqueued);
            }
            read_staging(s, ch.rows);
            perf::landed(bd, layer);
            route_rows(s, layer, ch.rows);
            perf::mark(bd, layer, perf::Event::picks);
            moe.route(chunk_input(layer, c, true));
        }
        for (int c = 0; c < W; ++c) {
            bind(c);
            run_segment(s, {.kind = SegmentId::Kind::B, .layer = layer}, false);
        }
        perf::mark(bd, layer, perf::Event::b_enqueued);
        moe.cold(chunk_input(layer, W - 1, true));
    }
    // The other chunks' layer-39 output reaches nothing: no logits, and attention wrote their KV rows.
    bind(W - 1);
    moe.cold_sum(chunk_input(args.n_layers - 1, W - 1, false));
    run_segment(s, {.kind = SegmentId::Kind::H, .layer = args.n_layers}, false);
    perf::mark(bd, args.n_layers - 1, perf::Event::a_next_enqueued);
    if (ring) {
        copy_out_of_chunk_ring(layers, kv, chunk_session);
    }
    s.host_tables = s.sweep_tables.back();  // head_row: the sweep's last row
    last_first_row = cut.back().first_row;
}

}  // namespace detail

LayerStack::LayerStack(std::unique_ptr<detail::Runtime> runtime) : runtime_(std::move(runtime)) {}
// The program cache keeps each compiled program's kernel binaries in DRAM. Programs first compiled after MOE measured
// its "auto" budget (the warm-up, the captures, later shapes) take them out of the reserve, so left in the cache they
// would lower the next open's budget by bytes the reserve already covers (docs/architecture.md § 4.3).
LayerStack::~LayerStack() {
    ttnn::MeshDevice& device = runtime_->device;
    runtime_.reset();  // the traces, then the buffers
    try {
        tt::tt_metal::distributed::Finish(device.mesh_command_queue(0));
        device.clear_program_cache();
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): a destructor; the device is reset after
    }
}

std::unique_ptr<LayerStack> LayerStack::open(
    ttnn::MeshDevice& device, const ModelDir& model_dir, const Config& config, MoeHook& moe, EngramHook* engram) {
    return testing::open(device, model_dir, config, moe, engram, testing::OpenOptions{});
}

void LayerStack::run(const Step& step) { runtime_->run(step); }

std::span<const float> LayerStack::logits() {
    {
        const perf::Scope wait(runtime_->config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(runtime_->device.mesh_command_queue(0));
    }
    if (runtime_->last_shape == nullptr) {
        return {};
    }
    if (runtime_->last_skipped) {
        throw std::logic_error("LayerStack::logits: the last step skipped the layers past the source (full_from)");
    }
    return runtime_->last_shape->stages.head().logits(runtime_->last_step);
}

std::vector<int32_t> LayerStack::sample(std::span<const RowSample> entries) {
    detail::Runtime& r = *runtime_;
    if (r.last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    if (r.last_skipped) {
        throw std::logic_error("LayerStack::sample: the last step skipped the layers past the source (full_from)");
    }
    const std::size_t words = (static_cast<std::size_t>(r.args.vocab_size) + 63) / 64;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::span<const std::uint64_t> allowed = entries[i].allowed;
        if (!allowed.empty() && allowed.size() != words) {
            throw std::invalid_argument(
                "LayerStack::sample: entry " + std::to_string(i) + " (row " + std::to_string(entries[i].row) +
                ") has a mask of " + std::to_string(allowed.size()) + " words; the vocabulary takes " +
                std::to_string(words));
        }
    }
    const auto rows = static_cast<int>(r.last_step.tokens.size());
    const std::vector<std::uint32_t>& head_row = r.last_shape->host_tables.head_row;
    const auto h_row =
        r.last_first_row + static_cast<int>(std::find(head_row.begin(), head_row.end(), 0u) - head_row.begin());
    const SampleReads reads = plan_sample_reads(entries, rows, h_row, r.last_shape->R != kDecodeRows);
    {
        const perf::Scope wait(r.config.breakdown, perf::Part::device_h);
        tt::tt_metal::distributed::Finish(r.device.mesh_command_queue(0));
    }
    std::vector<int32_t> out(entries.size());
    if (!entries.empty()) {
        r.last_shape->stages.head().sample(entries, reads, out);
    }
    return out;
}

int32_t LayerStack::sample(const Sampling& sampling, std::span<const std::uint64_t> allowed) {
    if (runtime_->last_shape == nullptr) {
        throw std::logic_error("LayerStack::sample: no step has run");
    }
    if (runtime_->last_skipped) {
        throw std::logic_error("LayerStack::sample: the last step skipped the layers past the source (full_from)");
    }
    const Step& last = runtime_->last_step;
    const auto rows = static_cast<int>(last.tokens.size());
    const auto session = static_cast<std::size_t>(last.sessions.empty() ? 0 : last.sessions.back());
    const RowSample entry{
        .row = rows - 1, .sampling = sampling, .position = runtime_->positions[session], .allowed = allowed};
    return sample(std::span(&entry, 1))[0];
}

namespace {

void check_session(int session, int sessions, const char* what) {
    if (session < 0 || session >= sessions) {
        throw std::invalid_argument(
            std::string("LayerStack::") + what + ": session " + std::to_string(session) + " is outside [0, " +
            std::to_string(sessions) + ")");
    }
}

}  // namespace

void LayerStack::reset(int session) {
    check_session(session, runtime_->config.sessions, "reset");
    runtime_->reset(session);
}

void LayerStack::reset() { reset(0); }

int64_t LayerStack::position(int session) const {
    check_session(session, runtime_->config.sessions, "position");
    return runtime_->positions[static_cast<std::size_t>(session)];
}

int64_t LayerStack::position() const { return position(0); }

namespace {

void check_stale(const detail::Runtime& r, int session, const char* what) {
    if (r.tile_stale[static_cast<std::size_t>(session)]) {
        throw std::logic_error(
            std::string("LayerStack::") + what + ": Session " + std::to_string(session) +
            " was written by write_rows; only write_rows, restore or reset may follow");
    }
}

}  // namespace

void LayerStack::read_rows(int session, int64_t first, int64_t end, std::span<std::byte> out) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "read_rows");
    check_stale(r, session, "read_rows");
    kv_io::read_rows(r.layers, r.kv, session, first, end, out);
}

void LayerStack::write_rows(int session, int64_t first, int64_t end, std::span<const std::byte> in) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "write_rows");
    kv_io::write_rows(r.layers, r.kv, session, first, end, in);
    r.tile_stale[static_cast<std::size_t>(session)] = true;
}

void LayerStack::read_point(int session, int64_t R, std::span<std::byte> out, KvRingSel from) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "read_point");
    check_stale(r, session, "read_point");
    kv_io::read_point(r.layers, r.kv, session, R, out, from);
}

void LayerStack::restore(int session, int64_t R, std::span<const std::byte> point, KvRingSel from) {
    detail::Runtime& r = *runtime_;
    check_session(session, r.config.sessions, "restore");
    if (R < 0 || R >= r.config.context_length) {
        throw std::invalid_argument(
            "LayerStack::restore: R " + std::to_string(R) + " is outside [0, " +
            std::to_string(r.config.context_length) + ")");
    }
    if (!point.empty() && point.size() != kv_io::point_bytes(r.layers, R)) {
        throw std::invalid_argument(
            "LayerStack::restore: a point of " + std::to_string(point.size()) + " B, not 0 or " +
            std::to_string(kv_io::point_bytes(r.layers, R)) + " B");
    }
    r.restore(session, R, point, from);
}

const MemoryReport& LayerStack::memory() const { return runtime_->report; }

ttnn::MeshDevice& LayerStack::device() { return runtime_->device; }

namespace testing {

using detail::Access;

void check_open(const Config& config, const ModelArgs& args) {
    if (config.chunk_tokens < kDecodeRows || config.chunk_tokens % kDecodeRows != 0) {
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) +
            " is not a multiple of 32 of at least 32");
    }
    if (config.chunk_tokens > attn::kScoreBlockRows && config.chunk_tokens % attn::kScoreBlockRows != 0) {
        // The indexer scores a chunk in whole blocks of kScoreBlockRows rows.
        throw std::invalid_argument(
            "LayerStack: chunk_tokens " + std::to_string(config.chunk_tokens) + " over " +
            std::to_string(attn::kScoreBlockRows) + " is not a multiple of " + std::to_string(attn::kScoreBlockRows));
    }
    if (config.context_length < 1 || config.context_length > kMaxContext) {
        throw std::invalid_argument(
            "LayerStack: context_length " + std::to_string(config.context_length) + " is outside [1, 131072]");
    }
    if (args.n_layers != kLayers || args.dim != 5120) {
        throw std::invalid_argument(
            "LayerStack: the model has " + std::to_string(args.n_layers) + " layers of dim " +
            std::to_string(args.dim) + ", not 40 of 5120");
    }
    if (config.sessions < 1 || config.sessions > kMaxSessions) {
        throw std::invalid_argument(
            "LayerStack: sessions " + std::to_string(config.sessions) + " is outside [1, " +
            std::to_string(kMaxSessions) + "]");
    }
    const int sweep = config.sweep_tokens;
    if (sweep != 0 && (sweep < config.chunk_tokens || sweep % config.chunk_tokens != 0)) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " is not 0 or a multiple of chunk_tokens " +
            std::to_string(config.chunk_tokens) + " of at least it");
    }
    if (sweep_rows(config) > config.chunk_tokens && config.chunk_tokens <= kDecodeRows) {
        // A sweep runs at the chunk shape, which a 32-row chunk_tokens does not have.
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " needs chunk_tokens over 32, not " +
            std::to_string(config.chunk_tokens));
    }
    if (sweep_rows(config) > config.chunk_tokens && sweep_rows(config) > config.context_length) {
        throw std::invalid_argument(
            "LayerStack: sweep_tokens " + std::to_string(sweep) + " exceeds context_length " +
            std::to_string(config.context_length));
    }
    if (config.alternates < 0 || config.alternates > args.n_routed_experts - args.n_activated_experts) {
        throw std::invalid_argument(
            "LayerStack: alternates " + std::to_string(config.alternates) + " is outside [0, " +
            std::to_string(args.n_routed_experts - args.n_activated_experts) + "]");
    }
}

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice& device,
    const ModelDir& model_dir,
    const Config& config,
    MoeHook& moe,
    EngramHook* engram,
    const OpenOptions& options) {
    return Access::make(std::make_unique<detail::Runtime>(device, model_dir, config, moe, engram, options));
}

Buffers& buffers(LayerStack& stack, int R) { return Access::runtime(stack).shape(R).buffers; }

const LayerTable& layer_table(const LayerStack& stack) { return Access::runtime(stack).layers; }

KvState& kv_state(LayerStack& stack) { return Access::runtime(stack).kv; }

const std::map<std::string, ttnn::Tensor, std::less<>>& shared(LayerStack& stack) {
    return Access::runtime(stack).shared;
}

const MemoryReport& memory_report(const LayerStack& stack) { return Access::runtime(stack).report; }

void set_point_sink(LayerStack& stack, PointSink* sink) { Access::runtime(stack).sink = sink; }

const Weights& weights(const LayerStack& stack) { return *Access::runtime(stack).weights; }

void set_breakdown(LayerStack& stack, perf::Breakdown* bd) {
    detail::Runtime& r = Access::runtime(stack);
    r.config.breakdown = bd;
    for (auto& s : r.shapes) {
        s->env.breakdown = bd;
    }
}

void set_replay(LayerStack& stack, bool on) { Access::runtime(stack).replay_on = on; }

void warm_kv_io(LayerStack& stack) { Access::runtime(stack).warm_kv_io(); }

const TraceStats& trace_stats(const LayerStack& stack) { return Access::runtime(stack).traces.stats(); }
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack& stack) { return Access::runtime(stack).traces.ids(); }

}  // namespace testing

}  // namespace ttiom::dense
