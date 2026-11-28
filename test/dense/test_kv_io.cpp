// SPDX-License-Identifier: Apache-2.0

// A Session's KV as plain host bytes through LayerStack (006-CACHE/KV-IO/KV-DENSE): read_rows, write_rows,
// read_point and restore over src/dense/kv_io. On identity stages: random bytes round trip through the copies, the
// other Sessions untouched, the TILE copy rebuilt at restore against attn::tile_index_keys of the same keys, the
// bounds checks change nothing, and a stale TILE copy stops a step. On dense_blocks' layers with zero MoE: a Session
// restored from another's rows and point (even and odd call ends, and a mid-call R cut in place from the chunk ring)
// continues with bitwise the logits of the run it is compared with. Opt-in: the every-layer ring reach of
// KV-ROUNDTRIP (dense_kv_io_reach) and the copy rates and Copy cost (dense_kv_io_rates). Expected values come from
// the Spec's rules and independent reference op chains, never from kv_io's code.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <utility>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/embedding.hpp"
#include "dense/kv_io.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/testing.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "fixture.hpp"
#include "model_stack.hpp"
#include "stack_hooks.hpp"
#include "sweep_hooks.hpp"
#include "ttiom/dense/layer_stack.hpp"

using ttiom::dense::Config;
using ttiom::dense::KvRingSel;
using ttiom::dense::KvState;
using ttiom::dense::LayerStack;
using ttiom::dense::LayerTable;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;
using ttiom::test::dense::machine_state;
using ttiom::test::dense::model_dir;
namespace kv_io = ttiom::dense::kv_io;
namespace testing = ttiom::dense::testing;
using Bytes = std::vector<std::byte>;
using Bits = std::vector<std::uint32_t>;
using Clock = std::chrono::steady_clock;

namespace {

// ZeroMoeHook that counts its begin calls: a step that throws before any device work never reaches it.
class CountingMoeHook : public ttiom::test::dense::ZeroMoeHook {
public:
    void begin(const Step&) override { ++begins; }
    int begins = 0;
};

enum class Weights : std::uint8_t {
    none,    // identity stages, no weights: the copies only
    blocks,  // dense_blocks' layers (2: ratio 2; 20: ratio 1; 24: its consumer), the others identity
    all,     // every layer's dense weights
};

// One stack at a time, closed before the next opens. The Weights::blocks opens share one upload of dense_blocks'
// layers (testing::OpenOptions::weights), dropped before an open of another kind; every open shares one embedding.
struct Open {
    std::unique_ptr<ttiom::dense::MoeHook> moe;  // a new one per open: prepare keeps per-shape state
    CountingMoeHook* counting = nullptr;         // moe, except with every layer's weights
    Config config{};
    Weights weights = Weights::none;
    std::shared_ptr<const ttiom::dense::Weights> blocks;  // Weights::blocks' layers and top, while its opens last
    std::shared_ptr<const ttiom::dense::EmbeddingTable> embedding;
    std::unique_ptr<LayerStack> stack;
};
Open& opened() {
    static Open* o = [] {
        (void)model_dir();
        auto* p = new Open;
        p->embedding =
            std::make_shared<const ttiom::dense::EmbeddingTable>(model_dir().device_pack(), model_dir().embedding());
        before_device_close([p] {
            p->stack.reset();
            p->blocks.reset();
        });
        return p;
    }();
    return *o;
}

LayerStack& stack_for(const Config& config, Weights weights) {
    Open& o = opened();
    if (!o.stack || o.weights != weights || o.config.sessions != config.sessions ||
        o.config.context_length != config.context_length || o.config.sweep_tokens != config.sweep_tokens) {
        o.stack.reset();
        if (weights != Weights::blocks) {
            o.blocks.reset();  // so an every-layer open does not carry dense_blocks' 3.75 GB too
        }
        if (weights == Weights::all) {  // its cold_sum runs Prefill Sweeps
            o.moe = std::make_unique<ttiom::test::dense::SweepMoeHook>();
            o.counting = nullptr;
        } else {
            auto hook = std::make_unique<CountingMoeHook>();
            o.counting = hook.get();
            o.moe = std::move(hook);
        }
        o.config = config;
        o.weights = weights;
        const auto t0 = Clock::now();
        testing::OpenOptions options;
        const char* what = "every layer's weights";
        if (weights == Weights::none) {
            options = {.weight_layers = std::vector<int>{}, .top_weights = false, .identity_stages = true};
            what = "identity stages";
        } else if (weights == Weights::blocks) {
            what = "dense_blocks' layers (shared, uploaded before)";
            if (!o.blocks) {
                o.blocks = std::make_shared<const ttiom::dense::Weights>(
                    device(), model_dir().device_pack(), ttiom::test::dense::kBlocksLayers, true);
                what = "dense_blocks' layers (shared, uploaded now)";
            }
            options.weights = o.blocks;
        }
        options.embedding = o.embedding;
        o.stack = testing::open(device(), model_dir(), config, *o.moe, nullptr, options);
        std::cout << "kv_io open: sessions " << config.sessions << ", context " << config.context_length << ", " << what
                  << ": " << std::chrono::duration<double>(Clock::now() - t0).count() << " s\n";
    }
    return *o.stack;
}

auto& cq() { return device().mesh_command_queue(0); }
void finish() { tt::tt_metal::distributed::Finish(cq()); }

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::int32_t token(int stream, std::int64_t p) {
    return static_cast<std::int32_t>(((std::int64_t{stream} * 7'919) + (p * 37)) % 50'000) + 3;
}

// `rows` rows of Session s from `first`, carrying stream `stream`'s tokens.
struct Part {
    int s;
    std::int64_t first;
    int rows;
    Mode mode = Mode::Prefill;
    int stream = -1;  // -1: s
};

// One step of parts; the last row's logits bits when `logits`.
Bits run(LayerStack& st, const std::vector<Part>& parts, bool logits = false) {
    std::vector<std::int32_t> tokens, sessions;
    std::vector<std::int64_t> positions;
    std::vector<Mode> modes;
    for (const Part& p : parts) {
        for (int i = 0; i < p.rows; ++i) {
            tokens.push_back(token(p.stream < 0 ? p.s : p.stream, p.first + i));
            sessions.push_back(p.s);
            positions.push_back(p.first + i);
            modes.push_back(p.mode);
        }
    }
    const bool per_row = testing::layer_table(st).sessions() > 1;
    st.run(Step{
        .mode = modes.front(),
        .tokens = tokens,
        .start_pos = positions.front(),
        .logits = logits ? Logits::Last : Logits::None,
        .sessions = per_row ? std::span<const std::int32_t>(sessions) : std::span<const std::int32_t>{},
        .positions = per_row ? std::span<const std::int64_t>(positions) : std::span<const std::int64_t>{},
        .modes = per_row ? std::span<const Mode>(modes) : std::span<const Mode>{}});
    if (!logits) {
        return {};
    }
    const std::span<const float> l = st.logits();
    Bits bits(l.size());
    std::transform(l.begin(), l.end(), bits.begin(), [](float v) { return std::bit_cast<std::uint32_t>(v); });
    return bits;
}

// Session s's one-row step at its position, with its logits.
Bits decode(LayerStack& st, int s, int stream) { return run(st, {{s, st.position(s), 1, Mode::Decode, stream}}, true); }

// Rows [row, row + rows) of a tensor of `row_bytes` pages, raw.
Bytes read_pages(const ttnn::Tensor& t, std::int64_t row, std::int64_t rows, std::size_t row_bytes) {
    Bytes out(static_cast<std::size_t>(rows) * row_bytes);
    ttnn::copy_to_host(
        cq(), t, out.data(), tt::tt_metal::BufferRegion(static_cast<std::size_t>(row) * row_bytes, out.size()));
    return out;
}

// Random bf16 values, every one finite (exponent bit 7, the high byte's bit 6, clear): bfp8_b packing of non-finite
// keys is not under test.
Bytes random_bytes(std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    Bytes out(n);
    for (std::size_t i = 0; i < n; i += 8) {
        const std::uint64_t v = rng() & 0xBFFF'BFFF'BFFF'BFFFull;  // little-endian: the odd bytes are high bytes
        std::memcpy(out.data() + i, &v, std::min<std::size_t>(8, n - i));
    }
    return out;
}

Bytes read_rows(LayerStack& st, int s, std::int64_t first, std::int64_t end) {
    Bytes out(kv_io::rows_bytes(testing::layer_table(st), first, end));
    st.read_rows(s, first, end, out);
    return out;
}
Bytes read_point(LayerStack& st, int s, std::int64_t R, KvRingSel from = KvRingSel::own) {
    Bytes out(kv_io::point_bytes(testing::layer_table(st), R));
    st.read_point(s, R, out, from);
    return out;
}

// Slot 2s of every ratio-2 source.
Bytes state_slot(LayerStack& st, int s) {
    const LayerTable& t = testing::layer_table(st);
    Bytes out(kv_io::state_bytes(t));
    kv_io::read_state_slot(t, testing::kv_state(st), s, out);
    return out;
}

// What a Session holds: its rows [0, context_length), its point at its position (with the state at an odd one).
struct Held {
    std::int64_t position = 0;
    Bytes rows, point;
    bool operator==(const Held&) const = default;
};
Held held(LayerStack& st, int s) {
    const std::int64_t ctx = testing::layer_table(st).context_length();
    return {.position = st.position(s), .rows = read_rows(st, s, 0, ctx), .point = read_point(st, s, st.position(s))};
}

// Session s filled with random rows [0, context_length) and a random point at R, restored.
void fill(LayerStack& st, int s, std::int64_t R, std::uint64_t seed) {
    const LayerTable& t = testing::layer_table(st);
    st.write_rows(s, 0, t.context_length(), random_bytes(kv_io::rows_bytes(t, 0, t.context_length()), seed));
    st.restore(s, R, random_bytes(kv_io::point_bytes(t, R), seed + 1));
}

// Session s's TILE copy of every source against attn::tile_index_keys of its keys, run on a scratch copy of its whole
// key region (never on the region itself: at N > 1 its 32 zero rows would overwrite the next Session's first rows).
void check_tiles(LayerStack& st, int s) {
    const LayerTable& t = testing::layer_table(st);
    KvState& kv = testing::kv_state(st);
    finish();
    const auto spec = [](std::uint32_t rows, ttnn::DataType dtype, ttnn::Layout layout) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, rows, 128}),
            tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{}));
    };
    ttnn::Tensor zeros =
        ttnn::create_device_tensor(spec(32, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &device());
    const Bytes zero_bytes(32 * kv_io::kKeyRowBytes, std::byte{0});
    ttnn::copy_to_device(cq(), zero_bytes.data(), zeros);
    for (const kv_io::Source& src : kv_io::sources(t)) {
        CAPTURE(src.layer);
        const std::int64_t stride = t.groups()[static_cast<std::size_t>(t[src.layer].kv_group)].stride;
        const Bytes keys = read_pages(kv.index_keys.at(src.layer), s * stride, stride, kv_io::kKeyRowBytes);
        ttnn::Tensor scratch = ttnn::create_device_tensor(
            spec(static_cast<std::uint32_t>(stride), ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR), &device());
        ttnn::copy_to_device(cq(), keys.data(), scratch);
        const ttnn::Tensor out = ttnn::create_device_tensor(
            spec(static_cast<std::uint32_t>(stride + 32), ttnn::DataType::BFLOAT8_B, ttnn::Layout::TILE), &device());
        ttiom::dense::attn::tile_index_keys(scratch, zeros, out);
        finish();
        // A tile row of 128 bfp8_b keys is 4 pages of 1,088 B: stride / 8 pages, the region's from page s · stride / 8.
        const Bytes want = read_pages(out, 0, stride / 8, 1'088);
        const Bytes got = read_pages(kv.index_key_tiles.at(src.layer), s * stride / 8, stride / 8, 1'088);
        CHECK(got == want);
    }
}

Config identity_config(int sessions) {
    return Config{.context_length = 8'192, .chunk_tokens = 2'048, .sessions = sessions};
}

// Bytes: Session 2 (0 at one Session) gets random rows over [0, 4,096) and then [1,024, 1,031), each followed by a
// restore with a random point (R wrapping the ring, then an odd R); both come back by read_rows and read_point, the
// TILE copy equals the reference, and the other Sessions (random rows and a point at an odd R) are unchanged. In
// place, the state stays at odd R = position(s) only.
void bytes_case(int N) {
    LayerStack& st = stack_for(identity_config(N), Weights::none);
    const LayerTable& t = testing::layer_table(st);
    const int s = N == 1 ? 0 : 2;
    std::vector<Held> before(static_cast<std::size_t>(N));
    for (int o = 0; o < N; ++o) {
        if (o != s) {
            fill(st, o, 4'097, 100 + o);
            before[static_cast<std::size_t>(o)] = held(st, o);
        }
    }
    const auto t0 = Clock::now();
    const std::int64_t even = N == 1 ? 2'200 : 4'096;  // its 127 positions wrap the ring of 2,176 or 160
    const std::int64_t odd = even + 1;
    const Bytes a = random_bytes(kv_io::rows_bytes(t, 0, 4'096), 1);
    const Bytes pa = random_bytes(kv_io::point_bytes(t, even), 2);
    st.write_rows(s, 0, 4'096, a);
    st.restore(s, even, pa);
    CHECK(st.position(s) == even);
    CHECK(read_rows(st, s, 0, 4'096) == a);
    CHECK(read_point(st, s, even) == pa);
    check_tiles(st, s);

    const Bytes b = random_bytes(kv_io::rows_bytes(t, 1'024, 1'031), 3);
    const Bytes pb = random_bytes(kv_io::point_bytes(t, odd), 4);
    st.write_rows(s, 1'024, 1'031, b);
    st.restore(s, odd, pb);
    CHECK(st.position(s) == odd);
    CHECK(read_rows(st, s, 1'024, 1'031) == b);
    CHECK(read_point(st, s, odd) == pb);
    check_tiles(st, s);

    // In place at odd R = position(s): ring and state stay. At an even R, or an odd R other than position(s), the
    // state is reset, to what reset(s) leaves.
    st.restore(s, odd, {});
    CHECK(st.position(s) == odd);
    CHECK(read_point(st, s, odd) == pb);
    st.restore(s, odd + 2, {});
    CHECK(st.position(s) == odd + 2);
    const Bytes reset_odd = state_slot(st, s);
    st.restore(s, odd, pb);
    st.restore(s, even, {});
    CHECK(st.position(s) == even);
    const Bytes reset_even = state_slot(st, s);
    st.reset(s);
    const Bytes reset = state_slot(st, s);
    CHECK(reset != Bytes(pb.end() - static_cast<std::ptrdiff_t>(reset.size()), pb.end()));
    CHECK(reset_even == reset);
    CHECK(reset_odd == reset);
    std::cout << "kv_io bytes N=" << N << ": " << seconds_since(t0) << " s\n";
    for (int o = 0; o < N; ++o) {
        if (o != s) {
            CAPTURE(o);
            CHECK(held(st, o) == before[static_cast<std::size_t>(o)]);
        }
    }
}

// Bounds: each call's std::invalid_argument cases (a Session out of range, end or R past context_length, a buffer of
// another size) leave every Session's rows, point and position as they were, and mark nothing stale.
void bounds_case(int N) {
    LayerStack& st = stack_for(identity_config(N), Weights::none);
    const LayerTable& t = testing::layer_table(st);
    const std::int64_t ctx = t.context_length();
    const int s = N == 1 ? 0 : 2;
    std::vector<Held> before;
    for (int o = 0; o < N; ++o) {
        fill(st, o, 4'097, 200 + o);
        before.push_back(held(st, o));
    }
    Bytes rows(kv_io::rows_bytes(t, 0, 512));
    Bytes past(kv_io::rows_bytes(t, 0, ctx + 2));
    Bytes point(kv_io::point_bytes(t, 4'096));
    Bytes far_point(kv_io::point_bytes(t, ctx + 2));
    Bytes odd_point(kv_io::point_bytes(t, 4'097));
    for (const int bad : {-1, N}) {
        CAPTURE(bad);
        CHECK_THROWS_AS(st.read_rows(bad, 0, 512, rows), std::invalid_argument);
        CHECK_THROWS_AS(st.write_rows(bad, 0, 512, rows), std::invalid_argument);
        CHECK_THROWS_AS(st.read_point(bad, 4'096, point, KvRingSel::own), std::invalid_argument);
        CHECK_THROWS_AS(st.restore(bad, 4'096, point), std::invalid_argument);
        CHECK_THROWS_AS(st.restore(bad, 4'096, {}), std::invalid_argument);
    }
    CHECK_THROWS_AS(st.read_rows(s, 0, ctx + 2, past), std::invalid_argument);
    CHECK_THROWS_AS(st.write_rows(s, 0, ctx + 2, past), std::invalid_argument);
    CHECK_THROWS_AS(st.read_point(s, ctx + 2, far_point, KvRingSel::own), std::invalid_argument);
    CHECK_THROWS_AS(st.restore(s, ctx, point), std::invalid_argument);
    CHECK_THROWS_AS(st.restore(s, ctx, {}), std::invalid_argument);
    const std::span<std::byte> short_rows = std::span(rows).first(rows.size() - 1);
    CHECK_THROWS_AS(st.read_rows(s, 0, 512, short_rows), std::invalid_argument);
    CHECK_THROWS_AS(st.write_rows(s, 0, 512, short_rows), std::invalid_argument);
    CHECK_THROWS_AS(st.read_point(s, 4'096, odd_point, KvRingSel::own), std::invalid_argument);
    CHECK_THROWS_AS(st.restore(s, 4'096, odd_point), std::invalid_argument);
    CHECK_THROWS_AS(st.restore(s, 4'097, point), std::invalid_argument);
    for (int o = 0; o < N; ++o) {
        CAPTURE(o);
        CHECK(held(st, o) == before[static_cast<std::size_t>(o)]);  // read_rows would throw if marked stale
    }
}

// Stale TILE: after write_rows on s, a step with a row of s throws std::logic_error before any work (no MoE begin,
// position unchanged), as do read_rows and read_point; another Session's step runs; a step restarting s at 0 runs;
// after reset, write_rows and restore, or write_rows and restore at R = 0, the step runs.
void stale_case(int N) {
    LayerStack& st = stack_for(identity_config(N), Weights::none);
    const LayerTable& t = testing::layer_table(st);
    CountingMoeHook& moe = *opened().counting;
    const int s = N == 1 ? 0 : 2;
    const Bytes rows = random_bytes(kv_io::rows_bytes(t, 0, 512), 7);
    const Bytes point = random_bytes(kv_io::point_bytes(t, 512), 8);
    st.restore(s, 512, point);
    st.write_rows(s, 0, 512, rows);
    const int begins = moe.begins;
    CHECK_THROWS_AS(run(st, {{s, 512, 1, Mode::Decode}}), std::logic_error);
    CHECK_THROWS_AS(run(st, {{s, 512, 40}}), std::logic_error);
    CHECK(moe.begins == begins);
    CHECK(st.position(s) == 512);
    Bytes out(rows.size());
    CHECK_THROWS_AS(st.read_rows(s, 0, 512, out), std::logic_error);
    Bytes pout(point.size());
    CHECK_THROWS_AS(st.read_point(s, 512, pout, KvRingSel::own), std::logic_error);
    if (N > 1) {
        const int o = 0;
        st.reset(o);
        CHECK_NOTHROW(run(st, {{o, 0, 1, Mode::Decode}}));
        CHECK_THROWS_AS(run(st, {{o, 1, 1, Mode::Decode}, {s, 512, 1, Mode::Decode}}), std::logic_error);
        CHECK(st.position(o) == 1);
    }
    // A step that starts s at 0 resets it: not stale.
    CHECK_NOTHROW(run(st, {{s, 0, 1, Mode::Decode}}));
    CHECK(st.position(s) == 1);
    st.write_rows(s, 0, 512, rows);
    st.reset(s);
    CHECK_NOTHROW(run(st, {{s, 0, 1, Mode::Decode}}));
    st.write_rows(s, 0, 512, rows);
    st.restore(s, 512, point);
    CHECK_NOTHROW(run(st, {{s, 512, 1, Mode::Decode}}));
    CHECK(st.position(s) == 513);
    // R = 0 acts as reset(s): position 0 and the stale mark cleared.
    st.write_rows(s, 0, 512, rows);
    st.restore(s, 0, {});
    CHECK(st.position(s) == 0);
    CHECK_NOTHROW(st.read_rows(s, 0, 512, out));
    CHECK_NOTHROW(run(st, {{s, 0, 1, Mode::Decode}}));
}

struct Snapshot {
    std::int64_t R = 0;
    Bytes rows, point;
};
Snapshot snapshot(LayerStack& st, int s, std::int64_t R, KvRingSel from) {
    return {.R = R, .rows = read_rows(st, s, 0, R), .point = read_point(st, s, R, from)};
}
// Session s from the snapshot: its rows by write_rows, then restore with the point.
void restore_from(LayerStack& st, int s, const Snapshot& snap) {
    st.write_rows(s, 0, snap.R, snap.rows);
    st.restore(s, snap.R, snap.point);
}

// Calls of Session s carrying stream 0, each to its `ends` from position(s), the last-row logits of each; then
// `decodes` decode steps' logits.
std::vector<Bits> continue_run(LayerStack& st, int s, const std::vector<std::int64_t>& ends, int decodes) {
    std::vector<Bits> out;
    for (const std::int64_t e : ends) {
        const std::int64_t p = st.position(s);
        out.push_back(run(st, {{s, p, static_cast<int>(e - p), Mode::Prefill, 0}}, true));
    }
    for (int i = 0; i < decodes; ++i) {
        out.push_back(decode(st, s, 0));
    }
    return out;
}

std::vector<Bits> tail(const std::vector<Bits>& v, std::size_t n) {
    return {v.end() - static_cast<std::ptrdiff_t>(n), v.end()};
}

// Restore exactness on dense_blocks' layers (real attention at layers 2, 20, 24; 8 and 14 identity): Session 0 runs
// [0, 2,048) (snapshot E), [2,048, 4,095) (snapshot O, odd, with the state; then restored in place at 4,095, which
// keeps the state), [4,095, 6,143) (snapshot M at the
// mid-call 5,000, from the chunk ring at 4 Sessions), then 8 decodes: the reference. Mid-call: Session 0 cut in place
// at 5,000 and Session t restored from M continue alike; odd and even: Session t restored from O and E continues with
// the reference's logits. t is 2 at 4 Sessions; at 1 Session it is Session 0 after reset, an unrelated prompt and a
// decode (stream 9).
void restore_case(int N) {
    LayerStack& st = stack_for(Config{.context_length = 8'192, .chunk_tokens = 2'048, .sessions = N}, Weights::blocks);
    const KvRingSel mid_ring = N == 1 ? KvRingSel::own : KvRingSel::chunk;
    const int target = N == 1 ? 0 : 2;
    for (int s = 0; s < N; ++s) {
        st.reset(s);
    }
    const auto clobber = [&] {
        if (N == 1) {
            st.reset(0);
            run(st, {{0, 0, 2'048, Mode::Prefill, 9}});
            run(st, {{0, 2'048, 1, Mode::Decode, 9}});
        }
    };
    auto t0 = Clock::now();
    std::vector<Bits> ref = continue_run(st, 0, {2'048}, 0);
    const Snapshot E = snapshot(st, 0, 2'048, KvRingSel::own);
    for (const Bits& b : continue_run(st, 0, {4'095}, 0)) {
        ref.push_back(b);
    }
    const Snapshot O = snapshot(st, 0, 4'095, KvRingSel::own);
    // In place at odd R = position(0): the state stays, so the reference goes on as uncut. Were it reset, the odd
    // restore from O (which holds the state) would not match the reference below.
    st.restore(0, 4'095, {});
    for (const Bits& b : continue_run(st, 0, {6'143}, 8)) {
        ref.push_back(b);
    }
    // After the decodes: they leave the chunk ring (rule 4); at one Session they overwrite slots of positions before
    // 4,873 only.
    const Snapshot M = snapshot(st, 0, 5'000, mid_ring);
    REQUIRE(ref.back().size() == 129'280);
    std::cout << "kv_io restore N=" << N << ": reference " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    st.restore(0, 5'000, {}, mid_ring);
    CHECK(st.position(0) == 5'000);
    CHECK(st.logits().empty());  // no last step after a restore
    CHECK_THROWS_AS(st.sample(ttiom::dense::Sampling{}), std::logic_error);
    const std::vector<Bits> cut = continue_run(st, 0, {6'143}, 8);
    clobber();
    restore_from(st, target, M);
    CHECK(continue_run(st, target, {6'143}, 8) == cut);
    std::cout << "kv_io restore N=" << N << ": mid-call R 5000 " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    clobber();
    restore_from(st, target, O);
    CHECK(continue_run(st, target, {6'143}, 8) == tail(ref, 9));
    std::cout << "kv_io restore N=" << N << ": odd R 4095 " << seconds_since(t0) << " s\n";

    t0 = Clock::now();
    clobber();
    restore_from(st, target, E);
    CHECK(continue_run(st, target, {4'095, 6'143}, 8) == tail(ref, 10));
    std::cout << "kv_io restore N=" << N << ": even R 2048 " << seconds_since(t0) << " s\n";
}

// No step slowdown: the warm-up keeps nothing allocated (measured on a second run, after open's compiled its
// programs); a write_rows of [0, 4,096) and its restore stay within context_length × 256 B + 1 MiB of DRAM.
void warm_case() {
    LayerStack& st = stack_for(identity_config(4), Weights::none);
    const LayerTable& t = testing::layer_table(st);
    ttiom::test::dense::expect_no_allocation(device(), [&] { testing::warm_kv_io(st); });
    const Bytes rows = random_bytes(kv_io::rows_bytes(t, 0, 4'096), 11);
    const Bytes point = random_bytes(kv_io::point_bytes(t, 4'096), 12);
    const auto peak = ttiom::test::dense::graph_peak(device(), [&] {
        st.write_rows(2, 0, 4'096, rows);
        st.restore(2, 4'096, point);
    });
    const long long bound = (t.context_length() * 256) + (1LL << 20);
    std::cout << "kv_io warm: write_rows [0, 4096) + restore: DRAM peak " << peak.dram_peak_bytes << " B (bound "
              << bound << ")\n";
    CHECK(peak.dram_peak_bytes <= bound);
}

// ---- Ring reach (opt-in, dense_kv_io_reach) ----

// A ring: Session s's own, or the chunk ring, as (first row of layer L's ring, slots).
struct RingPlace {
    std::int64_t offset, slots;  // from each layer's ring_base
};
RingPlace own_ring(const LayerTable& t, int s) {
    return t.sessions() == 1 ? RingPlace{0, t.ring_slots()}
                             : RingPlace{t.session_ring_offset(s), t.session_ring_slots()};
}
RingPlace chunk_ring(const LayerTable& t) { return {t.chunk_ring_offset(), t.ring_slots()}; }

// Every layer's ring rows by position, as the call that wrote them left them: rows[L][q].
struct Truth {
    std::vector<std::vector<Bytes>> rows = std::vector<std::vector<Bytes>>(40);

    // Positions [p, e) from `ring`, right after the call that wrote them there.
    void record(LayerStack& st, RingPlace ring, std::int64_t p, std::int64_t e) {
        const LayerTable& t = testing::layer_table(st);
        KvState& kv = testing::kv_state(st);
        finish();
        for (int L = 0; L < t.num_layers(); ++L) {
            const ttnn::Tensor& g = kv.kv_group.at(static_cast<std::size_t>(t[L].kv_group));
            const Bytes all = read_pages(g, t[L].ring_base + ring.offset, ring.slots, kv_io::kKvRowBytes);
            auto& v = rows[static_cast<std::size_t>(L)];
            if (static_cast<std::int64_t>(v.size()) < e) {
                v.resize(static_cast<std::size_t>(e));
            }
            for (std::int64_t q = std::max(p, e - ring.slots); q < e; ++q) {
                const auto at = static_cast<std::ptrdiff_t>((q % ring.slots) * 1'024);
                v[static_cast<std::size_t>(q)].assign(all.begin() + at, all.begin() + at + 1'024);
            }
        }
    }
};

// The lowest readable R ≤ end per layer from `ring` against the truth: the lowest q0 such that every position of
// [q0, end) is in the ring with its true bytes; R = 0 when q0 = 0, else q0 + 127; -1 when R = end is not readable.
std::vector<std::int64_t> reach(LayerStack& st, const Truth& truth, RingPlace ring, std::int64_t end) {
    const LayerTable& t = testing::layer_table(st);
    KvState& kv = testing::kv_state(st);
    finish();
    std::vector<std::int64_t> out;
    for (int L = 0; L < t.num_layers(); ++L) {
        const ttnn::Tensor& g = kv.kv_group.at(static_cast<std::size_t>(t[L].kv_group));
        const Bytes all = read_pages(g, t[L].ring_base + ring.offset, ring.slots, kv_io::kKvRowBytes);
        const auto& v = truth.rows[static_cast<std::size_t>(L)];
        std::int64_t q0 = end;
        while (q0 > 0 && q0 > end - ring.slots && q0 - 1 < static_cast<std::int64_t>(v.size()) &&
               !v[static_cast<std::size_t>(q0 - 1)].empty() &&
               std::memcmp(
                   all.data() + ((q0 - 1) % ring.slots) * 1'024, v[static_cast<std::size_t>(q0 - 1)].data(), 1'024) ==
                   0) {
            --q0;
        }
        const std::int64_t R = q0 == 0 ? 0 : q0 + kv_io::kRingPositions;
        out.push_back(R <= end ? R : -1);
    }
    return out;
}

// Prints the per-layer reach and CHECKs it against the expected value at every layer.
void check_reach(const std::string& label, const std::vector<std::int64_t>& got, std::int64_t expected) {
    const std::int64_t worst = *std::max_element(got.begin(), got.end());
    const bool none = std::find(got.begin(), got.end(), -1) != got.end();
    std::ostringstream line;
    line << "kv_io reach: " << label << ": expected " << expected << ", all layers " << (none ? -1 : worst);
    if (std::adjacent_find(got.begin(), got.end(), std::not_equal_to<>()) != got.end()) {
        line << ", per layer";
        for (const std::int64_t r : got) {
            line << ' ' << r;
        }
    }
    std::cout << line.str() << "\n";
    CAPTURE(label);
    for (std::size_t L = 0; L < got.size(); ++L) {
        CAPTURE(L);
        CHECK(got[L] == expected);
    }
}

// Session s's next steps after its position, each one Session's: two decodes, a 40-row chunk, a decode; their logits.
std::vector<Bits> tail_steps(LayerStack& st, int s, int stream) {
    std::vector<Bits> out;
    std::int64_t p = st.position(s);
    for (const int rows : {1, 1, 40, 1}) {
        out.push_back(run(st, {{s, p, rows, rows == 1 ? Mode::Decode : Mode::Prefill, stream}}, true));
        p += rows;
    }
    return out;
}

// ---- Rates (opt-in, dense_kv_io_rates) ----

// Median of 5 timed runs of f (after one warm-up run), in ms.
double median_ms(const std::function<void()>& f) {
    f();
    std::vector<double> ms;
    for (int i = 0; i < 5; ++i) {
        finish();
        const auto t0 = Clock::now();
        f();
        finish();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[2];
}

void rate_line(int N, const char* dir, const std::string& what, std::size_t bytes, double ms) {
    std::cout << "kv_io rate\tN=" << N << "\t" << dir << "\t" << what << "\tbytes=" << bytes << "\tms=" << ms
              << "\tGB/s=" << (static_cast<double>(bytes) / ms / 1e6) << "\n";
}

}  // namespace

TEST_CASE("Bytes at 4 Sessions") { bytes_case(4); }
TEST_CASE("Bounds at 4 Sessions") { bounds_case(4); }
TEST_CASE("Stale TILE at 4 Sessions") { stale_case(4); }
TEST_CASE("Warm-up and transients") { warm_case(); }
TEST_CASE("Bytes at 1 Session") { bytes_case(1); }
TEST_CASE("Bounds at 1 Session") { bounds_case(1); }
TEST_CASE("Stale TILE at 1 Session") { stale_case(1); }
TEST_CASE("Restore at 4 Sessions") { restore_case(4); }
TEST_CASE("Restore at 1 Session") { restore_case(1); }

// Ring reach after every call, every layer's dense weights (KV-ROUNDTRIP question 6 (a), KV-IO § Ring reach rules 2
// and the sweep): Session 0's chunks to 2,048 / 4,096 / 6,144 / 8,191, decode and short steps, a Prefill Sweep over
// the same rows; a dense round trip at an even and an odd R through write_rows and restore.
TEST_CASE("Reach at 1 Session: chunks, steps and a sweep; a round trip") {
    LayerStack& st = stack_for(
        Config{.context_length = 16'384, .chunk_tokens = 2'048, .sessions = 1, .sweep_tokens = 8'192}, Weights::all);
    const LayerTable& t = testing::layer_table(st);
    REQUIRE(t.ring_slots() == 2'176);
    const RingPlace ring = own_ring(t, 0);
    Truth truth;
    st.reset(0);
    const auto chunk = [&](std::int64_t p, int rows) {
        run(st, {{0, p, rows}});
        truth.record(st, ring, p, p + rows);
        // (a): e − 2,049, the ring of S slots
        check_reach(
            "N=1 chunk to " + std::to_string(p + rows),
            reach(st, truth, ring, p + rows),
            std::max<std::int64_t>(0, p + rows - 2'049));
    };
    chunk(0, 2'048);
    chunk(2'048, 2'048);
    chunk(4'096, 2'048);
    chunk(6'144, 2'047);
    std::int64_t p = 8'191;
    const auto step = [&](int rows, Mode mode) {
        run(st, {{0, p, rows, mode}});
        truth.record(st, ring, p, p + rows);
        p += rows;
        check_reach("N=1 step to " + std::to_string(p), reach(st, truth, ring, p), p - 2'049);  // rule 2
    };
    step(1, Mode::Decode);    // 8,192 even
    step(1, Mode::Decode);    // 8,193 odd
    step(20, Mode::Prefill);  // 8,213 odd
    const Snapshot odd = snapshot(st, 0, p, KvRingSel::own);
    step(21, Mode::Prefill);  // 8,234 even
    const Snapshot even = snapshot(st, 0, p, KvRingSel::own);
    const auto ref = tail_steps(st, 0, 0);

    // The round trip: Session 0 runs an unrelated prompt (stream 9), then gets the even point back.
    st.reset(0);
    run(st, {{0, 0, 2'048, Mode::Prefill, 9}});
    run(st, {{0, 2'048, 1, Mode::Decode, 9}});
    restore_from(st, 0, even);
    CHECK(tail_steps(st, 0, 0) == ref);
    // The odd point: the 21-row step to 8,234, then rows and point equal the even snapshot's, and the tail ref's.
    st.reset(0);
    run(st, {{0, 0, 2'048, Mode::Prefill, 9}});
    restore_from(st, 0, odd);
    run(st, {{0, odd.R, 21, Mode::Prefill, 0}});
    const Snapshot again = snapshot(st, 0, st.position(0), KvRingSel::own);
    CHECK(again.R == even.R);
    CHECK(again.rows == even.rows);
    CHECK(again.point == even.point);
    CHECK(tail_steps(st, 0, 0) == ref);

    // (a) after a Prefill Sweep: the same rows [0, 8,191) as one call of four chunks; the truth is the chunk steps'.
    st.reset(0);
    run(st, {{0, 0, 8'191}});
    check_reach("N=1 sweep to 8191", reach(st, truth, ring, 8'191), 8'191 - 2'049);
    opened().stack.reset();
}

// Ring reach at four Sessions (question 6 (b)-(c), rules 3 and 4): Session 1's chunks through the chunk ring, its
// short-prompt and decode steps beside Session 3's decode rows in its own ring of 160, then Session 2's chunk; a
// dense round trip Session 1 → Session 2 at the odd R 4,211.
TEST_CASE("Reach at 4 Sessions: own and chunk ring; a round trip into another Session") {
    LayerStack& st = stack_for(Config{.context_length = 16'384, .chunk_tokens = 2'048, .sessions = 4}, Weights::all);
    const LayerTable& t = testing::layer_table(st);
    REQUIRE(t.session_ring_slots() == 160);
    for (int s = 0; s < 4; ++s) {
        st.reset(s);
    }
    const RingPlace own = own_ring(t, 1);
    const RingPlace chunk_r = chunk_ring(t);
    Truth truth;  // Session 1's
    // The chunk ring's exact positions [lo_c, e_c): a chunk right after the Session's own chunk keeps the earlier
    // rows still in its slots (lo_c = max(lo_c, e − S)); else only the copy-in's 127 (rule 3's max(p − 127, e − S)).
    std::int64_t e_c = 0, lo_c = 0;
    const auto chunk = [&](std::int64_t p, int rows) {
        const std::string label = "N=4 chunk to " + std::to_string(p + rows);
        run(st, {{1, p, rows}});
        truth.record(st, chunk_r, p, p + rows);
        const std::int64_t rule3 = std::max<std::int64_t>(0, std::max(p - 127, p + rows - 2'176));
        lo_c = std::max<std::int64_t>(0, p == e_c && p > 0 ? std::max(lo_c, p + rows - 2'176) : rule3);
        e_c = p + rows;
        // (b): the own ring e − 1 (the copy-out keeps 128); the chunk ring from lo_c
        check_reach(label + " own", reach(st, truth, own, e_c), e_c - 1);
        check_reach(label + " chunk", reach(st, truth, chunk_r, e_c), lo_c == 0 ? 0 : lo_c + 127);
    };
    chunk(0, 2'048);
    chunk(2'048, 2'047);  // odd end 4,095
    std::int64_t p = e_c, p3 = 0;
    const auto step = [&](int rows, Mode mode) {
        run(st, {{1, p, rows, mode}, {3, p3, 1, Mode::Decode}});
        truth.record(st, own, p, p + rows);
        p += rows;
        ++p3;
        // (c): max(e_c − 1, e − 33) in the own ring
        check_reach("N=4 step to " + std::to_string(p) + " own", reach(st, truth, own, p), std::max(e_c - 1, p - 33));
    };
    step(1, Mode::Decode);    // 4,096 even
    step(20, Mode::Prefill);  // 4,116 even
    step(1, Mode::Decode);    // 4,117 odd
    step(31, Mode::Prefill);  // 4,148 even
    step(31, Mode::Prefill);  // 4,179 odd
    step(31, Mode::Prefill);  // 4,210 even
    step(1, Mode::Decode);    // 4,211 odd
    // The chunk ring still holds Session 1's chunk until another Session's chunk.
    check_reach("N=4 chunk ring after the steps", reach(st, truth, chunk_r, e_c), lo_c + 127);
    st.reset(3);
    run(st, {{2, 0, 2'048}});  // Session 2's chunk takes the chunk ring
    check_reach("N=4 chunk ring after Session 2's chunk", reach(st, truth, chunk_r, e_c), -1);
    check_reach("N=4 own ring after Session 2's chunk", reach(st, truth, own, p), std::max(e_c - 1, p - 33));

    // The round trip Session 1 → Session 2 at an odd R (4,211), then the same tail steps in both.
    const Snapshot snap = snapshot(st, 1, p, KvRingSel::own);
    restore_from(st, 2, snap);
    const auto in2 = tail_steps(st, 2, 1);
    const auto in1 = tail_steps(st, 1, 1);
    CHECK(in2 == in1);
    opened().stack.reset();
}

// The copies' rates and Copy cost on identity stages at 131,072 positions, Session 0 of 1 and Session 2 of 4, with
// the load and I/O pressure: the first restore after the open (warm-up: within 2 ms of the later ones' median),
// write_rows [0, 100,352) + restore with a point and read_rows + read_point each ≤ 0.40 s (medians of 5), the rates
// per object in region form, and the retile's DRAM peak ≤ context_length × 256 B + 1 MiB.
TEST_CASE("Rates") {
    constexpr std::int64_t kEnd = 196 * 512;  // 100,352 positions
    for (const int N : {1, 4}) {
        LayerStack& st =
            stack_for(Config{.context_length = 131'072, .chunk_tokens = 2'048, .sessions = N}, Weights::none);
        const LayerTable& t = testing::layer_table(st);
        KvState& kv = testing::kv_state(st);
        const int s = N == 1 ? 0 : 2;
        std::cout << "kv_io rates: N=" << N << ", Session " << s << ", at start: " << machine_state() << "\n";
        const Bytes rows = random_bytes(kv_io::rows_bytes(t, 0, kEnd), 21);
        const Bytes point = random_bytes(kv_io::point_bytes(t, kEnd), 22);

        std::vector<double> restores;  // the first after the open, then 5 more; each after its write_rows
        for (int i = 0; i < 6; ++i) {
            st.write_rows(s, 0, kEnd, rows);
            const auto t0 = Clock::now();
            st.restore(s, kEnd, point);
            restores.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        std::vector<double> later(restores.begin() + 1, restores.end());
        std::sort(later.begin(), later.end());
        std::cout << "kv_io rates: N=" << N << ": first restore " << restores.front() << " ms, later median "
                  << later[2] << " ms\n";
        CHECK(restores.front() - later[2] <= 2.0);

        const double save_in = median_ms([&] {
            st.write_rows(s, 0, kEnd, rows);
            st.restore(s, kEnd, point);
        });
        Bytes out_rows(rows.size()), out_point(point.size());
        const double save_out = median_ms([&] {
            st.read_rows(s, 0, kEnd, out_rows);
            st.read_point(s, kEnd, out_point, KvRingSel::own);
        });
        std::cout << "kv_io copy cost: N=" << N << ": write_rows [0, 100352) + restore " << save_in
                  << " ms, read_rows + read_point " << save_out << " ms (" << machine_state() << ")\n";
        CHECK(save_in <= 400.0);
        CHECK(save_out <= 400.0);

        rate_line(N, "read", "rows", rows.size(), median_ms([&] { kv_io::read_rows(t, kv, s, 0, kEnd, out_rows); }));
        rate_line(N, "write", "rows", rows.size(), median_ms([&] { kv_io::write_rows(t, kv, s, 0, kEnd, rows); }));
        const std::int64_t R = kEnd + 1;  // odd, wrapping the ring: 2 regions a layer
        Bytes odd_point(kv_io::point_bytes(t, R));
        const std::span<std::byte> ring(odd_point.data(), kv_io::ring_bytes(t));
        const std::span<std::byte> state(odd_point.data() + ring.size(), kv_io::state_bytes(t));
        rate_line(N, "read", "ring own", ring.size(), median_ms([&] { kv_io::read_ring(t, kv, s, R, ring); }));
        if (N > 1) {
            rate_line(N, "read", "ring chunk", ring.size(), median_ms([&] {
                          kv_io::read_ring(t, kv, s, R, ring, KvRingSel::chunk);
                      }));
        }
        rate_line(N, "write", "ring own", ring.size(), median_ms([&] { kv_io::write_ring(t, kv, s, R, ring); }));
        rate_line(N, "read", "state", state.size(), median_ms([&] { kv_io::read_state_slot(t, kv, s, state); }));
        rate_line(N, "write", "state", state.size(), median_ms([&] { kv_io::write_state_slot(t, kv, s, state); }));
        rate_line(
            N, "read", "point(odd)", odd_point.size(), median_ms([&] { kv_io::read_point(t, kv, s, R, odd_point); }));
        rate_line(
            N, "write", "point(odd)", odd_point.size(), median_ms([&] { kv_io::write_point(t, kv, s, R, odd_point); }));
        rate_line(N, "write", "retile_region", 0, median_ms([&] { kv_io::retile_region(t, kv, s); }));
        const auto peak = ttiom::test::dense::graph_peak(device(), [&] { kv_io::retile_region(t, kv, s); });
        const long long bound = (t.context_length() * 256) + (1LL << 20);
        std::cout << "kv_io rates: retile_region of Session " << s << " at N=" << N << ": DRAM peak "
                  << peak.dram_peak_bytes << " B (bound " << bound << ")\n";
        CHECK(peak.dram_peak_bytes <= bound);
        std::cout << "kv_io rates: N=" << N << ", at end: " << machine_state() << "\n";
    }
    opened().stack.reset();
}
