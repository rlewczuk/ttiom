// SPDX-License-Identifier: Apache-2.0

// KV on the device at several Sessions (002-ENGINE/BATCH/ROWS/KV): the KvState of § 8.2.2's layout with § 8.2.1's
// step and copy buffers, its bytes by B0's rule, reset(session), position(session), a chunk at several Sessions and the
// memory report at 32 × 16K. Opens with identity stages and no weights, one stack at a time. Expected shapes and bytes
// come from docs/architecture.md § 8.2.1–8.2.2 and B0's rule (DESIGN/experiments/B0/batch_budget.py), never from
// LayerTable or KvState.

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/eager_mode.hpp"
#include "dense/kv_state.hpp"
#include "dense/model_args.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "ref_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/ops/row_write.hpp"

using ttiom::ModelDir;
using ttiom::dense::Config;
using ttiom::dense::KvState;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::CallLog;
using ttiom::test::dense::device;
using ttiom::test::dense::RecordingMoeHook;
namespace testing = ttiom::dense::testing;

namespace {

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

// The stack of the last config, the hook log it records into; one at a time, closed before the next opens.
struct Open {
    CallLog log;
    RecordingMoeHook moe{log};
    Config config{};
    std::unique_ptr<LayerStack> stack;
};

Open& opened() {
    static Open* o = [] {
        auto* p = new Open;
        before_device_close([p] { p->stack.reset(); });
        return p;
    }();
    return *o;
}

LayerStack& stack_for(const Config& config) {
    Open& o = opened();
    if (!o.stack || o.config.sessions != config.sessions || o.config.context_length != config.context_length ||
        o.config.chunk_tokens != config.chunk_tokens) {
        o.stack.reset();
        o.config = config;
        o.stack = testing::open(
            device(),
            model_dir(),
            config,
            o.moe,
            nullptr,
            testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false, .identity_stages = true});
    }
    return *o.stack;
}

// ---- § 8.2.2's layout, written out ----

constexpr std::int64_t kChunkRing = 128 + 2'048;  // S at chunk_tokens 2,048
constexpr std::int64_t kSmallRing = 160;

struct Group {
    int source, ratio, layers;
};
// {0,1}, {2..7}, {8..13}, {14..19}, {20..39}
const std::vector<Group> kGroups{{-1, 0, 2}, {2, 2, 6}, {8, 2, 6}, {14, 2, 6}, {20, 1, 20}};

std::int64_t stride(const Group& g, int N, std::int64_t C) {
    if (g.ratio == 0) {
        return 0;
    }
    const std::int64_t rows = (C + g.ratio - 1) / g.ratio;
    return N == 1 ? rows : (rows + 63) / 64 * 64;
}
std::int64_t ring_block(int N) { return N == 1 ? kChunkRing : (N * kSmallRing) + kChunkRing; }
std::int64_t group_rows(const Group& g, int N, std::int64_t C) {
    return (g.layers * ring_block(N)) + (N * stride(g, N, C));
}
std::int64_t compressed_base(const Group& g, int N) { return g.layers * ring_block(N); }

// B0's rule: 8 · ceil(pages / 8) pages, each rounded up to 64 B.
std::size_t dram(std::int64_t pages, std::int64_t page) {
    return static_cast<std::size_t>(8 * ((pages + 7) / 8) * ((page + 63) / 64 * 64));
}
std::size_t rm(std::int64_t rows, std::int64_t row_bytes) { return dram(rows, row_bytes); }
std::size_t tile_bfp8(std::int64_t rows, std::int64_t width) { return dram(((rows + 31) / 32) * (width / 32), 1'088); }
std::size_t table_u32(std::int64_t n) { return dram(1, n * 4); }

// kv_all() by B0's rule over every KvState tensor.
std::size_t expected_kv_all(int N, std::int64_t C) {
    std::size_t sum = 0;
    for (const Group& g : kGroups) {
        sum += rm(group_rows(g, N, C), 1'024);
        if (g.source < 0) {
            continue;
        }
        sum += rm(N * stride(g, N, C), 256) + tile_bfp8((N * stride(g, N, C)) + 32, 128);
        if (g.ratio == 2) {
            sum += rm(std::int64_t{2} * N, 4'096);
        }
    }
    if (N > 1) {
        sum += rm(32, 4'096) + rm(160, 1'024) + (3 * table_u32(160)) + table_u32(kChunkRing);
    }
    return sum;
}

void check_shape(
    const ttnn::Tensor& t, std::int64_t rows, std::uint32_t width, ttnn::DataType dtype, ttnn::Layout layout) {
    CHECK(t.logical_shape() == ttnn::Shape({1, 1, static_cast<std::uint32_t>(rows), width}));
    CHECK(t.dtype() == dtype);
    CHECK(t.layout() == layout);
}

void check_layout(KvState& kv, int N, std::int64_t C) {
    using ttnn::DataType;
    using ttnn::Layout;
    REQUIRE(kv.kv_group.size() == kGroups.size());
    REQUIRE(kv.index_keys.size() == 4);
    REQUIRE(kv.index_key_tiles.size() == 4);
    REQUIRE(kv.compressor_state.size() == 3);
    for (std::size_t i = 0; i < kGroups.size(); ++i) {
        const Group& g = kGroups[i];
        CAPTURE(g.source);
        check_shape(kv.kv_group[i], group_rows(g, N, C), 512, DataType::BFLOAT16, Layout::ROW_MAJOR);
        if (g.source < 0) {
            continue;
        }
        REQUIRE(kv.index_keys.contains(g.source));
        REQUIRE(kv.index_key_tiles.contains(g.source));
        check_shape(kv.index_keys.at(g.source), N * stride(g, N, C), 128, DataType::BFLOAT16, Layout::ROW_MAJOR);
        check_shape(
            kv.index_key_tiles.at(g.source), (N * stride(g, N, C)) + 32, 128, DataType::BFLOAT8_B, Layout::TILE);
        if (g.ratio == 2) {
            REQUIRE(kv.compressor_state.contains(g.source));
            check_shape(
                kv.compressor_state.at(g.source), std::int64_t{2} * N, 1'024, DataType::FLOAT32, Layout::ROW_MAJOR);
        }
    }
}

std::vector<std::uint32_t> table_values(const std::optional<ttnn::Tensor>& t) {
    REQUIRE(t.has_value());
    const ttnn::Tensor& v = *t;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    CHECK(v.dtype() == ttnn::DataType::UINT32);
    CHECK(v.logical_shape().rank() == 1);
    return v.to_vector<std::uint32_t>();
}

}  // namespace

TEST_CASE("One Session is v1: shapes, no sessions > 1 buffer, no TILE copy in shared, kv_all() by B0's rule") {
    LayerStack& stack = stack_for(Config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 1});
    KvState& kv = testing::kv_state(stack);
    // group rows L_g · 2,176 + ceil(4,096 / r): § 8.2.2 at N = 1 is v1's
    CHECK(group_rows(kGroups[1], 1, 4'096) == (6 * 2'176) + 2'048);
    check_layout(kv, 1, 4'096);
    CHECK_FALSE(kv.partner.has_value());
    CHECK_FALSE(kv.ring_scratch.has_value());
    CHECK_FALSE(kv.all160.has_value());
    CHECK_FALSE(kv.in160.has_value());
    CHECK_FALSE(kv.back160.has_value());
    CHECK_FALSE(kv.out_rows.has_value());
    for (const auto& [name, t] : testing::shared(stack)) {
        CHECK_MESSAGE(name.rfind("attn.index_k_tile.", 0) != 0, name);
    }
    const auto& report = stack.memory();
    CHECK(report.kv_all() == expected_kv_all(1, 4'096));
    CHECK(report.kv_tile > 0);
}

TEST_CASE("Four Sessions: § 8.2.2's layout, kv_all() by B0's rule, kv_session, the row tables, Session 0's state") {
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 4};
    LayerStack& stack = stack_for(config);
    KvState& kv = testing::kv_state(stack);
    check_layout(kv, 4, 4'096);
    REQUIRE(kv.partner.has_value());
    REQUIRE(kv.ring_scratch.has_value());
    // NOLINTBEGIN(bugprone-unchecked-optional-access): REQUIREd
    check_shape(*kv.partner, 32, 1'024, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR);
    check_shape(*kv.ring_scratch, 160, 512, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR);
    // NOLINTEND(bugprone-unchecked-optional-access)

    const auto& report = stack.memory();
    CHECK(report.kv_all() == expected_kv_all(4, 4'096));
    CHECK(report.kv_session == 21'078'016);
    CHECK(report.kv_shared == report.kv_all() - (4 * report.kv_session));

    std::vector<std::uint32_t> iota(160);
    for (std::uint32_t i = 0; i < 160; ++i) {
        iota[i] = i;
    }
    CHECK(table_values(kv.all160) == iota);
    CHECK(table_values(kv.in160) == std::vector<std::uint32_t>(160, ttiom::ops::skip_row));
    CHECK(table_values(kv.back160) == std::vector<std::uint32_t>(160, ttiom::ops::skip_row));
    CHECK(table_values(kv.out_rows) == std::vector<std::uint32_t>(kChunkRing, ttiom::ops::skip_row));

    // The eager mode's state access addresses Session 0: its compressed row 0 is the group's compressed_base row.
    std::vector<float> row(512);
    for (std::size_t c = 0; c < row.size(); ++c) {
        row[c] = 0.5f * static_cast<float>((c % 16) + 1);  // exact in bf16
    }
    testing::write_state(stack, testing::State::compressed, 2, 0, row);
    std::vector<bfloat16> back(512);
    const std::size_t row_bytes = 512 * sizeof(bfloat16);
    ttnn::copy_to_host(
        device().mesh_command_queue(0),
        kv.kv_group[1],
        reinterpret_cast<std::byte*>(back.data()),
        tt::tt_metal::BufferRegion(static_cast<std::size_t>(compressed_base(kGroups[1], 4)) * row_bytes, row_bytes));
    for (std::size_t c = 0; c < row.size(); ++c) {
        CAPTURE(c);
        REQUIRE(static_cast<float>(back[c]) == row[c]);
    }
    CHECK_THROWS_AS(
        testing::write_state(stack, testing::State::compressed, 2, stride(kGroups[1], 4, 4'096), row),
        std::out_of_range);

    // An index key row of Session 0 reaches the TILE copy's row 0.
    std::vector<float> key(128);
    for (std::size_t c = 0; c < key.size(); ++c) {
        key[c] = static_cast<float>((c % 8) + 1);  // exact in bfp8_b: one exponent per block
    }
    testing::write_state(stack, testing::State::index_key, 20, 0, key);
    const std::vector<float> tiles = kv.index_key_tiles.at(20).to_vector<float>();
    REQUIRE(tiles.size() == static_cast<std::size_t>((4 * 4'096) + 32) * 128);
    for (std::size_t c = 0; c < key.size(); ++c) {
        CAPTURE(c);
        REQUIRE(tiles[c] == key[c]);
        REQUIRE(tiles[128 + c] == 0.0f);
    }
}

TEST_CASE("reset(session) at four Sessions writes that Session's compressor slots only; position(session)") {
    LayerStack& stack = stack_for(Config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 4});
    KvState& kv = testing::kv_state(stack);
    auto pattern = [](int layer, std::size_t i) {
        return static_cast<float>(layer * 10'000) + static_cast<float>(i) + 0.25f;
    };
    std::map<int, std::vector<float>> written;
    for (auto& [layer, t] : kv.compressor_state) {
        std::vector<float>& v = written[layer];
        v.resize(std::size_t{8} * 1'024);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = pattern(layer, i);
        }
        ttnn::copy_to_device(device().mesh_command_queue(0), reinterpret_cast<const std::byte*>(v.data()), t);
    }
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    stack.reset(2);
    tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    REQUIRE(kv.compressor_state.size() == 3);
    for (auto& [layer, t] : kv.compressor_state) {
        CAPTURE(layer);
        const std::vector<float> got = t.to_vector<float>();
        REQUIRE(got.size() == std::size_t{8} * 1'024);
        int kept = 0, reset = 0;
        for (std::size_t slot = 0; slot < 8; ++slot) {
            for (std::size_t c = 0; c < 1'024; ++c) {
                const std::size_t i = (slot * 1'024) + c;
                if (slot == 4 || slot == 5) {
                    reset += c < 512 ? static_cast<int>(std::bit_cast<std::uint32_t>(got[i]) == 0)
                                     : static_cast<int>(got[i] == -std::numeric_limits<float>::infinity());
                } else {
                    kept += static_cast<int>(got[i] == written.at(layer)[i]);
                }
            }
        }
        CHECK(reset == 2 * 1'024);
        CHECK(kept == 6 * 1'024);
    }
    for (int s = 0; s < 4; ++s) {
        CAPTURE(s);
        CHECK(stack.position(s) == 0);
    }
    CHECK(stack.position() == 0);
    CHECK_THROWS_AS(stack.reset(4), std::invalid_argument);
    CHECK_THROWS_AS(stack.reset(-1), std::invalid_argument);
    CHECK_THROWS_AS(static_cast<void>(stack.position(4)), std::invalid_argument);
    CHECK_THROWS_AS(static_cast<void>(stack.position(-1)), std::invalid_argument);
}

TEST_CASE("A 33-row chunk at four Sessions runs on one Session; a chunk of two Sessions throws before any hook phase") {
    const Config config{.context_length = 4'096, .chunk_tokens = 2'048, .sessions = 4};
    LayerStack& stack = stack_for(config);
    for (int s = 0; s < 4; ++s) {
        stack.reset(s);
    }
    const std::vector<std::int32_t> tokens(33, 17);
    stack.run(Step{.mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = Logits::Last});
    CHECK(stack.position(0) == 33);
    for (int s = 1; s < 4; ++s) {
        CAPTURE(s);
        CHECK(stack.position(s) == 0);
    }

    std::vector<std::int32_t> sessions(33, 0);
    std::vector<std::int64_t> positions(33);
    for (int i = 0; i < 33; ++i) {
        sessions[i] = i < 20 ? 0 : 1;
        positions[i] = i < 20 ? 33 + i : i - 20;
    }
    const std::vector<Mode> modes(33, Mode::Prefill);
    opened().log.calls.clear();
    const Step two{
        .mode = Mode::Prefill,
        .tokens = tokens,
        .start_pos = 33,
        .logits = Logits::Last,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    CHECK_THROWS_AS(stack.run(two), std::invalid_argument);
    CHECK(opened().log.calls.empty());
    CHECK(stack.position(0) == 33);
    CHECK(stack.position(1) == 0);
}

TEST_CASE("The Memory criterion at 32 Sessions of 16,384 positions") {
    LayerStack& stack = stack_for(Config{.context_length = 16'384, .chunk_tokens = 2'048, .sessions = 32});
    const auto& report = stack.memory();
    std::cout << "kv_all " << report.kv_all() << " B, kv_session " << report.kv_session << " B, kv_shared "
              << report.kv_shared << " B\n";
    CHECK(report.kv_session == 64'577'536);
    // § 8.2.1's 2,156,030,976 B includes TABLES' P tables (9,216 B); 1 % of it.
    const auto off = static_cast<std::int64_t>(report.kv_all()) + 9'216 - std::int64_t{2'156'030'976};
    CHECK(std::llabs(off) <= 21'560'310);
    CHECK(report.kv_all() == expected_kv_all(32, 16'384));
    opened().stack.reset();
}
