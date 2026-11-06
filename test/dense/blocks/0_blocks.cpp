// SPDX-License-Identifier: Apache-2.0

// BLOCKS-ENTRY's own cases in dense_blocks: the fixture's open, its guard, the Padding hooks and the identity fallback,
// on RUNTIME's identity stages until the block parts land. The file is named 0_blocks.cpp so that doctest's default
// order (by __FILE__) runs it before every part's file: BLOCKS: open pays the stack's one open, so no part's case time
// includes it. That needs one __FILE__ form for every object of the build dir (scripts/lib/machine.sh's ccache
// launcher, base_dir, in CMakeCache.txt), and BLOCKS: open checks that it ran first. Expected values come from the
// spec's layer set and call order, the golden tokens and the identity stages' rule (the embedding reaches x_host() and
// `out` of every layer bit-exact).

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/program_cache.hpp>

#include "alloc_check.hpp"
#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "dense/weights.hpp"
#include "block_checks.hpp"
#include "fixture.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::EagerMode;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

// The (layer, rows) of every MoeInput on_route sees.
struct Routes {
    std::vector<std::pair<int, int>> seen;
    void watch(PaddingMoeHook& moe) {
        moe.on_route([this](const ttiom::dense::MoeInput& in) { seen.emplace_back(in.layer, in.rows); });
    }
};

std::vector<std::pair<int, int>> every_layer(int rows) {
    std::vector<std::pair<int, int>> v;
    v.reserve(kLayers);
    for (int L = 0; L < kLayers; ++L) {
        v.emplace_back(L, rows);
    }
    return v;
}

bool all_zero(const ttnn::Tensor& t) {
    const std::vector<float> v = t.to_vector<float>();
    return std::all_of(v.begin(), v.end(), [](float f) { return f == 0.0f; });
}

// Nonzero junk in every row of the R = 32 junk of both Padding hooks, written and finished.
void fill_junk(Blocks& b, float value) {
    std::vector<float> keep_moe, keep_engram;
    HostRows moe{.tensor = b.moe.junk(32)}, engram{.tensor = b.engram.junk(32)};
    write_rows(moe, keep_moe, std::vector<float>(std::size_t{32} * kDim, value));
    write_rows(engram, keep_engram, std::vector<float>(std::size_t{32} * kHc * kDim, value));
    tt::tt_metal::distributed::Finish(b.stack.device().mesh_command_queue(0));
}

bool has_device_phase(const CallLog& log) {
    return std::any_of(log.calls.begin(), log.calls.end(), [](const HookCall& c) {
        return c.phase == HookPhase::Hot || c.phase == HookPhase::Combine || c.phase == HookPhase::Add;
    });
}

// Junk in the padding rows 1-31 of a 32-row tensor of `width` columns: (r * 37 + c) % 2001 - 1000, finite and
// |v| <= 1e3; row 0 (a Decode step's one valid row) is 0.
void write_padding_junk(const ttnn::Tensor& junk, int width) {
    std::vector<float> host(std::size_t{32} * width, 0.0f), keep;
    for (int r = 1; r < 32; ++r) {
        for (int c = 0; c < width; ++c) {
            host[(static_cast<std::size_t>(r) * width) + c] = static_cast<float>(((r * 37 + c) % 2001) - 1000);
        }
    }
    HostRows rows{.tensor = junk};
    write_rows(rows, keep, std::move(host));
    tt::tt_metal::distributed::Finish(junk.device()->mesh_command_queue(0));
}

// EagerMode that also keeps the whole [R, W] tensor at (routed.out, 0) and (in, 1), padding rows included.
class WholeRows : public EagerMode {
public:
    void at_point(
        std::string_view name, int layer, ttnn::Tensor& t, int rows, const ttiom::dense::PointMap* map) override {
        if ((name == "routed.out" && layer == 0) || (name == "in" && layer == 1)) {
            whole[std::string(name)] = t.to_vector<float>();
        }
        EagerMode::at_point(name, layer, t, rows, map);
    }
    std::map<std::string, std::vector<float>> whole;
};

// Rows [first, last) of a row-major tensor of `width` columns.
std::span<const float> rows_of(const std::vector<float>& v, int width, int first, int last) {
    return std::span(v).subspan(
        static_cast<std::size_t>(first) * width, static_cast<std::size_t>(last - first) * width);
}

bool bitwise_equal(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

std::uint16_t bf16_bits(float f) {  // round to nearest even; no NaN in the data
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

}  // namespace

// ~6.8 s quiet (load 1-2; ~4.6 s before the chunk warm-up), ~5.2-5.8 s at load 12-13 and up to ~9 s while other jobs
// read nvme1n1 (both before it): the entry's one open (7 layers and the head, 4.8 GiB of O_DIRECT reads at ~1.65 GB/s,
// then ~1.7 s of the chunk shape's warm-up, ~1.3 s of hooks and the 81 captures of HC's stages), shared by every part's
// cases; no faster version keeps its coverage (002-ENGINE/DENSE-BLOCKS-OPEN-SLOW-UNDER-LOAD,
// 002-ENGINE/DENSE/BLOCKS-OPEN-OVER-ITS-REASON).
TEST_CASE("BLOCKS: open") {
    // Runs first only while every object's __FILE__ has one form (doctest orders by it, strcmp): with ccache's
    // base_dir, ../test/...; without, the absolute path, which sorts after it. machine.sh's ccache launcher holds
    // base_dir, so a plain `cmake --build build` compiles as the scripts do.
    const bool first = !blocks_opened();
    CHECK_MESSAGE(
        first,
        "another case opened the stack before BLOCKS: open, so its time holds the open: the objects' "
        "__FILE__ forms differ (build/CMakeCache.txt's CMAKE_CXX_COMPILER_LAUNCHER must be "
        "scripts/lib/machine.sh's; run scripts/quickcheck once)");
    BlocksCase c;
    const ttiom::dense::Weights& w = testing::weights(c->stack);
    for (int L = 0; L < kLayers; ++L) {
        CAPTURE(L);
        const bool want = L == 0 || L == 1 || L == 2 || L == 3 || L == 20 || L == 21 || L == 24;
        CHECK(w.has_layer(L) == want);
    }
    CHECK(w.has_top());
    CHECK(testing::trace_stats(c->stack).bytes.size() == 81);
}

// Right after BLOCKS: open, so its first chunk is the binary's first since the open (PREFILL-WARM-OPEN): open warms
// the chunk shape, and no chunk program depends on the valid-row count, so chunks at new counts and a Decode step
// add no buffer and no program.
TEST_CASE("BLOCKS: chunks after open allocate nothing at any valid-row count") {
    BlocksCase c;
    c->ref_moe.use(c->s2);
    c->ref_engram.use(c->s2);
    ttnn::MeshDevice& device = c->stack.device();
    const auto programs = [&] { return device.get_program_cache().num_entries(); };
    expect_no_allocation(device, [&] { c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 150)); });
    const std::size_t before = programs();
    std::vector<AliveBuffer> alive;
    expect_no_allocation(
        device, [&] { alive = graph_alive(device, [&] { c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 199)); }); });
    CHECK(programs() == before);
    for (const AliveBuffer& b : alive) {
        FAIL_CHECK("the 199-row chunk left " << b.type << " " << b.size << " B alive, from " << b.op);
    }
    expect_no_allocation(device, [&] { c->stack.run(golden_step(c->s2, Mode::Decode, 199, 1)); });
}

TEST_CASE("BLOCKS: configure_blocks after the open throws") {
    BlocksCase c;
    CHECK_THROWS_AS(configure_blocks(BlocksConfig{}), std::logic_error);
}

// The six steps run twice, untraced under an empty EagerMode and replayed: the replay check's run, shared with every
// part's "replay equals eager" (block_checks.hpp), which this case pays for. ~3.8-3.9 s quiet (load 3-7), ~4.4-4.7 s
// at load 6-12, up to ~5.3 s at load ~8 and ~6.9 s at load 18-22, the untraced steps' dispatch most of it; no faster
// version keeps its coverage (002-ENGINE/DENSE/BLOCKS-CASES-OVER-5S-UNDER-LOAD).
TEST_CASE("BLOCKS: smoke") {
    BlocksCase c;
    const ReplayRecord& run = replay_record(*c);
    c->ref_moe.use(c->s2);  // the guard's and the last steps' set
    c->ref_engram.use(c->s2);
    const Golden& g = c->s2;
    for (const bool eager : {false, true}) {
        CAPTURE(eager);
        const std::size_t pass = eager ? 0 : 1;
        for (std::size_t i = 0; i < run.steps.size(); ++i) {
            const Step& step = run.steps[i];
            CAPTURE(step.start_pos);
            expect_calls(run.calls[pass].at(i), expected_calls(step, 32, true, eager));
            CHECK(run.routes[pass].at(i) == every_layer(static_cast<int>(step.tokens.size())));
        }
    }

    Routes routes;
    // The guard: every piece of state it restores changed inside one, then checked after it. The step runs first,
    // replayed (an eager one costs ~0.5 s; the replay run covers eager then replay), and the settings change after it.
    EagerMode mode;
    {
        BlocksCase inner;
        inner->stack.run(golden_step(g, Mode::Decode, 0, 1));
        REQUIRE(inner->stack.position() == 1);
        REQUIRE(!inner->log.calls.empty());
        testing::set_eager(inner->stack, &mode);
        testing::set_replay(inner->stack, false);
        inner->ref_moe.only_layers(std::set<int>{0});
        routes.watch(inner->moe);
        fill_junk(*inner, 1.0f);
        REQUIRE(!all_zero(inner->moe.junk(32)));
        REQUIRE(!all_zero(inner->engram.junk(32)));
    }
    CHECK(c->stack.position() == 0);
    CHECK(c->log.calls.empty());
    CHECK(c->ref_moe.only_layers() == std::nullopt);
    CHECK(all_zero(c->moe.junk(32)));
    CHECK(all_zero(c->engram.junk(32)));
    // Replay on and no sink: a Decode step replays, so the log holds no device phase; on_route was dropped.
    routes.seen.clear();
    const Step decode = golden_step(g, Mode::Decode, 0, 1);
    c->stack.run(decode);
    CHECK_FALSE(has_device_phase(c->log));
    expect_calls(c->log.calls, expected_calls(decode, 32, true, false));
    CHECK(routes.seen.empty());
}

TEST_CASE("BLOCKS: junk reaches the padding rows only") {
    BlocksCase c;
    c->ref_moe.use(c->s2);
    c->ref_engram.use(c->s2);
    const Step decode = golden_step(c->s2, Mode::Decode, 0, 1);
    const auto run = [&] {
        WholeRows mode;
        testing::set_eager(c->stack, &mode);
        c->stack.run(decode);
        testing::set_eager(c->stack, nullptr);
        REQUIRE(mode.whole.size() == 2);
        return mode.whole;
    };
    const auto clean = run();
    write_padding_junk(c->moe.junk(32), kDim);
    write_padding_junk(c->engram.junk(32), kHc * kDim);
    const auto junk = run();
    for (const auto& [point, width] : {std::pair<std::string, int>{"routed.out", kDim}, {"in", kHc * kDim}}) {
        CAPTURE(point);
        const std::vector<float>& a = clean.at(point);
        const std::vector<float>& b = junk.at(point);
        REQUIRE(a.size() == std::size_t{32} * width);
        REQUIRE(b.size() == a.size());
        CHECK(bitwise_equal(rows_of(a, width, 0, 1), rows_of(b, width, 0, 1)));
        CHECK_FALSE(bitwise_equal(rows_of(a, width, 1, 32), rows_of(b, width, 1, 32)));
    }
}

TEST_CASE("BLOCKS: identity fallback") {
    BlocksCase c;
    c->ref_moe.use(c->s2);
    c->ref_engram.use(c->s2);
    constexpr int kSkipped = 10;  // in 4-19, no weights and no Engram add
    std::vector<std::uint16_t> x_host;
    c->moe.on_route([&](const ttiom::dense::MoeInput& in) {
        if (in.layer == kSkipped) {
            const auto x = in.x_host();
            x_host.resize(x.size());
            std::memcpy(x_host.data(), x.data(), x.size_bytes());
        }
    });
    EagerMode mode;
    mode.probe("in", 39);
    mode.probe("out", 39);
    mode.probe("in", kSkipped);
    testing::set_eager(c->stack, &mode);
    c->stack.run(golden_step(c->s2, Mode::Decode, 0, 1));
    testing::set_eager(c->stack, nullptr);

    // Layer 39 has no weights: its stages are identity, so out is in.
    CHECK(bitwise_equal(mode.probed("out", 39), mode.probed("in", 39)));
    // At a layer without weights, x_host is stream 0 of in, rounded to bf16: the identity path.
    const std::span<const float> in = mode.probed("in", kSkipped);
    REQUIRE(in.size() == std::size_t{kHc} * kDim);
    REQUIRE(x_host.size() == std::size_t{kDim});
    std::size_t differ = 0;
    for (std::size_t i = 0; i < x_host.size(); ++i) {
        differ += x_host[i] != bf16_bits(in[i]) ? 1 : 0;
    }
    CHECK(differ == 0);
}
