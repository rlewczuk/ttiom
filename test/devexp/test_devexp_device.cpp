// SPDX-License-Identifier: Apache-2.0

// HotExpertFfn on synthetic Coded Form slots at real shapes against the host emulation (002-ENGINE/DEVEXP
// acceptance 1, 3, 4; 004-IQUANTS/CODED-FFN). Weights N(0, 0.02) rounded to FP4 values per 32 along K (the Coded
// Form's scale block), packed by pack_coded once per matrix. Slot s of a matrix holds those pages rotated by a
// slot-specific number of tile rows, a distinct expert; the reference is the emulation on the host decode of the
// pages. Inputs are golden s2 ffn.x rows, FP8-rounded.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <memory>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/allocator.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "alloc_check.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "devexp_test.hpp"
#include "emulation.hpp"
#include "golden.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"

using namespace ttiom;
using namespace ttiom::test::devexp;
using ttiom::test::dense::device;

namespace {

constexpr int kMaxRows = 128;

// One packing of an FP4-valued N(0, 0.02) matrix, gate and up [2304, 5120], down [5120, 2304]: its Coded Form pages
// and their host decode.
struct Base {
    std::vector<std::byte> pages;
    Matrix weights;
    int tile_rows;
};

std::vector<float> normal_weights(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    std::vector<float> w(static_cast<std::size_t>(rows) * cols);
    for (float& v : w) {
        v = normal(rng);
    }
    return w;
}

// pack_coded's Coded Form pages.
Base make_coded_base(int matrix) {
    const int rows = matrix == 2 ? kDim : kInter;
    const int cols = matrix == 2 ? kInter : kDim;
    std::vector<float> w = normal_weights(rows, cols, static_cast<unsigned>(100 + matrix));
    round_fp4_per32(w);
    std::vector<std::byte> pages = pack_coded(w, rows, cols);
    Matrix m = decode_coded(pages, rows, cols);
    return Base{std::move(pages), std::move(m), rows / 32};
}

// The three Coded Form packings, built on three threads once.
const Base& coded_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<std::future<Base>> built;
        built.reserve(3);
        for (int m = 0; m < 3; ++m) {
            built.push_back(std::async(std::launch::async, make_coded_base, m));
        }
        std::vector<Base> out;
        out.reserve(built.size());
        for (auto& b : built) {
            out.push_back(b.get());
        }
        return out;
    }();
    return bases[matrix];
}

struct Layer {
    SlotTensors slots;
    std::vector<Expert> experts;    // by slot
    std::vector<std::int16_t> ids;  // expert id by slot
};

// S slots; slot s holds expert order[s] (s when order is empty): expert j's matrices are the bases rotated by
// rotation(j) tile rows, and its id is id(j); [1, S, N·K / 2048, 272] UINT32 ROW_MAJOR tensors.
Layer make_layer(int S, int seed, std::vector<int> order = {}) {
    if (order.empty()) {
        for (int s = 0; s < S; ++s) {
            order.push_back(s);
        }
    }
    Layer layer;
    layer.slots.count = static_cast<std::uint16_t>(S);
    layer.experts.resize(S);
    for (int m = 0; m < 3; ++m) {
        const Base& b = coded_base(m);
        const std::uint32_t rows = m == 2 ? kDim : kInter;
        const std::uint32_t cols = m == 2 ? kInter : kDim;
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, static_cast<std::uint32_t>(S), rows * cols / 2048, 272}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::UINT32,
                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                tt::tt_metal::MemoryConfig{}));
        ttnn::Tensor t = ttnn::create_device_tensor(spec, &device());
        const auto row_bytes = static_cast<std::ptrdiff_t>(b.pages.size() / b.tile_rows);
        for (int s = 0; s < S; ++s) {
            const int rotation = (7 * order[s] + 3 * m + seed) % b.tile_rows;
            std::vector<std::byte> pages(b.pages.begin() + rotation * row_bytes, b.pages.end());
            pages.insert(pages.end(), b.pages.begin(), b.pages.begin() + rotation * row_bytes);
            ttnn::copy_to_device(
                device().mesh_command_queue(0),
                pages.data(),
                t,
                tt::tt_metal::BufferRegion(s * pages.size(), pages.size()));
            Matrix& e = m == 0 ? layer.experts[s].gate : m == 1 ? layer.experts[s].up : layer.experts[s].down;
            e = b.weights.shifted(32 * rotation);
        }
        (m == 0 ? layer.slots.gate : m == 1 ? layer.slots.up : layer.slots.down) = std::move(t);
    }
    for (int s = 0; s < S; ++s) {
        layer.ids.push_back(static_cast<std::int16_t>((5 * order[s] + 3 * seed) % 64));
    }
    return layer;
}

// The test model: per layer its slots; layer 4 has none (an all-CPU layer); layer 5 holds layer 2's experts in other
// slots.
struct Model {
    std::vector<Layer> layers;
    std::unique_ptr<HotExpertFfn> ffn;
};

Model& model() {
    static std::unique_ptr<Model> m;
    if (!m) {
        m = std::make_unique<Model>();
        m->layers.push_back(make_layer(8, 0));
        m->layers.push_back(make_layer(7, 1));
        m->layers.push_back(make_layer(6, 2));
        m->layers.push_back(make_layer(6, 3));
        m->layers.emplace_back();
        m->layers.push_back(make_layer(6, 2, {5, 3, 1, 4, 0, 2}));
        m->ffn = std::make_unique<HotExpertFfn>(device(), kMaxRows);
        std::vector<std::uint16_t> slots;
        for (const Layer& l : m->layers) {
            slots.push_back(l.slots.count);
        }
        m->ffn->allocate_scan(slots);
        test::dense::before_device_close([] { m.reset(); });
    }
    return *m;
}

// rows golden s2 ffn.x rows of layer 0 from position first, FP8-rounded: [rows, 5120].
std::vector<float> golden_x(int first, int rows) {
    static const test::dense::Golden golden = test::dense::Golden::open("s2");
    const auto x = golden.rows(0, "ffn.x", first, rows);
    return act_quant_fp8(std::span<const float>(x.data));
}

// picks for rows [0, rows): row r takes k slots starting at (r + start) % S, weights in (0, 0.5].
std::vector<HotPick> picks_for(const Layer& layer, int rows, int k, int start) {
    std::mt19937 rng(static_cast<unsigned>(rows * 100 + k * 10 + start));
    std::uniform_real_distribution<float> weight(0.01F, 0.5F);
    std::vector<HotPick> picks;
    const int S = layer.slots.count;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < k; ++j) {
            const int slot = (r + start + j) % S;
            picks.push_back({r, layer.ids[slot], static_cast<std::int16_t>(slot), weight(rng)});
        }
    }
    return picks;
}

// The emulation's row sums of the picks over x [rows, 5120].
std::vector<float> emulated(const Layer& layer, const std::vector<float>& x, std::span<const HotPick> picks) {
    const std::vector<Pick> emu = emulation_picks(picks, layer.experts);
    return row_sums(static_cast<int>(x.size() / kDim), emu, pick_outputs(x, emu));
}

// got [R, 5120] against the emulation on the used rows; every other row must be 0, and so must every row without
// picks.
void check_out(int layer_index, const std::vector<float>& got, const std::vector<float>& want, std::size_t picks) {
    std::size_t nonzero_elsewhere = 0;
    for (std::size_t i = want.size(); i < got.size(); ++i) {
        nonzero_elsewhere += got[i] != 0.0F;
    }
    CHECK(nonzero_elsewhere == 0);
    const std::span<const float> used(got.data(), want.size());
    if (picks == 0) {
        CHECK(std::all_of(used.begin(), used.end(), [](float v) { return v == 0.0F; }));
        return;
    }
    const Compared c = compare(used, want);
    MESSAGE(
        "layer ",
        layer_index,
        ": ",
        want.size() / kDim,
        " rows, ",
        picks,
        " picks: PCC ",
        c.pcc,
        ", rel L2 ",
        c.rel_l2);
    CHECK(c.pcc >= 0.9995);
    CHECK(c.rel_l2 <= 0.03);
}

std::vector<float> run_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model& m = model();
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, m.layers[layer_index].slots, device_x(x, R), picks, out);
    return to_host(out);
}

// Runs the call and checks it against the emulation.
void check_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model& m = model();
    const Layer& layer = m.layers[layer_index];
    const ttnn::Tensor x_device = device_x(x, R);
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, layer.slots, x_device, picks, out);
    check_out(layer_index, to_host(out), emulated(layer, x, picks), picks.size());
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("decode: one row with 0 to 6 picks") {
        const std::vector<float> x = golden_x(5, 1);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            for (int k = 0; k <= 6; ++k) {
                CAPTURE(k);
                check_call(layer, 32, x, picks_for(model().layers[layer], 1, k, k));
            }
        }
    }

    TEST_CASE("a layer without slots writes zeros") {
        const std::vector<float> x = golden_x(5, 1);
        check_call(4, 32, x, {});
    }

    TEST_CASE("score window: 16 rows with 6 picks each") {
        const std::vector<float> x = golden_x(20, 16);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call(layer, 32, x, picks_for(model().layers[layer], 16, 6, layer));
        }
    }

    TEST_CASE("other active slots after a call, eager and replayed from a trace: no stale places") {
        Model& m = model();
        const Layer& layer = m.layers[0];
        const std::vector<float> x = golden_x(40, 2);
        const std::vector<HotPick> first{
            {0, layer.ids[0], 0, 0.3F}, {0, layer.ids[1], 1, 0.2F}, {1, layer.ids[2], 2, 0.4F}};
        const std::vector<HotPick> second{{0, layer.ids[5], 5, 0.3F}, {1, layer.ids[7], 7, 0.25F}};
        const std::vector<float> want_first = emulated(layer, x, first);
        const std::vector<float> want_second = emulated(layer, x, second);
        const ttnn::Tensor x_device = device_x(x, 32);
        ttnn::Tensor out = device_out(32);
        SUBCASE("eager") {
            m.ffn->run(0, layer.slots, x_device, first, out);
            check_out(0, to_host(out), want_first, first.size());
            m.ffn->run(0, layer.slots, x_device, second, out);
            check_out(0, to_host(out), want_second, second.size());
            m.ffn->run(0, layer.slots, x_device, {}, out);
            check_out(0, to_host(out), want_second, 0);
        }
        SUBCASE("traced") {
            m.ffn->run(0, layer.slots, x_device, first, out);  // compiles every program before the capture
            auto& d = device();
            const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            m.ffn->enqueue(0, layer.slots, x_device, out);
            ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
            for (const auto* picks : {&second, &first}) {
                m.ffn->write_picks(0, 32, *picks);
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
                check_out(0, to_host(out), picks == &first ? want_first : want_second, picks->size());
            }
            ttnn::operations::trace::release_trace(&d, trace);
        }
    }

    // ~0.65 s quiet (load 4-8, io full avg60 5.5-9.5); before the emulation's AVX-512 clone 1.45 s (load 3-19, io
    // 5.3-6.9) and up to 14.6 s in a Quickcheck at load 51-76 (io full avg60 0.00); no faster version keeps its
    // coverage: the host fp32 emulation of 768 picks at 4 layers of distinct slot counts (8/7/6/6: 4, 4 and 3 passes),
    // the independent reference (005-SSD-STREAMING/DEVICE-CASES-OVER-10S-AT-LOAD-76).
    TEST_CASE("prefill chunk: 128 rows with 6 picks each, in several passes") {
        // Layer 0 has 8 slots: every slot gets 96 of the 128 rows, 2 groups of 128 rows fit a pass (2R = 256): 4
        // passes; layers 1-3 have 6 or 7.
        const std::vector<float> x = golden_x(0, kMaxRows);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call(layer, kMaxRows, x, picks_for(model().layers[layer], kMaxRows, 6, layer));
        }
    }

    TEST_CASE("a prefill chunk without picks writes zeros") {
        const std::vector<float> x = golden_x(0, kMaxRows);
        // device_out() fills out with 7s; the first call leaves passes in the prefill tables.
        (void)run_call(3, kMaxRows, x, picks_for(model().layers[3], kMaxRows, 6, 0));
        check_call(3, kMaxRows, x, {});
        check_call(4, kMaxRows, x, {});
    }

    TEST_CASE("prefill and the 32-row path agree on the same rows and picks") {
        Model& m = model();
        const Layer& layer = m.layers[2];
        const std::vector<float> x = golden_x(60, 16);
        const std::vector<HotPick> picks = picks_for(layer, 16, 6, 1);
        ttnn::Tensor scan_out = device_out(32);
        m.ffn->run(2, layer.slots, device_x(x, 32), picks, scan_out);
        ttnn::Tensor chunk_out = device_out(kMaxRows);
        m.ffn->run(2, layer.slots, device_x(x, kMaxRows), picks, chunk_out);
        const std::vector<float> a = to_host(scan_out);
        const std::vector<float> b = to_host(chunk_out);
        std::size_t same = 0;
        for (std::size_t i = 0; i < 16 * static_cast<std::size_t>(kDim); ++i) {
            same += a[i] == b[i];
        }
        // One FFN chain and the same summation order (ARCH § 5.2): the same bits.
        CHECK(same == 16 * static_cast<std::size_t>(kDim));
        CHECK(std::all_of(b.begin() + std::ptrdiff_t{16} * kDim, b.end(), [](float v) { return v == 0.0F; }));
    }

    TEST_CASE("prefill groups: a row's output is the same bits alone and among other rows' picks in its groups") {
        // 005-SSD-STREAMING/LAYER-SKIP (findings § 10 rule 12): rows a layer-skip prompt changes (the cone rows at
        // stale inputs) must not change a needed row's Hot sums through the grouped passes. Alone, each slot holds one
        // row (one group of 32); among the others ~96 rows a slot, several passes of 128-row groups.
        const std::vector<float> x = golden_x(0, kMaxRows);
        for (const int layer : {0, 3}) {
            CAPTURE(layer);
            const Layer& l = model().layers[layer];
            const std::vector<HotPick> all = picks_for(l, kMaxRows, 6, layer);
            for (const int t : {0, 77, kMaxRows - 1}) {
                CAPTURE(t);
                std::vector<HotPick> mine;
                for (const HotPick& p : all) {
                    if (p.row == t) {
                        mine.push_back(p);
                    }
                }
                REQUIRE(mine.size() == 6);
                const std::vector<float> alone = run_call(layer, kMaxRows, x, mine);
                const std::vector<float> among = run_call(layer, kMaxRows, x, all);
                const std::size_t at = static_cast<std::size_t>(t) * kDim;
                CHECK(
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    std::memcmp(among.data() + at, alone.data() + at, kDim * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("decode scan: a row's output is the same bits alone and among 31 other rows") {
        // 002-ENGINE/BATCH/MOE-ROWS: a row's Hot output must not depend on the other sessions' rows in the step.
        const std::vector<float> golden = golden_x(100, 32);
        const auto golden_row = [&](int g) {
            return std::span<const float>(golden).subspan(static_cast<std::size_t>(g) * kDim, kDim);
        };
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const Layer& l = model().layers[layer];
            const std::vector<HotPick> mine = picks_for(l, 1, 6, 0);
            const std::vector<float> alone =
                run_call(layer, 32, std::vector<float>(golden.begin(), golden.begin() + kDim), mine);
            const std::vector<HotPick> others = picks_for(l, 32, 6, layer);  // with 6+ picks each, every slot active
            for (const int t : {0, 17, 31}) {
                CAPTURE(t);
                std::vector<float> x(32 * static_cast<std::size_t>(kDim));
                for (int r = 0; r < 32; ++r) {
                    const auto src = golden_row(r == t ? 0 : r < t ? r + 1 : r);
                    std::copy(src.begin(), src.end(), x.begin() + static_cast<std::ptrdiff_t>(r) * kDim);
                }
                std::vector<HotPick> picks;
                for (HotPick p : mine) {
                    p.row = t;
                    picks.push_back(p);
                }
                for (const HotPick& p : others) {
                    if (p.row != t) {
                        picks.push_back(p);
                    }
                }
                const std::vector<float> among = run_call(layer, 32, x, picks);
                CHECK(
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    std::memcmp(
                        among.data() + static_cast<std::size_t>(t) * kDim, alone.data(), kDim * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE("a repeated call and permuted picks give the same bits") {
        const Layer& layer = model().layers[0];
        std::mt19937 rng(11);
        for (const auto [R, rows] : {std::pair{32, 1}, std::pair{32, 16}, std::pair{kMaxRows, kMaxRows}}) {
            CAPTURE(R);
            const std::vector<float> x = golden_x(3, rows);
            std::vector<HotPick> picks = picks_for(layer, rows, 6, 2);
            const std::vector<float> first = run_call(0, R, x, picks);
            CHECK(run_call(0, R, x, picks) == first);
            std::shuffle(picks.begin(), picks.end(), rng);
            CHECK(run_call(0, R, x, picks) == first);
        }
    }

    TEST_CASE("experts in other slots: the same bits per pick, rows within fp32 summation order") {
        // Layer 5 holds layer 2's experts: expert j of layer 2's slot j sits in layer 5's slot at(j).
        const Layer& two = model().layers[2];
        const Layer& five = model().layers[5];
        auto at = [&](int slot) {
            const auto it = std::find(five.ids.begin(), five.ids.end(), two.ids[slot]);
            REQUIRE(it != five.ids.end());
            return static_cast<std::int16_t>(it - five.ids.begin());
        };
        auto moved = [&](std::vector<HotPick> picks) {
            for (HotPick& p : picks) {
                p.slot = at(p.slot);
            }
            return picks;
        };
        for (const int R : {32, kMaxRows}) {
            CAPTURE(R);
            const std::vector<float> x = golden_x(9, 1);
            for (std::int16_t slot = 0; slot < 6; ++slot) {
                const std::vector<HotPick> one{{0, two.ids[slot], slot, 0.37F}};
                CHECK(run_call(2, R, x, one) == run_call(5, R, x, moved(one)));
            }
            const int rows = R == 32 ? 16 : kMaxRows;
            const std::vector<float> xs = golden_x(30, rows);
            const std::vector<HotPick> picks = picks_for(two, rows, 6, 4);
            const std::vector<float> a = run_call(2, R, xs, picks);
            const std::vector<float> b = run_call(5, R, xs, moved(picks));
            double worst = 0;
            for (int r = 0; r < rows; ++r) {
                const auto row = [&](const std::vector<float>& v) {
                    return std::span(v).subspan(static_cast<std::size_t>(r) * kDim, kDim);
                };
                worst = std::max(worst, rel_l2(row(b), row(a)));
            }
            MESSAGE("R ", R, ": largest row rel. L2 between the two placements ", worst);
            CHECK(worst <= 1e-5);
        }
    }

    TEST_CASE("300 calls of mixed shapes leave the allocator's totals unchanged") {
        // Per layer one pick set per shape, so that the warm-up compiles every program the calls use (a program's
        // first run allocates its kernel binaries); the calls then cycle through layers and shapes: 1 in 25 a
        // 128-row prefill chunk, 1 in 5 a 16-row window, the rest decode with 0-6 picks. 25 and 5 are coprime with
        // the 6 layers, so each layer gets every shape.
        // 300 calls, not DEVEXP Acceptance 4's 1,000: every layer x shape x pick count several times
        // (002-ENGINE/DEVEXP-1000-CALLS-OVER-5S).
        constexpr int kCalls = 300;
        Model& m = model();
        struct Sets {
            std::vector<std::vector<HotPick>> decode;  // by pick count
            std::vector<HotPick> window, chunk;
        };
        std::vector<Sets> sets;
        for (const Layer& l : m.layers) {
            Sets s;
            const int most = std::min<int>(6, l.slots.count);
            for (int k = 0; k <= most; ++k) {
                s.decode.push_back(picks_for(l, 1, k, k));
            }
            s.window = picks_for(l, 16, most, 1);
            s.chunk = picks_for(l, kMaxRows, most, 2);
            sets.push_back(std::move(s));
        }
        const ttnn::Tensor x32 = device_x(golden_x(0, 16), 32);
        const ttnn::Tensor x_chunk = device_x(golden_x(0, kMaxRows), kMaxRows);
        ttnn::Tensor out32 = device_out(32);
        ttnn::Tensor out_chunk = device_out(kMaxRows);
        auto call = [&](int i) {
            const int layer = i % static_cast<int>(m.layers.size());
            const Sets& s = sets[layer];
            const SlotTensors& slots = m.layers[layer].slots;
            if (i % 25 == 0) {
                m.ffn->run(layer, slots, x_chunk, s.chunk, out_chunk);
            } else if (i % 5 == 0) {
                m.ffn->run(layer, slots, x32, s.window, out32);
            } else {
                m.ffn->run(layer, slots, x32, s.decode[(i / 6) % s.decode.size()], out32);
            }
        };
        for (int layer = 0; layer < static_cast<int>(m.layers.size()); ++layer) {
            m.ffn->run(layer, m.layers[layer].slots, x32, sets[layer].window, out32);
            m.ffn->run(layer, m.layers[layer].slots, x_chunk, sets[layer].chunk, out_chunk);
        }
        test::dense::expect_no_allocation(device(), [&] {
            for (int i = 0; i < kCalls; ++i) {
                call(i);
            }
        });
    }
}

TEST_SUITE("device") {
    TEST_CASE("scan_bytes equals what allocate_scan takes for a layer of 7 slots") {
        // max_rows 32: no prefill buffers or tables. The layer's mask and weights tables are measured by allocating
        // tensors of their specs; the rest of allocate_scan's allocation is the scan buffers.
        constexpr std::uint32_t kSlots = 7;
        auto& d = device();
        std::size_t scan_alloc = 0;
        {
            HotExpertFfn ffn(d, 32);
            const auto [b, a] = test::dense::allocation_around(
                d, [&] { ffn.allocate_scan(std::vector<std::uint16_t>{kSlots}); }, "allocate_scan");
            scan_alloc = a.dram - b.dram;
        }
        std::size_t tables = 0;
        {
            std::vector<ttnn::Tensor> held;
            const auto [b, a] = test::dense::allocation_around(
                d,
                [&] {
                    held.push_back(ttnn::create_device_tensor(
                        tt::tt_metal::TensorSpec(
                            ttnn::Shape({1, 1, 1, kSlots}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::BFLOAT16,
                                tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                tt::tt_metal::MemoryConfig{})),
                        &d));
                    held.push_back(ttnn::create_device_tensor(
                        tt::tt_metal::TensorSpec(
                            ttnn::Shape({1, kSlots, 32, 1}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::FLOAT32,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                tt::tt_metal::MemoryConfig{})),
                        &d));
                },
                "the tables");
            tables = a.dram - b.dram;
        }
        // The allocator's unit, measured: total_allocated_bytes may count one bank's share of an interleaved buffer
        // (it does here), exact for the scan buffers, whole pages per bank at any slot count (72 and 160 tiles per
        // slot).
        const std::size_t banks = d.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        std::size_t unit = 0;
        {
            ttnn::Tensor probe;
            const auto [b, a] = test::dense::allocation_around(
                d,
                [&] {
                    probe = ttnn::create_device_tensor(
                        tt::tt_metal::TensorSpec(
                            ttnn::Shape({1, 1, 32, 32 * static_cast<std::uint32_t>(banks)}),
                            tt::tt_metal::TensorLayout(
                                ttnn::DataType::FLOAT32,
                                tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                                tt::tt_metal::MemoryConfig{})),
                        &d);
                },
                "one fp32 tile per bank");
            const std::size_t probe_bytes = a.dram - b.dram;
            REQUIRE((probe_bytes == 4096 || probe_bytes == 4096 * banks));
            unit = 4096 * banks / probe_bytes;
        }
        MESSAGE("allocate_scan ", scan_alloc, ", tables ", tables, ", unit x", unit);
        CHECK((scan_alloc - tables) * unit == HotExpertFfn::scan_bytes(kSlots));
    }

    TEST_CASE("each extra prefill table set takes prefill_table_bytes") {
        // Three sets against one at max_rows 128, the same largest layer: the difference is two sets' tables. The
        // budget's unit is free bytes per bank × banks; total_allocated_bytes counts one bank's share here.
        constexpr std::uint16_t kSlots = 7;
        auto& d = device();
        const std::size_t banks = d.allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        const auto taken = [&](int sets) {
            HotExpertFfn ffn(d, kMaxRows);
            const auto [b, a] = test::dense::allocation_around(
                d, [&] { ffn.allocate_scan(std::vector<std::uint16_t>{kSlots, 3}, sets); }, "allocate_scan");
            return a.dram - b.dram;
        };
        (void)taken(1);  // a first zeros_like in the process compiles its program, whose binary stays in DRAM
        const std::size_t one = taken(1), three = taken(3);
        HotExpertFfn ffn(d, kMaxRows);
        MESSAGE("one set ", one, ", three sets ", three, ", a set ", ffn.prefill_table_bytes(kSlots));
        CHECK((three - one) * banks == 2 * ffn.prefill_table_bytes(kSlots));
        CHECK(ffn.prefill_table_bytes(0) == 0);
        CHECK(HotExpertFfn(d, 32).prefill_table_bytes(kSlots) == 0);
    }
}

TEST_SUITE("device") {
    TEST_CASE("table sets: three chunks' tables written back to back, each chunk's sum as its own call") {
        // A Prefill Sweep's layer (docs/architecture.md § 10.7): every chunk's write_picks before the first enqueue,
        // each chunk in its own set, against the one-set FFN's run of that chunk alone, bit for bit.
        constexpr int kSets = 3;
        Model& m = model();
        const Layer& layer = m.layers[0];
        HotExpertFfn ffn(device(), kMaxRows);
        std::vector<std::uint16_t> slots;
        for (const Layer& l : m.layers) {
            slots.push_back(l.slots.count);
        }
        ffn.allocate_scan(slots, kSets);
        const std::vector<float> x = golden_x(0, kMaxRows);
        const ttnn::Tensor x_device = device_x(x, kMaxRows);
        std::vector<std::vector<HotPick>> picks;
        for (int c = 0; c < kSets; ++c) {
            picks.push_back(picks_for(layer, kMaxRows - (16 * c), 6 - c, 3 * c));  // other rows, ranks and slots
        }
        for (int c = 0; c < kSets; ++c) {
            CHECK(ffn.write_picks(0, kMaxRows, picks[c], c) == 4);
        }
        std::vector<ttnn::Tensor> outs;
        for (int c = 0; c < kSets; ++c) {
            outs.push_back(device_out(kMaxRows));
            ffn.enqueue(0, layer.slots, x_device, outs.back(), c);
        }
        for (int c = 0; c < kSets; ++c) {
            CAPTURE(c);
            ttnn::Tensor alone = device_out(kMaxRows);
            m.ffn->run(0, layer.slots, x_device, picks[c], alone);
            CHECK(to_host(outs[c]) == to_host(alone));
        }
        CHECK_THROWS_AS(ffn.write_picks(0, kMaxRows, picks[0], kSets), std::out_of_range);
        CHECK_THROWS_AS(ffn.write_picks(0, 32, {}, 1), std::out_of_range);
        ttnn::Tensor out = device_out(kMaxRows);
        CHECK_THROWS_AS(ffn.enqueue(0, layer.slots, x_device, out, -1), std::out_of_range);
    }
}

TEST_SUITE("device") {
    TEST_CASE("decode device time, printed: a traced call with 0 and 6 active slots") {
        // Not a bound: the numbers of docs/architecture.md § 5.2 (Debug packages; trace replays, so no host time).
        Model& m = model();
        auto& d = device();
        const ttnn::Tensor x = device_x(golden_x(5, 1), 32);
        ttnn::Tensor out = device_out(32);
        for (const int layer : {0, 1}) {
            const Layer& l = m.layers[layer];
            m.ffn->run(layer, l.slots, x, picks_for(l, 1, 6, 0), out);
            const auto trace = ttnn::operations::trace::begin_trace_capture(&d, ttnn::QueueId(0));
            m.ffn->enqueue(layer, l.slots, x, out);
            ttnn::operations::trace::end_trace_capture(&d, trace, ttnn::QueueId(0));
            double us[2] = {};
            for (const int k : {0, 6}) {
                m.ffn->write_picks(layer, 32, picks_for(l, 1, k, 0));
                ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), true);
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) {
                    ttnn::operations::trace::execute_trace(&d, trace, ttnn::QueueId(0), false);
                }
                tt::tt_metal::distributed::Finish(d.mesh_command_queue(0));
                us[k == 6] =
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 20;
            }
            ttnn::operations::trace::release_trace(&d, trace);
            MESSAGE(
                "layer ",
                layer,
                " (",
                l.slots.count,
                " slots, Coded Form): ",
                us[0],
                " us with 0 active, ",
                us[1],
                " us with 6 active: ",
                (us[1] - us[0]) / 6,
                " us per active slot");
        }
    }
}

TEST_SUITE("long") {
    TEST_CASE("prefill chunk of DENSE's prefill rows (2,048) with 6 picks each") {
        Model& m = model();
        const int R = dense::Config{}.chunk_tokens;
        HotExpertFfn ffn(device(), R);
        std::vector<std::uint16_t> slots;
        slots.reserve(m.layers.size());
        for (const Layer& l : m.layers) {
            slots.push_back(l.slots.count);
        }
        ffn.allocate_scan(slots);
        // s2's 200 prefill rows, repeated.
        const std::vector<float> distinct = golden_x(0, 200);
        std::vector<float> x;
        while (x.size() < static_cast<std::size_t>(R) * kDim) {
            x.insert(
                x.end(),
                distinct.begin(),
                distinct.begin() + static_cast<std::ptrdiff_t>(
                                       std::min(distinct.size(), static_cast<std::size_t>(R) * kDim - x.size())));
        }
        for (const int layer : {0, 2}) {
            CAPTURE(layer);
            const Layer& l = m.layers[layer];
            const std::vector<HotPick> picks = picks_for(l, R, 6, layer);
            ttnn::Tensor out = device_out(R);
            ffn.run(layer, l.slots, device_x(x, R), picks, out);
            check_out(layer, to_host(out), emulated(l, x, picks), picks.size());
        }
    }
}
