// SPDX-License-Identifier: Apache-2.0

// HotExpertFfn and CodedHotExpertFfn on synthetic slots at real shapes against the host emulation (002-ENGINE/DEVEXP
// acceptance 1, 3, 4; 004-IQUANTS/CODED-FFN). Native Form: weights N(0, 0.02) rounded to FP4 values per 16 along K,
// as the Device Variants (ARCH's LoFi is exact only on those), packed by tt-metal once per (format, matrix). Coded
// Form: N(0, 0.02) rounded per 32 (its scale block), packed by pack_coded once per matrix. Slot s of a matrix holds
// those pages rotated by a slot-specific number of tile rows, a distinct expert; each form's reference is the
// emulation on the host decode of its own pages. Inputs are golden s2 ffn.x rows, FP8-rounded. Each case of both
// forms is a TEST_CASE_TEMPLATE over NativeForm and CodedForm.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <future>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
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
#include "ttiom/devexp/coded_hot_expert_ffn.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"

using namespace ttiom;
using namespace ttiom::test::devexp;
using ttiom::test::dense::device;

namespace {

constexpr int kMaxRows = 128;

// One packing of an FP4-valued N(0, 0.02) matrix, gate and up [2304, 5120], down [5120, 2304]: its pages and their
// host decode.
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

// tt-metal's packing in format.
Base make_base(TensixFormat format, int matrix) {
    const int rows = matrix == 2 ? kDim : kInter;
    const int cols = matrix == 2 ? kInter : kDim;
    std::vector<float> w = normal_weights(rows, cols, static_cast<unsigned>(10 * matrix + static_cast<int>(format)));
    round_fp4_per16(w);
    std::vector<std::byte> pages = pack(w, format, rows, cols);
    Matrix m = unpack(pages, format, rows, cols);
    return Base{std::move(pages), std::move(m), rows / 32};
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

// The six packings, built on six threads once (~1 s each). The device opens on this thread first: the packers
// would otherwise create tt-metal's MetalContext, and take UMD's chip mutex, on a worker thread.
const Base& base(TensixFormat format, int matrix) {
    static const std::vector<Base> bases = [] {
        (void)device();
        std::vector<std::future<Base>> built;
        for (const TensixFormat f : {TensixFormat::bfp8_b, TensixFormat::bfp4_b}) {
            for (int m = 0; m < 3; ++m) {
                built.push_back(std::async(std::launch::async, make_base, f, m));
            }
        }
        std::vector<Base> out;
        out.reserve(built.size());
        for (auto& b : built) {
            out.push_back(b.get());
        }
        return out;
    }();
    return bases[(format == TensixFormat::bfp8_b ? 0 : 3) + matrix];
}

// The three Coded Form packings, built on three threads once.
const Base& coded_base(int matrix) {
    static const std::vector<Base> bases = [] {
        std::vector<std::future<Base>> built;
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
// rotation(j) tile rows, and its id is id(j). Native Form: the bases of formats gate_up and down, in TILE tensors
// of those formats. Coded Form: the Coded Form bases in [1, S, 5760, 272] UINT32 ROW_MAJOR tensors, the formats
// unused.
Layer make_layer(bool coded, int S, TensixFormat gate_up, TensixFormat down, int seed, std::vector<int> order) {
    if (order.empty()) {
        for (int s = 0; s < S; ++s) {
            order.push_back(s);
        }
    }
    Layer layer;
    layer.slots.count = static_cast<std::uint16_t>(S);
    layer.slots.form = coded ? ExpertForm::coded : ExpertForm::native;
    const std::array<TensixFormat, 3> formats{gate_up, gate_up, down};
    if (!coded) {
        layer.slots.formats = formats;
    }
    layer.experts.resize(S);
    for (int m = 0; m < 3; ++m) {
        const Base& b = coded ? coded_base(m) : base(formats[m], m);
        const std::uint32_t rows = m == 2 ? kDim : kInter;
        const std::uint32_t cols = m == 2 ? kInter : kDim;
        const auto spec = coded ? tt::tt_metal::TensorSpec(
                                      ttnn::Shape({1, static_cast<std::uint32_t>(S), rows * cols / 2048, 272}),
                                      tt::tt_metal::TensorLayout(
                                          ttnn::DataType::UINT32,
                                          tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR),
                                          tt::tt_metal::MemoryConfig{}))
                                : tt::tt_metal::TensorSpec(
                                      ttnn::Shape({1, static_cast<std::uint32_t>(S), rows, cols}),
                                      tt::tt_metal::TensorLayout(
                                          to_data_type(formats[m]),
                                          tt::tt_metal::PageConfig(ttnn::Layout::TILE),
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

// The two implementations under test: the FFN class, its slot form and the template's name.
struct NativeForm {
    using Ffn = HotExpertFfn;
    static constexpr bool coded = false;
};
struct CodedForm {
    using Ffn = CodedHotExpertFfn;
    static constexpr bool coded = true;
};

}  // namespace

TYPE_TO_STRING_AS("Native", NativeForm);
TYPE_TO_STRING_AS("Coded", CodedForm);

namespace {

// The test model of a form: per layer its slots and formats; layer 4 has none (an all-CPU layer); layer 5 holds
// layer 2's experts in other slots. In Coded Form every layer's slots are Coded Form, and the formats column has no
// meaning.
template <class F>
struct Model {
    std::vector<Layer> layers;
    std::unique_ptr<typename F::Ffn> ffn;
};

template <class F>
Model<F>& model() {
    static std::unique_ptr<Model<F>> m;
    if (!m) {
        m = std::make_unique<Model<F>>();
        const auto layer = [](int S, TensixFormat gate_up, TensixFormat down, int seed, std::vector<int> order = {}) {
            return make_layer(F::coded, S, gate_up, down, seed, std::move(order));
        };
        m->layers.push_back(layer(8, TensixFormat::bfp8_b, TensixFormat::bfp8_b, 0));
        m->layers.push_back(layer(7, TensixFormat::bfp4_b, TensixFormat::bfp4_b, 1));
        m->layers.push_back(layer(6, TensixFormat::bfp4_b, TensixFormat::bfp8_b, 2));
        m->layers.push_back(layer(6, TensixFormat::bfp8_b, TensixFormat::bfp4_b, 3));
        m->layers.emplace_back();
        m->layers.back().slots.form = F::coded ? ExpertForm::coded : ExpertForm::native;
        m->layers.push_back(layer(6, TensixFormat::bfp4_b, TensixFormat::bfp8_b, 2, {5, 3, 1, 4, 0, 2}));
        m->ffn = std::make_unique<typename F::Ffn>(device(), kMaxRows);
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

template <class F>
std::vector<float> run_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model<F>& m = model<F>();
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, m.layers[layer_index].slots, device_x(x, R), picks, out);
    return to_host(out);
}

// Runs the call and checks it against the emulation.
template <class F>
void check_call(int layer_index, int R, const std::vector<float>& x, std::span<const HotPick> picks) {
    Model<F>& m = model<F>();
    const Layer& layer = m.layers[layer_index];
    const ttnn::Tensor x_device = device_x(x, R);
    ttnn::Tensor out = device_out(R);
    m.ffn->run(layer_index, layer.slots, x_device, picks, out);
    check_out(layer_index, to_host(out), emulated(layer, x, picks), picks.size());
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE_TEMPLATE("decode: one row with 0 to 6 picks, every layer format", F, NativeForm, CodedForm) {
        const std::vector<float> x = golden_x(5, 1);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            for (int k = 0; k <= 6; ++k) {
                CAPTURE(k);
                check_call<F>(layer, 32, x, picks_for(model<F>().layers[layer], 1, k, k));
            }
        }
    }

    TEST_CASE_TEMPLATE("a layer without slots writes zeros", F, NativeForm, CodedForm) {
        const std::vector<float> x = golden_x(5, 1);
        check_call<F>(4, 32, x, {});
    }

    TEST_CASE_TEMPLATE("score window: 16 rows with 6 picks each, every layer format", F, NativeForm, CodedForm) {
        const std::vector<float> x = golden_x(20, 16);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call<F>(layer, 32, x, picks_for(model<F>().layers[layer], 16, 6, layer));
        }
    }

    TEST_CASE_TEMPLATE(
        "other active slots after a call, eager and replayed from a trace: no stale places", F, NativeForm, CodedForm) {
        Model<F>& m = model<F>();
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

    TEST_CASE_TEMPLATE(
        "prefill chunk: 128 rows with 6 picks each, in several passes, every layer format", F, NativeForm, CodedForm) {
        // Layer 0 has 8 slots: every slot gets 96 of the 128 rows, 2 groups of 128 rows fit a pass (2R = 256): 4
        // passes; layers 1-3 have 6 or 7.
        const std::vector<float> x = golden_x(0, kMaxRows);
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            check_call<F>(layer, kMaxRows, x, picks_for(model<F>().layers[layer], kMaxRows, 6, layer));
        }
    }

    TEST_CASE_TEMPLATE("a prefill chunk without picks writes zeros", F, NativeForm, CodedForm) {
        const std::vector<float> x = golden_x(0, kMaxRows);
        // device_out() fills out with 7s; the first call leaves passes in the prefill tables.
        (void)run_call<F>(3, kMaxRows, x, picks_for(model<F>().layers[3], kMaxRows, 6, 0));
        check_call<F>(3, kMaxRows, x, {});
        check_call<F>(4, kMaxRows, x, {});
    }

    TEST_CASE_TEMPLATE("prefill and the 32-row path agree on the same rows and picks", F, NativeForm, CodedForm) {
        Model<F>& m = model<F>();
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

    TEST_CASE("decode scan: a row's output is the same bits alone and among 31 other rows") {
        // 002-ENGINE/BATCH/MOE-ROWS: a row's Hot output must not depend on the other sessions' rows in the step.
        // Native Form only: Coded Form's is 004-IQUANTS/CODED-BATCH's.
        using F = NativeForm;
        const std::vector<float> golden = golden_x(100, 32);
        const auto golden_row = [&](int g) {
            return std::span<const float>(golden).subspan(static_cast<std::size_t>(g) * kDim, kDim);
        };
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const Layer& l = model<F>().layers[layer];
            const std::vector<HotPick> mine = picks_for(l, 1, 6, 0);
            const std::vector<float> alone =
                run_call<F>(layer, 32, std::vector<float>(golden.begin(), golden.begin() + kDim), mine);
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
                const std::vector<float> among = run_call<F>(layer, 32, x, picks);
                CHECK(
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    std::memcmp(
                        among.data() + static_cast<std::size_t>(t) * kDim, alone.data(), kDim * sizeof(float)) == 0);
            }
        }
    }

    TEST_CASE_TEMPLATE("a repeated call and permuted picks give the same bits", F, NativeForm, CodedForm) {
        const Layer& layer = model<F>().layers[0];
        std::mt19937 rng(11);
        for (const auto [R, rows] : {std::pair{32, 1}, std::pair{32, 16}, std::pair{kMaxRows, kMaxRows}}) {
            CAPTURE(R);
            const std::vector<float> x = golden_x(3, rows);
            std::vector<HotPick> picks = picks_for(layer, rows, 6, 2);
            const std::vector<float> first = run_call<F>(0, R, x, picks);
            CHECK(run_call<F>(0, R, x, picks) == first);
            std::shuffle(picks.begin(), picks.end(), rng);
            CHECK(run_call<F>(0, R, x, picks) == first);
        }
    }

    TEST_CASE_TEMPLATE(
        "experts in other slots: the same bits per pick, rows within fp32 summation order", F, NativeForm, CodedForm) {
        // Layer 5 holds layer 2's experts: expert j of layer 2's slot j sits in layer 5's slot at(j).
        const Layer& two = model<F>().layers[2];
        const Layer& five = model<F>().layers[5];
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
                CHECK(run_call<F>(2, R, x, one) == run_call<F>(5, R, x, moved(one)));
            }
            const int rows = R == 32 ? 16 : kMaxRows;
            const std::vector<float> xs = golden_x(30, rows);
            const std::vector<HotPick> picks = picks_for(two, rows, 6, 4);
            const std::vector<float> a = run_call<F>(2, R, xs, picks);
            const std::vector<float> b = run_call<F>(5, R, xs, moved(picks));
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

    TEST_CASE_TEMPLATE("300 calls of mixed shapes leave the allocator's totals unchanged", F, NativeForm, CodedForm) {
        // Per layer one pick set per shape, so that the warm-up compiles every program the calls use (a program's
        // first run allocates its kernel binaries); the calls then cycle through layers and shapes: 1 in 25 a
        // 128-row prefill chunk, 1 in 5 a 16-row window, the rest decode with 0-6 picks. 25 and 5 are coprime with
        // the 6 layers, so each layer gets every shape.
        // 300 calls, not DEVEXP Acceptance 4's 1,000: every layer x shape x pick count several times
        // (002-ENGINE/DEVEXP-1000-CALLS-OVER-5S).
        constexpr int kCalls = 300;
        Model<F>& m = model<F>();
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
    TEST_CASE_TEMPLATE("scan_bytes equals what allocate_scan takes for a layer of 7 slots", F, NativeForm, CodedForm) {
        // max_rows 32: no prefill buffers or tables. The layer's mask and weights tables are measured by allocating
        // tensors of their specs; the rest of allocate_scan's allocation is the scan buffers.
        constexpr std::uint32_t kSlots = 7;
        auto& d = device();
        std::size_t scan_alloc = 0;
        {
            typename F::Ffn ffn(d, 32);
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
        CHECK((scan_alloc - tables) * unit == F::Ffn::scan_bytes(kSlots));
    }

    TEST_CASE_TEMPLATE("the other form's slot tensors are refused", F, NativeForm, CodedForm) {
        Model<F>& m = model<F>();
        SlotTensors other = m.layers[0].slots;
        other.form = F::coded ? ExpertForm::native : ExpertForm::coded;
        const ttnn::Tensor x = device_x(golden_x(5, 1), 32);
        ttnn::Tensor out = device_out(32);
        const std::vector<HotPick> picks = picks_for(m.layers[0], 1, 2, 0);
        CHECK_THROWS_AS(m.ffn->run(0, other, x, picks, out), std::invalid_argument);
        CHECK_THROWS_AS(m.ffn->enqueue(0, other, x, out), std::invalid_argument);
        const std::vector<float> got = to_host(out);
        CHECK(std::all_of(got.begin(), got.end(), [](float v) { return v == 7.0F; }));  // nothing enqueued
    }
}

TEST_SUITE("device") {
    TEST_CASE_TEMPLATE(
        "decode device time, printed: a traced call with 0 and 6 active slots", F, NativeForm, CodedForm) {
        // Not a bound: the numbers of docs/architecture.md § 5.2 (Debug packages; trace replays, so no host time).
        Model<F>& m = model<F>();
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
                " slots, ",
                std::string(
                    F::coded     ? "Coded Form"
                    : layer == 0 ? "bfp8_b"
                                 : "bfp4_b"),
                "): ",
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
        using F = NativeForm;  // Coded Form's is optional (004-IQUANTS/CODED-FFN exclusions)
        Model<F>& m = model<F>();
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
