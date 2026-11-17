// SPDX-License-Identifier: Apache-2.0

// HotExpertFfn on the real Device Pack ($TTIOM_MODEL_DIR) against the golden sets s1 and s2 (002-ENGINE/DEVEXP
// acceptance 5, 6), and CodedHotExpertFfn the same way on the Coded Pack (004-IQUANTS/CODED-FFN). Per layer, the
// experts the tested rows pick are placed into 33 slots through ExpertCache, group by group (a fresh cache per group,
// load i in slot i); per group, the placed picks run on the device and in the emulation on the host decode of the
// same pages, against the golden routed.each. Each case exits 77 while the Model Directory has no manifest.json, a
// Coded case also without coded-pack.gguf.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "act_quant.hpp"
#include "coded.hpp"
#include "device_fixture.hpp"
#include "devexp_test.hpp"
#include "emulation.hpp"
#include "golden.hpp"
#include "test_paths.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/devexp/coded_hot_expert_ffn.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

using namespace ttiom;
using namespace ttiom::test::devexp;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;

namespace {

constexpr int kLayers = 40;
constexpr int kSlots = 33;       // the largest real S_l (docs/architecture.md § 5.1)
constexpr int kChunkRows = 224;  // s2's 200 prefill rows in one chunk, a multiple of 32
constexpr int kPicks = 6;

const std::filesystem::path& model_path() {
    static const std::filesystem::path path = [] {
        const auto p = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(p / "manifest.json")) {
            std::cerr << "skipped: no " << (p / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return p;
    }();
    return path;
}

const DevicePack& model_pack() {
    static const DevicePack pack = DevicePack::open(model_path() / "device-pack.gguf");
    return pack;
}

const CodedPack& coded_pack() {
    static const CodedPack pack = [] {
        const auto path = model_path() / "coded-pack.gguf";
        if (!std::filesystem::exists(path)) {
            std::cerr << "skipped: no " << path.string() << "; run ttiom-convert coded-pack\n";
            std::exit(77);
        }
        return CodedPack::open(path, model_pack());
    }();
    return pack;
}

template <class Ffn>
Ffn& ffn() {
    static std::unique_ptr<Ffn> f;
    if (!f) {
        f = std::make_unique<Ffn>(device(), kChunkRows);
        f->allocate_scan(std::vector<std::uint16_t>(kLayers, kSlots));
        test::dense::before_device_close([] { f.reset(); });
    }
    return *f;
}

// One device call's rows of one layer: x FP8-rounded, the golden picks, weights and routed.each.
struct Call {
    std::string what;
    int R = 32;
    int rows = 0;
    std::vector<float> x;             // [rows, 5120]
    std::vector<std::int64_t> picks;  // [rows, 6] expert ids, golden pick order
    std::vector<float> weights;       // [rows, 6]
    std::vector<float> each;          // [rows, 6, 5120]: w2's output per pick, weighted
};

Call read_call(const Golden& g, int layer, std::string what, int R, std::int64_t first, int rows) {
    REQUIRE_MESSAGE(g.holds(layer, "routed.each", first, rows), g.set(), " layer ", layer, " lacks routed.each");
    Call c;
    c.what = g.set() + " " + std::move(what);
    c.R = R;
    c.rows = rows;
    c.x = act_quant_fp8(std::span<const float>(g.rows(layer, "ffn.x", first, rows).data));
    c.picks = g.index_rows(layer, "router.picks", first, rows).data;
    c.weights = g.rows(layer, "router.weights", first, rows).data;
    c.each = g.rows(layer, "routed.each", first, rows).data;
    REQUIRE(c.picks.size() == static_cast<std::size_t>(rows) * kPicks);
    REQUIRE(c.each.size() == static_cast<std::size_t>(rows) * kPicks * kDim);
    return c;
}

// The decode steps (one row each); with a window, 16 teacher-forced rows (s1's prompt, s2's last 16 prompt
// rows) in the 32-row shape; with a chunk, s2's prompt as one prefill chunk.
std::vector<Call> calls(int layer, bool window_and_chunk) {
    static const Golden s1 = Golden::open("s1");
    static const Golden s2 = Golden::open("s2");
    std::vector<Call> out;
    for (const Golden* g : {&s1, &s2}) {
        for (int k = 0; k < g->n_decode(); ++k) {
            out.push_back(read_call(*g, layer, "decode " + std::to_string(k), 32, g->n_tokens() + k, 1));
        }
        if (window_and_chunk) {
            REQUIRE(g->n_tokens() >= 16);
            out.push_back(read_call(*g, layer, "window", 32, g->n_tokens() - 16, 16));
        }
    }
    if (window_and_chunk) {
        REQUIRE(s2.n_tokens() <= kChunkRows);
        out.push_back(read_call(s2, layer, "chunk", kChunkRows, 0, static_cast<int>(s2.n_tokens())));
    }
    return out;
}

Expert unpack_native(int layer, int expert) {
    const PackExpert& e = model_pack().expert(layer, expert);
    Expert out;
    for (int m = 0; m < 3; ++m) {
        const PackTensor& t = e.matrices[m];
        io::AlignedBuffer buf;
        const auto pages = model_pack().read(t.bytes, buf);
        const Matrix w = unpack(pages, t.format, static_cast<int>(t.shape[1]), static_cast<int>(t.shape[2]));
        (m == 0 ? out.gate : m == 1 ? out.up : out.down) = w;
    }
    return out;
}

Expert decode_coded_expert(int layer, int expert) {
    const CodedExpert& e = coded_pack().expert(layer, expert);
    Expert out;
    for (int m = 0; m < 3; ++m) {
        const CodedMatrix& t = e.matrices[m];
        io::AlignedBuffer buf;
        const Matrix w = decode_coded(coded_pack().read(t.bytes, buf), static_cast<int>(t.n), static_cast<int>(t.k));
        (m == 0 ? out.gate : m == 1 ? out.up : out.down) = w;
    }
    return out;
}

// The two implementations: the FFN, the cache of their pack, the host decode of an expert's pages and the per-pick
// bound (Native Form: 0.05 in bfp8_b-only layers, 0.5 where a bfp4_b matrix rounds the weights again; Coded Form is
// the checkpoint's FP4 values exactly, 0.05 everywhere).
struct NativeForm {
    static HotExpertFfn& ffn() { return ::ffn<HotExpertFfn>(); }
    static std::unique_ptr<ExpertCache> cache(const placement::Placement& placement) {
        return std::make_unique<ExpertCache>(device(), model_pack(), placement, ExpertCacheConfig{});
    }
    static std::map<int, Expert> experts(int layer, const std::vector<int>& group) {
        std::map<int, Expert> out;
        for (const int e : group) {
            out.emplace(e, unpack_native(layer, e));
        }
        return out;
    }
    static double pick_bound(bool bfp8_only) { return bfp8_only ? 0.05 : 0.5; }
};

struct CodedForm {
    static CodedHotExpertFfn& ffn() { return ::ffn<CodedHotExpertFfn>(); }
    static std::unique_ptr<ExpertCache> cache(const placement::Placement& placement) {
        return std::make_unique<ExpertCache>(device(), coded_pack(), placement, ExpertCacheConfig{});
    }
    // On up to 16 threads: one-threaded, decode_coded held these cases at one core (coded full a 199 s, against
    // full a's 57 s).
    static std::map<int, Expert> experts(int layer, const std::vector<int>& group) {
        std::vector<Expert> decoded(group.size());
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        for (std::size_t t = 0; t < std::min<std::size_t>(16, group.size()); ++t) {
            threads.emplace_back([&] {
                for (std::size_t i = next++; i < group.size(); i = next++) {
                    decoded[i] = decode_coded_expert(layer, group[i]);
                }
            });
        }
        for (std::thread& t : threads) {
            t.join();
        }
        std::map<int, Expert> out;
        for (std::size_t i = 0; i < group.size(); ++i) {
            out.emplace(group[i], std::move(decoded[i]));
        }
        return out;
    }
    static double pick_bound(bool /*bfp8_only*/) { return 0.05; }
};

struct Stats {
    double sum = 0, max = 0;
    std::size_t n = 0;
    void add(double v) {
        sum += v;
        max = std::max(max, v);
        ++n;
    }
    std::string text() const {
        return n == 0 ? "none"
                      : "mean " + std::to_string(sum / static_cast<double>(n)) + ", max " + std::to_string(max) + " (" +
                            std::to_string(n) + ")";
    }
};

struct Totals {
    Stats emulation_pick[2], device_row[2];  // [0] bfp8_b-only layers, [1] layers with a bfp4_b matrix (Device Pack)
    std::size_t rows = 0, over_margin = 0;   // rows with placed picks; of them, device > emulation + 0.02
};

// Every call of one layer, group by group.
template <class F>
void check_layer(int layer, const std::vector<Call>& layer_calls, Totals& totals) {
    CAPTURE(layer);
    const PackExpert& first = model_pack().expert(layer, 0);
    const bool bfp8_only = std::all_of(first.matrices.begin(), first.matrices.end(), [](const PackTensor& t) {
        return t.format == TensixFormat::bfp8_b;
    });
    const double pick_bound = F::pick_bound(bfp8_only);
    const int cls = bfp8_only ? 0 : 1;
    std::set<int> picked;
    for (const Call& c : layer_calls) {
        picked.insert(c.picks.begin(), c.picks.end());
    }
    const std::vector<int> experts(picked.begin(), picked.end());
    for (std::size_t g0 = 0; g0 < experts.size(); g0 += kSlots) {
        const std::vector<int> group(
            experts.begin() + static_cast<std::ptrdiff_t>(g0),
            experts.begin() + static_cast<std::ptrdiff_t>(std::min(experts.size(), g0 + kSlots)));
        placement::Placement placement;
        placement.slots.assign(kLayers, 0);
        placement.slots[layer] = kSlots;
        placement.spare.assign(kLayers, 0);
        for (std::size_t i = 0; i < group.size(); ++i) {
            placement.loads.push_back(
                {static_cast<std::uint32_t>(i + 1),
                 static_cast<std::uint16_t>(layer),
                 static_cast<placement::Expert>(group[i]),
                 -1});
        }
        const std::unique_ptr<ExpertCache> owned = F::cache(placement);
        ExpertCache& cache = *owned;
        cache.start_initial_load();
        const std::map<int, Expert> emu = F::experts(layer, group);  // meanwhile
        cache.wait_initial_load();
        for (const Call& c : layer_calls) {
            CAPTURE(c.what);
            std::vector<HotPick> picks;
            std::vector<Pick> emu_picks;
            std::vector<std::size_t> golden_index;  // per placed pick: r * 6 + j
            for (int r = 0; r < c.rows; ++r) {
                for (int j = 0; j < kPicks; ++j) {
                    const std::size_t i = static_cast<std::size_t>(r) * kPicks + j;
                    const int e = static_cast<int>(c.picks[i]);
                    if (!emu.contains(e)) {
                        continue;
                    }
                    const int slot = cache.slot(layer, e);
                    REQUIRE(slot >= 0);
                    picks.push_back({r, static_cast<std::int16_t>(e), static_cast<std::int16_t>(slot), c.weights[i]});
                    emu_picks.push_back({r, e, c.weights[i], &emu.at(e)});
                    golden_index.push_back(i);
                }
            }
            if (picks.empty()) {
                continue;
            }
            ttnn::Tensor out = device_out(c.R);
            F::ffn().run(layer, cache.slots(layer), device_x(c.x, c.R), picks, out);
            const std::vector<float> got = to_host(out);
            const std::vector<float> outputs = pick_outputs(c.x, emu_picks);
            const std::vector<float> sums = row_sums(c.rows, emu_picks, outputs);
            // Per pick: the emulation against the golden routed.each.
            for (std::size_t p = 0; p < picks.size(); ++p) {
                const std::span<const float> want(c.each.data() + golden_index[p] * kDim, kDim);
                const double err = rel_l2(std::span(outputs).subspan(p * kDim, kDim), want);
                totals.emulation_pick[cls].add(err);
                CHECK_MESSAGE(err <= pick_bound, "row ", picks[p].row, " expert ", picks[p].expert, ": ", err);
            }
            // Per row: the device against the golden sum of the placed picks, no worse than the emulation + 0.02.
            std::vector<float> golden_sum = row_sums(c.rows, emu_picks, [&] {
                std::vector<float> each(picks.size() * kDim);
                for (std::size_t p = 0; p < picks.size(); ++p) {
                    std::copy_n(c.each.data() + golden_index[p] * kDim, kDim, each.data() + p * kDim);
                }
                return each;
            }());
            std::vector<bool> placed(c.rows, false);
            for (const HotPick& p : picks) {
                placed[p.row] = true;
            }
            for (int r = 0; r < c.rows; ++r) {
                const auto row = [&](const std::vector<float>& v) {
                    return std::span(v).subspan(static_cast<std::size_t>(r) * kDim, kDim);
                };
                if (!placed[r]) {
                    CHECK(std::all_of(row(got).begin(), row(got).end(), [](float v) { return v == 0.0F; }));
                    continue;
                }
                const double device_err = rel_l2(row(got), row(golden_sum));
                const double emulation_err = rel_l2(row(sums), row(golden_sum));
                totals.device_row[cls].add(device_err);
                ++totals.rows;
                // The device's fp32 summation order can flip a bf16 or FP8 rounding where the emulation and the GPU
                // agree (s2 row 72 of layer 24): the margin holds for 99.9% of an entry's rows, every row within the
                // per-pick bound.
                CHECK_MESSAGE(device_err <= pick_bound, "row ", r, ": device ", device_err);
                if (device_err > emulation_err + 0.02) {
                    ++totals.over_margin;
                    MESSAGE(
                        "over the margin: layer ",
                        layer,
                        ", ",
                        c.what,
                        ", row ",
                        r,
                        ": device ",
                        device_err,
                        ", emulation ",
                        emulation_err);
                }
            }
            // The call: the device against the emulation, the synthetic test's bounds.
            const Compared d = compare(std::span(got).first(sums.size()), sums);
            CHECK_MESSAGE(d.pcc >= 0.9995, "PCC ", d.pcc);
            CHECK_MESSAGE(d.rel_l2 <= 0.03, "rel. L2 ", d.rel_l2);
        }
    }
}

void report(const Totals& t) {
    MESSAGE(
        "emulation per pick to routed.each: bfp8_b-only layers ",
        t.emulation_pick[0].text(),
        "; bfp4_b layers ",
        t.emulation_pick[1].text());
    MESSAGE(
        "device per row to the placed picks' sum: bfp8_b-only layers ",
        t.device_row[0].text(),
        "; bfp4_b layers ",
        t.device_row[1].text());
    MESSAGE(t.over_margin, " of ", t.rows, " rows over the emulation's error + 0.02");
    CHECK(t.over_margin * 1000 <= t.rows);
}

template <class F>
void check_layers(int first, int last, bool window_and_chunk, std::initializer_list<int> only = {}) {
    (void)model_path();
    Totals totals;
    for (int layer = first; layer <= last; ++layer) {
        if (only.size() != 0 && std::find(only.begin(), only.end(), layer) == only.end()) {
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        check_layer<F>(layer, calls(layer, window_and_chunk), totals);
        std::cerr << "layer " << layer << ": "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    }
    report(totals);
}

// The device decode of a Coded Form slot tensor's matrix, read out through mxfp4_matmul scan with unit rows of x
// (x[m][k0 + m] = 1) and fp32 out, so that out[s][m][n] = W_s[n, k0 + m]: per slot W [N, K], -0 as +0. Gate and up
// share x; down's per-slot x holds the same rows in each slot's block.
std::vector<std::vector<float>> device_decode(const ttnn::Tensor& w, int slots, int n, int k, bool per_slot_x) {
    namespace mt = tt::tt_metal;
    const auto S = static_cast<std::uint32_t>(slots);
    const auto N = static_cast<std::uint32_t>(n);
    const auto K = static_cast<std::uint32_t>(k);
    const ttnn::Tensor mask = ttnn::Tensor::from_vector(
        std::vector<bfloat16>(S, bfloat16(1.0F)),
        mt::TensorSpec(
            ttnn::Shape({1, 1, 1, S}),
            mt::TensorLayout(ttnn::DataType::BFLOAT16, mt::PageConfig(ttnn::Layout::ROW_MAJOR), mt::MemoryConfig{})),
        &device());
    const ttnn::Tensor out = ttnn::create_device_tensor(
        mt::TensorSpec(
            ttnn::Shape({1, S, 32, N}),
            mt::TensorLayout(ttnn::DataType::FLOAT32, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{})),
        &device());
    const std::uint32_t blocks = per_slot_x ? S : 1;
    std::vector<std::vector<float>> got(slots, std::vector<float>(static_cast<std::size_t>(n) * k));
    for (std::uint32_t k0 = 0; k0 < K; k0 += 32) {
        std::vector<bfloat16> xv(std::size_t{blocks} * 32 * K, bfloat16(0.0F));
        for (std::uint32_t b = 0; b < blocks; ++b) {
            for (std::uint32_t m = 0; m < 32; ++m) {
                xv[(std::size_t{b} * 32 + m) * K + k0 + m] = bfloat16(1.0F);
            }
        }
        const ttnn::Tensor x = ttnn::Tensor::from_vector(
            xv,
            mt::TensorSpec(
                ttnn::Shape({1, blocks, 32, K}),
                mt::TensorLayout(ttnn::DataType::BFLOAT16, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{})),
            &device());
        ops::mxfp4_matmul(ops::Mxfp4Mode::scan, x, w, mask, out);
        const std::vector<float> o = out.to_vector<float>();
        for (int s = 0; s < slots; ++s) {
            for (std::uint32_t m = 0; m < 32; ++m) {
                for (std::uint32_t c = 0; c < N; ++c) {
                    const float v = o[((std::size_t(s) * 32 + m) * N) + c];
                    got[s][std::size_t{c} * K + k0 + m] = v == 0.0F ? 0.0F : v;
                }
            }
        }
    }
    return got;
}

// The values that differ in bits between got and want's matrix (-0 as +0 on both sides).
std::size_t bit_differences(const std::vector<float>& got, const Matrix& want) {
    std::size_t differ = 0;
    for (int r = 0; r < want.rows; ++r) {
        const float* row = want.row(r);
        for (int c = 0; c < want.cols; ++c) {
            const float w = row[c] == 0.0F ? 0.0F : row[c];
            differ += std::bit_cast<std::uint32_t>(got[static_cast<std::size_t>(r) * want.cols + c]) !=
                      std::bit_cast<std::uint32_t>(w);
        }
    }
    return differ;
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model: nine layers of s1 and s2, decode, a score window and s2's prompt as one chunk") {
        check_layers<NativeForm>(0, 39, true, {0, 1, 2, 3, 14, 20, 21, 24, 39});
    }

    TEST_CASE("full a: layers 0-19, the decode rows of s1 and s2") { check_layers<NativeForm>(0, 19, false); }

    TEST_CASE("full b: layers 20-39, the decode rows of s1 and s2") { check_layers<NativeForm>(20, 39, false); }

    TEST_CASE("coded model: nine layers of s1 and s2, decode, a score window and s2's prompt as one chunk") {
        (void)coded_pack();
        check_layers<CodedForm>(0, 39, true, {0, 1, 2, 3, 14, 20, 21, 24, 39});
    }

    TEST_CASE("coded full a: layers 0-19, the decode rows of s1 and s2") {
        (void)coded_pack();
        check_layers<CodedForm>(0, 19, false);
    }

    TEST_CASE("coded full b: layers 20-39, the decode rows of s1 and s2") {
        (void)coded_pack();
        check_layers<CodedForm>(20, 39, false);
    }

    TEST_CASE("coded lossless: whole matrices of two experts in a bfp4_b and a bfp8_b layer") {
        (void)coded_pack();
        // The layers by their Device Pack formats: the first with a bfp4_b matrix, the first bfp8_b-only one.
        int bfp4_layer = -1, bfp8_layer = -1;
        for (int l = 0; l < kLayers; ++l) {
            const auto& m = model_pack().expert(l, 0).matrices;
            const bool any4 =
                std::any_of(m.begin(), m.end(), [](const PackTensor& t) { return t.format == TensixFormat::bfp4_b; });
            const bool all8 =
                std::all_of(m.begin(), m.end(), [](const PackTensor& t) { return t.format == TensixFormat::bfp8_b; });
            if (any4 && bfp4_layer < 0) {
                bfp4_layer = l;
            }
            if (all8 && bfp8_layer < 0) {
                bfp8_layer = l;
            }
        }
        REQUIRE(bfp4_layer >= 0);
        REQUIRE(bfp8_layer >= 0);
        constexpr int kExperts = 2;  // experts 0 and 1, in slots 0 and 1
        placement::Placement placement;
        placement.slots.assign(kLayers, 0);
        placement.spare.assign(kLayers, 0);
        for (const int l : {bfp4_layer, bfp8_layer}) {
            placement.slots[l] = kExperts;
            for (int e = 0; e < kExperts; ++e) {
                placement.loads.push_back(
                    {static_cast<std::uint32_t>(placement.loads.size() + 1),
                     static_cast<std::uint16_t>(l),
                     static_cast<placement::Expert>(e),
                     -1});
            }
        }
        ExpertCache cache(device(), coded_pack(), placement, ExpertCacheConfig{});
        cache.start_initial_load();
        cache.wait_initial_load();
        for (const int l : {bfp4_layer, bfp8_layer}) {
            CAPTURE(l);
            const SlotTensors& slots = cache.slots(l);
            REQUIRE(slots.form == ExpertForm::coded);
            REQUIRE(slots.count == kExperts);
            for (int e = 0; e < kExperts; ++e) {
                REQUIRE(cache.slot(l, e) == e);
            }
            for (int m = 0; m < 3; ++m) {
                CAPTURE(m);
                const int n = m == 2 ? kDim : kInter;
                const int k = m == 2 ? kInter : kDim;
                const auto start = std::chrono::steady_clock::now();
                const auto got = device_decode(
                    m == 0   ? slots.gate
                    : m == 1 ? slots.up
                             : slots.down,
                    kExperts,
                    n,
                    k,
                    m == 2);
                std::cerr << "layer " << l << " matrix " << m << ": "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
                for (int e = 0; e < kExperts; ++e) {
                    CAPTURE(e);
                    const CodedMatrix& t = coded_pack().expert(l, e).matrices[m];
                    io::AlignedBuffer buf;
                    CHECK(bit_differences(got[e], decode_coded(coded_pack().read(t.bytes, buf), n, k)) == 0);
                    const PackTensor& native = model_pack().expert(l, e).matrices[m];
                    if (native.format == TensixFormat::bfp8_b) {
                        io::AlignedBuffer nbuf;
                        CHECK(
                            bit_differences(
                                got[e], unpack(model_pack().read(native.bytes, nbuf), native.format, n, k)) == 0);
                    }
                }
            }
        }
    }
}
