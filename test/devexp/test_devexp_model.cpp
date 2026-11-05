// SPDX-License-Identifier: Apache-2.0

// HotExpertFfn on the real Device Pack ($TTIOM_MODEL_DIR) against the golden sets s1 and s2 (002-ENGINE/DEVEXP
// acceptance 5, 6). Per layer, the experts the tested rows pick are placed into 33 slots through ExpertCache, group
// by group (a fresh cache per group, load i in slot i); per group, the placed picks run on the device and in the
// emulation, against the golden routed.each. Each case exits 77 while the Model Directory has no manifest.json.

#include <doctest/doctest.h>

#include <algorithm>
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
#include <vector>

#include "act_quant.hpp"
#include "device_fixture.hpp"
#include "devexp_test.hpp"
#include "emulation.hpp"
#include "golden.hpp"
#include "test_paths.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/loader/device_pack.hpp"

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

HotExpertFfn& ffn() {
    static std::unique_ptr<HotExpertFfn> f;
    if (!f) {
        f = std::make_unique<HotExpertFfn>(device(), kChunkRows);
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

Expert unpack_expert(int layer, int expert) {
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
    Stats emulation_pick[2], device_row[2];  // [0] bfp8_b-only layers, [1] layers with a bfp4_b matrix
    std::size_t rows = 0, over_margin = 0;   // rows with placed picks; of them, device > emulation + 0.02
};

// Every call of one layer, group by group.
void check_layer(int layer, const std::vector<Call>& layer_calls, Totals& totals) {
    CAPTURE(layer);
    const PackExpert& first = model_pack().expert(layer, 0);
    const bool bfp8_only = std::all_of(first.matrices.begin(), first.matrices.end(), [](const PackTensor& t) {
        return t.format == TensixFormat::bfp8_b;
    });
    const double pick_bound = bfp8_only ? 0.05 : 0.5;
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
        ExpertCache cache(device(), model_pack(), placement, ExpertCacheConfig{});
        cache.start_initial_load();
        std::map<int, Expert> emu;  // unpacked meanwhile
        for (const int e : group) {
            emu.emplace(e, unpack_expert(layer, e));
        }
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
            ffn().run(layer, cache.slots(layer), device_x(c.x, c.R), picks, out);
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

void check_layers(int first, int last, bool window_and_chunk, std::initializer_list<int> only = {}) {
    (void)model_path();
    Totals totals;
    for (int layer = first; layer <= last; ++layer) {
        if (only.size() != 0 && std::find(only.begin(), only.end(), layer) == only.end()) {
            continue;
        }
        const auto start = std::chrono::steady_clock::now();
        check_layer(layer, calls(layer, window_and_chunk), totals);
        std::cerr << "layer " << layer << ": "
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    }
    report(totals);
}

}  // namespace

TEST_SUITE("model") {
    TEST_CASE("model: nine layers of s1 and s2, decode, a score window and s2's prompt as one chunk") {
        check_layers(0, 39, true, {0, 1, 2, 3, 14, 20, 21, 24, 39});
    }

    TEST_CASE("full a: layers 0-19, the decode rows of s1 and s2") { check_layers(0, 19, false); }

    TEST_CASE("full b: layers 20-39, the decode rows of s1 and s2") { check_layers(20, 39, false); }
}
