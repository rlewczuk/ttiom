// SPDX-License-Identifier: Apache-2.0

// The MXFP4 Host Form's kernel (005-SSD-STREAMING/HOST-TIER/MXFP4-FFN) on synthetic Coded Form records: the ggml check
// of each matrix against llama.cpp's reference C, the FFN rows against devexp's emulation, the bits across pools and
// rows, the ascending-id sums and the scratch bytes. Nothing is written to disk.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <thread>
#include <vector>

#include "act_quant.hpp"
#include "alloc_hook.hpp"
#include "emulation.hpp"
#include "ggml/ref_mxfp4.h"
#include "host/mxfp4_form.hpp"
#include "host_test.hpp"
#include "mxfp4_fixture.hpp"
#include "sweep_harness.hpp"
#include "synthetic.hpp"
#include "ttiom/host/host_form.hpp"

using ttiom::host::ColdPick;
using ttiom::host::HostKernel;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
using ttiom::host::WaveReads;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;
namespace devexp = ttiom::test::devexp;

namespace {

constexpr int kDim = 5120;
constexpr int kMaxRows = 2048;

hd::Mxfp4Layout layout() { return {th::mxfp4_layers, th::mxfp4_experts, 6, 10.0F}; }

ThreadPool& pool_of(int workers) {
    static std::unique_ptr<ThreadPool> pools[15];
    auto& p = pools[workers];
    if (!p) {
        p = std::make_unique<ThreadPool>(th::pool_options(static_cast<std::size_t>(workers)));
    }
    return *p;
}

struct Batch {
    int n_rows = 0;
    std::vector<float> x;  // bf16-exact
    std::vector<ColdPick> picks;
};

// n_rows rows of x (scale 0.004, block scales as mxfp4_rows); row r has picks[r] distinct experts of `experts`
// drawn at random (weights 0.05-0.5), each pick with its record of layer.
Batch batch(
    int layer, int n_rows, const std::vector<int>& per_row, const std::vector<int>& experts, std::uint64_t seed) {
    Batch b;
    b.n_rows = n_rows;
    b.x = th::mxfp4_rows(n_rows, kDim, 0.004, seed);
    th::Rng rng(seed + 1);
    for (int r = 0; r < n_rows; ++r) {
        auto pool = experts;
        const int k = per_row[static_cast<std::size_t>(r) % per_row.size()];
        for (int i = 0; i < k; ++i) {
            const std::size_t j = i + rng.below(pool.size() - static_cast<std::size_t>(i));
            std::swap(pool[static_cast<std::size_t>(i)], pool[j]);
            const int e = pool[static_cast<std::size_t>(i)];
            b.picks.push_back(
                {r,
                 e,
                 static_cast<float>(rng.uniform(0.05, 0.5)),
                 0,
                 th::Mxfp4Records::get().record(layer, e),
                 nullptr});
        }
    }
    return b;
}

std::vector<int> first_experts(int n) {
    std::vector<int> e(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        e[static_cast<std::size_t>(i)] = i;
    }
    return e;
}

std::vector<float> run(HostKernel& k, int layer, const Batch& b, const WaveReads& waves = {}) {
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * kDim, 123.0F);
    k.start(layer, b.x, b.n_rows, b.picks, y, -1, waves);
    k.wait();
    return y;
}

// The rows of b alone, as their own batch (rows renumbered from 0).
Batch rows_of(const Batch& b, int r0, int n) {
    Batch out;
    out.n_rows = n;
    out.x.assign(
        b.x.begin() + static_cast<std::ptrdiff_t>(r0) * kDim, b.x.begin() + static_cast<std::ptrdiff_t>(r0 + n) * kDim);
    for (ColdPick p : b.picks) {
        if (p.row >= r0 && p.row < r0 + n) {
            p.row -= r0;
            out.picks.push_back(p);
        }
    }
    return out;
}

// 4 rows over the 6 experts 1, 3, 6, 8, 11 and 14, every expert in 1 to 3 rows (hostform's six_experts_batch).
Batch six_experts(int layer) {
    Batch b;
    b.n_rows = 4;
    b.x = th::mxfp4_rows(4, kDim, 0.004, 960);
    th::Rng rng(961);
    const int rows[6][3] = {{0, 1, -1}, {1, 2, 3}, {0, -1, -1}, {2, 3, -1}, {0, 1, 3}, {2, -1, -1}};
    const int experts[6] = {1, 3, 6, 8, 11, 14};
    for (int i = 0; i < 6; ++i) {
        for (const int r : rows[i]) {
            if (r >= 0) {
                b.picks.push_back(
                    {r,
                     experts[i],
                     static_cast<float>(rng.uniform(0.05, 0.5)),
                     0,
                     th::Mxfp4Records::get().record(layer, experts[i]),
                     nullptr});
            }
        }
    }
    return b;
}

double rel_l2(const float* got, const float* want, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

// FFN rows of b against devexp's emulation: per row with picks rel L2 ≤ 0.01, rows without exactly +0.
void check_rows(int layer, const Batch& b) {
    std::vector<float> xq = devexp::act_quant_fp8(std::span<const float>(b.x));
    std::vector<devexp::Pick> picks;
    picks.reserve(b.picks.size());
    for (const auto& p : b.picks) {
        picks.push_back({p.row, p.expert, p.weight, &th::Mxfp4Records::get().expert(layer, p.expert)});
    }
    const auto want = devexp::row_sums(b.n_rows, picks, devexp::pick_outputs(xq, picks));
    auto k = hd::make_mxfp4_kernel(layout(), pool_of(14), kMaxRows);
    const auto y = run(*k, layer, b);
    double worst = 0;
    for (int r = 0; r < b.n_rows; ++r) {
        CAPTURE(r);
        const float* yr = y.data() + static_cast<std::size_t>(r) * kDim;
        const bool picked = std::any_of(b.picks.begin(), b.picks.end(), [r](const ColdPick& p) { return p.row == r; });
        if (!picked) {
            CHECK(std::all_of(yr, yr + kDim, [](float v) { return v == 0.0F && !std::signbit(v); }));
            continue;
        }
        const double l2 = rel_l2(yr, want.data() + static_cast<std::size_t>(r) * kDim, kDim);
        worst = std::max(worst, l2);
        CHECK(l2 <= 0.01);
    }
    std::printf("FFN rows, %d rows, %zu picks: worst rel L2 %.5f\n", b.n_rows, b.picks.size(), worst);
}

// gate, up and down of one expert on n_rows seeded rows: x for gate and up, rows of h's scale for down.
void check_expert(int layer, int expert, int n_rows, bool edge_only) {
    const auto& recs = th::Mxfp4Records::get();
    const auto& w = recs.expert(layer, expert);
    const std::byte* rec = recs.record(layer, expert);
    const auto x = th::mxfp4_rows(n_rows, 5120, 1.0, 900 + static_cast<std::uint64_t>(n_rows));
    const auto h = th::mxfp4_rows(n_rows, 2304, 0.5, 901 + static_cast<std::uint64_t>(n_rows));
    const char* names[3] = {"gate", "up", "down"};
    const ttiom::test::devexp::Matrix* mats[3] = {&w.gate, &w.up, &w.down};
    for (int m = 0; m < 3; ++m) {
        CAPTURE(names[m]);
        const auto c = th::ggml_check(
            rec + static_cast<std::size_t>(m) * th::mxfp4_matrix_bytes, *mats[m], m == 2 ? h : x, n_rows, edge_only);
        std::printf(
            "ggml check, %d rows, %s: worst err / bound %.4f over %ld outputs\n", n_rows, names[m], c.worst, c.outputs);
        CHECK(c.over == 0);
        CHECK(c.worst <= 1.0);
        CHECK(c.outputs == static_cast<long>(n_rows) * (edge_only ? 64 : mats[m]->rows));
    }
}

}  // namespace

TEST_SUITE("mxfp4") {
    TEST_CASE("the vendored ggml reference: one hand-built MXFP4 block against q8_0 of 127s") {
        std::array<float, 32> x{};
        x.fill(127.0F);
        std::array<std::uint8_t, 34> q8{};  // block_q8_0: fp16 d, 32 int8
        quantize_row_q8_0_ref(x.data(), q8.data(), 32);
        std::uint16_t d = 0;
        std::memcpy(&d, q8.data(), 2);
        CHECK(d == 0x3C00);  // 1.0
        CHECK(static_cast<std::int8_t>(q8[2]) == 127);
        // block_mxfp4: e = 127 (½ · 2^0 on the doubled values), elements 0-15 code 2 (1.0), 16-31 code 4 (2.0)
        std::array<std::uint8_t, 17> w{};
        w[0] = 127;
        for (int j = 0; j < 16; ++j) {
            w[1 + j] = 0x42;
        }
        float s = 0;
        ggml_vec_dot_mxfp4_q8_0_generic(32, &s, 0, w.data(), 0, q8.data(), 0, 1);
        CHECK(s == 16 * 127.0F + 16 * 254.0F);
    }

    TEST_CASE("ggml check: every output of gate, up and down at 1, 8 and 32 rows is within the bound") {
        check_expert(0, 5, 1, false);
        check_expert(1, 11, 8, false);
        check_expert(0, 14, 32, false);
    }

    TEST_CASE("FFN rows against devexp's emulation: 1 row of 6 experts, 8 rows over 12 experts with an empty row") {
        check_rows(0, batch(0, 1, {6}, first_experts(16), 920));
        check_rows(1, batch(1, 8, {6, 3, 1, 6, 2, 5, 4, 0}, {0, 1, 2, 3, 5, 7, 8, 9, 11, 12, 13, 15}, 921));
    }

    TEST_CASE("bits: the same y on pools of 1, 2, 5 and 14, and a row's bits alone, in 32 rows and in 2,048") {
        const Batch big = batch(1, 2048, {6}, first_experts(16), 930);
        const Batch b32 = rows_of(big, 0, 32);
        std::vector<float> want;
        for (const int workers : {1, 2, 5, 14}) {
            CAPTURE(workers);
            auto k = hd::make_mxfp4_kernel(layout(), pool_of(workers), kMaxRows);
            const auto y = run(*k, 1, b32);
            if (want.empty()) {
                want = y;
            }
            CHECK(th::same_bits(y, want));
        }
        auto k = hd::make_mxfp4_kernel(layout(), pool_of(14), kMaxRows);
        const auto y = run(*k, 1, big);
        CHECK(th::same_bits(std::span<const float>(y).first(std::size_t{32} * kDim), want));
        for (const int r : {0, 2047}) {
            CAPTURE(r);
            const auto alone = run(*k, 1, rows_of(big, r, 1));
            CHECK(th::same_bits(std::span<const float>(y).subspan(static_cast<std::size_t>(r) * kDim, kDim), alone));
        }
    }

    TEST_CASE("a row's bits in a Prefill Sweep's 8,192-row job equal its own 2,048-row chunk's") {
        // docs/architecture.md § 10.7 Accuracy, item 2: the sweep's one Cold job has n = 4 × 2,048 rows, ≈ 768 rows
        // an expert here (1 or 2 picks a row over 16 experts), against ≈ 192 in a chunk's job.
        const Batch big = batch(1, 4 * kMaxRows, {1, 2}, first_experts(16), 940);
        auto k = hd::make_mxfp4_kernel(layout(), pool_of(14), 4 * kMaxRows);
        const auto y = run(*k, 1, big);
        for (const int c : {0, 3}) {
            CAPTURE(c);
            const auto alone = run(*k, 1, rows_of(big, c * kMaxRows, kMaxRows));
            CHECK(th::same_bits(
                std::span<const float>(y).subspan(static_cast<std::size_t>(c) * kMaxRows * kDim, alone.size()), alone));
        }
    }

    TEST_CASE("start refuses a pick without a record and an expert with two records, before writing y") {
        auto k = hd::make_mxfp4_kernel(layout(), pool_of(14), kMaxRows);
        const Batch b = batch(0, 2, {6}, first_experts(16), 940);
        std::vector<float> y(std::size_t{2} * kDim, 7.0F);
        auto none = b.picks;
        none[3].record = nullptr;
        CHECK_THROWS_WITH_AS(
            k->start(0, b.x, 2, none, y, -1, {}), doctest::Contains("HostKernel (mxfp4)"), std::invalid_argument);
        auto two = b.picks;
        two.push_back(
            {1, two[0].expert, 0.1F, 0, th::Mxfp4Records::get().record(0, (two[0].expert + 1) % 16), nullptr});
        CHECK_THROWS_WITH_AS(
            k->start(0, b.x, 2, two, y, -1, {}),
            doctest::Contains("differ in record or landed"),
            std::invalid_argument);
        CHECK_THROWS_AS(k->start(2, b.x, 2, b.picks, y, -1, {}), std::invalid_argument);
        CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }));
        CHECK_THROWS_AS((void)hd::make_mxfp4_kernel(layout(), pool_of(1), 0), std::invalid_argument);
    }

    TEST_CASE(
        "make_kernel allocates at most scratch_bytes, at R 2,048 on 16 workers at least 95 %; start and wait nothing") {
        ThreadPool pool(th::pool_options(16));
        const std::size_t want = hd::mxfp4_scratch_bytes(layout(), kMaxRows);
        th::start_counting_allocations();
        auto k = hd::make_mxfp4_kernel(layout(), pool, kMaxRows);
        th::stop_counting_allocations();
        const std::size_t got = th::allocated_bytes();
        // The fixture has 16 experts; docs/architecture.md § 10.5 gives the model's figure (384 experts, 6 picks).
        const std::size_t model = hd::mxfp4_scratch_bytes({40, 384, 6, 10.0F}, kMaxRows);
        std::printf(
            "scratch_bytes(2,048) = %zu B (model layout: %zu B); make_kernel allocated %zu B\n", want, model, got);
        CHECK(got <= want);
        CHECK(static_cast<double>(got) >= 0.95 * static_cast<double>(want));
        const Batch b = batch(0, 32, {6}, first_experts(16), 950);
        std::vector<float> y(std::size_t{32} * kDim);
        k->start(0, b.x, 32, b.picks, y, -1, {});  // warm
        k->wait();
        th::start_counting_allocations();
        k->start(0, b.x, 32, b.picks, y, -1, {});
        k->wait();
        CHECK(th::stop_counting_allocations() == 0);
    }

    // std::stable_sort (devexp's row_sums) gets its buffer from a nothrow new and frees it with a sized delete. Under
    // ASan an unreplaced nothrow new is libasan's, and the hook's free-based delete of it is a mismatch. Direct calls,
    // not new-expressions: no compiler may elide them.
    TEST_CASE("the allocation hook counts and frees every nothrow new form") {
        th::start_counting_allocations();
        void* p = ::operator new(64, std::nothrow);
        CHECK(p != nullptr);
        ::operator delete(p, 64);
        p = ::operator new[](64, std::nothrow);
        CHECK(p != nullptr);
        ::operator delete[](p, 64);
        p = ::operator new(64, std::align_val_t{64}, std::nothrow);
        CHECK(p != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 64 == 0);
        ::operator delete(p, 64, std::align_val_t{64});
        p = ::operator new[](64, std::align_val_t{64}, std::nothrow);
        CHECK(p != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(p) % 64 == 0);
        ::operator delete[](p, std::align_val_t{64}, std::nothrow);
        CHECK(th::stop_counting_allocations() >= 4);
    }

    // 64 splits × 3 orders on a 4-worker pool and one wave chain: 193 jobs of 4 rows, each slot poisoned whole
    // (18.8 MB) before its arrival, each against the 14-worker pool's all-resident bits. 4 workers, not 14: every wait
    // in a job spins without yielding, and under CPU load 14 spinners starve the lander thread the job waits on
    // (6.1-6.9 s at load 28-32 on 14, 3.7-4.8 s on 4; ~1.8 s quiet both).
    TEST_CASE(
        "ascending-id sums: every Host/Offline split and arrival order, and a wave chain, give the all-resident bits") {
        const int layer = 1;
        const Batch b = six_experts(layer);
        const std::vector<int> experts = {1, 3, 6, 8, 11, 14};
        auto k = hd::make_mxfp4_kernel(layout(), pool_of(14), kMaxRows);
        const auto want = run(*k, layer, b);
        auto k4 = hd::make_mxfp4_kernel(layout(), pool_of(4), kMaxRows);
        th::Slots slots(
            {hd::mxfp4_record_bytes, [](int e) { return th::Mxfp4Records::get().record(layer, e); }},
            th::mxfp4_experts);
        th::Rng rng(962);
        int same = 0;
        int runs = 0;
        for (int split = 0; split < 64; ++split) {
            std::vector<int> offline;
            for (int i = 0; i < 6; ++i) {
                if ((split >> i & 1) != 0) {
                    offline.push_back(experts[static_cast<std::size_t>(i)]);
                }
            }
            for (int order = 0; order < 3; ++order) {
                auto arrival = offline;
                for (std::size_t i = arrival.size(); i > 1; --i) {
                    std::swap(arrival[i - 1], arrival[rng.below(i)]);
                }
                const auto picks = th::split_picks(b.picks, slots, offline);
                std::atomic<bool> go{false};
                std::thread t = th::arrive(slots, arrival, rng.next(), go);
                std::vector<float> y(want.size(), 123.0F);
                k4->start(layer, b.x, b.n_rows, picks, y, -1, {});
                go.store(true, std::memory_order_release);
                k4->wait();
                t.join();
                same += th::same_bits(y, want) ? 1 : 0;
                ++runs;
            }
        }
        CHECK(same == runs);
        // a wave chain: slot 1 holds 1, then 6, then 14
        th::FakeReader reader(slots);
        slots.poison(1);
        slots.land(1, 1);
        auto picks = b.picks;
        for (auto& p : picks) {
            if (p.expert == 1 || p.expert == 6 || p.expert == 14) {
                p.record = slots.slot(1);
                p.landed = p.expert == 1 ? nullptr : &slots.mark(1);
            }
        }
        const std::vector<ttiom::host::WaveRead> reads = {{1, 6, &slots.mark(1), 1}, {6, 14, &slots.mark(1), 1}};
        Batch waved = b;
        waved.picks = picks;
        CHECK(th::same_bits(run(*k, layer, waved, reader.hook(reads)), want));
        CHECK(reader.calls() == 2);
    }

    TEST_CASE("ggml check: 2,048 rows, the first and last tile row of gate, up and down, within the bound") {
        check_expert(1, 2, 2048, true);
    }
}
