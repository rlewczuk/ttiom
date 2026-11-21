// SPDX-License-Identifier: Apache-2.0

// The MXFP4 Host Form on the real Coded Pack ($TTIOM_MODEL_DIR): 24 expert records (layers 0, 19 and 39, experts
// 0, 48, ..., 336) read by O_DIRECT at the form's locate; the ggml check of each matrix at 1, 8 and 32 rows and the
// FFN rows against devexp's emulation. Nothing is written.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "act_quant.hpp"
#include "coded.hpp"
#include "emulation.hpp"
#include "host_test.hpp"
#include "mxfp4_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::host::ColdPick;
using ttiom::host::FormKind;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
namespace th = ttiom::test::host;
namespace devexp = ttiom::test::devexp;

namespace {

constexpr int kDim = 5120;
constexpr int kLayers[] = {0, 19, 39};
constexpr int kExperts = 8;  // 0, 48, ..., 336

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = [] {
        const auto p = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(p / "manifest.json")) {
            std::cerr << "skipped: no " << (p / "manifest.json").string() << "\n";
            std::exit(77);
        }
        return ttiom::ModelDir::open(p);
    }();
    return dir;
}

}  // namespace

TEST_SUITE("mxfp4_model") {
    TEST_CASE("the MXFP4 kernel on real Coded Pack records: the ggml check at 1, 8 and 32 rows and the FFN rows") {
        const ttiom::ModelDir& dir = model_dir();
        const auto form = ttiom::host::make_host_form(FormKind::mxfp4, dir);
        const ttiom::io::DirectReader& reader = dir.coded_pack().reader(0);
        ThreadPool pool(th::pool_options(16));
        const auto kernel = form->make_kernel(pool, 32);
        double worst = 0;
        double worst_l2 = 0;
        for (const int layer : kLayers) {
            CAPTURE(layer);
            // The records at locate, and their weights decoded from the same bytes.
            std::vector<ttiom::io::AlignedBuffer> bufs(kExperts);
            std::vector<const std::byte*> rec(kExperts);
            std::vector<devexp::Expert> w(kExperts);
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(kExperts));
            for (int i = 0; i < kExperts; ++i) {
                threads.emplace_back([&, i] {
                    const ttiom::FileRange r = form->locate(layer, 48 * i);
                    rec[static_cast<std::size_t>(i)] =
                        reader.read_into(r.offset, r.size, bufs[static_cast<std::size_t>(i)]).data();
                    const auto page = [&](int m) {
                        return std::span<const std::byte>(
                            rec[static_cast<std::size_t>(i)] + m * th::mxfp4_matrix_bytes, th::mxfp4_matrix_bytes);
                    };
                    w[static_cast<std::size_t>(i)] = {
                        devexp::decode_coded(page(0), 2304, kDim),
                        devexp::decode_coded(page(1), 2304, kDim),
                        devexp::decode_coded(page(2), kDim, 2304)};
                });
            }
            for (auto& t : threads) {
                t.join();
            }
            for (int i = 0; i < kExperts; ++i) {
                CAPTURE(i);
                const ttiom::test::devexp::Matrix* mats[3] = {&w[i].gate, &w[i].up, &w[i].down};
                for (const int n : {1, 8, 32}) {
                    const auto x = th::mxfp4_rows(n, kDim, 1.0, 1000 + layer * 64 + i * 4 + n);
                    const auto h = th::mxfp4_rows(n, 2304, 0.5, 2000 + layer * 64 + i * 4 + n);
                    for (int m = 0; m < 3; ++m) {
                        CAPTURE(m);
                        const auto c = th::ggml_check(
                            rec[static_cast<std::size_t>(i)] + m * th::mxfp4_matrix_bytes,
                            *mats[m],
                            m == 2 ? h : x,
                            n,
                            false);
                        CHECK(c.over == 0);
                        worst = std::max(worst, c.worst);
                    }
                }
            }
            // FFN: 1 row with 6 of the 8 experts.
            const auto x = th::mxfp4_rows(1, kDim, 1.0, 3000 + layer);
            std::vector<ColdPick> picks;
            std::vector<devexp::Pick> emu;
            for (int i = 1; i < 7; ++i) {
                const float weight = 0.1F + 0.05F * static_cast<float>(i);
                picks.push_back({0, 48 * i, weight, 0, rec[static_cast<std::size_t>(i)], nullptr});
                emu.push_back({0, 48 * i, weight, &w[static_cast<std::size_t>(i)]});
            }
            const auto want =
                devexp::row_sums(1, emu, devexp::pick_outputs(devexp::act_quant_fp8(std::span<const float>(x)), emu));
            std::vector<float> y(kDim);
            kernel->start(layer, x, 1, picks, y, -1, {});
            kernel->wait();
            double num = 0, den = 0;
            for (int j = 0; j < kDim; ++j) {
                num += (static_cast<double>(y[j]) - want[j]) * (static_cast<double>(y[j]) - want[j]);
                den += static_cast<double>(want[j]) * want[j];
            }
            const double l2 = std::sqrt(num / den);
            CHECK(l2 <= 0.01);
            worst_l2 = std::max(worst_l2, l2);
        }
        std::printf("real records: ggml check worst err / bound %.4f; FFN row worst rel L2 %.5f\n", worst, worst_l2);
        CHECK(worst <= 1.0);
    }
}
