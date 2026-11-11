// SPDX-License-Identifier: Apache-2.0

// dense_hc_full (long): HC's breadth (HC spec § _full) on dense-fast's 9 layers plus 38, for the lag pair 38→39:
// the shipped Sinkhorn split (ttiom::ops::split_sinkhorn) on the kernel set rows1024, golden s2 and c1 at layers 0,
// 1, 20 and 39 over every dense-fast schedule, and the lagged pre-mix between real blocks.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <tuple>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "block_checks.hpp"
#include "dense/hc.hpp"
#include "device_fixture.hpp"
#include "fixture.hpp"
#include "golden.hpp"
#include "hc_checks.hpp"
#include "metrics.hpp"
#include "ref_dump.hpp"
#include "ttiom/ops/sinkhorn.hpp"

using namespace ttiom::test::dense;
namespace hc = ttiom::dense::hc;

namespace {

[[maybe_unused]] const bool configured = [] {
    std::vector<int> layers = kFullLayers;
    layers.push_back(38);
    configure_blocks(BlocksConfig{.layers = layers});
    return true;
}();

}  // namespace

TEST_SUITE("hc") {
    TEST_CASE("HC full: Sinkhorn kernel") {
        const Timed t("HC full: Sinkhorn kernel");
        ttnn::MeshDevice& dev = device();
        const auto dump = ttiom::test::RefDump::open(refdata_dir() / "kernels/sinkhorn/rows1024.safetensors");
        const auto mixes = dump.data<float>("mixes");
        const auto scale = dump.data<float>("hc_scale");
        const auto base = dump.data<float>("hc_base");
        const auto rows = static_cast<std::uint32_t>(mixes.size() / hc::kMixes);
        const ttnn::Tensor in = fp32_tile({mixes.begin(), mixes.end()}, rows, hc::kMixes, dev);
        REQUIRE(scale.size() == 3);
        REQUIRE(base.size() == hc::kMixes);
        ttiom::ops::SinkhornParams params{.scale = {}, .base = {}, .iters = 20, .eps = 1e-6f};
        std::copy(scale.begin(), scale.end(), params.scale.begin());
        std::copy(base.begin(), base.end(), params.base.begin());
        constexpr std::uint32_t pitch = hc::kColumnPitch;
        const auto output = [&](std::uint32_t n) {
            return fp32_tile(std::vector<float>(std::size_t{rows} * n * pitch), rows, n * pitch, dev);
        };
        const ttnn::Tensor pre = output(4);
        const ttnn::Tensor post = output(4);
        const ttnn::Tensor comb = output(16);
        ttiom::ops::split_sinkhorn(in, params, pre, post, comb);
        for (const auto& [name, got, n] :
             {std::tuple{"pre", &pre, 4}, std::tuple{"post", &post, 4}, std::tuple{"comb", &comb, 16}}) {
            CAPTURE(name);
            const std::vector<float> values = hc::from_columns(got->to_vector<float>(), n);
            const Metrics m = compare(values, dump.data<float>(name));
            std::clog << "HC full: Sinkhorn " << name << ": max_abs " << m.max_abs << " rel_l2 " << m.rel_l2 << "\n";
            CHECK(m.max_abs <= 1e-3);
        }
        BlocksCase c;  // golden s2's rows for rms_scale at prefill's R
        check_rms_scale(c->s2, dev, 2048);
    }

    TEST_CASE("HC full: golden s2 and c1 at 0, 1, 20 and 39") {
        BlocksCase c;
        const Timed t("HC full: golden");
        for (const Golden* g : {&c->s2, &c->c1}) {
            for (const int layer : {0, 1, 20, 39}) {
                CAPTURE(g->set());
                CAPTURE(layer);
                check_hc_golden(*c, *g, layer, schedules_of(g->set()), g == &c->s2);
            }
        }
    }

    TEST_CASE("HC full: lagged pre-mix") {
        BlocksCase c;
        const Timed t("HC full: lagged pre-mix");
        const std::array<int, 3> from{0, 1, 38};
        check_hc_lag(*c, from);
    }
}
