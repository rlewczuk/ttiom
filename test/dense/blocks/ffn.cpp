// SPDX-License-Identifier: Apache-2.0

// FFN's default cases in dense_blocks (FFN spec § Default cases): the router, the Shared Expert and Shared + routed
// at layer 0 against golden s2, the padding rows, replay = eager and no allocation, on the fixture's stack. The
// router and the Shared Expert take the same path at every layer, so one layer is enough here; dense_ffn_full
// runs the same checks (ffn_checks.hpp) at more layers and sets.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "alloc_check.hpp"
#include "dense/testing.hpp"
#include "ffn_checks.hpp"
#include "fixture.hpp"
#include "replay_check.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

Step golden_step(const Golden& g, Mode mode, std::int64_t start, std::size_t rows) {
    return Step{
        .mode = mode,
        .tokens = std::span(g.tokens()).subspan(static_cast<std::size_t>(start), rows),
        .start_pos = start,
        .logits = Logits::None};
}

template <class T>
std::vector<std::byte> bytes_of(const std::vector<T>& v) {
    std::vector<std::byte> out(v.size() * sizeof(T));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

}  // namespace

TEST_SUITE("ffn") {
    TEST_CASE("FFN: golden s2 at 0") {
        BlocksCase c;
        check_golden(*c, c->s2, 0, schedules_of("s2"));
    }

    TEST_CASE("FFN: padding rows") {
        BlocksCase c;
        check_padding(*c, padding_steps(c->s2), padding_layers(*c));
    }

    TEST_CASE("FFN: replay equals eager") {
        BlocksCase c;
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        const Golden& g = c->s2;
        const std::vector<Step> steps{
            golden_step(g, Mode::Prefill, 0, 20),
            golden_step(g, Mode::Decode, 20, 1),
            golden_step(g, Mode::Decode, 21, 1),
            golden_step(g, Mode::Decode, 22, 1),
            golden_step(g, Mode::Decode, 23, 1),
            golden_step(g, Mode::Score, 24, 16)};
        // The host picks and weights of each real layer's last route.
        std::map<int, std::pair<std::vector<std::int32_t>, std::vector<float>>> routes;
        c->moe.on_route([&](const ttiom::dense::MoeInput& in) {
            auto& [picks, weights] = routes[in.layer];
            picks.assign(in.picks.begin(), in.picks.end());
            weights.assign(in.weights.begin(), in.weights.end());
        });
        expect_replay_equals_eager(c->stack, steps, [&] {
            Snapshot snap{{"shared_out", raw_bytes(testing::buffers(c->stack, 32).get("shared_out"))}};
            for (const int L : c->layers) {
                const auto& [picks, weights] = routes.at(L);
                snap.emplace_back("picks " + std::to_string(L), bytes_of(picks));
                snap.emplace_back("weights " + std::to_string(L), bytes_of(weights));
            }
            return snap;
        });
    }

    TEST_CASE("FFN: no allocation") {
        BlocksCase c;
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        const Golden& g = c->s2;
        const std::array<Step, 3> steps{
            golden_step(g, Mode::Decode, 0, 1),
            golden_step(g, Mode::Score, 1, 16),
            golden_step(g, Mode::Prefill, 0, 200)};
        const std::array<const char*, 3> names{"decode", "score window", "200-row chunk"};
        ttnn::MeshDevice& device = c->stack.device();
        for (const Step& step : steps) {  // warm-up of each kind
            c->stack.run(step);
        }
        for (std::size_t i = 0; i < steps.size(); ++i) {
            CAPTURE(names[i]);
            expect_no_allocation(device, [&] { c->stack.run(steps[i]); });
        }
        for (std::size_t i = 0; i < steps.size(); ++i) {
            CAPTURE(names[i]);
            const GraphPeak peak = graph_peak(device, [&] { c->stack.run(steps[i]); });
            std::clog << "FFN graph peak, " << names[i] << ": " << peak.buffer_allocations
                      << " buffer allocations, dram peak " << peak.dram_peak_bytes << " B, dram allocated "
                      << peak.dram_allocated_bytes << " B, l1 peak " << peak.l1_peak_bytes << " B\n";
            if (i < 2) {
                CHECK(peak.buffer_allocations == 0);
            } else {
                CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
            }
        }
    }
}
