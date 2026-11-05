// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "ffn_fixture.hpp"
#include "host_test.hpp"
#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"

using ttiom::host::ColdExpertFfn;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
namespace th = ttiom::test::host;

namespace {

std::vector<float> run_ffn(ThreadPool& pool, int layer, const th::Batch& b, const std::vector<ColdPick>& picks) {
    ColdExpertFfn ffn(th::SyntheticModel::get().source(), pool, 512);
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden);
    ffn.run(layer, b.x, b.n_rows, picks, y);
    return y;
}

struct Named {
    const char* name;
    th::Batch batch;
};

std::vector<Named> batches() {
    return {{"decode", th::decode_batch(500, 0.4)}, {"512 rows", th::prefill_batch(501, 0.4)}};
}

// Keeps the picks of every 3rd expert (715 of prefill_batch's 2080): it still has vec_dots
// experts (1, 4, 7 rows), tiled ones at 10 to 64 rows (every row tail mod 16), rows with
// no pick and rows with 2 to 4, and more tasks than workers at every pool size.
th::Batch every_third_expert(th::Batch b) {
    std::erase_if(b.picks, [](const ColdPick& p) { return p.expert % 3 != 0; });
    return b;
}

}  // namespace

TEST_SUITE("determinism") {
    // ~3 s quiet (load 12-16), up to 6.5 s at load ~29; no faster version keeps its coverage
    // (002-ENGINE/HOSTEXP-DETERMINISM-FAST, 002-ENGINE/SLOW-UNDER-LOAD-REASONS).
    TEST_CASE("y is identical bit for bit at pool sizes 1, 2, 5, 15 and 16") {
        const auto cpus = th::allowed_cpus();
        const std::vector<Named> inputs = {
            {"decode", th::decode_batch(500, 0.4)},
            {"512 rows, every 3rd expert", every_third_expert(th::prefill_batch(501, 0.4))}};
        for (const auto& [name, b] : inputs) {
            for (const int layer : {0, 2}) {  // the shuffle case takes 1 and 3
                CAPTURE(name);
                CAPTURE(layer);
                ThreadPool one(ThreadPoolOptions{th::first_cpus(1)});
                const auto want = run_ffn(one, layer, b, b.picks);
                for (const std::size_t size : {2U, 5U, 15U, 16U}) {
                    CAPTURE(size);
                    if (size > cpus.size()) {
                        WARN_MESSAGE(
                            false, "skipped pool size " << size << ": the affinity has " << cpus.size() << " CPUs");
                        continue;
                    }
                    ThreadPool pool(ThreadPoolOptions{th::first_cpus(size)});
                    CHECK(th::same_bits(run_ffn(pool, layer, b, b.picks), want));
                }
            }
        }
    }

    // ~2.5 s quiet (load 0.1-6), up to 5.4 s at load ~25; no faster version keeps its coverage: fewer runs or
    // picks give fewer jittered task orderings (002-ENGINE/HOSTEXP-DETERMINISM-FAST,
    // 002-ENGINE/DETERMINISM-JITTER-UNDER-LOAD).
    TEST_CASE("y is identical bit for bit over 20 runs with jittered task timing") {
        ThreadPool pool(ThreadPoolOptions{th::first_cpus(16), 2000, 200});
        for (const auto& [name, b] : batches()) {
            CAPTURE(name);
            ColdExpertFfn ffn(th::SyntheticModel::get().source(), pool, 512);
            std::vector<float> want(static_cast<std::size_t>(b.n_rows) * th::hidden);
            ffn.run(1, b.x, b.n_rows, b.picks, want);
            std::vector<float> y(want.size());
            int same = 0;
            for (int i = 0; i < 20; ++i) {
                ffn.run(1, b.x, b.n_rows, b.picks, y);
                same += th::same_bits(y, want) ? 1 : 0;
            }
            CHECK(same == 20);
        }
    }

    TEST_CASE("y is identical bit for bit with the picks shuffled") {
        ThreadPool pool(ThreadPoolOptions{th::first_cpus(8)});
        for (const auto& [name, b] : batches()) {
            CAPTURE(name);
            for (const int layer : {1, 3}) {
                CAPTURE(layer);
                const auto want = run_ffn(pool, layer, b, b.picks);
                th::Rng rng(600 + static_cast<std::uint64_t>(layer));
                for (int round = 0; round < 3; ++round) {
                    auto picks = b.picks;
                    for (std::size_t i = picks.size(); i > 1; --i) {
                        std::swap(picks[i - 1], picks[rng.below(i)]);
                    }
                    CHECK(th::same_bits(run_ffn(pool, layer, b, picks), want));
                }
            }
        }
    }
}
