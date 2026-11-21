// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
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

// Keeps the picks of every 3rd expert (715 of prefill_batch's 2080): it still has experts
// of 1, 4, 7 and 10 to 64 rows (every row tail mod 16, every row group tail mod 8), rows with
// no pick and rows with 2 to 4, and more tasks than workers at every pool size. All take the
// vec_dots: the tiled path is reached only when forced (kernels.hpp tiled_min_rows), and its
// rows are computed whole like theirs (test_kernels' window case).
th::Batch every_third_expert(th::Batch b) {
    std::erase_if(b.picks, [](const ColdPick& p) { return p.expert % 3 != 0; });
    return b;
}

// 64-bit FNV-1a over y's bytes.
std::uint64_t fnv1a(const std::vector<float>& y) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const float v : y) {
        unsigned char bytes[sizeof v];
        std::memcpy(bytes, &v, sizeof v);
        for (const unsigned char c : bytes) {
            h = (h ^ c) * 0x100000001b3ULL;
        }
    }
    return h;
}

std::string hex(std::uint64_t h) {
    char s[19];
    std::snprintf(s, sizeof s, "0x%016llx", static_cast<unsigned long long>(h));
    return s;
}

// fnv1a of y for batches()[i] at layer l, recorded on main 64fa5a7 (after
// 002-ENGINE/HOSTEXP-TILED-THRESHOLD), before ColdPick::group existed. Only an Issue that changes the
// kernels' bits re-records them, and says so in its change.
constexpr std::uint64_t v1_hashes[2][4] = {
    {0x61e1a87b7cff5b72ULL, 0x06971e0beb4b38cdULL, 0x1237ab934afe3fc4ULL, 0x6d82497f754891c0ULL},
    {0xad1bc509d03d32daULL, 0x171664a6ffbd2373ULL, 0xf0da0037eb9e6247ULL, 0xd023ac1af9a0ff5fULL},
};

}  // namespace

TEST_SUITE("determinism") {
    TEST_CASE("a row's y is the same bits alone and among 31 rows of other groups") {
        ThreadPool pool(th::pool_options(8));
        const th::Batch b = th::groups_batch(502, 0.4);  // expert 5 has 12 rows
        for (int layer = 0; layer < 4; ++layer) {
            CAPTURE(layer);
            const auto all = run_ffn(pool, layer, b, b.picks);
            int differing = 0;
            for (int r = 0; r < b.n_rows; ++r) {
                th::Batch alone;
                alone.n_rows = 1;
                alone.x.assign(
                    b.x.begin() + static_cast<std::ptrdiff_t>(r) * th::hidden,
                    b.x.begin() + static_cast<std::ptrdiff_t>(r + 1) * th::hidden);
                for (const ColdPick& p : b.picks) {
                    if (p.row == r) {
                        alone.picks.push_back({0, p.expert, p.weight, p.group});
                    }
                }
                const auto y = run_ffn(pool, layer, alone, alone.picks);
                const auto row =
                    std::span<const float>(all).subspan(static_cast<std::size_t>(r) * th::hidden, th::hidden);
                differing += th::same_bits(y, row) ? 0 : 1;
            }
            CHECK(differing == 0);
        }
    }

    TEST_CASE("one group gives v1's bits") {
        ThreadPool pool(th::pool_options(8));
        const auto inputs = batches();
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& [name, b] = inputs[i];
            CAPTURE(name);
            for (int layer = 0; layer < 4; ++layer) {
                CAPTURE(layer);
                CHECK(hex(fnv1a(run_ffn(pool, layer, b, b.picks))) == hex(v1_hashes[i][layer]));
                for (const int group : {0, 7}) {
                    CAPTURE(group);
                    auto picks = b.picks;
                    for (auto& p : picks) {
                        p.group = group;
                    }
                    CHECK(hex(fnv1a(run_ffn(pool, layer, b, picks))) == hex(v1_hashes[i][layer]));
                }
            }
        }
    }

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
                ThreadPool one(th::pool_options(1));
                const auto want = run_ffn(one, layer, b, b.picks);
                for (const std::size_t size : {2U, 5U, 15U, 16U}) {
                    CAPTURE(size);
                    if (size > cpus.size()) {
                        WARN_MESSAGE(
                            false, "skipped pool size " << size << ": the affinity has " << cpus.size() << " CPUs");
                        continue;
                    }
                    ThreadPool pool(th::pool_options(size));
                    CHECK(th::same_bits(run_ffn(pool, layer, b, b.picks), want));
                }
            }
        }
    }

    // ~2.5 s quiet, 1.8-2.1 s in Quickchecks at load 8-12 beside other checkouts' (28.7 s when pinned to the first
    // CPUs, unpinned since 003-SERVER/QUICKCHECK-SLOW-UNDER-CPU-LOAD-19); fewer runs or picks give fewer jittered
    // orderings (002-ENGINE/HOSTEXP-DETERMINISM-FAST, 002-ENGINE/DETERMINISM-JITTER-UNDER-LOAD,
    // 003-SERVER/DETERMINISM-JITTER-28S-IN-QUICKCHECK).
    TEST_CASE("y is identical bit for bit over 20 runs with jittered task timing") {
        ThreadPool pool(th::pool_options(16, 2000, 200));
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
        ThreadPool pool(th::pool_options(8));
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

    TEST_CASE("start/wait gives run()'s bits") {
        ThreadPool pool(th::pool_options(8, 2000, 50));
        for (const auto& [name, b] : batches()) {
            CAPTURE(name);
            const auto want = run_ffn(pool, 2, b, b.picks);
            ColdExpertFfn ffn(th::SyntheticModel::get().source(), pool, 512);
            std::vector<float> y(want.size(), -1.0F);
            ffn.start(2, b.x, b.n_rows, b.picks, y);
            CHECK_THROWS_AS(ffn.start(2, b.x, b.n_rows, b.picks, y), std::logic_error);
            const auto t = ffn.wait();
            CHECK(th::same_bits(y, want));
            CHECK(t.start <= t.first_task);
            CHECK(t.first_task <= t.done);
        }
    }

    TEST_CASE("two FFNs on one pool: each waits for and reports its own run only") {
        ThreadPool pool(th::pool_options(4, 2000, 50));
        const auto all = batches();
        const auto& [name, b] = all.front();
        CAPTURE(name);
        const auto want = run_ffn(pool, 2, b, b.picks);
        ColdExpertFfn a(th::SyntheticModel::get().source(), pool, 512);
        ColdExpertFfn other(th::SyntheticModel::get().source(), pool, 512);
        std::vector<float> y(want.size(), -1.0F);
        std::vector<float> y_other(want.size(), -1.0F);
        other.start(2, b.x, b.n_rows, {}, y_other);  // no picks: no job, all three times equal
        const auto mine = other.wait();
        a.start(2, b.x, b.n_rows, b.picks, y);
        const auto again = other.wait();  // a's job is in flight, but it is not other's
        CHECK(again.first_task == mine.first_task);
        CHECK(again.done == mine.done);
        CHECK_THROWS_AS(other.start(2, b.x, b.n_rows, b.picks, y_other), std::logic_error);  // the pool's job
        const auto t = a.wait();
        CHECK(th::same_bits(y, want));
        CHECK(t.start <= t.first_task);
        const auto last = other.wait();  // its failed start's times, not a's run
        CHECK(last.first_task == last.done);
    }
}
