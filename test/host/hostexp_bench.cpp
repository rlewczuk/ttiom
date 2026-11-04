// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: ColdExpertFfn::run() on the ISTA weights of layers 0, 17, 23 and 25,
// for decode (1 row, 6 experts) and batches of R rows per expert over 64 experts.
// Prints a Markdown table: ms per run(), rows/s and GB/s of expert weights read
// (the 3 slices of each distinct picked expert). Built, not registered in ctest; run
// it under `scripts/device-run --device --ram` (timing-sensitive).
//
//   hostexp_bench [--cpus LIST]... [--seconds S]
//
// Without --cpus: the core sets 0-15 (16 threads) and 2-15 (ARCH § 2's default).
// TTIOM_ISTA_DIR names the shards.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/loader/ista.hpp"

using ttiom::host::ColdExpertFfn;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;

namespace {

constexpr int hidden = 5120;
constexpr int layers[] = {0, 17, 23, 25};

struct Case {
    std::string name;
    int n_rows;
    std::vector<ColdPick> picks;
    int experts;
};

Case decode_case() {
    Case c{"decode", 1, {}, 6};
    for (int i = 0; i < 6; ++i) {
        c.picks.push_back({0, 17 + 61 * i, 0.25F});
    }
    return c;
}

// 64 experts (every 6th), each with exactly rows_per_expert rows; picks laid out
// expert-minor so each row's (at most) 6 picks are distinct experts.
Case batch_case(int rows_per_expert) {
    const int n_picks = 64 * rows_per_expert;
    Case c{"R=" + std::to_string(rows_per_expert), (n_picks + 5) / 6, {}, 64};
    for (int p = 0; p < n_picks; ++p) {
        c.picks.push_back({p / 6, 6 * (p % 64), 0.25F});
    }
    return c;
}

std::uint64_t layer_bytes(const ttiom::IstaGguf& g, int layer) {
    std::uint64_t b = 0;
    for (const auto m : {ttiom::Matrix::gate, ttiom::Matrix::up, ttiom::Matrix::down}) {
        b += g.experts(layer, m).slice_size;
    }
    return b;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> core_sets;
    double seconds = 2.0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            core_sets.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: hostexp_bench [--cpus LIST]... [--seconds S]\n");
            return 64;
        }
    }
    if (core_sets.empty()) {
        core_sets = {"0-15", "2-15"};
    }
    const char* dir = std::getenv("TTIOM_ISTA_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::fprintf(stderr, "hostexp_bench: set TTIOM_ISTA_DIR\n");
        return 64;
    }
    const ttiom::IstaGguf gguf(dir, ttiom::MapMode::map);

    std::vector<Case> cases{decode_case()};
    for (const int r : {1, 4, 8, 16, 64, 256}) {
        cases.push_back(batch_case(r));
    }
    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());
    }
    std::vector<float> y(x.size());

    std::printf("| core set | threads | case | rows | ms per run() | rows/s | GB/s |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    for (const auto& set : core_sets) {
        ThreadPool pool(ThreadPoolOptions{ttiom::host::parse_cpu_list(set)});
        ColdExpertFfn ffn(gguf, pool, max_rows);
        for (const auto& c : cases) {
            // warm-up: fault the slices in, one pass per layer
            for (const int l : layers) {
                ffn.run(l, x, c.n_rows, c.picks, y);
            }
            int runs = 0;
            std::uint64_t bytes = 0;
            const auto start = std::chrono::steady_clock::now();
            double elapsed = 0;
            do {
                for (const int l : layers) {
                    ffn.run(l, x, c.n_rows, c.picks, y);
                    bytes += layer_bytes(gguf, l) * static_cast<std::uint64_t>(c.experts);
                    ++runs;
                }
                elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            } while (elapsed < seconds);
            std::printf(
                "| %s | %d | %s | %d | %.3f | %.0f | %.1f |\n",
                set.c_str(),
                pool.size(),
                c.name.c_str(),
                c.n_rows,
                1e3 * elapsed / runs,
                c.n_rows * runs / elapsed,
                static_cast<double>(bytes) / elapsed / 1e9);
            std::fflush(stdout);
        }
    }
    return 0;
}
