// SPDX-License-Identifier: Apache-2.0

// engram_model (PATH spec § engram_model): the whole Engram path on the Model Directory's Engram File. Lookup's rows
// bit-exact with golden engram.rows; then one 40-layer stack at Config{} whose Engram hook is
// EngramStage(model_dir.engram(), Config{}): ADD's Device add bounds at blocks 1 and 14 under PerLayer, and DENSE's
// chained KL and top-1 bounds under Forced with RefMoeHook. Expected values: the golden sets and REF's reports.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "add_checks.hpp"
#include "block_checks.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "padding_hooks.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"
#include "stack_cases.hpp"
#include "stamp_moe_hook.hpp"
#include "test_paths.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace dense = ttiom::test::dense;
namespace engram = ttiom::engram;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;
using ttiom::test::engram::StampMoeHook;

namespace {

// $TTIOM_MODEL_DIR, opened once, or exit 77 (ctest's skip) while it holds no manifest.json.
const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string() << "\n";
            std::exit(77);
        }
        return ttiom::ModelDir::open(path);
    }();
    return dir;
}

// The stack of the stage cases, opened once per process.
struct Rig {
    Rig() :
        s2(dense::Golden::open("s2")),
        c1(dense::Golden::open("c1")),
        stage(model_dir().engram(), engram::Config{}),
        stack(ttiom::dense::testing::open(
            dense::device(), model_dir(), ttiom::dense::Config{}, stamp, &stage, ttiom::dense::testing::OpenOptions{})),
        blocks{
            .stack = *stack,
            .log = log,
            .ref_moe = ref_moe,
            .ref_engram = ref_engram,
            .moe = moe,
            .engram = spare_engram,
            .s2 = s2,
            .c1 = c1,
            .layers = layers} {}

    dense::CallLog log;
    dense::RefMoeHook ref_moe;
    dense::RefEngramHook ref_engram;  // spare: the drivers' use(golden); the stack has the stage
    dense::PaddingMoeHook moe{log, ref_moe};
    StampMoeHook stamp{moe};
    dense::PaddingEngramHook spare_engram{log, ref_engram};  // never in the stack: Blocks needs one
    dense::Golden s2, c1;
    std::vector<int> layers = dense::stack_layers();
    engram::EngramStage stage;
    std::unique_ptr<ttiom::dense::LayerStack> stack;
    dense::Blocks blocks;
};

Rig& rig() {
    static std::unique_ptr<Rig> r;
    if (!r) {
        const dense::Timed t("engram_model open");
        r = std::make_unique<Rig>();
        dense::before_device_close([] { r.reset(); });
        const auto& hooks = ttiom::dense::testing::memory_report(*r->stack).hooks;
        for (const auto& [name, bytes] : hooks) {
            std::clog << "engram_model memory report: " << name << " " << bytes << " B\n";
        }
    }
    r->log.calls.clear();
    return *r;
}

// The bf16 bits of golden values (bf16 widened to fp32 exactly).
std::uint16_t golden_bits(float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); }

// dense-fast's rule on c1 (test/dense/model/test_dense_model.cpp's mixed(), as dense_full_c1 cuts its schedules):
// a chunked prefill to T - 33, Rows32 to T - 1, a Score16 window straddling T, then Decode; compared from T - 33.
dense::Schedule mixed(const dense::Golden& g) {
    const std::int64_t t = g.n_tokens();
    return {
        {{dense::Shape::Chunk, 0, t - 33},
         {dense::Shape::Rows32, t - 33, t - 1},
         {dense::Shape::Score16, t - 1, t + 15},
         {dense::Shape::Decode, t + 15, g.end()}},
        t - 33};
}

}  // namespace

TEST_SUITE("engram_model") {
    // Every refdata/model/real set holding engram.rows at both layers and every position, fed as the stack feeds a
    // sequence: Prefill chunks of 2,048, then one Decode step per decode position (both reader pools).
    TEST_CASE("ENGRAM model: rows") {
        const dense::Timed t("ENGRAM model: rows");
        engram::Lookup lookup(model_dir().engram(), engram::Config{});
        std::vector<std::string> sets;
        for (const auto& entry : std::filesystem::directory_iterator(dense::refdata_dir() / "model" / "real")) {
            if (entry.is_directory() && std::filesystem::exists(entry.path() / "manifest.json")) {
                sets.push_back(entry.path().filename().string());
            }
        }
        std::sort(sets.begin(), sets.end());
        std::vector<std::string> checked;
        for (const std::string& name : sets) {
            std::unique_ptr<dense::Golden> g;
            try {
                g = std::make_unique<dense::Golden>(dense::Golden::open(name));
            } catch (const std::exception& e) {
                std::clog << "ENGRAM model rows: " << name << " not a golden set (" << e.what() << ")\n";
                continue;
            }
            if (!g->holds(1, "engram.rows", 0, g->end()) || !g->holds(14, "engram.rows", 0, g->end())) {
                const bool some = g->holds(1, "engram.rows", g->end() - 1, 1);
                std::clog << "ENGRAM model rows: " << name
                          << (some ? " holds engram.rows at some positions only: not checked\n"
                                   : " holds no engram.rows\n");
                continue;
            }
            CAPTURE(name);
            const std::span<const std::int32_t> tokens(g->tokens().data(), static_cast<std::size_t>(g->end()));
            std::vector<Step> steps;
            for (std::int64_t p = 0; p < g->n_tokens(); p += engram::kChunkRows) {
                const std::int64_t rows = std::min<std::int64_t>(engram::kChunkRows, g->n_tokens() - p);
                steps.push_back(
                    {Mode::Prefill,
                     tokens.subspan(static_cast<std::size_t>(p), static_cast<std::size_t>(rows)),
                     p,
                     Logits::None});
            }
            for (std::int64_t p = g->n_tokens(); p < g->end(); ++p) {
                steps.push_back({Mode::Decode, tokens.subspan(static_cast<std::size_t>(p), 1), p, Logits::None});
            }
            std::size_t mismatches = 0, values = 0;
            for (const Step& step : steps) {
                const auto n = static_cast<std::int64_t>(step.tokens.size());
                lookup.begin(step);
                for (const int layer : {1, 14}) {
                    const std::span<const bfloat16> got = lookup.wait(layer);
                    const std::vector<float> want = g->rows(layer, "engram.rows", step.start_pos, n).data;
                    REQUIRE(got.size() == want.size());
                    for (std::size_t i = 0; i < got.size(); ++i) {
                        if (std::bit_cast<std::uint16_t>(got[i]) == golden_bits(want[i])) {
                            continue;
                        }
                        if (++mismatches <= 10) {
                            std::clog << "ENGRAM model rows: " << name << " L" << layer << " position "
                                      << step.start_pos + static_cast<std::int64_t>(i / engram::kTokenValues)
                                      << " column " << i % engram::kTokenValues << ": got " << std::hex
                                      << std::bit_cast<std::uint16_t>(got[i]) << ", golden " << golden_bits(want[i])
                                      << std::dec << "\n";
                        }
                    }
                    values += got.size();
                }
            }
            std::clog << "ENGRAM model rows: " << name << ", " << g->end() << " positions, " << values << " values, "
                      << mismatches << " differ\n";
            CHECK(mismatches == 0);
            checked.push_back(name);
        }
        std::string list;
        for (const std::string& s : checked) {
            list += " " + s;
        }
        std::clog << "ENGRAM model rows: sets checked:" << list << "\n";
        CHECK(std::find(checked.begin(), checked.end(), "c1") != checked.end());  // dense-full's sets
        CHECK(std::find(checked.begin(), checked.end(), "cs1") != checked.end());
    }

    // ADD's Device add checks on the file-built stage, every dense_fast() schedule of s2 and c1 at layers 1 and 14;
    // each step's timings() filled.
    TEST_CASE("ENGRAM model: blocks 1 and 14") {
        const dense::Timed t("ENGRAM model: blocks 1 and 14");
        Rig& r = rig();
        for (const dense::Run& run : dense::dense_fast().runs) {
            const dense::Golden& g = run.set == "s2" ? r.s2 : r.c1;
            REQUIRE(g.set() == run.set);
            for (const int layer : {1, 14}) {
                for (std::size_t s = 0; s < run.schedules.size(); ++s) {
                    const std::string where = run.set + " L" + std::to_string(layer) + " schedule " + std::to_string(s);
                    CAPTURE(where);
                    std::size_t last_rows = 0, steps = 0;
                    const auto check_timings = [&] {
                        const engram::Timings& tm = r.stage.timings();
                        CHECK(tm.rows == 48 * last_rows);
                        CHECK(tm.unique_rows > 0);
                        CHECK(tm.unique_rows <= tm.rows);
                        CHECK(tm.read_ms[0] > 0);
                        CHECK(tm.read_ms[1] > 0);
                        CHECK(tm.wait_ms[0] >= 0);
                        CHECK(tm.wait_ms[1] >= 0);
                        CHECK(tm.hash_ms >= 0);
                    };
                    ttiom::test::engram::check_device_add(
                        ttiom::test::engram::AddRig{
                            .stack = *r.stack,
                            .ref_moe = r.ref_moe,
                            .ref_engram = r.ref_engram,
                            .stage = r.stage,
                            .last_step = [&] { return std::pair{r.stamp.last_start(), r.stamp.last_rows()}; },
                            .before_step =
                                [&](const Step& step) {
                                    if (last_rows > 0) {
                                        check_timings();
                                    }
                                    last_rows = step.tokens.size();
                                    ++steps;
                                }},
                        g,
                        layer,
                        run.schedules[s]);
                    check_timings();
                    std::clog << "ENGRAM model blocks, " << where << ": " << steps << " steps with timings\n";
                    r.log.calls.clear();
                }
            }
        }
    }

    // DENSE's chained bounds with the stage in place of RefEngramHook: s2 on dense-fast's schedules (as STACK full:
    // forced), c1 on dense_full_c1's cut (its prefill + Decode schedule and mixed()).
    TEST_CASE("ENGRAM model: forced") {
        const dense::Timed t("ENGRAM model: forced");
        Rig& r = rig();
        dense::check_forced(r.blocks, r.s2, "s2", dense::schedules_of("s2"), dense::stack_layers());
        r.log.calls.clear();
        for (const dense::Run& run : dense::dense_full().runs) {
            if (run.set != "c1" || run.mode != dense::RefMode::Forced) {
                continue;
            }
            const std::vector<dense::Schedule> schedules{run.schedules.front(), mixed(r.c1)};
            dense::check_forced(r.blocks, r.c1, run.ref_set, schedules, dense::stack_layers());
            r.log.calls.clear();
        }
    }
}
