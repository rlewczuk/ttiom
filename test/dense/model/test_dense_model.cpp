// SPDX-License-Identifier: Apache-2.0

// STACK's model tests (002-ENGINE/DENSE/STACK spec § Model tests), one doctest suite each, registered as
// dense_full_c1, dense_full_cs1, dense_long and dense_128k. Each opens its own LayerStack at every layer with Config{}
// (context 131,072): the golden runs over the Padding hooks on the Ref hooks (their junk stays zero), dense_128k with
// ZeroMoeHook and no Engram hook.
// Expected values: the golden sets, REF's reports and docs/architecture.md § 4.2.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "alloc_check.hpp"
#include "dense/step_tables.hpp"
#include "attn_golden.hpp"
#include "block_checks.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "indexer_golden.hpp"
#include "padding_hooks.hpp"
#include "ref_hooks.hpp"
#include "ref_report.hpp"
#include "selection.hpp"
#include "stack_cases.hpp"
#include "stack_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/loader/model_dir.hpp"

using namespace ttiom::test::dense;
namespace testing = ttiom::dense::testing;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = ttiom::ModelDir::open(ttiom::test::require_path("TTIOM_MODEL_DIR"));
    return dir;
}

std::deque<Golden> opened(const std::string& set) {
    std::deque<Golden> d;
    d.emplace_back(Golden::open(set));
    return d;
}

// The golden runs' stack, opened once per process on its first set.
struct Rig {
    Rig(const std::string& first_set, const ttiom::dense::Config& config) :
        golden(opened(first_set)),
        stack(testing::open(device(), model_dir(), config, moe, &engram, testing::OpenOptions{})),
        blocks{
            .stack = *stack,
            .log = log,
            .ref_moe = ref_moe,
            .ref_engram = ref_engram,
            .moe = moe,
            .engram = engram,
            .s2 = golden.front(),
            .c1 = golden.front(),
            .layers = layers} {}

    const Golden& set(const std::string& name) {
        for (const Golden& g : golden) {
            if (g.set() == name) {
                return g;
            }
        }
        return golden.emplace_back(Golden::open(name));
    }

    CallLog log;
    RefMoeHook ref_moe;
    RefEngramHook ref_engram;
    PaddingMoeHook moe{log, ref_moe};
    PaddingEngramHook engram{log, ref_engram};
    std::deque<Golden> golden;
    std::vector<int> layers = stack_layers();
    std::unique_ptr<ttiom::dense::LayerStack> stack;
    Blocks blocks;
};

// `config` applies to the first call only: one suite per process.
Rig& rig(const std::string& first_set, const ttiom::dense::Config& config = {}) {
    static std::unique_ptr<Rig> r;
    if (!r) {
        const Timed t("model open");
        r = std::make_unique<Rig>(first_set, config);
        before_device_close([] { r.reset(); });
    }
    r->log.calls.clear();
    return *r;
}

// Every run of `selection` on `set` whose golden holds the routed output (spec § Runs: l1 and cs2 are not run).
std::vector<Run> runs_of(const Selection& selection, const std::string& set) {
    std::vector<Run> out;
    for (const Run& run : selection.runs) {
        if (run.set == set && run.golden_routed) {
            out.push_back(run);
        }
    }
    return out;
}

// dense-fast's rule on a set of T prompt and D decode positions (plan.md Decision 2, the first dense_full run over
// 20 minutes): a chunked prefill to T - 33, Rows32 to T - 1, a Score16 window straddling T, then Decode; compared
// from T - 33.
Schedule mixed(const Golden& g) {
    const std::int64_t t = g.n_tokens();
    return {
        {{Shape::Chunk, 0, t - 33},
         {Shape::Rows32, t - 33, t - 1},
         {Shape::Score16, t - 1, t + 15},
         {Shape::Decode, t + 15, g.end()}},
        t - 33};
}

// The run's schedules, or with `cut` its prefill + Decode schedule and the mixed one in place of the whole-sequence
// Rows32 and Score16 schedules (dense-full: plan.md Decisions 2 and 14, one model test per set within 22.5 minutes).
std::vector<Schedule> schedules_for(const Run& run, const Golden& g, bool cut) {
    if (!cut) {
        return run.schedules;
    }
    return {run.schedules.front(), mixed(g)};
}

void golden_set(const Selection& selection, const std::string& set, bool cut) {
    Rig& r = rig(set);
    const Golden& g = r.set(set);
    for (const Run& run : runs_of(selection, set)) {
        CAPTURE(name(run.mode));
        if (run.mode == RefMode::PerLayer) {
            for (const int L : run.layers) {
                CAPTURE(L);
                check_per_layer(r.blocks, g, run.ref_set, L, schedules_for(run, g, cut));
                r.log.calls.clear();
            }
        } else {
            check_forced(r.blocks, g, run.ref_set, schedules_for(run, g, cut), stack_layers());
            r.log.calls.clear();
        }
    }
}

// Layer 20's golden candidate blocks for the step's rows into attn.candidates of its shape (block ids ascending,
// kSentinel after): a per-layer run of a layer that applies them leaves them as at open (blocks 0 .. 2047), which
// past 16,384 compressed positions hides the newest ones from it.
void write_golden_candidates(ttiom::dense::LayerStack& stack, const Golden& g, int chunk_tokens, const Step& step) {
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    ttnn::Tensor& t = testing::buffers(stack, rows > 32 ? chunk_tokens : 32).get("attn.candidates");
    const std::size_t width = t.logical_shape()[-1];
    std::vector<std::uint32_t> v(t.logical_shape().volume(), ttiom::dense::kSentinel);
    const HostTensor<std::int64_t> mask = g.index_rows(kCandidateSource, "indexer.candidates", step.start_pos, rows);
    for (std::int64_t r = 0; r < rows; ++r) {
        std::size_t n = 0;
        std::int64_t last = -1;
        const auto row = mask.row(r);
        for (std::size_t c = 0; c < row.size(); ++c) {
            const auto b = static_cast<std::int64_t>(c) / kCandidateBlock;
            if (row[c] != 0 && b != last) {
                REQUIRE(n < width);
                v[(static_cast<std::size_t>(r) * width) + n++] = static_cast<std::uint32_t>(b);
                last = b;
            }
        }
    }
    ttnn::copy_to_device(ttnn::Tensor::from_vector(std::move(v), t.tensor_spec()), t);
    tt::tt_metal::distributed::Finish(t.device()->mesh_command_queue(0));
}

}  // namespace

TEST_SUITE("dense_full_c1") {
    TEST_CASE("dense_full: c1") {
        const Timed t("dense_full: c1");
        golden_set(dense_full(), "c1", true);
    }
}

TEST_SUITE("dense_full_cs1") {
    TEST_CASE("dense_full: cs1") {
        const Timed t("dense_full: cs1");
        golden_set(dense_full(), "cs1", true);
    }
}

// LAYER-MAJOR-SWEEP (docs/architecture.md § 10.7 Accuracy): cs1's forced prefill + Decode run on a stack opened at
// sweep_tokens 4,096 (R 2,048), its 3,800-row prefill once as one W = 2 Prefill Sweep and once as its two chunk steps,
// each within dense_full's bounds, both printed.
TEST_SUITE("dense_sweep_cs1") {
    TEST_CASE("dense_sweep: cs1 forced, a W = 2 Prefill Sweep and its chunk steps") {
        const Timed t("dense_sweep: cs1");
        Rig& r = rig("cs1", ttiom::dense::Config{.sweep_tokens = 4'096});
        REQUIRE(r.ref_moe.sweep_tokens() == 4'096);
        const Golden& g = r.set("cs1");
        for (const Run& run : runs_of(dense_full(), "cs1")) {
            if (run.mode != RefMode::Forced) {
                continue;
            }
            const std::vector<Schedule> prefill_decode{run.schedules.front()};
            for (const int rows : {4'096, r.ref_moe.chunk_tokens()}) {
                CAPTURE(rows);
                check_forced(r.blocks, g, run.ref_set, prefill_decode, stack_layers(), rows);
                r.log.calls.clear();
            }
        }
    }
}

TEST_SUITE("dense_long") {
    TEST_CASE("dense_long: l1-inject") {
        const Timed t("dense_long: l1-inject");
        golden_set(dense_long(), "l1-inject", false);
    }

    // The top-512 at the index sources 2, 20 and 24 unforced, on per-layer inputs: window columns equal and the
    // compressed columns' topk_shared_fraction >= 0.95 on the device's own index scores; layer 20's candidates
    // printed (the filter acts past 16,384 compressed positions).
    TEST_CASE("dense_long: top-512 overlap") {
        const Timed t("dense_long: top-512 overlap");
        Rig& r = rig("l1-inject");
        const Golden& g = r.set("l1-inject");
        const Run run = runs_of(dense_long(), "l1-inject").front();
        REQUIRE(run.mode == RefMode::PerLayer);
        const std::optional<RefReport> ref = RefReport::open(run.ref_set, "per-layer");
        for (const int L : {2, 20, 24}) {
            CAPTURE(L);
            attn_golden::LayerRun::PerSchedule out;
            const ProbeSink append = appender(out.probes);
            PerLayerOptions options{.force_topk = false, .check_out = false, .points = {"attn.topk", "indexer.score"}};
            if (L == kCandidateSource) {
                options.points.emplace_back("indexer.candidates");
            }
            if (testing::layer_table(*r.stack)[L].candidates == ttiom::dense::Candidates::applies) {
                options.before_step = [&](const Step& s) {
                    write_golden_candidates(*r.stack, g, r.ref_moe.chunk_tokens(), s);
                };
            }
            options.extra = [&](const ProbeKey& k, const Probe& p) {
                if (k.point == "indexer.score") {
                    for (std::size_t i = 0; i < p.positions.size(); ++i) {
                        const auto row = p.values.row(static_cast<std::int64_t>(i));
                        out.scores[p.positions[i]].assign(row.begin(), row.end());
                    }
                    return;
                }
                append(k, p);
            };
            check_per_layer(r.blocks, g, run.ref_set, L, run.schedules, options);
            r.log.calls.clear();
            indexer_golden::check_topk(g, ref, L, out, L, true);
            if (L == kCandidateSource) {
                indexer_golden::check_candidates(g, L, run.schedules.front(), out, false);
            }
        }
    }
}

TEST_SUITE("dense_128k") {
    // A chunked prefill of positions 0-131,039 (63 chunks of 2,048 and one of 2,016) on l1-inject's prompt ids
    // repeated, 32 traced Decode steps to 131,071, then a step at 131,072, which throws.
    TEST_CASE("dense_128k: 131,072 positions") {
        const Timed t("dense_128k");
        constexpr std::int64_t kContext = 131'072, kPrefill = kContext - 32;
        std::vector<std::int32_t> tokens;
        {
            const Golden g = Golden::open("l1-inject");
            const auto prompt = std::span(g.tokens()).first(static_cast<std::size_t>(g.n_tokens()));
            for (std::int64_t i = 0; i <= kContext; ++i) {
                tokens.push_back(prompt[static_cast<std::size_t>(i % static_cast<std::int64_t>(prompt.size()))]);
            }
        }
        ZeroMoeHook moe;
        ttnn::MeshDevice& dev = device();
        const std::shared_ptr<AllocationLog> log = AllocationLog::install(dev);
        std::unique_ptr<ttiom::dense::LayerStack> stack =
            ttiom::dense::LayerStack::open(dev, model_dir(), ttiom::dense::Config{}, moe, nullptr);
        log->mark_open_done();
        const AllocTotals opened = alloc_totals(dev);
        const auto run = [&](const Step& s) { stack->run(s); };

        // MemoryReport by class, against docs/architecture.md § 4.2.
        const ttiom::dense::MemoryReport& report = testing::memory_report(*stack);
        const WeightBytes w = weight_bytes(*stack, model_dir().device_pack());
        std::clog << std::format(
            "dense_128k weights: {} B, Pack {} B + alignment {} B\n", report.weights, w.pack, w.alignment);
        CHECK(report.weights <= w.pack + w.alignment);
        const std::size_t kv_align = kv_alignment(*stack);
        std::clog << std::format("dense_128k kv: {} B, § 4.2 508,583,936 B + alignment {} B\n", report.kv, kv_align);
        CHECK(report.kv <= 508'583'936 + kv_align);  // § 4.2 "KV cache" + each KV tensor's alignment (Decision 13)
        // § 4.2: activations of both shapes, the RoPE tables and the index keys' TILE copies.
        CHECK(report.activations <= std::size_t{1'672'596'480} + 45'394'944 + 67'182'592 + 61'446'144);
        CHECK(report.trace_region == ttiom::dense::DeviceConfig{}.trace_region_bytes);

        const auto finite = [](std::span<const float> v) {
            return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
        };
        const auto step = [&](Mode mode, std::int64_t start, std::int64_t rows, Logits logits) {
            return Step{
                .mode = mode,
                .tokens = std::span(tokens).subspan(static_cast<std::size_t>(start), static_cast<std::size_t>(rows)),
                .start_pos = start,
                .logits = logits};
        };
        for (std::int64_t start = 0; start < kPrefill; start += 2048) {
            const std::int64_t rows = std::min<std::int64_t>(2048, kPrefill - start);
            const bool last = start + rows == kPrefill;
            const Step s = step(Mode::Prefill, start, rows, last ? Logits::Last : Logits::None);
            if (!last) {
                run(s);
                continue;
            }
            GraphPeak peak{};
            const auto [before, after] =
                allocation_around(dev, [&] { peak = graph_peak(dev, [&] { run(s); }); }, "dense_128k last chunk");
            std::clog << "dense_128k last chunk [" << start << ", " << start + rows << "): dram peak "
                      << peak.dram_peak_bytes << " B, " << peak.buffer_allocations << " buffer allocations\n";
            CHECK(after.dram == before.dram);
            CHECK(after.l1 == before.l1);
            CHECK(peak.dram_peak_bytes < static_cast<long long>(transient_reserve_bytes));
            CHECK_MESSAGE(finite(stack->logits()), "non-finite logits at position ", kPrefill - 1);
        }
        for (std::int64_t p = kPrefill; p < kContext; ++p) {
            const Step s = step(Mode::Decode, p, 1, Logits::Last);
            if (p + 1 < kContext) {
                run(s);
            } else {
                const GraphPeak peak = graph_peak(dev, [&] { run(s); });
                CHECK(peak.buffer_allocations == 0);
            }
            CHECK_MESSAGE(finite(stack->logits()), "non-finite logits at position ", p);
        }
        CHECK(stack->position() == kContext);
        CHECK_THROWS(stack->run(step(Mode::Decode, kContext, 1, Logits::Last)));
        const AllocTotals end = alloc_totals(dev);
        CHECK(end.dram == opened.dram);
        // The buffers a step allocated that are still alive (PREFILL-WARM-OPEN: none); the AllocationLog's records map
        // each to its step when a regression needs diagnosis.
        const std::vector<AllocationRecord> records = log->records();
        const auto alive = std::count_if(
            records.begin(), records.end(), [](const AllocationRecord& rec) { return rec.after_open && rec.alive; });
        CHECK_MESSAGE(alive == 0, alive, " buffers allocated in steps still alive");
        expect_no_buffer_in_transients(dev, *log, testing::trace_ids(*stack));
        stack.reset();
    }
}
