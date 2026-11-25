// SPDX-License-Identifier: Apache-2.0

// The batch model entries (002-ENGINE/BATCH/TESTS spec § The four checks): the 32 committed prompts at
// sessions=32 × context_length 4096 (docs/architecture.md § 8.2's TESTS row) on the real Model Directory, through the
// bodies of support/batch_run.hpp, whose fast default check is host_engine_batch.

#include <doctest/doctest.h>

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "support/batch_run.hpp"
#include "support/model_run.hpp"
#include "support/trace_facts.hpp"

using namespace ttiom::test::engine;
using namespace ttiom::test::engine::batch;

namespace {

Rig model_rig() {
    const std::filesystem::path model = model_dir_or_skip();
    // The default cap and fill (test/engine/CMakeLists.txt): at 16 GiB without the fill the 32 prompts' chunk steps
    // alone would pass the 22.5-min device-job rule.
    std::vector<std::string> args = {
        "--model-dir", model.string(), "--set", "sessions=32", "--set", "context_length=4096"};
    args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const PromptSet set = read_prompt_set(TTIOM_SOURCE_DIR);
    return {
        .name = "batch",
        .args = std::move(args),
        .repro_args = {"--set", "reproducible=true"},
        .prompts = set.prompts,
        .start_s = set.start_s,
        .tokens = 256,
        .short_tokens = 64,
        .cancel_after = 16,
        .cancel_index = 7,
        .b_engines = 2,
        .parallel_runs = false,                  // one device
        .timeout = std::chrono::seconds(1200)};  // within the 22.5-min device-job rule
}

}  // namespace

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram -- ctest --preset model -R '^batch_concurrent$'
TEST_CASE("batch_concurrent") { concurrent(model_rig()); }

// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram -- ctest --preset model -R '^batch_queue$'
TEST_CASE("batch_queue") { queue(model_rig()); }

// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram -- ctest --preset model -R '^batch_cancel$'
TEST_CASE("batch_cancel") { cancel(model_rig()); }

// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro$'
TEST_CASE("batch_repro") {
    const nlohmann::json slots = repro(model_rig());
    REQUIRE(slots.is_number_integer());
    CHECK(slots.get<int>() > 0);
}

// batch_repro_capped (005-SSD-STREAMING/BATCH-STREAM): batch_repro under a 64 GB cap, IQ2_XS, the fill waited for
// (Reproducible Mode), 32 Sessions on the Model Directory's drive alone, with the prompts and tokens cut to fit the
// 22.5-min device-job rule per engine: every prompt cut to 16 ids (two short-prompt parts per 32-row step) but two
// cut to 100 ids (streamed chunks), 16 tokens each. Run A concurrent with a routing trace, run B one at a time at
// 64 GB, run C one at a time at the default cap (every Host Variant resident, so no Offline pick): the ids of all
// three equal, and cache_slots. After the fill nothing moves: the trace's ticks from the last fill Result on decide
// nothing, and every final has no Promotion and no prefetch or Promotion bytes.
// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro_capped$'
TEST_CASE("batch_repro_capped") {
    const std::filesystem::path model = model_dir_or_skip();
    const PromptSet set = read_prompt_set(TTIOM_SOURCE_DIR);
    Rig rig{
        .name = "batch-capped",
        .args =
            {"--model-dir",
             model.string(),
             "--set",
             "sessions=32",
             "--set",
             "context_length=4096",
             "--set",
             "host.form=iq2_xs",
             "--set",
             "memory.cap_mib=65536",
             "--set",
             "moe.host_fill=true",
             "--set",
             "placement.profile.read_only=true"},
        .repro_args = {"--set", "reproducible=true"},
        .start_s = set.start_s,
        .tokens = 16,
        .b_engines = 2,
        .parallel_runs = false,                  // one device
        .timeout = std::chrono::seconds(1350)};  // the 22.5-min device-job rule
    for (std::size_t k = 0; k < set.prompts.size(); ++k) {
        const std::size_t ids = k == 8 || k == 24 ? 100 : 16;
        rig.prompts.emplace_back(set.prompts[k].begin(), set.prompts[k].begin() + static_cast<std::ptrdiff_t>(ids));
    }
    const KeptRunDir trace_dir("batch-capped-trace");
    const std::filesystem::path trace = trace_dir.dir.path / "a.trace";
    rig.a_args = {"--set", "placement.trace=" + trace.string()};
    rig.c_args = kDefaultCapAndFill;
    rig.each_run = [](const EngineRun& r, char run) {
        CAPTURE(run);
        for (const auto& f : r.of("final", false)) {
            CAPTURE(f.value("id", ""));
            const auto& st = f.at("stats");
            CHECK(st.at("promotions") == 0);
            CHECK(st.at("ssd_prefetch_bytes") == 0);
            CHECK(st.at("ssd_promotion_bytes") == 0);
            if (run == 'C') {
                CHECK(st.at("offline_picks") == 0);  // every Host Variant resident: no second capped run
            }
        }
    };
    const nlohmann::json slots = repro(rig);
    REQUIRE(slots.is_number_integer());
    CHECK(slots.get<int>() > 0);
    const TraceFacts f = trace_facts(trace);
    MESSAGE(
        "batch_repro_capped: run A's trace ",
        std::filesystem::file_size(trace),
        " B, Offline ",
        f.offline,
        " of ",
        f.picks,
        " picks, ",
        f.ticks,
        " ticks, the last Prefetch Result at tick ",
        f.last_prefetch_result_tick);
    CHECK(f.last_prefetch_result_tick > 0);
    CHECK(f.moved_from_last_prefetch_result == 0);
    CHECK(f.offline > 0);
}
