// SPDX-License-Identifier: Apache-2.0

// The batch model entries (002-ENGINE/BATCH/TESTS spec § The four checks): the 32 committed prompts at
// sessions=32 × context_length 4096 (docs/architecture.md § 8.2's TESTS row) on the real Model Directory, through the
// bodies of support/batch_run.hpp, whose fast default check is host_engine_batch.

#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "support/batch_run.hpp"
#include "support/model_run.hpp"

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
