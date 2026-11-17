// SPDX-License-Identifier: Apache-2.0

// The batch model entries (002-ENGINE/BATCH/TESTS spec § The four checks): the 32 committed prompts at
// sessions=32 × context_length 4096 (docs/architecture.md § 8.2's TESTS row) on the real Model Directory, through the
// bodies of support/batch_run.hpp, whose fast default check is host_engine_batch.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "support/batch_run.hpp"
#include "support/model_run.hpp"

using namespace ttiom::test::engine;
using namespace ttiom::test::engine::batch;

namespace {

// The Coded Form entries need the coded pack beside the device pack (exit 77 without it, as devexp_coded_* do).
void coded_pack_or_skip(const std::filesystem::path& model) {
    if (!std::filesystem::exists(model / "coded-pack.gguf")) {
        std::cerr << "skipped: no " << (model / "coded-pack.gguf").string() << "; run ttiom-convert coded-pack\n";
        std::exit(77);  // NOLINT(concurrency-mt-unsafe): before any thread
    }
}

// coded: the same rig in the Coded Form mode (cache.expert_form=coded), with its own kept-line directories.
Rig model_rig(bool coded = false) {
    const std::filesystem::path model = model_dir_or_skip();
    std::vector<std::string> args = {
        "--model-dir", model.string(), "--set", "sessions=32", "--set", "context_length=4096"};
    if (coded) {
        coded_pack_or_skip(model);
        args.insert(args.end(), {"--set", "cache.expert_form=coded"});
    }
    const PromptSet set = read_prompt_set(TTIOM_SOURCE_DIR);
    return {
        .name = coded ? "batch-coded" : "batch",
        .args = std::move(args),
        .repro_args = {"--set", "reproducible=true"},
        .prompts = set.prompts,
        .start_s = set.start_s,
        .tokens = 256,
        .short_tokens = 64,
        .cancel_after = 16,
        .cancel_index = 7,
        .b_engines = 2,
        .parallel_b = false,                     // one device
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
TEST_CASE("batch_repro") { repro(model_rig()); }

// Coded Form mode (004-IQUANTS/CODED-BATCH): the same bodies with cache.expert_form=coded.
// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram -- ctest --preset model -R '^batch_concurrent_coded$'
TEST_CASE("batch_concurrent_coded") { concurrent(model_rig(true)); }

// Run: TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^batch_repro_coded$'
TEST_CASE("batch_repro_coded") {
    const nlohmann::json slots = repro(model_rig(true));
    REQUIRE(slots.is_number_integer());
    CHECK(slots.get<int>() > 0);
}
