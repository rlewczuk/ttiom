// SPDX-License-Identifier: Apache-2.0

// build/ttiom at context_length 131072 on the ≥ 130,000-token passkey prompt (002-ENGINE/ENGINE/LONG-CONTEXT
// acceptance.md, 128K context): the opt-in model entry engine_128k, ~29 min of device time under its recorded
// exception (docs/TESTING_MANUAL.md § Recorded exceptions).

#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>

#include "support/model_run.hpp"
#include "support/passkey.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/tokenizer.hpp"

using nlohmann::json;
using namespace ttiom::test::engine;
using ttiom::test::Subprocess;

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 21600 -- ctest --preset model -R '^engine_128k$'
TEST_CASE("128k") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    // Shard 1's tokenizer only; ModelDir would map every shard.
    const PasskeyPrompt prompt = [&] {
        const ttiom::gguf::Reader shard(model / ttiom::IstaGguf::shard_name(0));
        return passkey_prompt(ttiom::Tokenizer(shard));
    }();
    const RunDir dir;
    bool loaded = false;
    const EngineRun r = run_engine(
        // The watchdog restarts per prefill chunk, and a 2048-token chunk near 128K positions may take over the
        // 120 s default; the run's deadline and ctest's TIMEOUT bound a hang.
        // The default cap and fill (test/engine/CMakeLists.txt): 64 chunks at 16 GiB without the fill would take hours.
        {"--model-dir",
         model.string(),
         "--set",
         "context_length=131072",
         "--set",
         "step_timeout_ms=3600000",
         "--set",
         "memory.cap_mib=auto",
         "--set",
         "moe.host_fill=true"},
        {{{"type", "generate"},
          {"id", "k"},
          {"tokens", prompt.tokens},
          {"temperature", 0},
          {"max_tokens", 16},
          {"ignore_eos", true}}},
        dir,
        std::chrono::seconds(21000),  // under the 21,600 s of ctest and device-run, so the lines are kept
        {.before_requests = [&](Subprocess& p) {
            const auto line = p.wait_line(
                Subprocess::Stream::err,
                [](const std::string& t) {
                    const json j = json::parse(t, nullptr, false);
                    return j.is_object() && j.value("type", "") == "cache_loaded";
                },
                Subprocess::Clock::now() + std::chrono::seconds(1200));
            loaded = line.has_value();
        }});
    CHECK(loaded);
    CHECK(r.exit_code == 0);
    CHECK_FALSE(r.killed);
    CHECK(r.of("startup_failed").empty());
    CHECK(r.of("error").empty());
    CHECK(r.of("fatal").empty());
    for (const auto& w : r.of("warning")) {
        const std::string code = w.value("code", "");  // an uncalibrated Model Directory
        CHECK_MESSAGE(code == "reader_uncalibrated", w.dump());
    }
    const json f = r.final_of("k");
    REQUIRE(f.is_object());
    const std::string text = r.text("k");
    MESSAGE(
        "engine_128k: passkey ",
        prompt.passkey,
        ", text \"",
        text,
        "\", prompt_tokens ",
        f.value("prompt_tokens", 0),
        ", prefill_ms ",
        f.value("/timings/prefill_ms"_json_pointer, 0.0),
        ", decode_tok_s ",
        f.value("/timings/decode_tok_s"_json_pointer, 0.0),
        ", ",
        r.seconds,
        " s");
    CHECK(f.at("finish_reason") == "length");
    CHECK(f.at("prompt_tokens").get<std::size_t>() == prompt.tokens.size());
    CHECK(f.at("completion_tokens") == 16);
    CHECK(text.find(prompt.passkey) != std::string::npos);
    check_unchanged_since(model, t0);
    dir.remove();
}
