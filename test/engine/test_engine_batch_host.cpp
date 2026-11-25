// SPDX-License-Identifier: Apache-2.0

// host_engine_batch (002-ENGINE/BATCH/TESTS spec § Default tests): the four batch bodies of support/batch_run.hpp on
// build/ttiom --fake-backend at sessions=8, the stream checker's rejections, and the committed prompt set.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "support/batch_run.hpp"

using nlohmann::json;
using namespace ttiom::test::engine;
using namespace ttiom::test::engine::batch;

namespace {

// 8 prompts of 4-39 fake ids at a 0.05 s stagger. 100 ms a step: a request of 8 tokens lasts ≈ 0.9 s, well past the
// last write (0.35 s) and the last first token, so every request is still running then. The reproducible runs take
// 50 ms a step (A and B share their configuration): an 8-token request (≈ 0.45 s) still outlasts the last write, so
// run A's 8 streams interleave, all 8 in flight at once (2026-11-15: 62 id changes), as on the device; at 0 ms each
// ended before the next was written. A and B's two engines run side by side (each engine's start and exit under load
// is paid once, not twice): the case takes ≈ 1.9 s, B's 2 × 4 requests one at a time (2026-11-24, was 2.9 s serial).
// batch_cancel's victim asks for 64 tokens, so the cancel, written once the test has read its 2nd token, still lands
// before its end when the test process is descheduled for up to ≈ 6 s under load (2026-11-24: 8 tokens left a 0.6 s
// window, lost at load 50-95).
Rig host_rig() {
    Rig rig{
        .name = "host-batch",
        .args = {"--fake-backend", "--set", "sessions=8", "--set", "fake.step_ms=100"},
        .repro_args = {"--set", "reproducible=true", "--set", "fake.step_ms=50"},
        .tokens = 8,
        .short_tokens = 8,
        .cancel_after = 2,
        .cancel_tokens = 64,
        .cancel_index = 7,
        .b_engines = 2,
        .parallel_runs = true,
        .timeout = std::chrono::seconds(30)};
    for (std::size_t k = 0; k < 8; ++k) {
        Ids p;
        for (std::size_t j = 0; j < 4 + 5 * k; ++j) {
            p.push_back(static_cast<std::int32_t>(3 + (31 * k + 7 * j) % 256));
        }
        rig.prompts.push_back(p);
        rig.start_s.push_back(0.05 * static_cast<double>(k));
    }
    return rig;
}

json token(const std::string& id) { return {{"type", "token"}, {"id", id}, {"token", 5}, {"text", "a"}, {"ms", 1.0}}; }

json busy() { return {{"type", "busy"}, {"ms", 10309.0}}; }

json progress(const std::string& id) {
    return {{"type", "progress"}, {"id", id}, {"prompt_tokens", 4}, {"prefilled", 0}};
}

json final_of(const std::string& id, int completion, const std::string& reason = "length") {
    return {
        {"type", "final"},
        {"id", id},
        {"finish_reason", reason},
        {"prompt_tokens", 4},
        {"completion_tokens", completion}};
}

const Expected two{
    {"a", {.prompt_tokens = 4, .min_tokens = 2, .max_tokens = 2, .finish_reason = "length"}},
    {"b", {.prompt_tokens = 4, .min_tokens = 2, .max_tokens = 2, .finish_reason = "length"}}};

bool has(const std::vector<std::string>& errors, const std::string& part) {
    return std::any_of(errors.begin(), errors.end(), [&](const std::string& e) { return e.find(part) != e.npos; });
}

}  // namespace

TEST_SUITE("batch") {
    TEST_CASE("check_streams: a good interleaved stream gives no error") {
        const std::vector<json> out{token("a"), token("b"), token("a"), token("b"), final_of("b", 2), final_of("a", 2)};
        CHECK(check_streams(out, two).empty());
    }

    TEST_CASE("check_streams skips the engine's id-less busy lines") {
        // The engine writes {"type":"busy","ms":…} without an id when a backend call is silent for
        // min(step_timeout_ms / 2, 10 s), anywhere between two lines (docs/ENGINE-JSONL.md § Interleaving).
        const std::vector<json> out{
            progress("a"),
            busy(),
            token("a"),
            busy(),
            token("b"),
            token("a"),
            final_of("a", 2),
            busy(),
            token("b"),
            final_of("b", 2),
            busy()};
        CHECK(check_streams(out, two).empty());
    }

    TEST_CASE("check_streams rejects a token after a final, a missing final, an unknown id and a short count") {
        SUBCASE("a token after a final") {
            const std::vector<json> out{
                token("a"), token("a"), final_of("a", 2), token("a"), token("b"), token("b"), final_of("b", 2)};
            CHECK(has(check_streams(out, two), "a: a token after its final"));
        }
        SUBCASE("a missing final") {
            const std::vector<json> out{token("a"), token("a"), final_of("a", 2), token("b"), token("b")};
            CHECK(check_streams(out, two) == std::vector<std::string>{"b: no final"});
        }
        SUBCASE("an unknown id") {
            const std::vector<json> out{
                token("a"), token("a"), final_of("a", 2), token("c"), token("b"), token("b"), final_of("b", 2)};
            const auto errors = check_streams(out, two);
            REQUIRE(errors.size() == 1);
            CHECK(has(errors, "unknown id"));
        }
        SUBCASE("a short count") {
            const std::vector<json> out{token("a"), token("a"), final_of("a", 2), token("b"), final_of("b", 1)};
            CHECK(check_streams(out, two) == std::vector<std::string>{"b: 1 tokens, expected 2-2"});
        }
        SUBCASE("completion_tokens unlike the token events, and a wrong finish_reason") {
            const std::vector<json> out{
                token("a"), token("a"), final_of("a", 3), token("b"), token("b"), final_of("b", 2, "cancel")};
            const auto errors = check_streams(out, two);
            CHECK(has(errors, "a: 2 token events, completion_tokens 3"));
            CHECK(has(errors, "b: finish_reason cancel, expected length"));
        }
    }

    TEST_CASE("first_difference") {
        CHECK_FALSE(first_difference({1, 2, 3}, {1, 2, 3}).has_value());
        CHECK(first_difference({1, 2, 3}, {1, 5, 3}) == 1);
        CHECK(first_difference({1, 2}, {1, 2, 3}) == 2);
    }

    TEST_CASE("the committed prompt set: 32 prompts of 100-2,000 ids, 33,585 in all, BOS first") {
        const PromptSet set = read_prompt_set(TTIOM_SOURCE_DIR);
        REQUIRE(set.prompts.size() == 32);
        std::size_t total = 0;
        for (const Ids& p : set.prompts) {
            total += p.size();
            CHECK(p.front() == 0);
        }
        CHECK(total == 33585);
        CHECK(set.prompts[3].size() == 529);
        CHECK(set.start_s.back() == 31);
    }

    TEST_CASE("batch_concurrent's body on the fake") { concurrent(host_rig()); }
    TEST_CASE("batch_queue's body on the fake") { queue(host_rig()); }
    TEST_CASE("batch_cancel's body on the fake") { cancel(host_rig()); }
    TEST_CASE("batch_repro's body on the fake") { repro(host_rig()); }
    TEST_CASE("batch_repro_capped's body on the fake") {
        // Run C at other args (a faster step: no id depends on it), beside A and B; every run seen once, by its
        // name. Run A's own key (the model case's routing trace; the fake writes none) is no config difference
        // between A and B.
        Rig rig = host_rig();
        const RunDir dir;
        rig.a_args = {"--set", "placement.trace=" + (dir.path / "a.trace").string()};
        rig.c_args = {"--set", "fake.step_ms=20"};
        std::string runs;
        rig.each_run = [&](const EngineRun& r, char run) {
            CHECK(r.exit_code == 0);
            runs += run;
        };
        const json slots = repro(rig);
        CHECK_FALSE(slots.is_null());
        CHECK(runs == "A" + std::string(rig.b_engines, 'B') + "C");
        dir.remove();
    }
}
