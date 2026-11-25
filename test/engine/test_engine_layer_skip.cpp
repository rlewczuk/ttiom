// SPDX-License-Identifier: Apache-2.0

// prefill.layer_skip's exactness (005-SSD-STREAMING/LAYER-SKIP) on the full model in process: MOE's kit (LayerStack
// + MoeStep, every Host Variant resident, Reproducible Mode), opened once with Config::layer_skip, each prompt's
// chunks given the engine's full_from (engine::detail::full_from) with the layout's tail T, a test-only T − 1, or 0
// (the flag off). Bitwise: the prompt's last-row logits and every decode step's logits; the runs need host logits,
// which build/ttiom does not emit, so the key → engine → DeviceBackend path is engine_layer_skip_stream's.
// Run: see the entries' registration (test/engine/CMakeLists.txt).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "device_fixture.hpp"
#include "engine/scheduler.hpp"
#include "moe_stack.hpp"

namespace moe = ttiom::test::moe;
using ttiom::test::dense::device;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<std::int32_t>;

namespace {

constexpr int kChunk = 2'048;     // the built-in prefill.chunk_tokens, Reproducible Mode's
constexpr int kDecode = 64;       // greedy decode steps after each prompt
constexpr int kPool = 16;         // the pool of the gate's 16-core cell
constexpr int kContext = 16'384;  // the 8,192-token prompt and its decode

// python/src/ttiom/eval/data/speed-prompt.ids.json: BOS, then 8,191 ids of the speed prompt.
Ids speed_prompt() {
    const std::filesystem::path path =
        std::filesystem::path(TTIOM_SOURCE_DIR) / "python/src/ttiom/eval/data/speed-prompt.ids.json";
    const nlohmann::json j = nlohmann::json::parse(std::ifstream(path));
    Ids ids = j.at("ids").get<Ids>();
    if (ids.size() != 8'192) {
        throw std::runtime_error(path.string() + ": " + std::to_string(ids.size()) + " ids, not 8,192");
    }
    return ids;
}

// The model's tail, from the Device Pack's inference config as DeviceBackend computes it.
std::int64_t model_tail() {
    return ttiom::dense::skip_layout(
               ttiom::dense::ModelArgs::parse(
                   moe::model_dir().device_pack().metadata().get<std::string>("ttiom-pack.config.inference")))
        .tail;
}

std::unique_ptr<moe::MoeStack> open_stack() {
    (void)moe::model_dir();  // the exit 77 before the device opens
    std::unique_ptr<moe::MoeStepKit> kit;
    try {
        kit = moe::make_moe_step(
            moe::model_dir(),
            {.moe = {.reproducible = true, .overlap = true}, .pool_size = kPool, .host = moe::KitHost::full});
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
    const auto t0 = Clock::now();
    auto stack = std::make_unique<moe::MoeStack>(
        device(),
        moe::model_dir(),
        std::move(kit),
        moe::StackOptions{.config = {.context_length = kContext, .chunk_tokens = kChunk, .layer_skip = true}});
    std::cout << "engine_layer_skip: open, fill and initial load "
              << std::chrono::duration<double>(Clock::now() - t0).count() << " s\n";
    return stack;
}

struct Run {
    moe::Generated g;
    std::int64_t skipped = 0;  // the rows whose chunks skipped
    double seconds = 0;
};

Run run(moe::MoeStack& stack, const Ids& prompt, std::int64_t tail, const char* name) {
    Run r;
    const auto t0 = Clock::now();
    r.g = stack.generate_greedy(prompt, kDecode, true, tail);
    r.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    for (std::size_t at = 0; at < prompt.size(); at += kChunk) {
        const auto rows = static_cast<std::int64_t>(std::min<std::size_t>(kChunk, prompt.size() - at));
        r.skipped +=
            ttiom::engine::detail::full_from(static_cast<std::int64_t>(prompt.size() - at), rows, kChunk, tail);
    }
    std::cout << "engine_layer_skip: " << name << ": " << prompt.size() << " tokens, tail " << tail << ", " << r.skipped
              << " rows skipped, " << r.seconds << " s\n";
    return r;
}

// Bitwise: the ids, then every row's logits (row 0 the prompt's last, row i decode step i's).
bool same(const Run& a, const Run& b) { return a.g.tokens == b.g.tokens && a.g.logits == b.g.logits; }

void check_same(const Run& a, const Run& b) {
    CHECK(a.g.tokens == b.g.tokens);
    REQUIRE(a.g.logits.size() == b.g.logits.size());
    REQUIRE(a.g.logits.size() % kDecode == 0);
    const std::size_t vocab = a.g.logits.size() / kDecode;
    for (int i = 0; i < kDecode; ++i) {
        CAPTURE(i);
        const auto first = static_cast<std::ptrdiff_t>(i * vocab);
        CHECK(std::equal(
            a.g.logits.begin() + first,
            a.g.logits.begin() + first + static_cast<std::ptrdiff_t>(vocab),
            b.g.logits.begin() + first));
    }
}

}  // namespace

// The speed prompt, fresh and on rings an earlier request left, and the 6,509-token cut at T and T − 1.
TEST_CASE("layer_skip") {
    const std::int64_t T = model_tail();
    REQUIRE(T == 2'414);  // LAYER-SKIP-CHECK findings § 2
    const Ids prompt = speed_prompt();
    const auto stack = open_stack();
    // 1. T, fresh rings: the first two chunks skip.
    const Run a = run(*stack, prompt, T, "speed prompt, T, fresh");
    CHECK(a.skipped == 2 * kChunk);
    // 2. Off.
    const Run b = run(*stack, prompt, 0, "speed prompt, off");
    CHECK(b.skipped == 0);
    check_same(a, b);
    // 3. The cut 2C + T − 1: the second chunk ends one row after P − T, so it runs at T and skips at T − 1, whose
    // last row then reads a window K/V of row P − T computed from no layer-20 FFN output.
    const Ids cut(prompt.begin(), prompt.begin() + (2 * kChunk) + T - 1);
    const Run off = run(*stack, cut, 0, "cut 2C + T - 1, off");
    const Run on = run(*stack, cut, T, "cut 2C + T - 1, T");
    CHECK(on.skipped == kChunk);
    check_same(on, off);
    const Run short_tail = run(*stack, cut, T - 1, "cut 2C + T - 1, T - 1");
    CHECK(short_tail.skipped == 2 * kChunk);
    CHECK_FALSE(same(short_tail, off));
    // 4. T again, on rings the cut prompts left: as fresh.
    const Run again = run(*stack, prompt, T, "speed prompt, T, stale rings");
    check_same(again, a);
}

// The other cuts: C + T (one chunk just skips), and 2C + T of the reversed speed prompt (two skip), off against on.
TEST_CASE("layer_skip_cuts") {
    const std::int64_t T = model_tail();
    const Ids prompt = speed_prompt();
    Ids reversed(prompt.rbegin(), prompt.rend());
    reversed.insert(reversed.begin(), prompt.front());  // BOS first, then the rest reversed
    reversed.pop_back();
    const auto stack = open_stack();
    for (const auto& [name, ids, skips] :
         {std::tuple{"C + T", Ids(prompt.begin(), prompt.begin() + kChunk + T), std::int64_t{kChunk}},
          std::tuple{
              "reversed, 2C + T",
              Ids(reversed.begin(), reversed.begin() + (2 * kChunk) + T),
              std::int64_t{2} * kChunk}}) {
        CAPTURE(name);
        const Run off = run(*stack, ids, 0, name);
        const Run on = run(*stack, ids, T, name);
        CHECK(on.skipped == skips);
        CHECK(on.g.tokens == off.g.tokens);
        CHECK(on.g.tokens.size() == kDecode);
    }
}
