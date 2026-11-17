// SPDX-License-Identifier: Apache-2.0

// MoeStep with real stages on the device (002-ENGINE/MOE/DEVICE): a LayerStack with weights at layers 2 and 3 (the
// other layers' stages are identity, their router picks experts 0-5 in every row), a forced placement of each opened
// layer's 32 most-counted experts (0 slots elsewhere), no allocation inside a step, and no buffer in a capture's
// transients after a prefill chunk (docs/architecture.md § 4.3 items 4-5 and "Test"). A recorder hook in front of
// the MoeStep is the independent source of the picks and their Hot/Cold split. The cases share one stack and run in
// file order.

#include <doctest/doctest.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>

#include "alloc_check.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "moe/adapters.hpp"
#include "moe_stack.hpp"
#include "transients.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace moe = ttiom::test::moe;
namespace testing = ttiom::dense::testing;
namespace placement = ttiom::placement;
using ttiom::dense::Mode;
using ttiom::test::dense::AllocationLog;
using ttiom::test::dense::before_device_close;
using ttiom::test::dense::device;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kK = 6;
constexpr int kVocab = 129'280;
constexpr int kChunk = 128;
constexpr int kHotPerLayer = 32;
constexpr int kPromptRows = 100;
constexpr int kScoreRows = 16;
constexpr int kDecodeSteps = 3;
const std::vector<int> kOpened{2, 3};

// The first CPU of the affinity other than 0 and 1 (the step thread's and the Expert Cache's I/O CPU).
int first_pool_cpu() {
    cpu_set_t set;
    CPU_ZERO(&set);
    REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
    for (int c = 2; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) {
            return c;
        }
    }
    FAIL("no CPU above 1 in the affinity");
    return -1;
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// The exit 77 before any case opens the device (test/dense/blocks/fixture.cpp).
struct CheckModelDirAtRunStart : doctest::IReporter {
    explicit CheckModelDirAtRunStart(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override { (void)moe::model_dir(); }
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_start(const doctest::TestCaseData&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

DOCTEST_REGISTER_LISTENER("ttiom_moe_model_dir", 2, CheckModelDirAtRunStart);

// Each opened layer's 32 experts the shipped profile counts most, ties to the lower id; nothing elsewhere.
std::vector<std::vector<int>> top_hot() {
    const placement::UsageProfile profile = placement::UsageProfile::load(
        {.shipped = moe::model_dir().shipped_profile(),
         .learned = moe::model_dir().learned_profile(),
         .read_only = true,
         .shipped_only = true});
    std::vector<std::vector<int>> hot(kLayers);
    for (const int l : kOpened) {
        const auto counts = profile.counts(static_cast<std::uint16_t>(l));
        std::vector<int> ids(kExperts);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        hot[l].assign(ids.begin(), ids.begin() + kHotPerLayer);
    }
    return hot;
}

struct Route {
    int step, layer, rows;
    std::vector<std::int32_t> picks;
    int hot = 0;
};

// Forwards every call to the MoeStep and records each route's picks and their split by the cache's residency.
class Recorder final : public ttiom::dense::MoeHook {
public:
    ttiom::MoeStep* moe = nullptr;
    std::vector<Mode> steps;  // by begin
    std::vector<Route> routes;
    std::function<void()> before_prepare;  // optional: runs before MoeStep::prepare

    void clear() {
        steps.clear();
        routes.clear();
    }
    void prepare(const ttiom::dense::Context& c) override {
        if (before_prepare) {
            before_prepare();
        }
        moe->prepare(c);
    }
    void begin(const ttiom::dense::Step& s) override {
        steps.push_back(s.mode);
        moe->begin(s);
    }
    void end(const ttiom::dense::Step& s) override { moe->end(s); }
    void route(const ttiom::dense::MoeInput& in) override {
        moe->route(in);
        Route r{
            .step = static_cast<int>(steps.size()) - 1,
            .layer = in.layer,
            .rows = in.rows,
            .picks = {in.picks.begin(), in.picks.end()}};
        for (const std::int32_t e : r.picks) {
            r.hot += moe->cache().slot(in.layer, e) >= 0 ? 1 : 0;
        }
        routes.push_back(std::move(r));
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { moe->hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { moe->cold(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { moe->combine(in, out); }
};

// The step kinds the cases run on the shared stack.
enum class Kind : std::uint8_t { decode, score, chunk };

struct Shared {
    std::shared_ptr<AllocationLog> allocations;
    std::vector<std::vector<int>> hot;
    Recorder recorder;
    std::unique_ptr<moe::MoeStack> stack;
    double open_s = 0, load_s = 0;
    // What the stack has run since its open, so a case warms up, or runs a chunk, only when an earlier case has not:
    // each chunk is ≈ 2 s of Cold Experts (≈ 150 s under TSan). Each case still passes when run alone.
    std::set<Kind> ran;
    bool chunk_last = false;  // the last step run was a chunk

    void ran_step(Kind k) {
        ran.insert(k);
        chunk_last = k == Kind::chunk;
    }
};

std::unique_ptr<Shared> shared_state;

Shared& shared() {
    if (!shared_state) {
        auto s = std::make_unique<Shared>();
        s->hot = top_hot();
        s->allocations = AllocationLog::install(device());
        auto kit = moe::make_moe_step(
            moe::model_dir(), {.moe = {.overlap = true, .forced = moe::forced_placement(s->hot)}, .pool_size = 8});
        s->recorder.moe = &kit->step();
        const auto t0 = Clock::now();
        s->stack = std::make_unique<moe::MoeStack>(
            device(),
            moe::model_dir(),
            std::move(kit),
            moe::StackOptions{
                .config = {.context_length = 1'024, .chunk_tokens = kChunk},
                .weight_layers = kOpened,
                .top_weights = true,
                .hook = &s->recorder,
                .initial_load = moe::InitialLoad::None});
        s->open_s = seconds_since(t0);
        const auto t1 = Clock::now();
        s->stack->moe().load_initial_experts(true);
        s->load_s = seconds_since(t1);
        s->allocations->mark_open_done();
        shared_state = std::move(s);
        before_device_close([] { shared_state.reset(); });  // its traces and slots go before the device
    }
    return *shared_state;
}

std::vector<std::int32_t> tokens(int rows, std::uint32_t seed) {
    std::vector<std::int32_t> t(static_cast<std::size_t>(rows));
    std::uint32_t s = seed;
    for (auto& v : t) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v = static_cast<std::int32_t>(s % kVocab);
    }
    return t;
}

// Every measured chunk is a fresh session over these tokens, so its picks and DEVEXP's programs are its warm-up's.
// About 10 % of the opened layers' picks are Hot, so a decode step's 12 picks miss every Hot Expert about one time in
// four: seed 2 is one whose 3 greedy decode steps each have a Hot pick (4242, 1 and 3 had a step without).
const std::vector<std::int32_t>& prompt() {
    static const std::vector<std::int32_t> p = tokens(kPromptRows, 2);
    return p;
}

void chunk(moe::MoeStack& stack) {
    stack.reset();
    (void)stack.prefill(prompt());
}

}  // namespace

// 002-ENGINE/MOE/REOPEN-DRAM: closing a stack leaves the device's free DRAM as before its open, so a second "auto"
// open in the process gets the same budget and placement. First in the file: no other stack may be alive. Two opens
// with the 81 captures each (≈ 2 × 5 s); none shorter reaches the captures that compile after the budget.
TEST_CASE("Two \"auto\" opens in one process: the same cache budget and slot counts") {
    struct Round {
        placement::Budgets budgets;
        std::vector<int> slots;
        std::size_t dram_after_close = 0;
        double open_s = 0;
    };
    const std::size_t dram_before = ttiom::test::dense::alloc_totals(device()).dram;
    std::vector<Round> rounds;
    for (int round = 0; round < 2; ++round) {
        Round r;
        {
            auto kit = moe::make_moe_step(moe::model_dir(), {.pool_size = 8});
            Recorder probe;  // records the "auto" budget that MoeStep::prepare will see
            probe.moe = &kit->step();
            probe.before_prepare = [&r] {
                r.budgets =
                    ttiom::ExpertCache::budgets(device(), moe::model_dir().device_pack(), ttiom::ExpertCacheConfig{});
            };
            const auto t0 = Clock::now();
            moe::MoeStack stack(
                device(),
                moe::model_dir(),
                std::move(kit),
                moe::StackOptions{
                    .config = {.context_length = 1'024, .chunk_tokens = kChunk},
                    .weight_layers = kOpened,
                    .top_weights = true,
                    .hook = &probe,
                    .initial_load = moe::InitialLoad::None});
            r.open_s = seconds_since(t0);
            for (int l = 0; l < kLayers; ++l) {
                r.slots.push_back(stack.moe().cache().slots(l).count);
            }
        }
        r.dram_after_close = ttiom::test::dense::alloc_totals(device()).dram;
        std::clog << "moe_device: round " << round << ": open " << r.open_s << " s, cache_bytes "
                  << r.budgets.cache_bytes << ", DRAM allocated before the first open " << dram_before
                  << ", after this close " << r.dram_after_close << "\n";
        rounds.push_back(std::move(r));
    }
    CHECK(rounds[1].budgets.cache_bytes == rounds[0].budgets.cache_bytes);
    CHECK(rounds[1].slots == rounds[0].slots);
    CHECK(rounds[0].dram_after_close == dram_before);
}

TEST_CASE("forced_placement: 40 layers of distinct experts in 0..383, load i to slot i") {
    std::vector<std::vector<int>> hot(kLayers);
    hot[2] = {7, 3, 383};
    const placement::Placement p = moe::forced_placement(hot);
    CHECK(p.slots[2] == 3);
    CHECK(p.slots[0] == 0);
    CHECK(p.spare == std::vector<std::uint8_t>(kLayers, 0));
    REQUIRE(p.loads.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(p.loads[i].id == i + 1);
        CHECK(p.loads[i].layer == 2);
        CHECK(p.loads[i].expert == hot[2][i]);
        CHECK(p.loads[i].replaces == -1);
    }
    CHECK_THROWS_AS(moe::forced_placement(std::vector<std::vector<int>>(39)), std::invalid_argument);
    hot[3] = {1, 1};
    CHECK_THROWS_AS(moe::forced_placement(hot), std::invalid_argument);
    hot[3] = {384};
    CHECK_THROWS_AS(moe::forced_placement(hot), std::invalid_argument);
    hot[3] = {-1};
    CHECK_THROWS_AS(moe::forced_placement(hot), std::invalid_argument);
}

// The shared open: 2 layers with the 81 captures (≈ 2.7 s) and the blocking load of 64 experts, ≈ 1.3 GB (≈ 1.1 s).
// ~3.8 s quiet (load 1.8-5.0, io full avg60 0.7-2.0, 2026-11-17), 10.2 s at load 16.2 and io full avg60 41-48 (O_DIRECT
// reads behind a bulk disk job); no faster version keeps its coverage (004-IQUANTS/MOE-DEVICE-OPEN-SLOW-UNDER-LOAD).
TEST_CASE("Open: residency equals the forced placement; open and load times") {
    Shared& s = shared();
    std::clog << "moe_device: open " << s.open_s << " s, initial load " << s.load_s << " s\n";
    ttiom::ExpertCache& cache = s.stack->moe().cache();
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        std::vector<int> want(kExperts, -1);
        for (std::size_t i = 0; i < s.hot[l].size(); ++i) {
            want[s.hot[l][i]] = static_cast<int>(i);
        }
        const auto got = cache.residency(l);
        CHECK(std::vector<int>(got.begin(), got.end()) == want);
        CHECK(cache.slots(l).count == s.hot[l].size());
    }
    CHECK(cache.stats().done == 2 * kHotPerLayer);
}

TEST_CASE("Real picks at the opened layers; Hot and Cold in each step; counters agree with the recorder") {
    Shared& s = shared();
    moe::MoeStack& stack = *s.stack;
    const ttiom::MoeCounters before = stack.moe().counters();
    s.recorder.clear();
    stack.reset();
    std::int32_t t = stack.prefill(prompt());  // one eager R = 128 chunk
    for (int i = 0; i < kDecodeSteps; ++i) {
        t = stack.decode(t);
    }
    (void)stack.score(tokens(kScoreRows, 99));
    const ttiom::MoeCounters after = stack.moe().counters();
    s.ran_step(Kind::chunk);
    s.ran_step(Kind::decode);
    s.ran_step(Kind::score);

    const auto& r = s.recorder;
    REQUIRE(r.steps.size() == 2 + kDecodeSteps);
    CHECK(r.steps.front() == Mode::Prefill);
    CHECK(r.steps.back() == Mode::Score);
    REQUIRE(r.routes.size() == r.steps.size() * kLayers);
    std::uint64_t routed = 0, hot = 0;
    std::vector<int> step_hot(r.steps.size()), step_cold(r.steps.size());
    std::set<int> real_layers;  // opened layers with a row whose picks are not 0-5
    for (const Route& route : r.routes) {
        routed += route.picks.size();
        hot += static_cast<std::uint64_t>(route.hot);
        if (std::find(kOpened.begin(), kOpened.end(), route.layer) == kOpened.end()) {
            continue;
        }
        step_hot[route.step] += route.hot;
        step_cold[route.step] += static_cast<int>(route.picks.size()) - route.hot;
        for (std::ptrdiff_t row = 0; row < route.rows; ++row) {
            std::vector<std::int32_t> p(route.picks.begin() + (row * kK), route.picks.begin() + ((row + 1) * kK));
            std::sort(p.begin(), p.end());
            if (p != std::vector<std::int32_t>{0, 1, 2, 3, 4, 5}) {
                real_layers.insert(route.layer);
            }
        }
    }
    CHECK(real_layers == std::set<int>(kOpened.begin(), kOpened.end()));
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        std::clog << "step " << i << " at the opened layers: " << step_hot[i] << " Hot, " << step_cold[i] << " Cold\n";
    }
    for (std::size_t i = 0; i < r.steps.size(); ++i) {
        CAPTURE(i);
        CHECK(step_hot[i] >= 1);
        CHECK(step_cold[i] >= 1);
    }
    CHECK(after.routed_picks - before.routed_picks == routed);
    CHECK(after.hot_picks - before.hot_picks == hot);
}

TEST_CASE("No allocation inside a Decode step, a Score Window and a 100-row chunk; the graph capture's peak") {
    Shared& s = shared();
    moe::MoeStack& stack = *s.stack;
    std::int32_t t = 1;
    const std::vector<std::int32_t> window = tokens(kScoreRows, 7);
    const std::array<std::function<void()>, 3> steps{
        [&] { t = stack.decode(t); }, [&] { (void)stack.score(window); }, [&] { chunk(stack); }};
    const std::array<const char*, 3> names{"decode", "score window", "100-row chunk"};
    const std::array<Kind, 3> kinds{Kind::decode, Kind::score, Kind::chunk};
    for (std::size_t i = 0; i < steps.size(); ++i) {  // warm-up of each kind no earlier case ran
        if (!s.ran.contains(kinds[i])) {
            steps[i]();
            s.ran_step(kinds[i]);
        }
    }
    // One measured run of each kind: the totals around it, and its graph capture's peak inside (a chunk is ≈ 2 s of
    // Cold Experts at 38 identity layers, so the two checks share it).
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CAPTURE(names[i]);
        ttiom::test::dense::GraphPeak peak{};
        ttiom::test::dense::expect_no_allocation(
            device(), [&] { peak = ttiom::test::dense::graph_peak(device(), steps[i]); });
        s.ran_step(kinds[i]);
        std::clog << "graph peak, " << names[i] << ": " << peak.buffer_allocations << " buffer allocations, dram peak "
                  << peak.dram_peak_bytes << " B, dram allocated " << peak.dram_allocated_bytes << " B, l1 peak "
                  << peak.l1_peak_bytes << " B\n";
        if (i < 2) {
            CHECK(peak.buffer_allocations == 0);
        } else {
            CHECK(peak.dram_peak_bytes < static_cast<long long>(ttiom::test::dense::transient_reserve_bytes));
        }
    }
}

TEST_CASE("After a prefill chunk, nothing allocated after a capture lies in its transients") {
    Shared& s = shared();
    if (!s.chunk_last) {  // the previous case ends on a measured chunk
        chunk(*s.stack);
        s.ran_step(Kind::chunk);
    }
    ttiom::test::dense::expect_no_buffer_in_transients(device(), *s.allocations, testing::trace_ids(s.stack->stack()));
}

// CODED-MODE: moe::make_backend, the one place that reads cache.expert_form, builds each form's Hot implementation and
// Expert Cache as a pair: each FFN refuses the other form's slot tensors, so one pick enqueued at R = 32 on the
// cache's slots would throw on a swapped pairing. One expert of layer kOpened[0] per form, outside a MoeStack.
TEST_CASE("make_backend: each form builds its own Hot implementation and slot tensors") {
    ttiom::host::ThreadPool pool({.cpus = {first_pool_cpu()}});  // kept by the Backend, unused: no make_cold
    std::vector<std::vector<std::uint64_t>> slot_bytes;
    for (const ttiom::ExpertForm form : {ttiom::ExpertForm::native, ttiom::ExpertForm::coded}) {
        CAPTURE(static_cast<int>(form));
        const ttiom::ExpertCacheConfig config{.budget_mib = 64, .form = form};
        const auto backend = ttiom::moe::make_backend(moe::model_dir(), pool, config);
        backend->bind(device());
        const auto hot = backend->make_hot(32);
        std::vector<std::vector<int>> experts(kLayers);
        experts[kOpened[0]] = {5};
        const placement::Placement p = moe::forced_placement(experts);
        hot->allocate_scan(p.slots);
        slot_bytes.push_back(backend->budgets().slot_bytes);
        CHECK(slot_bytes.back().size() == kLayers);
        const auto cache = backend->make_cache(p);
        cache->start_initial_load({});
        cache->wait_initial_load();
        const ttiom::SlotTensors& slots = cache->slots(kOpened[0]);
        CHECK(slots.form == form);
        REQUIRE(cache->slot(kOpened[0], 5) == 0);
        const auto shape = ttnn::Shape({1, 1, 32, 5120});
        const ttnn::Tensor x = ttnn::zeros(
            shape, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, std::ref(device()), tt::tt_metal::MemoryConfig{});
        ttnn::Tensor out = ttnn::zeros(
            shape, ttnn::DataType::FLOAT32, ttnn::Layout::TILE, std::ref(device()), tt::tt_metal::MemoryConfig{});
        const std::vector<ttiom::HotPick> picks{{.row = 0, .expert = 5, .slot = 0, .weight = 1.0F}};
        CHECK_NOTHROW(hot->write_picks(kOpened[0], 32, picks));
        CHECK_NOTHROW(hot->enqueue(kOpened[0], slots, x, out));
        tt::tt_metal::distributed::Finish(device().mesh_command_queue(0));
    }
    CHECK(slot_bytes[0] != slot_bytes[1]);  // the Device Pack's Device Variants against the Coded Pack's pages
}
