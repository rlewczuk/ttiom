// SPDX-License-Identifier: Apache-2.0

#include "fixture.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <ttnn/operations/data_movement/copy/copy.hpp>

#include "dense/buffers.hpp"
#include "dense/eager_mode.hpp"
#include "dense/embedding.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "engram/testing.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::engram {

namespace testing = ttiom::dense::testing;
using ttiom::test::dense::CallLog;
using ttiom::test::dense::Golden;
using ttiom::test::dense::PaddingMoeHook;
using ttiom::test::dense::RefEngramHook;
using ttiom::test::dense::RefMoeHook;

namespace {

// $TTIOM_MODEL_DIR, opened once, or exit 77 (ctest's skip) while it holds no manifest.json.
const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

const std::vector<int> kLayers{1, 14};

struct Opened {
    Opened(ttnn::MeshDevice& dev, std::shared_ptr<const ttiom::dense::EmbeddingTable> table) :
        log_alloc(ttiom::test::dense::AllocationLog::install(dev)),
        stack(testing::open(
            dev,
            model_dir(),
            ttiom::dense::Config{4096, 2048},
            stamp,
            &stage,
            testing::OpenOptions{.weight_layers = kLayers, .top_weights = true, .embedding = std::move(table)})),
        engram{
            .stack = *stack,
            .ref_moe = ref_moe,
            .ref_engram = ref_engram,
            .moe = moe,
            .stamp = stamp,
            .golden_rows = golden_rows,
            .source = source,
            .stage = stage,
            .s2 = s2,
            .c1 = c1,
            .allocations = *log_alloc} {
        log_alloc->mark_open_done();
    }

    CallLog log;
    RefMoeHook ref_moe;
    RefEngramHook ref_engram;
    PaddingMoeHook moe{log, ref_moe};
    StampMoeHook stamp{moe};
    GoldenSource golden_rows;
    SwitchSource source{golden_rows};
    ttiom::engram::EngramStage stage{source};
    Golden s2 = Golden::open("s2");
    Golden c1 = Golden::open("c1");
    std::shared_ptr<ttiom::test::dense::AllocationLog> log_alloc;
    std::unique_ptr<ttiom::dense::LayerStack> stack;
    Engram engram;
};

std::unique_ptr<Opened>& opened() {
    static std::unique_ptr<Opened> o;
    return o;
}

double& open_seconds() {
    static double s = 0;
    return s;
}

// The exit 77 before any case opens the device.
struct CheckModelDirAtRunStart : doctest::IReporter {
    explicit CheckModelDirAtRunStart(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override { (void)model_dir(); }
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

DOCTEST_REGISTER_LISTENER("ttiom_engram_model_dir", 2, CheckModelDirAtRunStart);

}  // namespace

Engram& engram() {
    if (!opened()) {
        const auto start = std::chrono::steady_clock::now();
        // The embedding table (1.26 GiB) is read while the device opens.
        auto table = std::async(std::launch::async, [] {
            const ModelDir& d = model_dir();
            return std::make_shared<const ttiom::dense::EmbeddingTable>(d.device_pack(), d.embedding());
        });
        ttnn::MeshDevice& dev = ttiom::test::dense::device();
        auto o = std::make_unique<Opened>(dev, table.get());
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        open_seconds() = took.count();
        std::clog << "engram_device open: " << took.count() << " s\n";
        o->log.calls.clear();
        opened() = std::move(o);
        ttiom::test::dense::before_device_close([] { opened().reset(); });  // its traces go before the device
    }
    return opened()->engram;
}

double engram_open_seconds() { return open_seconds(); }

void reset_pre_mix(ttiom::dense::LayerStack& stack) {
    ttiom::dense::Buffers& b = testing::buffers(stack, 32);
    ttnn::copy(b.get("one_hot_pre_mix"), b.get("pre_mix"));
}

EngramCase::EngramCase() : engram_(engram()) {}

EngramCase::~EngramCase() {
    Engram& e = engram_;
    try {
        testing::set_eager(e.stack, nullptr);
        testing::set_replay(e.stack, true);
        testing::set_point_sink(e.stack, nullptr);
        e.ref_moe.only_layers(std::nullopt);
        e.moe.clear();
        ttiom::engram::testing::on_add(e.stage, {});
        e.source.set(e.golden_rows);
        e.stack.reset();
    } catch (const std::exception& ex) {
        std::cerr << "EngramCase: restoring the stack failed: " << ex.what() << "\n";
        std::abort();  // the next cases would run on a stack in an unknown state
    }
}

}  // namespace ttiom::test::engram
