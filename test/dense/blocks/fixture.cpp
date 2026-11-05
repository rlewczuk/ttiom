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
#include <stdexcept>
#include <utility>

#include "dense/eager_mode.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::dense {

namespace testing = ttiom::dense::testing;

namespace {

// Function-local statics only: a _full binary's static initializer may call configure_blocks before this file's
// namespace-scope objects exist.
// Two slots, so configure_blocks wins over default_blocks whichever static initializer runs first.
struct Setup {
    BlocksConfig fallback;               // default_blocks', else kBlocksLayers
    std::optional<BlocksConfig> chosen;  // configure_blocks'
    bool used = false;                   // blocks() was called
};

Setup& setup() {
    static Setup s;
    return s;
}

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

struct Opened {
    Opened(const BlocksConfig& c, ttnn::MeshDevice& dev, std::shared_ptr<const ttiom::dense::EmbeddingTable> table) :
        layers(c.layers),
        stack(testing::open(
            dev,
            model_dir(),
            c.config,
            moe,
            &engram,
            testing::OpenOptions{.weight_layers = layers, .top_weights = true, .embedding = std::move(table)})),
        blocks{
            .stack = *stack,
            .log = log,
            .ref_moe = ref_moe,
            .ref_engram = ref_engram,
            .moe = moe,
            .engram = engram,
            .s2 = s2,
            .c1 = c1,
            .layers = layers} {}

    CallLog log;
    RefMoeHook ref_moe;
    RefEngramHook ref_engram;
    PaddingMoeHook moe{log, ref_moe};
    PaddingEngramHook engram{log, ref_engram};
    Golden s2 = Golden::open("s2");
    Golden c1 = Golden::open("c1");
    std::vector<int> layers;
    std::unique_ptr<ttiom::dense::LayerStack> stack;
    Blocks blocks;
};

std::unique_ptr<Opened>& opened() {
    static std::unique_ptr<Opened> o;
    return o;
}

// The exit 77 before any case opens the device. It sits in this file, which every binary needs for blocks(), so
// the static library links it in.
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

DOCTEST_REGISTER_LISTENER("ttiom_blocks_model_dir", 2, CheckModelDirAtRunStart);

}  // namespace

void configure_blocks(BlocksConfig config) {
    if (setup().used) {
        throw std::logic_error("configure_blocks: after the first blocks(); the stack is already open");
    }
    setup().chosen = std::move(config);
}

void default_blocks(BlocksConfig config) {
    if (setup().used) {
        throw std::logic_error("default_blocks: after the first blocks(); the stack is already open");
    }
    setup().fallback = std::move(config);
}

Blocks& blocks() {
    setup().used = true;
    if (!opened()) {
        const auto start = std::chrono::steady_clock::now();
        // The embedding table (1.26 GiB) is read while the device opens, which leaves the disk idle.
        auto table = std::async(std::launch::async, [] {
            const ModelDir& d = model_dir();
            return std::make_shared<const ttiom::dense::EmbeddingTable>(d.device_pack(), d.embedding());
        });
        ttnn::MeshDevice& dev = device();
        auto o = std::make_unique<Opened>(setup().chosen.value_or(setup().fallback), dev, table.get());
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        std::clog << "dense_blocks open: " << took.count() << " s\n";
        o->log.calls.clear();
        opened() = std::move(o);
        before_device_close([] { opened().reset(); });  // its traces go before the device
    }
    return opened()->blocks;
}

bool blocks_opened() { return opened() != nullptr; }

BlocksCase::BlocksCase() : blocks_(blocks()) {}

BlocksCase::~BlocksCase() {
    Blocks& b = blocks_;
    try {
        testing::set_eager(b.stack, nullptr);
        testing::set_replay(b.stack, true);
        testing::set_point_sink(b.stack, nullptr);
        b.ref_moe.only_layers(std::nullopt);
        b.moe.clear();
        b.engram.clear();
        b.log.calls.clear();
        b.stack.reset();
    } catch (const std::exception& e) {
        std::cerr << "BlocksCase: restoring the stack failed: " << e.what() << "\n";
        std::abort();  // the next cases would run on a stack in an unknown state
    }
}

}  // namespace ttiom::test::dense
