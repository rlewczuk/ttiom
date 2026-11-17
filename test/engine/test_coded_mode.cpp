// SPDX-License-Identifier: Apache-2.0

// CODED-MODE: cache.expert_form picks the Backend in moe::make_backend, the one place (docs/architecture.md § 5.4),
// on the loader fixtures' Model Directories (loader_fixtures; suite coded_mode), and build/ttiom's startup failure
// without the Coded Pack on a copy of $TTIOM_MODEL_DIR (suite coded_startup). No device: nothing is bound, and the
// engine fails at step moe, before step device.

#include <doctest/doctest.h>
#include <sched.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader_test.hpp"
#include "moe/adapters.hpp"
#include "support/subprocess.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace {

using ttiom::ExpertCacheConfig;
using ttiom::ExpertForm;
using ttiom::LoadError;
using ttiom::MapMode;
using ttiom::ModelDir;
using ttiom::ModelShape;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

ModelDir open_fixture(const char* name) {
    const auto& s = record()["modeldir"]["shape"];
    const ModelShape shape{
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = s["ista_tensors"].get<std::uint32_t>()};
    return ModelDir::open(fixture(name), MapMode::none, shape);
}

// One unpinned worker on the process's first CPU: the Backend only keeps the pool.
ttiom::host::ThreadPool& pool() {
    static ttiom::host::ThreadPool p = [] {
        cpu_set_t set;
        CPU_ZERO(&set);
        REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
        int cpu = 0;
        while (!CPU_ISSET(cpu, &set)) {
            ++cpu;
        }
        return ttiom::host::ThreadPool({.cpus = {cpu}, .unpinned = 1});
    }();
    return p;
}

// $TTIOM_MODEL_DIR's manifest without the Coded Pack, and symlinks to the other files it lists: nothing unlisted
// (usage-profile.learned, the journal) is linked, so the engine cannot write into the real Model Directory.
struct NoCodedPackCopy {
    std::filesystem::path dir;
    NoCodedPackCopy() {
        const char* model = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): read only
        REQUIRE(model != nullptr);
        const std::filesystem::path source(model);
        const char* tmp = std::getenv("TMPDIR");  // NOLINT(concurrency-mt-unsafe): read only
        std::string templ = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/ttiom-coded-XXXXXX";
        REQUIRE(mkdtemp(templ.data()) != nullptr);
        dir = templ;
        std::ifstream in(source / "manifest.json");
        REQUIRE(in.good());
        nlohmann::json manifest = nlohmann::json::parse(in);
        nlohmann::json files = nlohmann::json::array();
        bool had_coded = false;
        for (const auto& f : manifest.at("files")) {
            const std::string name = f.at("name");
            if (name == "coded-pack.gguf") {
                had_coded = true;
                continue;
            }
            std::filesystem::create_symlink(source / name, dir / name);
            files.push_back(f);
        }
        CHECK(had_coded);  // else the case would not test a Coded Pack removed from the manifest
        manifest["files"] = files;
        std::ofstream(dir / "manifest.json") << manifest.dump();
    }
    ~NoCodedPackCopy() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);  // the symlinks only, never their targets
    }
};

}  // namespace

TEST_SUITE("coded_startup") {
    TEST_CASE("build/ttiom: coded without a Coded Pack is startup_failed at step moe, exit 3, naming the file") {
        const NoCodedPackCopy copy;
        using ttiom::test::engine::Subprocess;
        Subprocess p(
            {TTIOM_BIN,
             "--model-dir",
             copy.dir.string(),
             "--set",
             "cache.expert_form=coded",
             "--set",
             "memory.lock_host_variants=false",
             "--set",
             "placement.profile.read_only=true"});
        p.close_stdin();
        const Subprocess::Finished f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        CHECK_FALSE(f.killed);
        CHECK(f.exit_code == 3);
        CHECK(f.out.empty());
        REQUIRE(f.err.size() == 2);
        const auto config = nlohmann::json::parse(f.err[0].text);
        CHECK(config["type"] == "config");
        CHECK(config["config"]["cache.expert_form"] == "coded");
        const auto fatal = nlohmann::json::parse(f.err[1].text);
        CHECK(fatal["type"] == "fatal");
        CHECK(fatal["code"] == "startup_failed");
        const std::string message = fatal.value("message", "");
        CAPTURE(message);
        CHECK(message.rfind("moe: ", 0) == 0);
        CHECK(message.find((copy.dir / "coded-pack.gguf").string()) != std::string::npos);
        CHECK(message.find("not in manifest.json") != std::string::npos);
    }
}

TEST_SUITE("coded_mode") {
    TEST_CASE("make_backend: coded without a Coded Pack throws LoadError naming the file") {
        const ModelDir dir = open_fixture("model");
        const ExpertCacheConfig config{.form = ExpertForm::coded};
        try {
            (void)ttiom::moe::make_backend(dir, pool(), config);
            FAIL("no LoadError");
        } catch (const LoadError& e) {
            const std::string what = e.what();
            CHECK(what.find((fixture("model") / "coded-pack.gguf").string()) != std::string::npos);
            CHECK(what.find("not in manifest.json") != std::string::npos);
        }
    }

    TEST_CASE("make_backend: native without a Coded Pack, and coded with one, construct") {
        const ModelDir native_dir = open_fixture("model");
        CHECK(ttiom::moe::make_backend(native_dir, pool(), ExpertCacheConfig{}) != nullptr);
        const ModelDir coded_dir = open_fixture("model-coded");
        CHECK(ttiom::moe::make_backend(coded_dir, pool(), ExpertCacheConfig{.form = ExpertForm::coded}) != nullptr);
        CHECK(ttiom::moe::make_backend(coded_dir, pool(), ExpertCacheConfig{}) != nullptr);
    }
}
