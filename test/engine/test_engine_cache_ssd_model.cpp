// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's SSD Tier on the device (006-CACHE/SSD-READS): Engine over make_device_backend in process,
// Reproducible Mode with prompt_cache.reproducible, sessions 1, two engine runs over one temp SSD dir. Engine 1: A
// (BOS + 4,095 passage ids, 32 greedy ids), a side Request displacing the Session, then B (A + its ids + 16 fixed ids)
// restored from the host Tier; the 16 fixed ids' score logits after run(). Engine 2 (same dir): B, queued before
// `ready` so the whole read is at its admission, restored from SSD: the same ids and bitwise the same logits, and
// ssd_cache_bytes the restored objects' file sizes. Run: see the entry's registration (test/engine/CMakeLists.txt).

#include <doctest/doctest.h>
#include <sched.h>
#include <stdlib.h>  // mkdtemp

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <istream>
#include <memory>
#include <nlohmann/json.hpp>
#include <ostream>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "support/engine_harness.hpp"
#include "support/passage.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/engine.hpp"

using nlohmann::json;
using ttiom::test::engine::LineSink;
using ttiom::test::engine::PipeBuf;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;
namespace fs = std::filesystem;

namespace {

constexpr std::int64_t kTokens = 32;
constexpr std::size_t kPrompt = 4096;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

ttiom::engine::Config model_config(const fs::path& dir) {
    const char* model = std::getenv("TTIOM_MODEL_DIR");
    if (model == nullptr || !fs::exists(fs::path(model) / "manifest.json")) {
        std::cerr << "skipped: no TTIOM_MODEL_DIR with a manifest.json\n";
        std::exit(77);
    }
    ttiom::engine::Config c(ttiom::engine::ConfigOptions{});
    for (const std::string& s :
         {std::string("reproducible=true"),
          std::string("prompt_cache.reproducible=true"),
          std::string("sessions=1"),
          std::string("context_length=8192"),
          std::string("memory.cap_mib=16384"),
          std::string("moe.host_fill=false"),
          std::string("prompt_cache.host.mib=256"),
          "prompt_cache.ssd.dirs=" + json::array({{{"path", dir.string()}, {"max_gib", 1}}}).dump()}) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// app/main.cpp's step 2: the other threads on threads.aux_cpus, this one (the Step Thread) on threads.step_cpu.
void pin_step_thread(const ttiom::engine::Config& c) {
    ttiom::dense::move_other_threads(c.get_cpus("threads.aux_cpus"));
    const std::vector<int> step{static_cast<int>(c.get_int("threads.step_cpu"))};
    const cpu_set_t set = ttiom::dense::detail::cpu_set_from(step, false);
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
    }
}

json gen(const std::string& id, const Ids& tokens, std::int64_t n = kTokens) {
    return {
        {"type", "generate"},
        {"id", id},
        {"tokens", tokens},
        {"max_tokens", n},
        {"ignore_eos", true},
        {"temperature", 0}};
}

Lines of(const Lines& lines, const std::string& type, const std::string& id) {
    Lines out;
    for (const json& l : lines) {
        if (l.at("type") == type && l.contains("id") && l.at("id") == id) {
            out.push_back(l);
        }
    }
    return out;
}

Ids token_ids(const Lines& out, const std::string& id) {
    Ids ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

bool has_final(const Lines& out, const std::string& id) { return !of(out, "final", id).empty(); }

struct Run {
    Lines out, err;
    std::vector<float> logits;  // the probe's score logits on Session 0 after run()
};

// One engine over a fresh device backend. `drive` writes the requests (before run() starts: queued before `ready`)
// and closes stdin; after run() the 16 probe ids are scored on Session 0.
Run run_engine(
    const ttiom::engine::Config& config,
    const char* name,
    const std::function<void(PipeBuf&, LineSink&, const ttiom::engine::Codec&, std::int32_t bos)>& drive,
    const Ids* probe) {
    PipeBuf pipe;
    std::istream in(&pipe);
    LineSink out_sink(std::nullopt, ttiom::protocol::Stream::out), err_sink(std::nullopt, ttiom::protocol::Stream::err);
    std::ostream out(&out_sink), err(&err_sink);
    ttiom::engine::Engine engine(config, in, out, err);
    const auto t_open = Clock::now();
    const std::unique_ptr<ttiom::engine::Backend> backend = ttiom::engine::make_device_backend(config, engine);
    std::cout << name << ": open " << seconds_since(t_open) << " s\n";
    std::thread driver([&] { drive(pipe, out_sink, backend->codec(), backend->info().bos); });
    const int code = engine.run(*backend, backend->codec());
    driver.join();
    REQUIRE(code == 0);
    Run r{.out = out_sink.lines(), .err = err_sink.lines(), .logits = {}};
    if (probe != nullptr) {
        ttiom::engine::Backend& b = *backend;
        r.logits.resize(probe->size() * static_cast<std::size_t>(b.info().vocab));
        const ttiom::engine::Part part{
            .session = 0, .kind = ttiom::engine::PartKind::score, .ids = *probe, .logits = r.logits};
        b.window(std::span(&part, 1));
    }
    return r;
}

}  // namespace

TEST_CASE("cache_ssd_restore") {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;
    std::string tmpl = (fs::temp_directory_path() / "ttiom-cache-ssd-model-XXXXXX").string();
    REQUIRE(mkdtemp(tmpl.data()) != nullptr);
    const fs::path root = tmpl, dir = root / "pc";
    const ttiom::engine::Config config = model_config(dir);
    pin_step_thread(config);

    Ids A, B, fixed;
    const auto make_a = [&](const ttiom::engine::Codec& codec, std::int32_t bos) {
        const Ids body = codec.encode_plain(ttiom::test::engine::passage_text(TTIOM_SOURCE_DIR));
        A = {bos};
        while (A.size() < kPrompt) {
            A.insert(
                A.end(),
                body.begin(),
                body.begin() + static_cast<std::ptrdiff_t>(std::min(body.size(), kPrompt - A.size())));
        }
        fixed.assign(body.begin() + 100, body.begin() + 116);
    };
    const Run e1 = run_engine(
        config,
        "engine 1",
        [&](PipeBuf& pipe, LineSink& out, const ttiom::engine::Codec& codec, std::int32_t bos) {
            make_a(codec, bos);
            const auto wait = [&](const std::string& id) {
                return out.wait_for(
                    [&](const Lines& o) { return has_final(o, id); }, ttiom::test::engine::Seconds(1500));
            };
            const auto t_a = Clock::now();
            pipe.write(gen("a", A).dump() + "\n");
            if (wait("a")) {
                std::cout << "engine 1: A " << seconds_since(t_a) << " s\n";
                B = A;
                const Ids a_ids = token_ids(out.lines(), "a");
                B.insert(B.end(), a_ids.begin(), a_ids.end());
                B.insert(B.end(), fixed.begin(), fixed.end());
                pipe.write(gen("side", Ids(fixed.begin(), fixed.end()), 4).dump() + "\n");
                if (wait("side")) {
                    const auto t_b = Clock::now();
                    pipe.write(gen("b", B).dump() + "\n");
                    wait("b");
                    std::cout << "engine 1: B " << seconds_since(t_b) << " s\n";
                }
            }
            pipe.close();
        },
        &fixed);
    REQUIRE(has_final(e1.out, "b"));
    const json p1 = of(e1.out, "progress", "b").at(0);
    std::cout << "engine 1: b " << p1.dump() << "\n";
    CHECK(p1.at("cache").at("tier") == "host");
    const std::int64_t R = static_cast<std::int64_t>(kPrompt) + kTokens - 1;  // A's end-of-generation point
    CHECK(p1.at("cache").at("cached_tokens") == R);

    // The restored objects' files, before engine 2 writes its own: A's Blocks and the point at R.
    std::uint64_t want_bytes = 0;
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        const std::string ext = e.path().extension().string(), name = e.path().stem().string();
        if (ext != ".blk" && ext != ".pt") {
            continue;
        }
        const std::size_t a = name.find('-'), b = name.find('-', a + 1);
        const std::int64_t at = std::stoll(name.substr(a + 1, b - a - 1));
        if ((ext == ".blk" && at <= R) || (ext == ".pt" && at == R)) {
            want_bytes += fs::file_size(e.path());
        }
    }

    const Run e2 = run_engine(
        config,
        "engine 2",
        [&](PipeBuf& pipe, LineSink& out, const ttiom::engine::Codec&, std::int32_t) {
            pipe.write(gen("b", B).dump() + "\n");  // before ready: read at admission
            const auto t_b = Clock::now();
            out.wait_for([&](const Lines& o) { return has_final(o, "b"); }, ttiom::test::engine::Seconds(1500));
            std::cout << "engine 2: B " << seconds_since(t_b) << " s\n";
            pipe.close();
        },
        &fixed);
    REQUIRE(has_final(e2.out, "b"));
    const json p2 = of(e2.out, "progress", "b").at(0);
    std::cout << "engine 2: b " << p2.dump() << "\n";
    CHECK(p2.at("cache").at("tier") == "ssd");
    CHECK(p2.at("cache").at("cached_tokens") == R);
    const Ids ids1 = token_ids(e1.out, "b"), ids2 = token_ids(e2.out, "b");
    CHECK(ids1.size() == kTokens);
    CHECK(ids1 == ids2);
    const bool same = e1.logits == e2.logits;
    CHECK(same);
    const json stats = of(e2.out, "final", "b").at(0).at("stats");
    std::cout << "engine 2: ssd_cache_bytes " << stats.at("ssd_cache_bytes") << ", files " << want_bytes << "\n";
    CHECK(stats.at("ssd_cache_bytes").get<std::uint64_t>() > 0);
    CHECK(stats.at("ssd_cache_bytes").get<std::uint64_t>() == want_bytes);
    std::cout << "cache_ssd_restore: ids " << (ids1 == ids2 ? "equal" : "DIFFERENT") << ", logits "
              << (same ? "bitwise" : "DIFFERENT") << "; total " << seconds_since(t_all) << " s\n";
    std::error_code ec;
    fs::remove_all(root, ec);
}
