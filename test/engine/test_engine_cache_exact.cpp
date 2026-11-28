// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's exactness on the device (006-CACHE/ENGINE-RESTORE spec § Reproducible Mode and Exactness): Engine
// over make_device_backend in process, Reproducible Mode with prompt_cache.reproducible, sessions 2. A (BOS + the
// passage, 32 greedy ids), then in one write B_ref and B_rest (A's prompt + A's 32 ids + 16 fixed ids, 32 greedy ids
// each): B_ref continues Session 0 in place, B_rest restores A's end-of-generation point into Session 1 from the host
// Tier. Their ids, both Sessions' rows and rings, and the score logits of 16 ids on each Session must be bitwise equal.
// build/ttiom emits no logits, hence in process. Run: see the entry's registration (test/engine/CMakeLists.txt).

#include <doctest/doctest.h>
#include <sched.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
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
#include "ttiom/dense/device.hpp"
#include "support/engine_harness.hpp"
#include "support/passage.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/engine.hpp"

using nlohmann::json;
using ttiom::test::engine::LineSink;
using ttiom::test::engine::PipeBuf;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<std::int32_t>;
using Bytes = std::vector<std::byte>;
using Lines = std::vector<json>;

namespace {

constexpr std::int64_t kTokens = 32;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

ttiom::engine::Config model_config() {
    const char* dir = std::getenv("TTIOM_MODEL_DIR");
    if (dir == nullptr || !std::filesystem::exists(std::filesystem::path(dir) / "manifest.json")) {
        std::cerr << "skipped: no TTIOM_MODEL_DIR with a manifest.json\n";
        std::exit(77);
    }
    ttiom::engine::Config c(ttiom::engine::ConfigOptions{});
    for (const char* s :
         {"reproducible=true",
          "prompt_cache.reproducible=true",
          "sessions=2",
          "context_length=4096",
          "memory.cap_mib=16384",
          "moe.host_fill=false",
          "prompt_cache.host.mib=256"}) {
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

json gen(const std::string& id, const Ids& tokens) {
    return {
        {"type", "generate"},
        {"id", id},
        {"tokens", tokens},
        {"max_tokens", kTokens},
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

}  // namespace

TEST_CASE("cache_exact") {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;
    const ttiom::engine::Config config = model_config();
    pin_step_thread(config);
    PipeBuf pipe;
    std::istream in(&pipe);
    LineSink out_sink(std::nullopt, ttiom::protocol::Stream::out), err_sink(std::nullopt, ttiom::protocol::Stream::err);
    std::ostream out(&out_sink), err(&err_sink);
    ttiom::engine::Engine engine(config, in, out, err);
    const auto t_open = Clock::now();
    const std::unique_ptr<ttiom::engine::Backend> backend = ttiom::engine::make_device_backend(config, engine);
    std::cout << "cache_exact: open " << seconds_since(t_open) << " s\n";
    const ttiom::engine::Codec& codec = backend->codec();
    Ids A{backend->info().bos};
    const Ids body = codec.encode_plain(ttiom::test::engine::passage_text(TTIOM_SOURCE_DIR));
    A.insert(A.end(), body.begin(), body.end());
    const Ids fixed(body.begin() + 100, body.begin() + 116);  // 16 fixed ids: the B suffix and the probe
    const auto n = static_cast<std::int64_t>(A.size());
    std::cout << "cache_exact: A " << n << " tokens\n";

    // The driver: A, then B_ref and B_rest in one write after A's final, then EOF.
    Ids B;
    std::thread driver([&] {
        const auto t_a = Clock::now();
        pipe.write(gen("a", A).dump() + "\n");
        const bool a_done =
            out_sink.wait_for([](const Lines& o) { return has_final(o, "a"); }, ttiom::test::engine::Seconds(1500));
        std::cout << "cache_exact: A " << seconds_since(t_a) << " s\n";
        if (a_done) {
            B = A;
            const Ids a_ids = token_ids(out_sink.lines(), "a");
            B.insert(B.end(), a_ids.begin(), a_ids.end());
            B.insert(B.end(), fixed.begin(), fixed.end());
            const auto t_b = Clock::now();
            pipe.write(gen("b_ref", B).dump() + "\n" + gen("b_rest", B).dump() + "\n");
            out_sink.wait_for(
                [](const Lines& o) { return has_final(o, "b_ref") && has_final(o, "b_rest"); },
                ttiom::test::engine::Seconds(1500));
            std::cout << "cache_exact: B_ref and B_rest " << seconds_since(t_b) << " s\n";
        }
        pipe.close();
    });
    const int code = engine.run(*backend, codec);
    driver.join();
    REQUIRE(code == 0);
    const Lines o = out_sink.lines();
    REQUIRE(has_final(o, "a"));
    REQUIRE(has_final(o, "b_ref"));
    REQUIRE(has_final(o, "b_rest"));
    CHECK(token_ids(o, "a").size() == kTokens);

    const json ref = of(o, "progress", "b_ref").at(0), rest = of(o, "progress", "b_rest").at(0);
    std::cout << "cache_exact: b_ref " << ref.dump() << "\ncache_exact: b_rest " << rest.dump() << "\n";
    CHECK(ref.at("session") == 0);
    CHECK(rest.at("session") == 1);
    CHECK(ref.at("cache").at("tier") == "device");
    CHECK(rest.at("cache").at("tier") == "host");
    const std::int64_t R = n + kTokens - 1;
    CHECK(ref.at("cache").at("cached_tokens") == R);
    CHECK(rest.at("cache").at("cached_tokens") == R);
    CHECK(of(o, "final", "b_ref").at(0).at("cached_tokens") == R);
    CHECK(of(o, "final", "b_rest").at(0).at("cached_tokens") == R);
    std::cout << "cache_exact: B_rest restore_ms " << rest.at("cache").at("restore_ms") << "\n";
    const Ids ids_ref = token_ids(o, "b_ref"), ids_rest = token_ids(o, "b_rest");
    CHECK(ids_ref.size() == kTokens);
    CHECK(ids_ref == ids_rest);

    // Both Sessions' KV after run() returned, on this (the Step) thread: rows, ring, and a 16-id score part.
    ttiom::engine::Backend& b = *backend;
    const std::int64_t P = b.position(0);
    REQUIRE(b.position(1) == P);
    const ttiom::engine::KvLayout layout = b.kv_layout();
    Bytes rows0(ttiom::engine::rows_bytes(layout, 0, P)), rows1(rows0.size());
    b.read_rows(0, 0, P, rows0);
    b.read_rows(1, 0, P, rows1);
    CHECK(rows0 == rows1);
    Bytes ring0(ttiom::engine::point_bytes(layout, P)), ring1(ring0.size());
    b.read_point(0, P, ring0);
    b.read_point(1, P, ring1);
    CHECK(ring0 == ring1);
    const auto vocab = static_cast<std::size_t>(b.info().vocab);
    std::vector<std::vector<float>> logits;
    for (std::int32_t s = 0; s < 2; ++s) {
        logits.emplace_back(fixed.size() * vocab);
        const ttiom::engine::Part part{
            .session = s, .kind = ttiom::engine::PartKind::score, .ids = fixed, .logits = logits.back()};
        b.window(std::span(&part, 1));
    }
    const bool same = logits[0] == logits[1];
    CHECK(same);
    std::cout << "cache_exact: ids " << (ids_ref == ids_rest ? "equal" : "DIFFERENT") << ", rows "
              << (rows0 == rows1 ? "equal" : "DIFFERENT") << ", ring " << (ring0 == ring1 ? "equal" : "DIFFERENT")
              << ", logits " << (same ? "bitwise" : "DIFFERENT") << "; total " << seconds_since(t_all) << " s\n";
}
