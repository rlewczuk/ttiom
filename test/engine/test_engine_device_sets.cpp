// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's device Tier on the device (006-CACHE/DEVICE-SETS): Engine over make_device_backend in process,
// sessions 1, context_length 16,384, memory.cap_mib 16,384, moe.host_fill false, prompt_cache.host.mib 256. Run 1 with
// no extra set only to `ready`; run 2 with prompt_cache.device.sessions 1: A (BOS + 511 passage ids, 32 greedy ids),
// then B (64 unrelated ids, 8 ids), then A' (A's prompt + its 32 ids + 200 fixed ids, 16 ids), each after the previous
// final. ready's KV is § 8.2.1's for 2 sets at 16K, the Expert Cache gives up at most the slots that KV takes, B parks
// A in set 0 by taking set 1, and A' resumes in set 0 in place. In process for the parsed lines and the staged writes,
// as engine_cache_exact. Run: see the entry's registration (test/engine/CMakeLists.txt).

#include <doctest/doctest.h>
#include <sched.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <istream>
#include <memory>
#include <nlohmann/json.hpp>
#include <ostream>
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

namespace {

constexpr std::int64_t kContext = 16'384;
// docs/architecture.md § 8.2.1 at C = 16,384: one set's own KV (rings 6,553,600 + state 24,576 + 3,540 B × C), and
// the shared chunk ring, TILE zero rows and step and copy buffers once at several sets.
constexpr std::uint64_t kSetBytes = 6'578'176 + 3'540 * kContext;  // 64,577,536
constexpr std::uint64_t kTwoSets = 2 * kSetBytes + 89'128'960 + 17'408 + 386'048;
constexpr std::uint64_t kCodedSlot = 18'800'640;  // a Coded Form slot (docs/formats.md § Expert regions)

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

ttiom::engine::Config model_config(int extra) {
    const char* dir = std::getenv("TTIOM_MODEL_DIR");
    if (dir == nullptr || !std::filesystem::exists(std::filesystem::path(dir) / "manifest.json")) {
        std::cerr << "skipped: no TTIOM_MODEL_DIR with a manifest.json\n";
        std::exit(77);
    }
    ttiom::engine::Config c(ttiom::engine::ConfigOptions{});
    for (const char* s :
         {"sessions=1",
          "context_length=16384",
          "memory.cap_mib=16384",
          "moe.host_fill=false",
          "prompt_cache.host.mib=256"}) {
        c.apply_set(s);
    }
    c.apply_set("prompt_cache.device.sessions=" + std::to_string(extra));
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

json gen(const std::string& id, const Ids& tokens, std::int64_t max_tokens) {
    return {
        {"type", "generate"},
        {"id", id},
        {"tokens", tokens},
        {"max_tokens", max_tokens},
        {"ignore_eos", true},
        {"temperature", 0}};
}

Lines of(const Lines& lines, const std::string& type, const std::string& id = "") {
    Lines out;
    for (const json& l : lines) {
        if (l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id))) {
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

// One engine over a freshly opened device backend; `drive` writes the requests (a function of the backend's codec and
// the stdout sink) and closes the pipe. Returns stdout's and stderr's lines once run() returned 0.
struct Run {
    Lines out, err;
};
template <class Drive>
Run run(const ttiom::engine::Config& config, const Drive& drive) {
    pin_step_thread(config);
    PipeBuf pipe;
    std::istream in(&pipe);
    LineSink out_sink(std::nullopt, ttiom::protocol::Stream::out), err_sink(std::nullopt, ttiom::protocol::Stream::err);
    std::ostream out(&out_sink), err(&err_sink);
    ttiom::engine::Engine engine(config, in, out, err);
    const auto t_open = Clock::now();
    const std::unique_ptr<ttiom::engine::Backend> backend = ttiom::engine::make_device_backend(config, engine);
    std::cout << "device_sets: extra " << config.get_int("prompt_cache.device.sessions") << ", open "
              << seconds_since(t_open) << " s\n";
    std::thread driver([&] {
        drive(backend->codec(), backend->info(), pipe, out_sink);
        pipe.close();
    });
    const int code = engine.run(*backend, backend->codec());
    driver.join();
    REQUIRE(code == 0);
    return {out_sink.lines(), err_sink.lines()};
}

}  // namespace

TEST_CASE("device_sets") {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;
    // Both configs before the first pin: the CPU defaults come from this thread's affinity, which the pin narrows.
    const ttiom::engine::Config none = model_config(0), one = model_config(1);
    const Run base = run(none, [](const auto&, const auto&, PipeBuf&, LineSink&) {});
    const json ready0 = of(base.err, "ready").at(0);
    std::cout << "device_sets: extra 0 ready " << ready0.dump() << "\n";

    Ids A, a_ids;
    const Run two =
        run(one,
            [&](const ttiom::engine::Codec& codec, const ttiom::engine::ModelInfo& info, PipeBuf& pipe, LineSink& out) {
                const Ids body = codec.encode_plain(ttiom::test::engine::passage_text(TTIOM_SOURCE_DIR));
                REQUIRE(body.size() >= 1000);
                A = {info.bos};
                A.insert(A.end(), body.begin(), body.begin() + 511);
                const Ids B(body.begin() + 600, body.begin() + 664);
                const Ids more(body.begin() + 800, body.begin() + 1000);
                const auto step = [&](const json& request) {
                    const std::string id = request.at("id");
                    const auto t0 = Clock::now();
                    pipe.write(request.dump() + "\n");
                    const bool done = out.wait_for(
                        [&](const Lines& o) { return has_final(o, id); }, ttiom::test::engine::Seconds(900));
                    std::cout << "device_sets: " << id << " " << seconds_since(t0) << " s\n";
                    return done;
                };
                if (!step(gen("a", A, 32)) || !step(gen("b", B, 8))) {
                    return;
                }
                a_ids = token_ids(out.lines(), "a");
                Ids A2 = A;
                A2.insert(A2.end(), a_ids.begin(), a_ids.end());
                A2.insert(A2.end(), more.begin(), more.end());
                step(gen("a2", A2, 16));
            });
    const Lines& o = two.out;
    const json ready1 = of(two.err, "ready").at(0);
    std::cout << "device_sets: extra 1 ready " << ready1.dump() << "\n";

    // KV and slots (spec § Device memory).
    const double kv0 = ready0.at("kv_mib").get<double>(), kv1 = ready1.at("kv_mib").get<double>();
    CHECK(std::abs(kv1 - static_cast<double>(kTwoSets) / (1 << 20)) <= 0.1);  // 208.56 MiB
    const auto slots0 = ready0.at("cache_slots").get<std::int64_t>(),
               slots1 = ready1.at("cache_slots").get<std::int64_t>();
    const double delta_kv = (kv1 - kv0) * (1 << 20);
    const auto most = static_cast<std::int64_t>(std::ceil(delta_kv / static_cast<double>(kCodedSlot))) + 2;
    std::cout << "device_sets: kv " << kv0 << " -> " << kv1 << " MiB, slots " << slots0 << " -> " << slots1
              << " (at most " << most << " fewer)\n";
    CHECK(slots1 >= slots0 - most);
    CHECK(ready1.at("sessions") == 1);
    REQUIRE(ready1.contains("prompt_cache"));
    CHECK(ready1.at("prompt_cache").at("device") == json{{"sessions", 1}, {"bytes", kSetBytes}});
    CHECK(ready0.at("prompt_cache").at("device") == json{{"sessions", 0}, {"bytes", 0}});

    // A, B, A': B takes the other set, A' resumes in A's in place.
    REQUIRE(has_final(o, "a"));
    REQUIRE(has_final(o, "b"));
    REQUIRE(has_final(o, "a2"));
    CHECK(a_ids.size() == 32);
    const json pa = of(o, "progress", "a").at(0), pb = of(o, "progress", "b").at(0),
               pa2 = of(o, "progress", "a2").at(0);
    std::cout << "device_sets: a " << pa.dump() << "\ndevice_sets: b " << pb.dump() << "\ndevice_sets: a2 "
              << pa2.dump() << "\n";
    CHECK(pa.at("session") == 0);
    CHECK(pb.at("session") == 1);
    CHECK(pa2.at("session") == 0);
    const auto R = static_cast<std::int64_t>(A.size()) + 31;  // 543
    REQUIRE(pa2.contains("cache"));
    CHECK(pa2.at("cache").at("tier") == "device");  // in place: no row upload
    CHECK(pa2.at("cache").at("cached_tokens") == R);
    CHECK(of(o, "final", "a2").at(0).at("cached_tokens") == R);
    CHECK(token_ids(o, "a2").size() == 16);
    std::cout << "device_sets: a2 restore_ms " << pa2.at("cache").at("restore_ms") << "; total " << seconds_since(t_all)
              << " s\n";
}
