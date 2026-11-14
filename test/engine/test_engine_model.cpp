// SPDX-License-Identifier: Apache-2.0

// build/ttiom on the real Model Directory (002-ENGINE/ENGINE/DEVICE and MODEL acceptance.md, Model items): opt-in
// model entries, one build/ttiom at a time, run under scripts/device-run --device --ram.

#include <doctest/doctest.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "support/model_run.hpp"
#include "support/passage.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/tokenizer.hpp"

using nlohmann::json;
using namespace ttiom::test::engine;

namespace {

constexpr auto kRunTimeout = std::chrono::seconds(1200);  // within the entries' 1350 s

const char* const kPrompt =
    "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France? Answer in one word.<｜Assistant｜></think>";

json greedy(const std::string& id, int max_tokens) {
    return {{"type", "generate"}, {"id", id}, {"text", kPrompt}, {"max_tokens", max_tokens}, {"temperature", 0}};
}

std::size_t index_of(const EngineRun& r, const std::string& type) {
    for (std::size_t i = 0; i < r.err.size(); ++i) {
        if (r.err[i].value("type", "") == type) {
            return i;
        }
    }
    return r.err.size();
}

void check_no_failure(const EngineRun& r) {
    CHECK(r.of("startup_failed").empty());
    CHECK(r.of("error").empty());
    CHECK(r.of("fatal").empty());
    for (const auto& j : r.err) {
        CHECK_MESSAGE(j.value("code", "") != "startup_failed", j.dump());
    }
}

std::vector<int> cpus_of(const json& config, const char* key) {
    std::vector<int> c = ttiom::host::parse_cpu_list(config.at(key).get<std::string>());
    std::sort(c.begin(), c.end());
    return c;
}

bool within(const std::vector<int>& a, const std::vector<int>& set) {
    return std::includes(set.begin(), set.end(), a.begin(), a.end());
}

bool meets(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> both;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
    return !both.empty();
}

// acceptance.md's thread masks, against the config event's own values.
void check_masks(pid_t pid, const json& config) {
    const int step_cpu = config.at("threads.step_cpu").get<int>();
    const std::vector<int> host = cpus_of(config, "host.cpus");
    const std::vector<int> io = cpus_of(config, "cache.io_cpus");
    const std::vector<int> aux = cpus_of(config, "threads.aux_cpus");
    const std::vector<ThreadMask> masks = thread_masks(pid);
    std::vector<int> pool;
    for (const ThreadMask& m : masks) {
        INFO("thread ", m.tid, " (", m.name, ")");
        const bool has_step = std::find(m.cpus.begin(), m.cpus.end(), step_cpu) != m.cpus.end();
        if (m.tid == pid) {
            CHECK(m.cpus == std::vector<int>{step_cpu});
            continue;
        }
        CHECK_FALSE(has_step);
        if (meets(m.cpus, host)) {
            CHECK(m.cpus.size() == 1);
            pool.push_back(m.cpus.front());
            continue;
        }
        CHECK((within(m.cpus, io) || within(m.cpus, aux)));
    }
    std::sort(pool.begin(), pool.end());
    CHECK(pool == host);  // distinct, together host.cpus (its size too; startup pins the literal)
}

// The config event, the child's first stderr line, read while it runs.
json config_of(Subprocess& p) {
    const auto line = p.wait_line(
        Subprocess::Stream::err,
        [](const std::string& t) {
            const json j = json::parse(t, nullptr, false);
            return j.is_object() && j.value("type", "") == "config";
        },
        Subprocess::Clock::now() + std::chrono::seconds(5));
    REQUIRE(line.has_value());
    return json::parse(line->text).at("config");  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

std::vector<std::string> close_order(const EngineRun& r) {
    std::vector<std::string> names;
    for (const auto& j : r.of("diag")) {
        if (j.contains("close")) {
            names.push_back(j.at("close").get<std::string>());
        }
    }
    return names;
}

}  // namespace

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_startup$'
TEST_CASE("startup") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const RunDir dir;
    bool masks = false;
    const EngineRun r = run_engine(
        {"--model-dir", model.string(), "--set", "log.level=debug"},
        {greedy("s1", 4)},
        dir,
        kRunTimeout,
        {.after_finals = [&](Subprocess& p) {
            const json config = config_of(p);
            // acceptance's literal masks: the main thread exactly {0}, the pool together {2..17}. They hold
            // through the default config on this machine, which check_masks then compares against.
            CHECK(config.at("threads.step_cpu") == 0);
            CHECK(config.at("host.cpus") == "2-17");
            check_masks(p.pid(), config);
            masks = true;
        }});
    CHECK(masks);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    const std::size_t ready = index_of(r, "ready"), loaded = index_of(r, "cache_loaded");
    REQUIRE(ready < r.err.size());
    REQUIRE(loaded < r.err.size());
    CHECK(ready < loaded);
    const json& rd = r.err[ready];
    CHECK(rd.at("startup_ms").get<double>() > 0);
    CHECK(r.err[loaded].at("ms").get<double>() > 0);
    CHECK(rd.at("cache_slots").get<std::uint64_t>() > 0);
    CHECK(rd.at("vocab").get<int>() == 129280);
    const json f = r.final_of("s1");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens").get<int>() >= 1);
    CHECK(f.at("finish_reason") != "error");
    CHECK(close_order(r) == std::vector<std::string>{"layer_stack", "moe", "engram", "device"});
    bool dram = false;
    for (const auto& j : r.of("diag")) {
        if (j.contains("dram_after_open")) {
            dram = true;
            CHECK(j.at("dram_before_close") == j.at("dram_after_open"));
        }
    }
    CHECK(dram);
    check_unchanged_since(model, t0);
    MESSAGE("engine_startup: ", r.seconds, " s");
    dir.remove();
}

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_smoke$'
TEST_CASE("smoke") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    for (const bool all_cpu : {false, true}) {
        CAPTURE(all_cpu);
        const RunDir dir;
        std::vector<std::string> args{"--model-dir", model.string()};
        if (all_cpu) {
            args.insert(args.end(), {"--set", "cache.budget_mib=0"});
        }
        const EngineRun r = run_engine(args, {greedy("p", 16)}, dir, kRunTimeout);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        const auto ready = r.of("ready");
        REQUIRE(ready.size() == 1);
        const json f = r.final_of("p");
        REQUIRE(f.is_object());
        const std::string text = r.text("p");
        MESSAGE("all_cpu ", all_cpu, ": \"", text, "\" in ", r.seconds, " s");
        CHECK(text.find("Paris") != std::string::npos);
        const std::string reason = f.at("finish_reason");
        CHECK((reason == "stop" || reason == "length"));
        // PERF/BREAKDOWN: every phase present; decode's components account for its time; per step 81 replays,
        // 40 L1 readbacks, and one more per sample.
        const json& bd = f.at("timings").at("breakdown");
        for (const char* phase : {"prefill", "decode", "score"}) {
            CAPTURE(phase);
            CHECK(bd.contains(phase));
        }
        const json& dec = bd.at("decode");
        MESSAGE("decode breakdown: ", dec.dump());
        const auto steps = dec.at("steps").get<std::uint64_t>();
        CHECK(steps + 1 == f.at("completion_tokens").get<std::uint64_t>());
        CHECK(dec.at("other_ms").get<double>() <= 0.10 * dec.at("total_ms").get<double>());
        CHECK(dec.at("replays").get<std::uint64_t>() == 81 * steps);
        CHECK(dec.at("readbacks").get<std::uint64_t>() == (40 * steps) + steps + 1);
        if (all_cpu) {
            CHECK(ready[0].at("cache_slots").get<std::uint64_t>() == 0);
            CHECK(f.at("stats").at("hot_picks").get<std::uint64_t>() == 0);
        } else {
            CHECK(ready[0].at("cache_slots").get<std::uint64_t>() > 0);
        }
        dir.remove();
    }
    check_unchanged_since(model, t0);
}

// MODEL's cases (002-ENGINE/ENGINE/MODEL acceptance.md, Model entries): each waits for cache_loaded before its
// first request and accepts only the Host Variant lock's warning.
namespace {

bool wait_cache_loaded(Subprocess& p) {
    return p
        .wait_line(
            Subprocess::Stream::err,
            [](const std::string& t) {
                const json j = json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == "cache_loaded";
            },
            Subprocess::Clock::now() + std::chrono::seconds(1200))
        .has_value();
}

void check_only_lock_warning(const EngineRun& r) {
    for (const auto& w : r.of("warning")) {
        CHECK_MESSAGE(w.value("code", "") == "memory_lock_failed", w.dump());
    }
}

// The final line of `id` from the child while it runs, with its arrival time.
std::optional<Subprocess::Line> wait_final(Subprocess& p, const std::string& id, Subprocess::Clock::time_point until) {
    return p.wait_line(
        Subprocess::Stream::out,
        [&](const std::string& t) {
            const json j = json::parse(t, nullptr, false);
            return j.is_object() && j.value("type", "") == "final" && j.value("id", "") == id;
        },
        until);
}

// Removes the RunDir (and so its learned profile) on every path, pass or fail (MODEL Decision 3), after copying
// the run's lines to $TMPDIR/ttiom-engine-model-<name>-lines/, which the next run of the case replaces.
class KeptRunDir {
public:
    explicit KeptRunDir(const std::string& name) :
        lines_(std::filesystem::temp_directory_path() / ("ttiom-engine-model-" + name + "-lines")) {}
    ~KeptRunDir() {
        std::error_code ec;
        std::filesystem::remove_all(lines_, ec);
        std::filesystem::create_directories(lines_, ec);
        for (const char* f : {"stdout.jsonl", "stderr.jsonl"}) {
            std::filesystem::copy_file(dir.path / f, lines_ / f, ec);
        }
        std::filesystem::remove_all(dir.path, ec);
    }
    KeptRunDir(const KeptRunDir&) = delete;
    KeptRunDir& operator=(const KeptRunDir&) = delete;

    const RunDir dir;

private:
    std::filesystem::path lines_;
};

ttiom::Tokenizer model_tokenizer(const std::filesystem::path& model) {
    const ttiom::gguf::Reader shard(model / ttiom::IstaGguf::shard_name(0));  // shard 1 only; ModelDir maps all
    return ttiom::Tokenizer(shard);
}

bool finite_logp(const json& v) { return v.is_number() && std::isfinite(v.get<double>()) && v.get<double>() <= 0; }

struct FileStat {
    bool exists = false;
    std::uintmax_t size = 0;
    std::filesystem::file_time_type mtime;
    bool operator==(const FileStat&) const = default;
};

FileStat stat_of(const std::filesystem::path& p) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) {
        return {};
    }
    return {.exists = true, .size = std::filesystem::file_size(p), .mtime = std::filesystem::last_write_time(p)};
}

std::uint64_t total_counts(const ttiom::placement::UsageProfile& u) {
    std::uint64_t n = 0;
    for (std::uint16_t l = 0; l < ttiom::placement::kLayers; ++l) {
        for (const std::uint64_t c : u.counts(l)) {
            n += c;
        }
    }
    return n;
}

double ms_between(Subprocess::Clock::time_point a, Subprocess::Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_score$'
TEST_CASE("score") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> ids = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    const std::size_t n = ids.size();
    const KeptRunDir kept("score");
    bool loaded = false;
    const EngineRun r = run_engine(
        {"--model-dir", model.string()},
        {{{"type", "score"}, {"id", "s"}, {"tokens", ids}}},
        kept.dir,
        kRunTimeout,
        {.before_requests = [&](Subprocess& p) { loaded = wait_cache_loaded(p); }});
    CHECK(loaded);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    check_only_lock_warning(r);
    const json f = r.final_of("s");
    REQUIRE(f.is_object());
    CHECK(f.at("finish_reason") == "done");
    CHECK(f.at("positions") == n - 1);
    std::vector<json> rows;
    for (const auto& j : r.of("score", false)) {
        if (j.value("id", "") == "s") {
            rows.push_back(j);
        }
    }
    REQUIRE(rows.size() == n - 1);
    double nll = 0;
    std::size_t bad = 0;
    for (std::size_t p = 0; p < rows.size(); ++p) {
        const json& row = rows[p];
        CHECK(row.at("pos") == p);
        CHECK(row.at("target") == ids[p + 1]);
        bool ok = finite_logp(row.at("logp")) && finite_logp(row.at("logp_argmax")) && finite_logp(row.at("logp_eos"));
        for (const auto& t : row.at("top")) {
            ok = ok && finite_logp(t.at(1));
        }
        if (!ok) {
            ++bad;
            CHECK_MESSAGE(ok, "row ", row.dump());
        } else {
            nll -= row.at("logp").get<double>();
        }
    }
    CHECK(bad == 0);
    const double ppl = std::exp(nll / static_cast<double>(rows.size()));
    MESSAGE(
        "engine_score: ",
        n,
        " tokens, ppl ",
        ppl,
        ", score_ms ",
        f.value("/timings/score_ms"_json_pointer, 0.0),
        ", ",
        r.seconds,
        " s");
    CHECK(ppl <= 15.0);
    check_unchanged_since(model, t0);
}

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_learned$'
TEST_CASE("learned") {
    const std::filesystem::path model = model_dir_or_skip();
    const std::filesystem::path model_learned = model / "usage-profile.learned";
    const FileStat before = stat_of(model_learned);
    std::filesystem::path run_path;
    {
        const KeptRunDir kept("learned");
        run_path = kept.dir.path;
        bool loaded = false;
        const EngineRun r = run_engine(
            {"--model-dir", model.string()},
            {greedy("l", 16)},
            kept.dir,
            kRunTimeout,
            {.before_requests = [&](Subprocess& p) { loaded = wait_cache_loaded(p); }});
        CHECK(loaded);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        check_only_lock_warning(r);
        const json f = r.final_of("l");
        REQUIRE(f.is_object());
        const auto fed =
            f.at("prompt_tokens").get<std::uint64_t>() + f.at("completion_tokens").get<std::uint64_t>() - 1;
        const ttiom::placement::ProfileOptions o{
            .shipped = model / "usage-profile.shipped",  // the engine's default (device_backend.cpp)
            .learned = kept.dir.path / "learned"};
        CHECK(std::filesystem::exists(o.learned));
        ttiom::placement::ProfileOptions shipped = o;
        shipped.shipped_only = true;
        const std::uint64_t learned = total_counts(ttiom::placement::UsageProfile::load(o)) -
                                      total_counts(ttiom::placement::UsageProfile::load(shipped));
        MESSAGE(
            "engine_learned: \"",
            r.text("l"),
            "\", ",
            f.at("prompt_tokens"),
            " + ",
            f.at("completion_tokens"),
            " tokens, ",
            learned,
            " learned picks, ",
            r.seconds,
            " s");
        CHECK(learned == std::uint64_t{ttiom::placement::kPicks} * ttiom::placement::kLayers * fed);
    }
    CHECK_FALSE(std::filesystem::exists(run_path));
    CHECK(stat_of(model_learned) == before);
}

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_cancel$'
TEST_CASE("cancel") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> prompt =
        cancel_prompt(passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR)));
    const KeptRunDir kept("cancel");
    const auto deadline = Subprocess::Clock::now() + kRunTimeout;
    json a{{"type", "generate"}, {"id", "a"}, {"tokens", prompt}, {"temperature", 0}, {"max_tokens", 1}};
    json b = a;
    b["id"] = "b";  // Decision 5: a late cancel ends B after 1 token, not at the context end
    bool loaded = false, b_before_cancel = false, finals = false;
    double prefill_ms = 0, chunk_ms = 0, after_cancel_ms = 0, after_b_ms = 0;
    const EngineRun r =
        run_engine({"--model-dir", model.string()}, {}, kept.dir, kRunTimeout, {.before_requests = [&](Subprocess& p) {
                       const auto chunk = config_of(p).at("prefill.chunk_tokens").get<std::int64_t>();
                       const std::int64_t chunks = (8192 + chunk - 1) / chunk;
                       loaded = wait_cache_loaded(p);
                       p.write(a.dump() + "\n");
                       const auto fa = wait_final(p, "a", deadline);
                       if (!fa) {
                           return;
                       }
                       prefill_ms = json::parse(fa->text).value("/timings/prefill_ms"_json_pointer, 0.0);
                       chunk_ms = prefill_ms / static_cast<double>(chunks);
                       const auto tb = Subprocess::Clock::now();
                       p.write(b.dump() + "\n");
                       const auto half = std::chrono::duration_cast<Subprocess::Clock::duration>(
                           std::chrono::duration<double, std::milli>(prefill_ms / 2));
                       b_before_cancel = wait_final(p, "b", tb + half).has_value();  // drains both pipes while it waits
                       const auto tc = Subprocess::Clock::now();
                       p.write(json{{"type", "cancel"}, {"id", "b"}}.dump() + "\n");
                       const auto fb = wait_final(p, "b", deadline);
                       if (!fb) {
                           return;
                       }
                       after_cancel_ms = ms_between(tc, fb->at);
                       after_b_ms = ms_between(tb, fb->at);
                       p.write(greedy("c", 16).dump() + "\n");
                       finals = wait_final(p, "c", deadline).has_value();
                   }});
    MESSAGE(
        "engine_cancel: P ",
        prefill_ms,
        " ms, C ",
        chunk_ms,
        " ms; B's final ",
        after_cancel_ms,
        " ms after the cancel, ",
        after_b_ms,
        " ms after B; \"",
        r.text("c"),
        "\"; ",
        r.seconds,
        " s");
    CHECK(loaded);
    CHECK_FALSE(b_before_cancel);
    CHECK(finals);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    check_only_lock_warning(r);
    const json fa = r.final_of("a"), fb = r.final_of("b"), fc = r.final_of("c");
    REQUIRE(fa.is_object());
    REQUIRE(fb.is_object());
    REQUIRE(fc.is_object());
    CHECK(fa.at("finish_reason") == "length");
    CHECK(fa.at("prompt_tokens") == 8192);
    CHECK(prefill_ms > 0);
    CHECK(fb.at("finish_reason") == "cancel");
    CHECK(fb.at("completion_tokens") == 0);
    std::size_t b_tokens = 0;
    for (const auto& j : r.of("token", false)) {
        b_tokens += j.value("id", "") == "b" ? 1 : 0;
    }
    CHECK(b_tokens == 0);
    CHECK(after_cancel_ms <= 1.5 * chunk_ms);
    CHECK(after_b_ms < prefill_ms);
    const std::string reason = fc.at("finish_reason");
    CHECK((reason == "stop" || reason == "length"));
    CHECK(r.text("c").find("Paris") != std::string::npos);
    check_unchanged_since(model, t0);
}
