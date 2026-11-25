// SPDX-License-Identifier: Apache-2.0

// build/ttiom on the real Model Directory (002-ENGINE/ENGINE/DEVICE and MODEL acceptance.md, Model items): opt-in
// model entries, one build/ttiom at a time, run under scripts/device-run --device --ram.

#include <doctest/doctest.h>
#include <sys/resource.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <variant>
#include <vector>

#include "support/model_run.hpp"
#include "support/passage.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/tokenizer.hpp"

using nlohmann::json;
using namespace ttiom::test::engine;
using ttiom::test::Subprocess;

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
    const std::vector<int> service = cpus_of(config, "reader.cpus");  // CACHE's thread and the reader's pools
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
        CHECK((within(m.cpus, service) || within(m.cpus, aux)));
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

// The memory_ledger event's entries, in docs/architecture.md § 10.8's order.
const std::vector<std::string> kLedgerEntries{
    "engram_allowance",
    "fixed_buffers",
    "prefill_window",
    "promotion_staging",
    "startup_transient",
    "session_state",
    "ttmetal_sysmem",
    "ttmetal_libraries",
    "page_tables",
    "page_cache_slab",
    "malloc_slack",
    "host_cache_metadata",
    "router_copies",
    "host_form_scratch"};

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
    // The default cap and fill: the case checks the default cap's ledger (the small cap's start is the other cases').
    std::vector<std::string> args{"--model-dir", model.string(), "--set", "log.level=debug"};
    args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const EngineRun r = run_engine(args, {greedy("s1", 4)}, dir, kRunTimeout, {.after_finals = [&](Subprocess& p) {
                                       const json config = config_of(p);
                                       // acceptance's literal masks: the main thread exactly {0}, the pool together
                                       // {2..17}. They hold through the default config on this machine, which
                                       // check_masks then compares against.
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
    // The memory ledger (docs/architecture.md § 10.8): once, before ready, every entry, no classes yet.
    REQUIRE(r.of("memory_ledger").size() == 1);
    CHECK(index_of(r, "memory_ledger") < ready);
    const json ledger = r.of("memory_ledger")[0];
    std::vector<std::string> names;
    for (const json& e : ledger.at("entries")) {
        names.push_back(e.at("name"));
    }
    CHECK(names == kLedgerEntries);
    CHECK(ledger.at("host_cache").at("bytes").get<std::uint64_t>() > 0);
    // The IQ2_XS Host Form's 7 slot sizes at the default cap (docs/architecture.md § 10.3's table): every record fits,
    // with a floor of the Host Pack drive's lane + 16 pool CPUs.
    std::vector<std::uint32_t> slots;
    for (const json& c : ledger.at("host_cache").at("classes")) {
        slots.push_back(c.at("slots").get<std::uint32_t>());
        CHECK(c.at("reserve_floor") == 17);
    }
    if (ledger.at("cap_source") == "rlimit_memlock") {
        CHECK(slots == std::vector<std::uint32_t>{6161, 2321, 3089, 1553, 1169, 401, 785});
        CHECK(ledger.at("host_cache").at("region") == 150'309'363'712ULL);
    } else {
        CHECK(slots.size() == 7);
    }
    MESSAGE("memory_ledger: cap ", ledger.at("cap"), " (", ledger.at("cap_source"), ")");
    if (ledger.at("cap_source") == "rlimit_memlock") {
        rlimit rl{};
        REQUIRE(getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
        CHECK(ledger.at("cap").get<std::uint64_t>() == rl.rlim_cur);
    } else {
        CHECK(ledger.at("cap_source") == "mem_available");  // a loaded machine: MemAvailable − 8 GiB is smaller
    }
    const json f = r.final_of("s1");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens").get<int>() >= 1);
    CHECK(f.at("finish_reason") != "error");
    CHECK(close_order(r) == std::vector<std::string>{"layer_stack", "moe", "engram", "reader", "device"});
    // Step reader (docs/architecture.md § 10.4): one diag before memory_ledger (the ledger's floor takes the reader's
    // lanes) and the device's first output; this machine's Model Directory holds both packs and engram.gguf on one
    // 660p, so one pool of depth 2 - 1.
    std::size_t reader_at = r.err.size(), device_at = r.err.size();
    for (std::size_t i = 0; i < r.err.size(); ++i) {
        const json& j = r.err[i];
        if (j.value("type", "") != "diag") {
            continue;
        }
        if (reader_at == r.err.size() && j.contains("reader")) {
            reader_at = i;
        }
        if (device_at == r.err.size() && j.contains("source") && j.at("source") == "stdout") {
            device_at = i;
        }
    }
    REQUIRE(reader_at < r.err.size());
    CHECK(reader_at < device_at);
    CHECK(reader_at < index_of(r, "memory_ledger"));
    const json drives = r.err[reader_at].at("reader").at("drives");
    REQUIRE(drives.size() == 1);
    CHECK(drives[0].at("depth") == 1);
    CHECK(drives[0].at("packs") == json::array({"coded", "host"}));
    CHECK(drives[0].at("engram") == true);
    MESSAGE("reader: ", drives.dump());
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
// first request (cancel also for host_cache_loaded) and accepts only the Host Variant lock's warning.
namespace {

// The stderr event `type` so far or until `deadline` (wait_line rescans every line kept, so waits in a row may come
// in any order).
bool wait_err_event(Subprocess& p, const std::string& type, Subprocess::Clock::time_point deadline) {
    return p
        .wait_line(
            Subprocess::Stream::err,
            [&](const std::string& t) {
                const json j = json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == type;
            },
            deadline)
        .has_value();
}

bool wait_cache_loaded(Subprocess& p) {
    return wait_err_event(p, "cache_loaded", Subprocess::Clock::now() + std::chrono::seconds(1200));
}

void check_only_reader_warning(const EngineRun& r) {
    for (const auto& w : r.of("warning")) {
        const std::string code = w.value("code", "");
        CHECK_MESSAGE(code == "reader_uncalibrated", w.dump());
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
    for (std::uint16_t l = 0; l < u.layers(); ++l) {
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
    // The default cap and fill (test/engine/CMakeLists.txt: 4.1x at 16 GiB without the fill).
    std::vector<std::string> args{"--model-dir", model.string()};
    args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const EngineRun r = run_engine(
        args,
        {{{"type", "score"}, {"id", "s"}, {"tokens", ids}}},
        kept.dir,
        kRunTimeout,
        {.before_requests = [&](Subprocess& p) { loaded = wait_cache_loaded(p); }});
    CHECK(loaded);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    check_only_reader_warning(r);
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
        check_only_reader_warning(r);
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
        CHECK(learned == std::uint64_t{6} * 40 * fed);  // k picks × 40 layers per token
    }
    CHECK_FALSE(std::filesystem::exists(run_path));
    CHECK(stat_of(model_learned) == before);
}

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_cancel$'
// MODEL's cancel mid-prefill (ends within 1.5 chunks, 0 tokens, before P), timed from B's own first chunk rather than
// P/2 of A's: A's prefill is cold (kernel compiles, page cache), about 2.3x B's, so a P/2 timer came after B's end.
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
    // B's progress line: its admission one (prefilled 0) or its first after a prefill chunk (prefilled > 0).
    const auto b_progress = [&](Subprocess& p, bool after_chunk) {
        return p.wait_line(
            Subprocess::Stream::out,
            [&](const std::string& t) {
                const json j = json::parse(t, nullptr, false);
                if (!j.is_object() || j.value("type", "") != "progress" || j.value("id", "") != "b") {
                    return false;
                }
                return after_chunk == (j.value("prefilled", std::int64_t{0}) > 0);
            },
            deadline);
    };
    bool loaded = false, b_admitted = false, b_before_cancel = false, finals = false;
    std::int64_t chunks = 0, b_prefilled = 0, b_prompt_tokens = 0;
    double prefill_ms = 0, chunk_a_ms = 0, chunk_ms = 0, after_cancel_ms = 0, after_b_ms = 0;
    // The default cap and fill (test/engine/CMakeLists.txt: +59 % at 16 GiB without the fill).
    std::vector<std::string> args{"--model-dir", model.string()};
    args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const EngineRun r = run_engine(
        args, {}, kept.dir, kRunTimeout, {.before_requests = [&](Subprocess& p) {
            const auto chunk = config_of(p).at("prefill.chunk_tokens").get<std::int64_t>();
            chunks = (8192 + chunk - 1) / chunk;
            // A's prefill must not join the Host Cache's fill (docs/engine.md § Startup, step 6).
            loaded = wait_err_event(p, "cache_loaded", deadline) && wait_err_event(p, "host_cache_loaded", deadline);
            p.write(a.dump() + "\n");
            const auto fa = wait_final(p, "a", deadline);
            if (!fa) {
                return;
            }
            prefill_ms = json::parse(fa->text).value("/timings/prefill_ms"_json_pointer, 0.0);
            chunk_a_ms = prefill_ms / static_cast<double>(chunks);  // cold: kernel compiles, page cache
            const auto tb = Subprocess::Clock::now();
            p.write(b.dump() + "\n");
            // The cancel goes in as soon as B's first chunk is out, so it lands while the next one runs
            // (the engine checks cancels at step boundaries); C is that first, warm, chunk of B's own.
            const auto admitted = b_progress(p, false);
            const auto first = b_progress(p, true);
            if (!admitted || !first) {
                return;
            }
            const auto tc = Subprocess::Clock::now();
            p.write(json{{"type", "cancel"}, {"id", "b"}}.dump() + "\n");
            b_admitted = true;
            const json fj = json::parse(first->text);
            b_prefilled = fj.at("prefilled").get<std::int64_t>();
            b_prompt_tokens = fj.at("prompt_tokens").get<std::int64_t>();
            chunk_ms = ms_between(admitted->at, first->at);
            const auto fb = wait_final(p, "b", deadline);
            if (!fb) {
                return;
            }
            b_before_cancel = fb->at < tc;
            after_cancel_ms = ms_between(tc, fb->at);
            after_b_ms = ms_between(tb, fb->at);
            p.write(greedy("c", 16).dump() + "\n");
            finals = wait_final(p, "c", deadline).has_value();
        }});
    MESSAGE(
        "engine_cancel: P ",
        prefill_ms,
        " ms, C_A ",
        chunk_a_ms,
        " ms (A's P / ",
        chunks,
        "), C ",
        chunk_ms,
        " ms (B's first chunk, to prefilled ",
        b_prefilled,
        "); B's final ",
        after_cancel_ms,
        " ms after the cancel, ",
        after_b_ms,
        " ms after B; \"",
        r.text("c"),
        "\"; ",
        r.seconds,
        " s");
    CHECK(loaded);
    CHECK(b_admitted);
    CHECK(b_prefilled > 0);
    CHECK(b_prefilled < b_prompt_tokens);  // the cancel came mid-prompt
    CHECK(chunks >= 3);
    CHECK_FALSE(b_before_cancel);
    CHECK(finals);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    check_only_reader_warning(r);  // a late cancel's unknown_cancel fails here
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

namespace {

// The first token line of `id` from the child while it runs.
bool wait_token(Subprocess& p, const std::string& id, Subprocess::Clock::time_point until) {
    return p
        .wait_line(
            Subprocess::Stream::out,
            [&](const std::string& t) {
                const json j = json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == "token" && j.value("id", "") == id;
            },
            until)
        .has_value();
}

}  // namespace

// DEVICE-BACKEND (002-ENGINE/BATCH/DEVICE-BACKEND acceptance.md): four staggered requests at sessions=4, the
// 1,000-token one alone in the same configuration, then a configuration under the slot floor.
// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_sessions4$'
TEST_CASE("sessions4") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> passage = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    // Static placement (reproducible): the alone and shared runs have the same Hot set (plan decision 1). The default
    // cap and fill for time: at 16 GiB without the fill run 1 takes ≈ 470 s, past kRun (test/engine/CMakeLists.txt).
    std::vector<std::string> args{
        "--model-dir",
        model.string(),
        "--set",
        "sessions=4",
        "--set",
        "context_length=16384",
        "--set",
        "reproducible=true"};
    args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const std::vector<std::string> ids{"a", "b", "c", "d"};
    const std::vector<std::size_t> lengths{50, 300, 1000, 2500};  // d: over one chunk of 2,048
    std::vector<json> requests;
    requests.reserve(ids.size());
    for (std::size_t k = 0; k < ids.size(); ++k) {
        requests.push_back(
            {{"type", "generate"},
             {"id", ids[k]},
             {"tokens", cancel_prompt(passage, lengths[k])},
             {"temperature", 0},
             {"max_tokens", 64},
             {"ignore_eos", true}});
    }
    constexpr auto kRun = std::chrono::seconds(450);  // three runs within the entry's 1350 s

    const KeptRunDir kept1("sessions4-shared");
    bool staggered = true, finals = true;
    const EngineRun r1 = run_engine(args, {}, kept1.dir, kRun, {.before_requests = [&](Subprocess& p) {
                                        const auto deadline = Subprocess::Clock::now() + kRun;
                                        for (std::size_t k = 0; k < requests.size(); ++k) {
                                            p.write(requests[k].dump() + "\n");
                                            if (k + 1 < requests.size()) {
                                                staggered = staggered && wait_token(p, ids[k], deadline);
                                            }
                                        }
                                        for (const std::string& id : ids) {
                                            finals = finals && wait_final(p, id, deadline).has_value();
                                        }
                                    }});
    CHECK(staggered);
    CHECK(finals);
    CHECK(r1.exit_code == 0);
    check_no_failure(r1);
    for (const std::string& id : ids) {
        CHECK_MESSAGE(token_ids(r1, id).size() == 64, id);
        const json f = r1.final_of(id);
        REQUIRE_MESSAGE(f.is_object(), id);
        CHECK(f.at("finish_reason") == "length");
        std::size_t finals_of_id = 0, after_final = 0;
        for (const auto& j : r1.out) {
            if (j.value("id", "") != id) {
                continue;
            }
            after_final += finals_of_id > 0 ? 1 : 0;
            finals_of_id += j.value("type", "") == "final" ? 1 : 0;
        }
        CHECK(finals_of_id == 1);
        CHECK(after_final == 0);
    }
    int changes = 0;
    std::string last;
    for (const auto& j : r1.of("token", false)) {
        const std::string id = j.value("id", "");
        changes += !last.empty() && id != last ? 1 : 0;
        last = id;
    }
    CHECK(changes > 3);  // the ids' tokens interleave
    const std::vector<json> ready = r1.of("ready");
    REQUIRE(ready.size() == 1);
    // docs/architecture.md § 8.2.1: B0's kv_items(4, 16384), 347,859,968 B, TILE copies and chunk ring included.
    const double kv_mib = ready[0].at("kv_mib").get<double>();
    CHECK_MESSAGE(std::abs(kv_mib - 347859968.0 / (1 << 20)) <= 1.0, kv_mib);
    CHECK(ready[0].at("cache_slots").get<std::uint32_t>() > 80);

    const KeptRunDir kept2("sessions4-alone");
    const EngineRun r2 = run_engine(args, {requests[2]}, kept2.dir, kRun);
    CHECK(r2.exit_code == 0);
    check_no_failure(r2);
    CHECK(token_ids(r2, "c").size() == 64);
    CHECK(token_ids(r2, "c") == token_ids(r1, "c"));

    // Last: § 8.2.1's ✗ cell, 32 × 131,072, whose KV allocates but leaves layers under 2 slots.
    const KeptRunDir kept3("sessions4-floor");
    std::vector<std::string> floor_args{
        "--model-dir", model.string(), "--set", "sessions=32", "--set", "context_length=131072"};
    floor_args.insert(floor_args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
    const EngineRun r3 = run_engine(floor_args, {}, kept3.dir, kRun);
    CHECK(r3.exit_code == 3);
    const std::vector<json> fatal = r3.of("fatal");
    REQUIRE(fatal.size() == 1);
    CHECK(fatal[0].value("code", "") == "startup_failed");
    const std::string message = fatal[0].value("message", "");
    MESSAGE("engine_sessions4: run 3: ", message, "; runs ", r1.seconds, " s, ", r2.seconds, " s, ", r3.seconds, " s");
    CHECK(message.find("below the floor") != std::string::npos);
    CHECK(message.find("sessions=32") != std::string::npos);
    CHECK(message.find("context_length=131072") != std::string::npos);
    check_unchanged_since(model, t0);
}

namespace {

// The ISTA shard paths in /proc/<pid>/maps (MXFP4-KERNEL: none while the engine serves).
std::vector<std::string> mapped_shards(pid_t pid) {
    std::ifstream maps("/proc/" + std::to_string(pid) + "/maps");
    REQUIRE(maps);
    std::vector<std::string> found;
    std::string line;
    while (std::getline(maps, line)) {
        for (std::uint32_t f = 0; f < ttiom::IstaGguf::shard_count; ++f) {
            if (line.find(ttiom::IstaGguf::shard_name(f)) != std::string::npos) {
                found.push_back(line);
            }
        }
    }
    return found;
}

}  // namespace

// MXFP4-KERNEL: host.form=mxfp4 at 16 GiB with the fill, no Host Pack read: the ledger's one class of 18,800,640 B
// slots and no ISTA shard mapped after ready and after the request.
// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 900 -- ctest --preset model -R '^engine_mxfp4$'
TEST_CASE("mxfp4") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    std::vector<ttiom::TokenId> ids = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    REQUIRE(ids.size() > 16);
    ids.resize(16);
    const RunDir dir;
    bool loaded = false, after_ready = false, after_request = false;
    const std::vector<std::string> args{
        "--model-dir",
        model.string(),
        "--set",
        "host.form=mxfp4",
        "--set",
        "moe.host_fill=true",
        "--set",
        "placement.profile.read_only=true"};
    const json request{{"type", "generate"}, {"id", "m"}, {"tokens", ids}, {"max_tokens", 8}, {"temperature", 0}};
    const EngineRun r = run_engine(
        args,
        {request},
        dir,
        kRunTimeout,
        {.before_requests =
             [&](Subprocess& p) {
                 const auto deadline = Subprocess::Clock::now() + std::chrono::seconds(600);
                 loaded = wait_err_event(p, "ready", deadline) && wait_err_event(p, "host_cache_loaded", deadline);
                 const std::vector<std::string> shards = mapped_shards(p.pid());
                 CHECK_MESSAGE(shards.empty(), "mapped after ready: ", shards.empty() ? "" : shards.front());
                 after_ready = true;
             },
         .after_finals =
             [&](Subprocess& p) {
                 const std::vector<std::string> shards = mapped_shards(p.pid());
                 CHECK_MESSAGE(shards.empty(), "mapped after the request: ", shards.empty() ? "" : shards.front());
                 after_request = true;
             }});
    CHECK(loaded);
    CHECK(after_ready);
    CHECK(after_request);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    check_only_reader_warning(r);
    REQUIRE(r.of("config").size() == 1);
    CHECK(r.of("config")[0].at("config").at("host.form") == "mxfp4");
    REQUIRE(r.of("memory_ledger").size() == 1);
    const json ledger = r.of("memory_ledger")[0];
    std::vector<std::string> names;
    std::uint64_t scratch = 0;
    for (const json& e : ledger.at("entries")) {
        names.push_back(e.at("name"));
        if (e.at("name") == "host_form_scratch") {
            scratch = e.at("bytes").get<std::uint64_t>();
        }
    }
    CHECK(names == kLedgerEntries);
    CHECK(scratch > 0);
    const json& classes = ledger.at("host_cache").at("classes");
    REQUIRE(classes.size() == 1);
    CHECK(classes[0].at("slot_bytes") == 18'800'640);
    CHECK(classes[0].at("reserve_floor") == 17);
    const json f = r.final_of("m");
    REQUIRE(f.is_object());
    const std::string reason = f.at("finish_reason");
    CHECK((f.at("completion_tokens") == 8 || reason == "stop"));
    CHECK(reason != "error");
    const std::vector<json> host_loaded = r.of("host_cache_loaded");
    REQUIRE(host_loaded.size() == 1);
    MESSAGE(
        "engine_mxfp4: ledger ",
        ledger.at("host_cache").dump(),
        ", scratch ",
        scratch,
        " B; fill ",
        host_loaded[0].dump(),
        "; \"",
        r.text("m"),
        "\" in ",
        r.seconds,
        " s");
    check_unchanged_since(model, t0);
    dir.remove();
}

// OFFLINE-SKIP: the opt-in skip rule on real routing. A, B, C in Reproducible Mode at the default cap and fill (its
// tiers are static, so B against C is bitwise): A skips (cold, budget 0.2), B has the rule on at budget 0, C off;
// each a prompt-only request, a 32-token greedy decode and a 64-token score request. D, E live at 16 GiB without the
// fill (every non-Hot expert starts Offline): D skips Offline picks with stand-ins, E is off; the same decode each.
// Run: see engine_skip's registration (test/engine/CMakeLists.txt).
namespace {

std::uint64_t stat_of(const EngineRun& r, const std::string& id, const char* field) {
    const json f = r.final_of(id);
    REQUIRE_MESSAGE(f.is_object(), id);
    return f.at("stats").at(field).get<std::uint64_t>();
}

std::vector<json> logps_of(const EngineRun& r, const std::string& id) {
    std::vector<json> v;
    for (const auto& j : r.of("score", false)) {
        if (j.value("id", "") == id) {
            v.push_back(j.at("logp"));
        }
    }
    return v;
}

// ssd_demand_bytes per decode step of a request's decode phase.
double demand_per_token(const EngineRun& r, const std::string& id) {
    const json f = r.final_of(id);
    REQUIRE_MESSAGE(f.is_object(), id);
    const json& d = f.at("timings").at("breakdown").at("decode");
    const auto steps = d.at("steps").get<double>();
    return steps > 0 ? d.at("ssd_demand_bytes").get<double>() / steps : 0.0;
}

}  // namespace

TEST_CASE("skip") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> passage = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    REQUIRE(passage.size() >= 80);
    const std::vector<ttiom::TokenId> prompt(passage.begin(), passage.begin() + 72);
    const std::vector<ttiom::TokenId> scored(passage.begin() + 72, passage.begin() + 136);
    json decode = greedy("d", 32);
    decode["ignore_eos"] = true;  // 32 decode steps, whatever the answer's length
    const std::vector<json> repro_requests{
        {{"type", "generate"}, {"id", "p"}, {"tokens", prompt}, {"max_tokens", 1}, {"temperature", 0}},
        decode,
        {{"type", "score"}, {"id", "s"}, {"tokens", scored}}};
    constexpr auto kRun = std::chrono::seconds(240);  // five runs within the entry's 1350 s

    const auto repro = [&](const std::string& name, std::vector<std::string> skip) {
        std::vector<std::string> args{"--model-dir", model.string(), "--set", "reproducible=true"};
        args.insert(args.end(), kDefaultCapAndFill.begin(), kDefaultCapAndFill.end());
        args.insert(args.end(), skip.begin(), skip.end());
        const KeptRunDir kept("skip-" + name);
        EngineRun r = run_engine(args, repro_requests, kept.dir, kRun);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        CHECK(r.strict_problems.empty());
        MESSAGE(name, ": ", r.seconds, " s; d \"", r.text("d"), "\"");
        return r;
    };
    const EngineRun a = repro("a", {"--set", "moe.skip.candidates=cold", "--set", "moe.skip.mass_budget=0.2"});
    const EngineRun b = repro("b", {"--set", "moe.skip.candidates=cold"});
    const EngineRun c = repro("c", {});

    CHECK(stat_of(a, "p", "skipped_picks") == 0);  // prefill rows only
    CHECK(stat_of(a, "d", "skipped_picks") > 0);
    CHECK(stat_of(a, "s", "skipped_picks") > 0);
    for (const char* id : {"p", "d", "s"}) {
        CAPTURE(id);
        CHECK(
            stat_of(a, id, "hot_picks") + stat_of(a, id, "host_picks") + stat_of(a, id, "offline_picks") +
                stat_of(a, id, "skipped_picks") ==
            stat_of(a, id, "routed_picks"));
        CHECK(stat_of(b, id, "skipped_picks") == 0);
        CHECK(stat_of(c, id, "skipped_picks") == 0);
    }
    MESSAGE(
        "A skipped ",
        stat_of(a, "d", "skipped_picks"),
        " of ",
        stat_of(a, "d", "routed_picks"),
        " decode picks, ",
        stat_of(a, "s", "skipped_picks"),
        " of ",
        stat_of(a, "s", "routed_picks"),
        " score picks");
    const std::vector<json> la = logps_of(a, "s"), lb = logps_of(b, "s"), lc = logps_of(c, "s");
    REQUIRE(lc.size() == scored.size() - 1);
    CHECK(la.size() == lc.size());
    CHECK(la != lc);  // skipping changes the logits
    CHECK(lb == lc);  // the rule at budget 0 changes nothing, bit for bit
    CHECK(token_ids(b, "d") == token_ids(c, "d"));
    CHECK(token_ids(b, "p") == token_ids(c, "p"));
    CHECK(c.final_of("d").at("completion_tokens") == token_ids(c, "d").size());

    const auto live = [&](const std::string& name, std::vector<std::string> skip) {
        std::vector<std::string> args{"--model-dir", model.string()};  // run_engine's kSmallCapNoFill
        args.insert(args.end(), skip.begin(), skip.end());
        const KeptRunDir kept("skip-" + name);
        EngineRun r = run_engine(args, {decode}, kept.dir, kRun);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        MESSAGE(name, ": ", r.seconds, " s; ", demand_per_token(r, "d"), " demand B per decode token");
        return r;
    };
    const EngineRun d = live(
        "d",
        {"--set",
         "moe.skip.candidates=offline",
         "--set",
         "moe.skip.mass_budget=0.2",
         "--set",
         "moe.skip.substitute=true"});
    const EngineRun e = live("e", {});
    CHECK(stat_of(d, "d", "skipped_picks") > 0);
    CHECK(stat_of(d, "d", "substituted_picks") > 0);
    CHECK(stat_of(e, "d", "skipped_picks") == 0);
    CHECK(demand_per_token(d, "d") < demand_per_token(e, "d"));
    check_unchanged_since(model, t0);
}

// POLICY-IFACE: tier independence and Reproducible Mode. One build/ttiom per cap (64 GB, 128 GB and the cap key's
// default, auto, which resolves from RLIMIT_MEMLOCK on this machine), each in Reproducible Mode with the IQ2_XS Host
// Form and the fill waited for; the 64 GB one serves the requests twice. At sessions 2 the generate prompt is a
// short-prompt part of a 32-row step and decode runs in 32-row steps, not prefill chunks (those, with Offline
// Experts, are PREFILL-STREAM's); context_length 65536 keeps the KV, and so the auto Expert Cache budget, of one
// default session. The score rows' top and argmax and the generated ids must be
// bit-identical across caps and repeats; the routing traces show the Offline share and that nothing moves after the
// fill. With TTIOM_TIER_TRACE_DIR set the traces are kept there (TRACE-REPLAY validates against them).
// Run: see engine_tier_caps' registration (test/engine/CMakeLists.txt).
namespace {

struct TraceFacts {
    std::uint64_t picks = 0, offline = 0;
    // The last tick with any Prefetch Result (id >= kFirstPrefetchId; 1-based; 0: none), and the ticks from it on
    // with admit, host_evict, prefetch or promote. The fill's end only for a Policy whose every Prefetch is a fill
    // load (static, engine_tier_caps); for one with its own Prefetches (tiered) use fill_done_tick below.
    std::size_t ticks = 0, last_prefetch_result_tick = 0;
    std::size_t moved_from_last_prefetch_result = 0;
    // With trace_facts' fill_loads > 0: the tick at which every fill load (ids kFirstPrefetchId ..
    // kFirstPrefetchId + fill_loads - 1) has its Result (1-based; 0: the fill never completes in the trace), and the
    // ticks after it with admit, with host_evict.
    std::size_t fill_done_tick = 0, fill_results = 0;
    std::uint32_t first_own_prefetch = 0;  // the Policy's least Prefetch id in Decisions; 0: none
    std::size_t admit_after_fill = 0, evict_after_fill = 0;
};

TraceFacts trace_facts(const std::filesystem::path& path, std::uint64_t fill_loads = 0) {
    TraceFacts f;
    std::vector<std::uint8_t> fill_seen(fill_loads, 0);
    std::vector<ttiom::placement::TickRecord> ticks;
    ttiom::placement::TraceReader reader(path);
    CHECK(reader.header().minor == 1);
    while (const auto rec = reader.next()) {
        if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*rec)) {
            CHECK(s->tiers.size() == s->experts.size());
            for (const ttiom::placement::Tier t : s->tiers) {
                ++f.picks;
                f.offline += t == ttiom::placement::Tier::offline ? 1 : 0;
            }
            continue;
        }
        ticks.push_back(std::get<ttiom::placement::TickRecord>(*rec));
        CHECK(ticks.back().host);
        for (const ttiom::placement::Prefetch& q : ticks.back().decisions.prefetch) {
            f.first_own_prefetch = f.first_own_prefetch == 0 ? q.id : std::min(f.first_own_prefetch, q.id);
        }
        for (const ttiom::placement::Result& r : ticks.back().results) {
            if (r.id >= ttiom::placement::kFirstPrefetchId) {
                f.last_prefetch_result_tick = ticks.size();
                const std::uint64_t i = r.id - ttiom::placement::kFirstPrefetchId;
                if (i < fill_loads && fill_seen[i] == 0) {
                    fill_seen[i] = 1;
                    f.fill_done_tick = ++f.fill_results == fill_loads ? ticks.size() : f.fill_done_tick;
                }
            }
        }
    }
    CHECK_FALSE(reader.truncated());
    f.ticks = ticks.size();
    for (std::size_t t = f.last_prefetch_result_tick == 0 ? 0 : f.last_prefetch_result_tick - 1; t < ticks.size();
         ++t) {
        const ttiom::placement::Decisions& d = ticks[t].decisions;
        if (!d.admit.empty() || !d.host_evict.empty() || !d.prefetch.empty() || !d.promote.empty()) {
            ++f.moved_from_last_prefetch_result;
        }
    }
    for (std::size_t t = f.fill_done_tick; f.fill_done_tick > 0 && t < ticks.size(); ++t) {  // the ticks after it
        f.admit_after_fill += ticks[t].decisions.admit.empty() ? 0 : 1;
        f.evict_after_fill += ticks[t].decisions.host_evict.empty() ? 0 : 1;
    }
    return f;
}

// Each score row's argmax and top, in order.
std::vector<json> score_rows(const EngineRun& r, const std::string& id) {
    std::vector<json> v;
    for (const auto& j : r.of("score", false)) {
        if (j.value("id", "") == id) {
            v.push_back({j.at("argmax"), j.at("top")});
        }
    }
    return v;
}

}  // namespace

TEST_CASE("tier_caps") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> passage = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    REQUIRE(passage.size() >= 256);
    const std::vector<ttiom::TokenId> scored(passage.begin(), passage.begin() + 256);
    const std::vector<ttiom::TokenId> prompt(passage.begin(), passage.begin() + 24);  // a part of one 32-row step
    const auto requests = [&](const std::string& n) {
        return std::vector<json>{
            {{"type", "score"}, {"id", "s" + n}, {"tokens", scored}},
            {{"type", "generate"},
             {"id", "g" + n},
             {"tokens", prompt},
             {"max_tokens", 64},
             {"temperature", 0},
             {"ignore_eos", true}}};
    };
    const char* kept = std::getenv("TTIOM_TIER_TRACE_DIR");  // NOLINT(concurrency-mt-unsafe): before any thread
    constexpr auto kRun = std::chrono::seconds(420);         // three runs within the entry's 1350 s

    struct Cap {
        std::string name, mib;
        bool repeat;
        double min_offline;  // the least share of the picks Offline; 0: none Offline
    };
    const std::vector<Cap> caps{
        {"64g", "65536", true, 0.01}, {"128g", "131072", false, 0.005}, {"auto", "auto", false, 0.0}};
    std::vector<EngineRun> runs;
    for (const Cap& cap : caps) {
        CAPTURE(cap.name);
        const KeptRunDir dir("tier-caps-" + cap.name);
        const std::filesystem::path trace =
            (kept != nullptr && *kept != '\0' ? std::filesystem::path(kept) : dir.dir.path) /
            ("tier-caps-" + cap.name + ".trace");
        std::filesystem::create_directories(trace.parent_path());
        const std::vector<std::string> args{
            "--model-dir",
            model.string(),
            "--set",
            "reproducible=true",
            "--set",
            "sessions=2",
            "--set",
            "context_length=65536",
            "--set",
            "moe.host_fill=true",
            "--set",
            "host.form=iq2_xs",
            "--set",
            "memory.cap_mib=" + cap.mib,
            "--set",
            "placement.trace=" + trace.string(),
            "--set",
            "placement.profile.read_only=true"};
        std::vector<json> reqs = requests("1");
        if (cap.repeat) {
            const std::vector<json> again = requests("2");
            reqs.insert(reqs.end(), again.begin(), again.end());
        }
        EngineRun r = run_engine(args, reqs, dir.dir, kRun);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        CHECK(r.strict_problems.empty());
        REQUIRE(r.of("memory_ledger").size() == 1);
        const json ledger = r.of("memory_ledger")[0];
        const TraceFacts f = trace_facts(trace);
        const double share = f.picks > 0 ? static_cast<double>(f.offline) / static_cast<double>(f.picks) : 0.0;
        MESSAGE(
            "engine_tier_caps ",
            cap.name,
            ": cap ",
            ledger.at("cap").dump(),
            " B (",
            ledger.at("cap_source").get<std::string>(),
            "), ",
            r.seconds,
            " s, Offline ",
            f.offline,
            " of ",
            f.picks,
            " picks (",
            100.0 * share,
            " %), ",
            f.ticks,
            " ticks, the last Prefetch Result (the fill's) at tick ",
            f.last_prefetch_result_tick,
            ", trace ",
            std::filesystem::file_size(trace),
            " B");
        CHECK(f.last_prefetch_result_tick > 0);
        CHECK(f.moved_from_last_prefetch_result == 0);
        if (cap.min_offline > 0) {
            CHECK_MESSAGE(share >= cap.min_offline, "cap ", ledger.at("cap").dump());
        } else {
            CHECK_MESSAGE(f.offline == 0, "the auto cell's cap ", ledger.at("cap").dump(), " B");
        }
        for (const char* id : {"s1", "g1"}) {
            CHECK(r.final_of(id).is_object());
        }
        CHECK(score_rows(r, "s1").size() == scored.size() - 1);
        CHECK(token_ids(r, "g1").size() == 64);
        if (cap.repeat) {
            CHECK(score_rows(r, "s2") == score_rows(r, "s1"));
            CHECK(token_ids(r, "g2") == token_ids(r, "g1"));
        }
        runs.push_back(std::move(r));
    }
    for (std::size_t i = 1; i < runs.size(); ++i) {
        CAPTURE(caps[i].name);
        CHECK(score_rows(runs[i], "s1") == score_rows(runs[0], "s1"));
        CHECK(token_ids(runs[i], "g1") == token_ids(runs[0], "g1"));
    }
    check_unchanged_since(model, t0);
}

// POLICY-TIERED/PROPERTIES: tiered in the engine under a 64 GB cap, IQ2_XS, live (reproducible=false), on the shipped
// profile alone so the replay's profile is the same. tier_caps' score and generate pair is served twice: once during
// the Host Cache fill, then again after host_cache_loaded, so the trace has ticks after the tick at which every fill
// load has its Result (the first pair alone ends with the fill about half done). Its trace has admissions and Host
// evictions after that tick, and placement_sweep replays it in recorded mode with tiered's Decisions at every tick
// (property 4 on a real trace). With TTIOM_TIER_TRACE_DIR set the trace is kept there. Run: see engine_tiered_cap's
// registration (test/engine/CMakeLists.txt).
TEST_CASE("tiered_cap") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const std::vector<ttiom::TokenId> passage = passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR));
    REQUIRE(passage.size() >= 256);
    const std::vector<ttiom::TokenId> scored(passage.begin(), passage.begin() + 256);
    const std::vector<ttiom::TokenId> prompt(passage.begin(), passage.begin() + 24);
    const auto pair = [&](const std::string& n) {
        return json{{"type", "score"}, {"id", "s" + n}, {"tokens", scored}}.dump() + "\n" +
               json{
                   {"type", "generate"},
                   {"id", "g" + n},
                   {"tokens", prompt},
                   {"max_tokens", 64},
                   {"temperature", 0},
                   {"ignore_eos", true}}
                   .dump() +
               "\n";
    };
    const char* kept = std::getenv("TTIOM_TIER_TRACE_DIR");  // NOLINT(concurrency-mt-unsafe): before any thread
    const KeptRunDir dir("tiered-cap");
    const std::filesystem::path trace =
        (kept != nullptr && *kept != '\0' ? std::filesystem::path(kept) : dir.dir.path) / "tiered-cap-64g.trace";
    std::filesystem::create_directories(trace.parent_path());
    const std::vector<std::string> args{"--model-dir", model.string(),
                                        "--set",       "reproducible=false",
                                        "--set",       "placement.policy=tiered",
                                        "--set",       "sessions=2",
                                        "--set",       "context_length=65536",
                                        "--set",       "moe.host_fill=true",
                                        "--set",       "host.form=iq2_xs",
                                        "--set",       "memory.cap_mib=65536",
                                        "--set",       "placement.trace=" + trace.string(),
                                        "--set",       "placement.profile.shipped_only=true",
                                        "--set",       "placement.profile.read_only=true"};
    bool served = false;
    const auto serve_twice = [&](Subprocess& p) {
        const auto deadline = Subprocess::Clock::now() + std::chrono::seconds(780);
        CHECK(p.write(pair("1")));
        served = wait_final(p, "s1", deadline) && wait_final(p, "g1", deadline);
        // The second pair's ticks come after the fill's end: its first delivers the fill's last Results.
        served = served && wait_err_event(p, "host_cache_loaded", deadline);
        served = served && p.write(pair("2"));
        served = served && wait_final(p, "s2", deadline) && wait_final(p, "g2", deadline);
    };
    const EngineRun r = run_engine(args, {}, dir.dir, std::chrono::seconds(780), {.before_requests = serve_twice});
    CHECK(served);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    CHECK(r.strict_problems.empty());
    for (const char* id : {"s1", "g1", "s2", "g2"}) {
        CHECK(r.final_of(id).is_object());
    }
    CHECK(token_ids(r, "g1").size() == 64);
    CHECK(token_ids(r, "g2").size() == 64);
    REQUIRE(r.of("host_cache_loaded").size() == 1);
    const json loaded = r.of("host_cache_loaded")[0];
    const std::uint64_t fill_loads =
        loaded.at("experts").get<std::uint64_t>() + loaded.at("failed").get<std::uint64_t>();
    CHECK(fill_loads > 0);
    REQUIRE(r.of("memory_ledger").size() == 1);
    REQUIRE(r.of("ready").size() == 1);
    const json ledger = r.of("memory_ledger")[0];
    const json& host = ledger.at("host_cache");
    REQUIRE(!host.at("classes").empty());
    const TraceFacts f = trace_facts(trace, fill_loads);
    MESSAGE(
        "engine_tiered_cap: ",
        r.seconds,
        " s, fill ",
        loaded.dump(),
        ", Offline ",
        f.offline,
        " of ",
        f.picks,
        " picks, ",
        f.ticks,
        " ticks, ",
        f.fill_results,
        " of ",
        fill_loads,
        " fill Results, all in by tick ",
        f.fill_done_tick,
        ", after it ",
        f.admit_after_fill,
        " ticks with admit and ",
        f.evict_after_fill,
        " with host_evict; trace ",
        std::filesystem::file_size(trace),
        " B");
    // The fill's ids end where tiered's own Prefetches begin (tiered_policy.cpp numbers them after host_loads).
    CHECK((f.first_own_prefetch == 0 || f.first_own_prefetch == ttiom::placement::kFirstPrefetchId + fill_loads));
    REQUIRE(f.fill_done_tick > 0);  // every fill load has its Result in the trace
    CHECK(f.fill_done_tick < f.ticks);
    CHECK(f.admit_after_fill >= 1);
    CHECK(f.evict_after_fill >= 1);
    // Property 4 on the engine's trace: the documented validation path (docs/PERF.md § Placement sweep).
    ttiom::test::Subprocess sweep(
        {TTIOM_PLACEMENT_SWEEP,
         "--trace",
         trace.string(),
         "--slots",
         std::to_string(r.of("ready")[0].at("cache_slots").get<std::uint64_t>()),
         "--mode",
         "recorded",
         "--set",
         "placement.policy=tiered",
         "--set",
         "host.bytes=" + std::to_string(host.at("bytes").get<std::uint64_t>()),
         "--set",
         "host.reserve_floor=" + std::to_string(host.at("classes")[0].at("reserve_floor").get<std::uint32_t>()),
         "--model-dir",
         model.string()});
    sweep.close_stdin();
    const ttiom::test::Subprocess::Finished done =
        sweep.finish(ttiom::test::Subprocess::Clock::now() + std::chrono::seconds(300));
    std::string err;
    for (const auto& line : done.err) {
        err += line.text + "\n";
    }
    REQUIRE_MESSAGE(done.exit_code == 0, err);
    REQUIRE(done.out.size() == 2);  // the header, the "all" row
    const auto split = [](const std::string& line) {
        std::vector<std::string> v;
        std::size_t a = 0;
        for (std::size_t b = line.find('\t'); b != std::string::npos; a = b + 1, b = line.find('\t', a)) {
            v.push_back(line.substr(a, b - a));
        }
        v.push_back(line.substr(a));
        return v;
    };
    const std::vector<std::string> head = split(done.out[0].text), row = split(done.out[1].text);
    REQUIRE(head.size() == row.size());
    const auto column = [&](const std::string& name) {
        const auto it = std::find(head.begin(), head.end(), name);
        REQUIRE_MESSAGE(it != head.end(), name);
        return row[static_cast<std::size_t>(it - head.begin())];
    };
    MESSAGE("placement_sweep recorded: ", done.out[1].text);
    CHECK(column("diverged_tick") == "0");
    CHECK(std::stod(column("admissions_per_token")) > 0);
    check_unchanged_since(model, t0);
}

// PREFILL-STREAM: one 2,048-token prompt (one chunk step at the default prefill.chunk_tokens) and 64 greedy tokens in
// Reproducible Mode with the MXFP4 Host Form at a 64 GB cap, the fill waited for, once on the Model Directory alone
// and once with the Replicas of $TTIOM_REPLICA_DIRS (a failure without them): the same ids; the chunk step's demand
// bytes within 1.02 × the distinct Offline bytes it streamed; the Host Cache's resident set (the debug
// host_residents diag at each step's begin) the same at the first decode step as at the chunk step.
// Run: see engine_prefill_stream's registration (test/engine/CMakeLists.txt).
TEST_CASE("prefill_stream") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    std::vector<ttiom::TokenId> prompt =
        cancel_prompt(passage_ids(model_tokenizer(model), passage_text(TTIOM_SOURCE_DIR)));
    REQUIRE(prompt.size() >= 2048);
    prompt.resize(2048);
    const char* replicas = std::getenv("TTIOM_REPLICA_DIRS");  // NOLINT(concurrency-mt-unsafe): before any thread
    std::vector<std::pair<std::string, std::string>> cells{{"one drive", "[]"}};
    if (replicas != nullptr && *replicas != '\0') {
        cells.emplace_back("replicas", replicas);
    } else {
        // The criterion compares the two runs' ids: without the Replicas the case runs the one-drive cell and fails.
        FAIL_CHECK(
            "engine_prefill_stream: TTIOM_REPLICA_DIRS is unset (source .cswd/machine.env): no three-Replica run");
    }
    constexpr auto kRun = std::chrono::seconds(600);  // two runs within the entry's 1350 s
    std::vector<std::vector<std::int32_t>> ids;
    for (const auto& [name, dirs] : cells) {
        CAPTURE(name);
        const KeptRunDir dir("prefill-stream");
        const std::vector<std::string> args{"--model-dir", model.string(),
                                            "--set",       "reproducible=true",
                                            "--set",       "sessions=1",
                                            "--set",       "context_length=4096",
                                            "--set",       "host.form=mxfp4",
                                            "--set",       "moe.host_fill=true",
                                            "--set",       "memory.cap_mib=65536",
                                            "--set",       "log.level=debug",
                                            "--set",       "reader.replica_dirs=" + dirs,
                                            "--set",       "placement.profile.read_only=true"};
        const json request{
            {"type", "generate"},
            {"id", "p"},
            {"tokens", prompt},
            {"max_tokens", 64},
            {"temperature", 0},
            {"ignore_eos", true}};
        const EngineRun r = run_engine(args, {request}, dir.dir, kRun);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        const json f = r.final_of("p");
        REQUIRE(f.is_object());
        const json& pre = f.at("timings").at("breakdown").at("prefill");
        const auto demand = pre.at("ssd_demand_bytes").get<double>();
        const auto offline = pre.at("stream_offline_bytes").get<double>();
        std::vector<json> residents;
        for (const auto& j : r.of("diag")) {
            if (j.contains("host_residents")) {
                residents.push_back(j.at("host_residents"));
            }
        }
        MESSAGE(
            "engine_prefill_stream ",
            name,
            ": ",
            r.seconds,
            " s; prefill ",
            pre.dump(),
            "; residents at the chunk step ",
            residents.empty() ? "?" : residents.front().dump());
        CHECK(pre.at("steps") == 1);
        CHECK(offline > 0);
        CHECK(demand <= 1.02 * offline);
        REQUIRE(residents.size() >= 2);  // the chunk step's begin, then the first decode step's
        CHECK(residents[0].at("count").get<std::uint64_t>() > 0);
        CHECK(residents[1] == residents[0]);
        ids.push_back(token_ids(r, "p"));
        CHECK(ids.back().size() == 64);
    }
    for (std::size_t i = 1; i < ids.size(); ++i) {
        CHECK(ids[i] == ids[0]);
    }
    check_unchanged_since(model, t0);
}

// LAYER-SKIP: the key → engine → DeviceBackend path. The speed prompt (8,192 ids, 4 chunks of 2,048) and 64 greedy
// tokens in Reproducible Mode with the MXFP4 Host Form at a 64 GB cap over the three Replicas, the fill waited for,
// without Prefill Sweeps (prefill.sweep_tokens 2,048) once with prefill.layer_skip off and once on: the same ids; with
// the key, the prompt's demand bytes within 1.02 × the distinct Offline bytes it streamed, which are fewer than without
// it; prefill_skipped_rows 4,096 on, 0 off. Then on with sweep_tokens "auto", which this cell resolves to a sweep
// (16,384 at this context_length): the prompt is one Prefill Sweep, which never skips (0 rows), and the same ids.
// Run: see engine_layer_skip_stream's registration (test/engine/CMakeLists.txt).
TEST_CASE("layer_skip_stream") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const nlohmann::json speed = nlohmann::json::parse(
        std::ifstream(std::filesystem::path(TTIOM_SOURCE_DIR) / "python/src/ttiom/eval/data/speed-prompt.ids.json"));
    const std::vector<std::int32_t> prompt = speed.at("ids").get<std::vector<std::int32_t>>();
    REQUIRE(prompt.size() == 8192);
    const char* replicas = std::getenv("TTIOM_REPLICA_DIRS");  // NOLINT(concurrency-mt-unsafe): before any thread
    REQUIRE_MESSAGE(
        (replicas != nullptr && *replicas != '\0'),
        "engine_layer_skip_stream: TTIOM_REPLICA_DIRS is unset (source .cswd/machine.env)");
    constexpr auto kRun = std::chrono::seconds(600);
    std::vector<std::vector<std::int32_t>> ids;
    std::vector<double> offline_bytes;
    struct Arm {
        bool on;
        const char* sweep_tokens;
    };
    for (const Arm arm : {Arm{false, "2048"}, Arm{true, "2048"}, Arm{true, "auto"}}) {
        const bool on = arm.on, sweep = std::string_view(arm.sweep_tokens) == "auto";
        CAPTURE(on);
        CAPTURE(sweep);
        const KeptRunDir dir("layer-skip-stream");
        const std::vector<std::string> args{"--model-dir", model.string(),
                                            "--set",       "reproducible=true",
                                            "--set",       "sessions=1",
                                            "--set",       "context_length=16384",
                                            "--set",       "host.form=mxfp4",
                                            "--set",       "moe.host_fill=true",
                                            "--set",       "memory.cap_mib=65536",
                                            "--set",       "log.level=debug",
                                            "--set",       std::string("reader.replica_dirs=") + replicas,
                                            "--set",       std::string("prefill.layer_skip=") + (on ? "true" : "false"),
                                            "--set",       std::string("prefill.sweep_tokens=") + arm.sweep_tokens,
                                            "--set",       "placement.profile.read_only=true"};
        const json request{
            {"type", "generate"},
            {"id", "p"},
            {"tokens", prompt},
            {"max_tokens", 64},
            {"temperature", 0},
            {"ignore_eos", true}};
        const EngineRun r = run_engine(args, {request}, dir.dir, kRun);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        const json f = r.final_of("p");
        REQUIRE(f.is_object());
        const json& pre = f.at("timings").at("breakdown").at("prefill");
        const auto demand = pre.at("ssd_demand_bytes").get<double>();
        const auto offline = pre.at("stream_offline_bytes").get<double>();
        std::optional<std::int64_t> skipped;
        for (const auto& j : r.of("diag")) {
            if (j.value("id", "") == "p" && j.contains("prefill_skipped_rows")) {
                skipped = j.at("prefill_skipped_rows").get<std::int64_t>();
            }
        }
        const std::vector<json> ledger = r.of("memory_ledger");
        REQUIRE(ledger.size() == 1);
        CHECK(ledger[0].at("sweep_tokens") == (sweep ? 16384 : 2048));
        MESSAGE(
            "engine_layer_skip_stream ",
            std::string(on ? "on" : "off") + (sweep ? " (sweep)" : ""),
            ": ",
            r.seconds,
            " s; prefill_ms ",
            f.at("timings").at("prefill_ms").dump(),
            "; prefill ",
            pre.dump());
        REQUIRE(skipped.has_value());
        CHECK(*skipped == (on && !sweep ? 4096 : 0));
        CHECK(offline > 0);
        if (on) {
            CHECK(demand <= 1.02 * offline);
        }
        offline_bytes.push_back(offline);
        ids.push_back(token_ids(r, "p"));
        CHECK(ids.back().size() == 64);
    }
    REQUIRE(ids.size() == 3);
    CHECK(ids[1] == ids[0]);
    CHECK(ids[2] == ids[0]);
    CHECK(offline_bytes[1] < offline_bytes[0]);
    check_unchanged_since(model, t0);
}
