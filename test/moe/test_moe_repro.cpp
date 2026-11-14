// SPDX-License-Identifier: Apache-2.0

// moe_repro (002-ENGINE/MOE/REPRO, the Epic's acceptance item 5): in Reproducible Mode, MoeStep's routed outputs at
// the dense-fast layers (`fast`) and the full model's logits and 32 greedy tokens after s2 (`full`) are bitwise the
// same across two processes and across HOSTEXP pool sizes, under the "auto" budget and under budget 0.
//
// `fast` and `full` without TTIOM_MOE_REPRO_DIGEST are the parent: no device, the binary re-run twice as the child
// with the variable set, then the two digests compared. The child runs its case's configurations (budget, pool) and
// writes one digest line per record. `compare` checks the comparison on hand-written digests.

#include <doctest/doctest.h>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "drivers.hpp"
#include "golden.hpp"
#include "moe_stack.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"

extern char** environ;  // NOLINT: POSIX

namespace moe = ttiom::test::moe;
namespace testing = ttiom::dense::testing;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;
using ttiom::test::dense::PerLayer;
using ttiom::test::dense::Probe;
using ttiom::test::dense::ProbeKey;
using ttiom::test::dense::RefEngramHook;
using ttiom::test::dense::RefMoeHook;
using ttiom::test::dense::Schedule;

namespace {

// ---- Digests

struct Record {
    std::string budget;  // "auto" or "0"
    int pool = 0;
    std::string key{};
    std::int64_t rows = 0;
    std::uint64_t hash = 0;
    std::string extra{};  // after the hash, for reading a failure (full's token ids); not compared
    bool operator==(const Record&) const = default;
};
using Digest = std::vector<Record>;

std::uint64_t fnv1a64(std::span<const std::byte> bytes) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const std::byte b : bytes) {
        h ^= static_cast<std::uint64_t>(b);
        h *= 0x100000001b3ULL;
    }
    return h;
}

std::string hex(std::uint64_t h) {
    std::ostringstream s;
    s << std::hex << h;
    return s.str();
}

std::string to_line(const Record& r) {
    std::string line =
        r.budget + " " + std::to_string(r.pool) + " " + r.key + " " + std::to_string(r.rows) + " " + hex(r.hash);
    if (!r.extra.empty()) {
        line += " " + r.extra;
    }
    return line;
}

void write_digest(const std::string& path, const Digest& d) {
    std::ofstream out(path);
    for (const Record& r : d) {
        out << to_line(r) << "\n";
    }
    if (!out.flush()) {
        throw std::runtime_error("moe_repro: cannot write " + path);
    }
}

Digest parse_digest(std::istream& in) {
    Digest d;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) {
            continue;
        }
        std::istringstream s(line);
        Record r;
        std::string hash;
        if (!(s >> r.budget >> r.pool >> r.key >> r.rows >> hash)) {
            throw std::runtime_error("moe_repro: bad digest line: " + line);
        }
        r.hash = std::stoull(hash, nullptr, 16);
        std::getline(s >> std::ws, r.extra);
        d.push_back(std::move(r));
    }
    return d;
}

Digest read_digest(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("moe_repro: cannot read " + path);
    }
    return parse_digest(in);
}

// One process's records of one budget, by pool in the order they appear.
using Groups = std::vector<std::pair<int, std::vector<Record>>>;

Groups groups(const Digest& d, const std::string& budget) {
    Groups g;
    for (const Record& r : d) {
        if (r.budget != budget) {
            continue;
        }
        if (g.empty() || g.back().first != r.pool) {
            g.emplace_back(r.pool, std::vector<Record>{});
        }
        g.back().second.push_back(r);
    }
    return g;
}

std::string pools(const Groups& g) {
    std::string s = "[";
    for (const auto& [pool, records] : g) {
        s += (s.size() > 1 ? " " : "") + std::to_string(pool);
    }
    return s + "]";
}

// "" when, per budget, both processes ran the same pools and every (process, pool) record list equals process 0's
// first pool's, in order; else the first difference: budget, key, the two (process, pool) pairs and both hashes.
std::string first_difference(const std::array<Digest, 2>& d) {
    std::vector<std::string> budgets;
    for (const Digest& digest : d) {
        for (const Record& r : digest) {
            if (std::find(budgets.begin(), budgets.end(), r.budget) == budgets.end()) {
                budgets.push_back(r.budget);
            }
        }
    }
    for (const std::string& budget : budgets) {
        const std::array<Groups, 2> g{groups(d[0], budget), groups(d[1], budget)};
        std::vector<int> p0, p1;
        for (const auto& [pool, records] : g[0]) {
            p0.push_back(pool);
        }
        for (const auto& [pool, records] : g[1]) {
            p1.push_back(pool);
        }
        if (p0.empty() || p0 != p1) {
            return "budget " + budget + ": process 0 ran pools " + pools(g[0]) + ", process 1 pools " + pools(g[1]);
        }
        const std::vector<Record>& want = g[0].front().second;
        const std::string ref = "process 0 pool " + std::to_string(g[0].front().first);
        for (std::size_t p = 0; p < 2; ++p) {
            for (const auto& [pool, got] : g[p]) {
                const std::string at = "process " + std::to_string(p) + " pool " + std::to_string(pool);
                for (std::size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
                    if (i >= got.size()) {
                        std::string m = "budget ";
                        m += budget;
                        m += ", ";
                        m += want[i].key;
                        m += ": missing in ";
                        m += at;
                        m += " (";
                        m += ref;
                        m += " hash ";
                        m += hex(want[i].hash);
                        m += ")";
                        return m;
                    }
                    if (i >= want.size()) {
                        std::string m = "budget ";
                        m += budget;
                        m += ", ";
                        m += got[i].key;
                        m += ": extra in ";
                        m += at;
                        m += ", not in ";
                        m += ref;
                        return m;
                    }
                    const Record& a = got[i];
                    const Record& b = want[i];
                    if (a.key != b.key || a.rows != b.rows || a.hash != b.hash) {
                        std::string m = "budget ";
                        m += budget;
                        m += ", ";
                        m += b.key;
                        m += ": ";
                        m += at;
                        m += " has ";
                        m += a.key;
                        m += " rows ";
                        m += std::to_string(a.rows);
                        m += " hash ";
                        m += hex(a.hash);
                        m += ", ";
                        m += ref;
                        m += " rows ";
                        m += std::to_string(b.rows);
                        m += " hash ";
                        m += hex(b.hash);
                        return m;
                    }
                }
            }
        }
    }
    return {};
}

// ---- Configurations

using Clock = std::chrono::steady_clock;
constexpr int kChunk = 256;  // s2's 200-row prompt is one chunk
constexpr int kContext = 1'024;
constexpr int kGenerate = 32;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? v : "";
}

struct Config {
    std::string budget;  // "auto" or "0"
    int pool;
};

// The case's (budget, pool)s, narrowed by TTIOM_MOE_REPRO_CONFIGS: a comma list of <budget> or <budget>:<pool>.
std::vector<Config> configs(const std::vector<int>& pool_sizes) {
    std::vector<Config> all;
    for (const char* budget : {"auto", "0"}) {
        for (const int pool : pool_sizes) {
            all.push_back({budget, pool});
        }
    }
    const std::string filter = env("TTIOM_MOE_REPRO_CONFIGS");
    if (filter.empty()) {
        return all;
    }
    std::vector<std::string> items;
    std::stringstream s(filter);
    for (std::string item; std::getline(s, item, ',');) {
        items.push_back(item);
    }
    std::vector<Config> out;
    for (const Config& c : all) {
        for (const std::string& item : items) {
            if (item == c.budget || item == c.budget + ":" + std::to_string(c.pool)) {
                out.push_back(c);
                break;
            }
        }
    }
    if (out.empty()) {
        throw std::invalid_argument("moe_repro: TTIOM_MOE_REPRO_CONFIGS selects nothing: " + filter);
    }
    return out;
}

std::unique_ptr<moe::MoeStepKit> make_kit(const Config& c) {
    ttiom::ExpertCacheConfig cache;
    if (c.budget == "0") {
        cache.budget_mib = 0;
    }
    try {
        return moe::make_moe_step(
            moe::model_dir(), {.moe = {.reproducible = true}, .cache = cache, .pool_size = c.pool});
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

struct Load {
    ttiom::InitialLoadReport report{};
    double wall_s = 0;  // load_initial_experts(true) to its return
};

// The blocking initial load; every load must succeed.
Load load(ttiom::MoeStep& step) {
    Load l;
    const auto t0 = Clock::now();
    step.load_initial_experts(true, [&](const ttiom::InitialLoadReport& r) { l.report = r; });
    l.wall_s = seconds_since(t0);
    REQUIRE(l.report.failed == 0);
    return l;
}

std::string load1() {
    std::ifstream in("/proc/loadavg");
    std::string first;
    in >> first;
    return first.empty() ? "?" : first;
}

// spec § Sanity: "auto" runs both paths, budget 0 none Hot.
void check_counters(const Config& c, const ttiom::MoeCounters& before, const ttiom::MoeCounters& after) {
    const std::uint64_t routed = after.routed_picks - before.routed_picks;
    const std::uint64_t hot = after.hot_picks - before.hot_picks;
    CAPTURE(c.budget);
    CAPTURE(c.pool);
    if (c.budget == "auto") {
        CHECK(hot > 0);
        CHECK(hot < routed);
    } else {
        CHECK(hot == 0);
    }
}

void print_config(
    const char* name,
    const Config& c,
    double open_s,
    const Load& l,
    double run_s,
    const ttiom::MoeCounters& before,
    const ttiom::MoeCounters& after) {
    std::cout << "moe_repro: " << name << " " << c.budget << ":" << c.pool << ": open " << std::fixed
              << std::setprecision(1) << open_s << " s, initial load " << l.wall_s << " s (report "
              << l.report.ms / 1000 << " s, " << l.report.experts << " experts), run " << run_s << " s, load1 "
              << load1() << ", routed picks " << after.routed_picks - before.routed_picks << ", hot picks "
              << after.hot_picks - before.hot_picks << std::defaultfloat << '\n'
              << std::flush;
}

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

const ttiom::test::dense::Run& fast_run() {
    for (const auto& run : ttiom::test::dense::dense_fast().runs) {
        if (run.set == "s2") {
            return run;
        }
    }
    throw std::logic_error("moe_repro: dense-fast has no s2 run");
}

template <typename T>
std::uint64_t hash_of(std::span<const T> values) {
    return fnv1a64(std::as_bytes(values));
}

// ---- fast

// The stack holds one hook for its life; this one forwards to the LayerForwardHook of the layer under test.
// prepare goes to the first (ref, then the MoeStep: its cache stays the last device allocation).
class Retarget final : public ttiom::dense::MoeHook {
public:
    explicit Retarget(std::vector<std::unique_ptr<moe::LayerForwardHook>>& hooks) : hooks_(hooks) {}
    void select(std::size_t i) { current_ = i; }
    void prepare(const ttiom::dense::Context& c) override { hooks_.front()->prepare(c); }
    void begin(const ttiom::dense::Step& s) override { hooks_.at(current_)->begin(s); }
    void end(const ttiom::dense::Step& s) override { hooks_.at(current_)->end(s); }
    void route(const ttiom::dense::MoeInput& in) override { hooks_.at(current_)->route(in); }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { hooks_.at(current_)->hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override { hooks_.at(current_)->cold(in); }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        hooks_.at(current_)->combine(in, out);
    }

private:
    std::vector<std::unique_ptr<moe::LayerForwardHook>>& hooks_;
    std::size_t current_ = 0;
};

// One stack with weights at the fast layers per configuration; per layer L and per s2 schedule, PerLayer with the
// MoeStep at L: one record per step of the routed.out probe at L.
void run_fast(const Config& c, Digest& digest) {
    const std::vector<int>& layers = fast_run().layers;
    // Locals in this order, so the stack goes first and the kit last.
    auto kit = make_kit(c);
    ttiom::MoeStep& step = kit->step();
    RefMoeHook ref;
    RefEngramHook engram;
    std::vector<std::unique_ptr<moe::LayerForwardHook>> forward;
    forward.reserve(layers.size());
    for (const int layer : layers) {
        forward.push_back(std::make_unique<moe::LayerForwardHook>(step, ref, layer));
    }
    Retarget hook(forward);
    const auto t0 = Clock::now();
    auto stack = testing::open(
        device(),
        moe::model_dir(),
        ttiom::dense::Config{.context_length = kContext, .chunk_tokens = kChunk},
        hook,
        &engram,
        testing::OpenOptions{.weight_layers = layers, .top_weights = true});
    const double open_s = seconds_since(t0);
    const Load report = load(step);

    const auto t1 = Clock::now();
    const ttiom::MoeCounters before = step.counters();
    for (std::size_t li = 0; li < layers.size(); ++li) {
        const int layer = layers[li];
        hook.select(li);
        const std::vector<ProbeKey> keys{{layer, "routed.out"}};
        const std::vector<Schedule>& schedules = fast_run().schedules;
        for (std::size_t si = 0; si < schedules.size(); ++si) {
            PerLayer driver(*stack, ref, engram, s2(), layer);
            driver.run(schedules[si], keys, [&](const ProbeKey&, const Probe& p) {
                REQUIRE(!p.positions.empty());
                const std::span<const float> values(p.values.data);
                digest.push_back(
                    {.budget = c.budget,
                     .pool = c.pool,
                     .key = "L" + std::to_string(layer) + "/" + std::to_string(si) + "/" +
                            std::to_string(p.positions.front()),
                     .rows = static_cast<std::int64_t>(p.positions.size()),
                     .hash = hash_of(values)});
            });
        }
    }
    const double run_s = seconds_since(t1);
    const ttiom::MoeCounters after = step.counters();
    print_config("fast", c, open_s, report, run_s, before, after);
    check_counters(c, before, after);
}

// ---- full

// All 40 layers chained, no Engram: s2's prompt, then 32 greedy tokens with their logits.
void run_full(const Config& c, Digest& digest) {
    const auto t0 = Clock::now();
    moe::MoeStack stack(
        device(),
        moe::model_dir(),
        make_kit(c),
        {.config = {.context_length = kContext, .chunk_tokens = kChunk}, .initial_load = moe::InitialLoad::None});
    const double open_s = seconds_since(t0);
    const Load report = load(stack.moe());

    const auto t1 = Clock::now();
    const ttiom::MoeCounters before = stack.moe().counters();
    const std::span<const std::int32_t> prompt =
        std::span(s2().tokens()).first(static_cast<std::size_t>(s2().n_tokens()));
    const moe::Generated g = stack.generate_greedy(prompt, kGenerate, true);
    const double run_s = seconds_since(t1);
    const ttiom::MoeCounters after = stack.moe().counters();
    REQUIRE(g.tokens.size() == kGenerate);
    REQUIRE(!g.logits.empty());
    REQUIRE(g.logits.size() % kGenerate == 0);
    const std::size_t vocab = g.logits.size() / kGenerate;
    for (std::size_t i = 0; i < kGenerate; ++i) {
        digest.push_back(
            {.budget = c.budget,
             .pool = c.pool,
             .key = "logits/" + std::to_string(i),
             .rows = 1,
             .hash = hash_of(std::span(g.logits).subspan(i * vocab, vocab))});
    }
    std::string ids;
    for (const std::int32_t t : g.tokens) {
        ids += (ids.empty() ? "" : " ") + std::to_string(t);
    }
    digest.push_back(
        {.budget = c.budget,
         .pool = c.pool,
         .key = "tokens",
         .rows = kGenerate,
         .hash = hash_of(std::span<const std::int32_t>(g.tokens)),
         .extra = ids});
    print_config("full", c, open_s, report, run_s, before, after);
    check_counters(c, before, after);
}

// ---- Two processes

// Runs this binary as the child of `name` with TTIOM_MOE_REPRO_DIGEST=digest; its exit status. Without the times
// and writes files: the parent's case line counts the reaped child's bytes already.
int run_child(const std::string& name, const std::string& digest) {
    std::vector<std::string> vars;
    for (char** e = environ; *e != nullptr; ++e) {
        const std::string v(*e);
        if (v.starts_with("TTIOM_TEST_TIMES=") || v.starts_with("TTIOM_TEST_WRITES=") ||
            v.starts_with("TTIOM_MOE_REPRO_DIGEST=")) {
            continue;
        }
        vars.push_back(v);
    }
    vars.push_back("TTIOM_MOE_REPRO_DIGEST=" + digest);
    std::vector<char*> envp;
    envp.reserve(vars.size() + 1);
    for (std::string& v : vars) {
        envp.push_back(v.data());
    }
    envp.push_back(nullptr);
    std::string exe = "/proc/self/exe";
    std::string arg0 = "test_moe_repro";
    std::string arg1 = "--test-case=" + name;
    std::array<char*, 3> argv{arg0.data(), arg1.data(), nullptr};
    std::cout.flush();
    pid_t pid = 0;
    const int err = posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), envp.data());
    if (err != 0) {
        throw std::runtime_error(std::string("moe_repro: posix_spawn: ") + std::strerror(err));
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error(std::string("moe_repro: waitpid: ") + std::strerror(errno));
        }
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

// The parent (no device): the child twice, then the two digests compared. The child: its case's configurations.
// The wanted pools are clamped to the affinity's CPUs besides 0 and 1 (the same in parent and child).
void run_case(const char* name, const std::vector<int>& wanted, void (*run)(const Config&, Digest&)) {
    std::vector<std::string> notes;
    const std::vector<int> pools = moe::clamp_pools(wanted, moe::pool_cpus_available(), &notes);
    const std::string digest_path = env("TTIOM_MOE_REPRO_DIGEST");
    if (!digest_path.empty()) {
        Digest digest;
        for (const Config& c : configs(pools)) {
            run(c, digest);
        }
        write_digest(digest_path, digest);
        return;
    }
    (void)moe::model_dir();  // the exit 77 before anything
    for (const std::string& note : notes) {
        std::cout << "moe_repro: " << note << '\n';
    }
    if (pools.empty()) {
        std::cerr << "skipped: no pool fits the affinity\n";
        std::exit(77);
    }
    (void)configs(pools);  // a bad filter before the children
    const std::filesystem::path tmp = env("TMPDIR").empty() ? "/tmp" : env("TMPDIR");
    std::array<std::string, 2> paths;
    std::array<Digest, 2> digests;
    for (std::size_t i = 0; i < 2; ++i) {
        paths[i] = (tmp / ("moe_repro_" + std::string(name) + "_" + std::to_string(getpid()) + "_" + std::to_string(i) +
                           ".txt"))
                       .string();
        std::cout << "moe_repro: " << name << " process " << i << '\n';
        const int status = run_child(name, paths[i]);
        if (status == 77) {
            std::exit(77);
        }
        CAPTURE(i);
        REQUIRE(status == 0);
        digests[i] = read_digest(paths[i]);
    }
    const std::string diff = first_difference(digests);
    CHECK_MESSAGE(diff.empty(), diff);
    if (diff.empty()) {
        for (const std::string& p : paths) {
            std::filesystem::remove(p);
        }
    }
}

}  // namespace

TEST_CASE("compare") {
    auto rec = [](std::string budget, int pool, std::string key, std::uint64_t hash) {
        return Record{.budget = std::move(budget), .pool = pool, .key = std::move(key), .rows = 1, .hash = hash};
    };
    // Two budgets, pools 1 and 8, two keys each: within a budget every (process, pool) list is the same.
    Digest one;
    for (const char* budget : {"auto", "0"}) {
        const std::uint64_t base = std::string(budget) == "auto" ? 100 : 200;  // budgets differ from each other
        for (const int pool : {1, 8}) {
            one.push_back(rec(budget, pool, "L0/0/0", base + 1));
            one.push_back(rec(budget, pool, "L0/1/0", base + 2));
        }
    }

    SUBCASE("a digest round-trips through its text") {
        Digest withextra = one;
        withextra.back().extra = "1 2 3";
        std::stringstream s;
        for (const Record& r : withextra) {
            s << to_line(r) << "\n";
        }
        CHECK(parse_digest(s) == withextra);
    }

    SUBCASE("equal digests: no difference, budgets compared only within themselves") {
        CHECK(first_difference({one, one}) == "");
    }

    SUBCASE("one record differs: its key, budget, process and pool named, with both hashes") {
        Digest two = one;
        two[6].hash = 0xabc;  // budget 0, pool 8, L0/0/0
        const std::string msg = first_difference({one, two});
        CAPTURE(msg);
        CHECK(msg.find("budget 0") != std::string::npos);
        CHECK(msg.find("L0/0/0") != std::string::npos);
        CHECK(msg.find("process 1 pool 8") != std::string::npos);
        CHECK(msg.find("process 0 pool 1") != std::string::npos);
        CHECK(msg.find("abc") != std::string::npos);
        CHECK(msg.find(hex(201)) != std::string::npos);
    }

    SUBCASE("a pool differs within one process") {
        Digest two = one;
        two[3].hash = 0xdef;  // auto, pool 8, L0/1/0
        const std::string msg = first_difference({two, one});
        CAPTURE(msg);
        CHECK(msg.find("budget auto") != std::string::npos);
        CHECK(msg.find("L0/1/0") != std::string::npos);
        CHECK(msg.find("process 0 pool 8") != std::string::npos);
    }

    SUBCASE("a record missing at the end, or an extra one") {
        Digest two = one;
        two.pop_back();  // budget 0, pool 8, L0/1/0
        std::string msg = first_difference({one, two});
        CAPTURE(msg);
        CHECK(msg.find("L0/1/0") != std::string::npos);
        CHECK(msg.find("process 1 pool 8") != std::string::npos);
        CHECK(msg.find("missing") != std::string::npos);
        Digest three = one;
        three.push_back(rec("0", 8, "L0/2/0", 203));
        msg = first_difference({one, three});
        CHECK(msg.find("L0/2/0") != std::string::npos);
        CHECK(msg.find("extra in process 1 pool 8") != std::string::npos);
    }

    SUBCASE("a configuration missing from one process") {
        Digest two;
        for (const Record& r : one) {
            if (r.budget != "0") {
                two.push_back(r);
            }
        }
        const std::string msg = first_difference({one, two});
        CAPTURE(msg);
        CHECK(msg.find("budget 0") != std::string::npos);
        CHECK(msg.find("process 1") != std::string::npos);
    }
}

TEST_CASE("pools") {
    std::vector<std::string> notes;
    CHECK(moe::clamp_pools({1, 8, 16}, 30, &notes) == std::vector<int>{1, 8, 16});
    CHECK(notes.empty());
    CHECK(moe::clamp_pools({1, 8, 16}, 14, &notes) == std::vector<int>{1, 8, 14});
    CHECK(notes == std::vector<std::string>{"pool 16 clamped to 14: the affinity has 14 CPUs besides 0 and 1"});
    notes.clear();
    CHECK(moe::clamp_pools({1, 8, 16}, 6, &notes) == std::vector<int>{1, 6});
    CHECK(
        notes == std::vector<std::string>{
                     "pool 8 clamped to 6: the affinity has 6 CPUs besides 0 and 1",
                     "pool 16 skipped: the affinity has 6 CPUs besides 0 and 1"});
    notes.clear();
    CHECK(moe::clamp_pools({8, 16}, 0, &notes).empty());
    CHECK(notes.size() == 2);
    CHECK(moe::clamp_pools({24}, 30, nullptr) == std::vector<int>{24});
}

TEST_CASE("fast") { run_case("fast", {1, 8, 16}, run_fast); }

TEST_CASE("full") { run_case("full", {8, 16}, run_full); }
