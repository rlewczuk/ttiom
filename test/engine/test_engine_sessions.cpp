// SPDX-License-Identifier: Apache-2.0

// Concurrent requests (002-ENGINE/BATCH/SCHEDULER): the multi-session seam on FakeBackend and the request loop at
// several sessions, through Engine with FakeBackend (support/engine_harness.hpp). Expected ids come from the same
// request run alone; expected v1 behaviour from a recording made before the loop changed.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <nlohmann/json.hpp>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/hostcache/host_cache.hpp"

using nlohmann::json;
using ttiom::engine::FakeBackend;
using ttiom::engine::Part;
using ttiom::engine::PartKind;
using ttiom::engine::SampleRow;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::Forwarding;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;
using Row = std::vector<float>;

namespace {

constexpr std::size_t vocab = ttiom::engine::FakeBackend::vocab;

struct Quiet final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const json&) override {}
    void memory_ledger(const json&) override {}
};

// A FakeBackend of its own over fake_config(sets).
struct Fake {
    Quiet quiet;
    ttiom::engine::Config config;
    FakeBackend b;
    explicit Fake(const std::vector<std::string>& sets) :
        // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.UninitializedObject): FakeBackend initializes every member
        config(ttiom::test::engine::fake_config(sets)), b(config, quiet) {}
};

Row expected_row(std::int64_t p, std::int32_t x, std::uint64_t g) {
    Row row(vocab);
    FakeBackend::logits(0, -1, false, p, x, g, row);
    return row;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

std::int32_t sample1(FakeBackend& b, std::int32_t session, std::uint64_t step) {
    const SampleRow r{.session = session, .sampling = {.temperature = 0.0f}, .step = step};
    std::int32_t id = -1;
    b.sample(std::span(&r, 1), std::span(&id, 1));
    return id;
}

json gen(const std::string& id, const json& fields = json::object()) {
    json j{{"type", "generate"}, {"id", id}};
    j.update(fields);
    return j;
}

json cancel(const std::string& id) { return {{"type", "cancel"}, {"id", id}}; }

// n byte ids in a fixed pseudo-random order, offset by `salt`.
Ids sequence(std::size_t n, std::size_t salt = 0) {
    Ids ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = 3 + static_cast<std::int32_t>((i * 37 + i / 7 + salt * 11) % 256);
    }
    return ids;
}

// Waits until pred() holds, polling; false after the timeout.
template <class Pred>
bool poll(Pred pred, std::chrono::seconds timeout = std::chrono::seconds(10)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

Ids token_ids(const Lines& out, const std::string& id) {
    Ids ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

bool has_warning(const Lines& err, std::string_view code) {
    return std::any_of(
        err.begin(), err.end(), [&](const json& e) { return e.at("type") == "warning" && e.at("code") == code; });
}

// Queues `lines` before run() starts (a sentinel cancel's unknown_cancel shows the reader has read them all), so
// the first boundary admits them in arrival order: the k-th request takes session k while no request has ended.
void queue_all(EngineHarness& h, const std::vector<json>& lines) { REQUIRE(h.queue(lines)); }

// queue_all, EOF, run(); run() must return 0. Returns stdout's lines.
Lines serve(EngineHarness& h, const std::vector<json>& lines) {
    queue_all(h, lines);
    h.close();
    h.start();
    CHECK(h.join() == 0);
    return h.out().lines();
}

// A request's calls in the FakeRecord, by its session, in call order: chunks, window parts (with logits or not),
// end_prompt and samples.
std::vector<std::string> path(const ttiom::engine::FakeRecord& r, std::int32_t session) {
    std::vector<std::tuple<std::uint64_t, int, std::string>> calls;
    for (const auto& c : r.chunks) {
        if (c.session == session) {
            calls.emplace_back(c.step, 0, "chunk " + std::to_string(c.length));
        }
    }
    for (const auto& w : r.windows) {
        if (w.session == session) {
            calls.emplace_back(w.step, 0, "part " + std::to_string(w.length) + (w.all_logits ? " logits" : ""));
        }
    }
    for (const auto& p : r.prefills) {
        if (p.session == session) {
            calls.emplace_back(p.step, 1, std::string("end_prompt ") + (p.completed ? "done" : "cancelled"));
        }
    }
    for (const auto& x : r.samples) {
        if (x.session == session) {
            calls.emplace_back(x.step, 2, "sample");
        }
    }
    std::stable_sort(calls.begin(), calls.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) < std::get<0>(b) : std::get<1>(a) < std::get<1>(b);
    });
    std::vector<std::string> out;
    out.reserve(calls.size());
    for (const auto& c : calls) {
        out.push_back(std::get<2>(c));
    }
    return out;
}

// `request` served alone with `sets`: stdout's lines and the FakeRecord.
struct Alone {
    Lines out;
    ttiom::engine::FakeRecord record;
};
Alone alone(const std::vector<std::string>& sets, const json& request) {
    EngineHarness h(sets);
    Alone a;
    a.out = serve(h, {request});
    a.record = h.fake().record();
    return a;
}

// A generate of `n` prompt tokens, salted by k, with its own seed.
json numbered(std::size_t k, std::size_t n, int max_tokens) {
    json g = gen("r" + std::to_string(k), {{"max_tokens", max_tokens}, {"seed", 100 + k}, {"temperature", 0.9}});
    g["tokens"] = sequence(n, k);
    return g;
}

std::string id_of(std::size_t k) { return "r" + std::to_string(k); }

// The FakeRecord fields v1 had, as JSON.
json v1_record(const ttiom::engine::FakeRecord& r) {
    json windows = json::array(), prefills = json::array();
    for (const auto& w : r.windows) {
        windows.push_back({w.start, w.length, w.all_logits});
    }
    for (const auto& p : r.prefills) {
        prefills.push_back({p.start, p.tokens, p.chunks, p.completed});
    }
    return {
        {"windows", windows},
        {"prefills", prefills},
        {"ticks", r.ticks},
        {"steps", r.steps},
        {"resets", r.resets},
        {"save_calls", r.save_calls},
        {"saves", r.saves}};
}

// A cancelled prefill's final (R1-1): prefill_ms the prompt's wall time, breakdown.prefill's total_ms that value
// and other_ms the non-negative remainder.
void check_cancelled_prefill(const json& f) {
    CHECK(f.at("finish_reason") == "cancel");
    const json& t = f.at("timings");
    CHECK(t.at("prefill_ms").get<double>() > 0);
    const json& p = t.at("breakdown").at("prefill");
    CHECK(p.at("steps").get<std::uint64_t>() > 0);
    CHECK(p.at("total_ms").get<double>() == t.at("prefill_ms").get<double>());
    double sum = 0;
    for (const std::string_view name : ttiom::perf::kPartNames) {
        sum += p.at(std::string(name)).get<double>();
    }
    CHECK(sum > 0);
    CHECK(p.at("other_ms").get<double>() >= 0);
    CHECK(std::abs(p.at("other_ms").get<double>() - (p.at("total_ms").get<double>() - sum)) <= 1e-6);
}

// Forwards to the FakeBackend for every KV set, logging every write_rows call's set and rows.
struct RecordWrites final : Forwarding {
    using Forwarding::Forwarding;
    using Forwarding::prefill;
    void prefill(std::int32_t s, std::span<const std::int32_t> ids, std::size_t full_from) override {
        fake_.prefill(s, ids, full_from);
    }
    struct Write {
        std::int32_t session;
        std::int64_t first, end;
    };
    std::vector<Write> writes;  // the Step Thread's alone; read after join
    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        writes.push_back({s, first, end});
        Forwarding::write_rows(s, first, end, in);
    }
};

// Forwards to the FakeBackend; `at_hang` once a prefill call that begins step `hang_step` has started: past the
// engine's cancel checks (between calls) and held by fake.hang_at_step until release_hang().
struct AtHang final : Forwarding {
    AtHang(EngineHarness& h, std::uint64_t hang_step) : Forwarding(h), hang_step_(hang_step) {}
    using Forwarding::prefill;
    std::atomic<bool> at_hang{false};
    void prefill(std::int32_t s, std::span<const std::int32_t> ids, std::size_t full_from) override {
        if (fake_.record().steps >= hang_step_) {
            at_hang = true;
        }
        fake_.prefill(s, ids, full_from);
    }

private:
    std::uint64_t hang_step_;
};

// Greedy generates served one at a time, each sent after the previous final, on `backend` (the FakeBackend unless
// given). Returns stdout's lines.
Lines one_by_one(EngineHarness& h, const std::vector<json>& requests, ttiom::engine::Backend* backend = nullptr) {
    h.start(backend);
    for (const json& r : requests) {
        const std::string id = r.at("id");
        h.send(r);
        REQUIRE(h.out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
    }
    h.close();
    CHECK(h.join() == 0);
    return h.out().lines();
}

// The admission progress line of `id`: its session and cache.
json admission(const Lines& out, const std::string& id) {
    const Lines p = of(out, "progress", id);
    REQUIRE_FALSE(p.empty());
    return p[0];
}

json greedy(const std::string& id, const Ids& tokens, int max_tokens) {
    json g = gen(id, {{"max_tokens", max_tokens}, {"temperature", 0}, {"ignore_eos", true}});
    g["tokens"] = tokens;
    return g;
}

}  // namespace

TEST_SUITE("sessions") {
    TEST_CASE("fake seam: kv_sets(info()) is sessions + prompt_cache.device.sessions, sessions with the cache off") {
        Fake on({"sessions=2", "prompt_cache.device.sessions=2"});
        const ttiom::engine::ModelInfo i = on.b.info();
        CHECK(i.sessions == 2);
        CHECK(i.kv_sets == 4);
        CHECK(ttiom::engine::kv_sets(i) == 4);
        CHECK(i.prompt_cache_device_bytes == 0);
        on.b.reset(3);
        CHECK(on.b.position(3) == 0);
        CHECK_THROWS_AS(on.b.reset(4), std::invalid_argument);
        // Reproducible Mode without prompt_cache.reproducible: the Prompt Cache off, no extra sets.
        Fake off({"sessions=2", "prompt_cache.device.sessions=2", "reproducible=true"});
        CHECK(off.b.info().sessions == 2);
        CHECK(ttiom::engine::kv_sets(off.b.info()) == 2);
        CHECK_THROWS_AS(off.b.reset(2), std::invalid_argument);
        // A ModelInfo that leaves kv_sets at 0 has `sessions` sets.
        CHECK(ttiom::engine::kv_sets(ttiom::engine::ModelInfo{.sessions = 3}) == 3);
    }

    TEST_CASE("running cap: sessions 2 + 2 extra sets, 6 requests at once; at most 2 sets a step, sets 0-3 used") {
        const std::vector<std::string> sets{"sessions=2", "prompt_cache.device.sessions=2", "fake.eos_after=8"};
        std::vector<json> requests;
        for (std::size_t k = 0; k < 6; ++k) {
            requests.push_back(numbered(k, 40 + k * 52, 64));
        }
        EngineHarness h(sets);
        const Lines out = serve(h, requests);
        std::set<std::int32_t> used;
        for (std::size_t k = 0; k < 6; ++k) {
            CAPTURE(k);
            const Lines f = of(out, "final", id_of(k));
            REQUIRE(f.size() == 1);
            CHECK(f[0].at("finish_reason") == "stop");
            used.insert(admission(out, id_of(k)).at("session").get<std::int32_t>());
        }
        CHECK(used == std::set<std::int32_t>{0, 1, 2, 3});
        const auto rec = h.fake().record();
        std::map<std::uint64_t, std::set<std::int32_t>> step_sets;
        for (const auto& w : rec.windows) {
            step_sets[w.step].insert(w.session);
        }
        for (const auto& c : rec.chunks) {
            step_sets[c.step].insert(c.session);
        }
        for (const auto& [step, in] : step_sets) {
            CAPTURE(step);
            CHECK(in.size() <= 2);
        }
        // At most 2 requests between an admission and its final: the progress lines and finals in stdout order.
        std::set<std::string> open;
        std::size_t most = 0;
        for (const json& l : out) {
            if (l.at("type") == "progress" && l.contains("session")) {
                open.insert(l.at("id").get<std::string>());
            } else if (l.at("type") == "final") {
                open.erase(l.at("id").get<std::string>());
            }
            most = std::max(most, open.size());
        }
        CHECK(most == 2);
    }

    TEST_CASE("parking: sessions 1 + 2 extra sets; A, B, C, then A' resumes in place in A's set as with one set") {
        const std::vector<std::string> base{
            "sessions=1", "fake.kv_logits=true", "fake.eos_after=-1", "prompt_cache.min_tokens=0"};
        const Ids A = sequence(300, 1);
        const auto run = [&](const std::string& extra, bool between) {
            std::vector<std::string> sets = base;
            sets.push_back(extra);
            auto h = std::make_unique<EngineHarness>(sets);
            RecordWrites backend(*h);
            std::vector<json> first{greedy("a", A, 32)};
            if (between) {
                first.push_back(greedy("b", sequence(120, 2), 32));
                first.push_back(greedy("c", sequence(150, 3), 32));
            }
            h->start(&backend);
            for (const json& r : first) {
                const std::string id = r.at("id");
                h->send(r);
                REQUIRE(h->out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
            }
            Ids a2 = A;
            const Ids a_ids = token_ids(h->out().lines(), "a");
            REQUIRE(a_ids.size() == 32);
            a2.insert(a2.end(), a_ids.begin(), a_ids.end());
            const Ids more = sequence(200, 4);
            a2.insert(a2.end(), more.begin(), more.end());
            const std::size_t writes_before = backend.writes.size();
            h->send(greedy("a2", a2, 16));
            REQUIRE(h->out().wait_for([&](const Lines& out) { return !of(out, "final", "a2").empty(); }));
            h->close();
            CHECK(h->join() == 0);
            struct Result {
                Lines out;
                ttiom::engine::FakeRecord record;
                std::size_t new_writes;
            };
            return Result{h->out().lines(), h->fake().record(), backend.writes.size() - writes_before};
        };
        const auto parked = run("prompt_cache.device.sessions=2", true);
        const Lines& out = parked.out;
        const std::int32_t a_set = admission(out, "a").at("session");
        CHECK(admission(out, "b").at("session") != a_set);
        CHECK(admission(out, "c").at("session") != a_set);
        CHECK(admission(out, "b").at("session") != admission(out, "c").at("session"));
        const json p = admission(out, "a2");
        CHECK(p.at("session") == a_set);
        const std::int64_t R = 300 + 31;  // A's prompt and its 31 fed ids: the set's position
        REQUIRE(p.contains("cache"));
        CHECK(p.at("cache").at("cached_tokens") == R);
        CHECK(p.at("cache").at("tier") == "device");
        CHECK(of(out, "final", "a2").at(0).at("cached_tokens") == R);
        REQUIRE_FALSE(parked.record.restore_log.empty());
        const auto& last = parked.record.restore_log.back();
        CHECK(last.session == a_set);
        CHECK(last.R == R);
        CHECK(last.in_place);
        CHECK(parked.new_writes == 0);  // no rows uploaded
        // The reference: A then A' in one set.
        const auto ref = run("prompt_cache.device.sessions=0", false);
        CHECK(admission(ref.out, "a2").at("cache").at("cached_tokens") == R);
        CHECK(token_ids(out, "a2") == token_ids(ref.out, "a2"));
        CHECK(token_ids(out, "a2").size() == 16);
    }

    TEST_CASE("Reproducible Mode at sessions 1 with an extra set: whole chunks, as without it") {
        const auto chunks = [](const char* extra) {
            EngineHarness h(
                {"sessions=1",
                 extra,
                 "reproducible=true",
                 "prompt_cache.reproducible=true",
                 "prefill.chunk_tokens=2048",
                 "prefill.shared_chunk_tokens=512",
                 "fake.eos_after=-1"});
            json g = gen("a", {{"max_tokens", 2}, {"temperature", 0}});
            g["tokens"] = sequence(5000, 1);
            serve(h, {g});
            std::vector<std::size_t> lengths;
            for (const auto& c : h.fake().record().chunks) {
                lengths.push_back(c.length);
            }
            return lengths;
        };
        const std::vector<std::size_t> with = chunks("prompt_cache.device.sessions=1");
        CHECK(with == chunks("prompt_cache.device.sessions=0"));
        CHECK(with == std::vector<std::size_t>{2048, 2048, 904});
    }

    TEST_CASE("fake seam: a session's rows equal FakeBackend::logits with its own p and g, whatever the others do") {
        Fake f({"sessions=4", "fake.eos_after=-1", "prefill.chunk_tokens=32"});
        const Ids a = sequence(40), b = sequence(10, 1), c = sequence(3, 2);
        // Session 2: a 32-id chunk; sessions 0, 2, 3 share a window: a score part, a prompt part, a decode part.
        f.b.prefill(2, std::span(a).subspan(0, 32), 0);
        Row score(3 * vocab);
        const Part parts[] = {
            {.session = 3, .kind = PartKind::score, .ids = c, .logits = score},
            {.session = 2, .kind = PartKind::prompt, .ids = std::span(a).subspan(32), .logits = {}},
            {.session = 0, .kind = PartKind::decode, .ids = std::span(b).subspan(0, 1), .logits = {}},
        };
        f.b.window(parts);
        for (std::size_t i = 0; i < 3; ++i) {
            CAPTURE(i);
            CHECK(same_bits(
                std::span(score).subspan(i * vocab, vocab), expected_row(static_cast<std::int64_t>(i), c[i], 0)));
        }
        CHECK(f.b.position(0) == 1);
        CHECK(f.b.position(1) == 0);
        CHECK(f.b.position(2) == 40);
        CHECK(f.b.position(3) == 3);
        // Each sample reads its own session's last row; g counts per session.
        const SampleRow rows[] = {
            {.session = 2, .sampling = {.temperature = 0.0f}, .step = 0},
            {.session = 0, .sampling = {.temperature = 0.0f}, .step = 0}};
        std::int32_t out[2] = {-1, -1};
        f.b.sample(rows, out);
        const auto argmax = [](const Row& r) {
            return static_cast<std::int32_t>(std::max_element(r.begin(), r.end()) - r.begin());
        };
        CHECK(out[0] == argmax(expected_row(39, a[39], 0)));
        CHECK(out[1] == argmax(expected_row(0, b[0], 0)));
        Row two(vocab);
        const Part next[] = {{.session = 2, .kind = PartKind::score, .ids = std::span(&out[0], 1), .logits = two}};
        f.b.window(next);
        CHECK(same_bits(two, expected_row(40, out[0], 1)));
        // A reset changes only its own session.
        f.b.reset(0);
        CHECK(f.b.position(0) == 0);
        CHECK(f.b.position(2) == 41);
        CHECK_THROWS_AS(sample1(f.b, 0, 0), std::logic_error);
        CHECK(sample1(f.b, 3, 0) == argmax(expected_row(2, c[2], 0)));
    }

    TEST_CASE("fake seam: one step per chunk or window, ticks only with decode or score parts, the record fields") {
        Fake f({"sessions=3", "fake.eos_after=-1", "prefill.chunk_tokens=32"});
        const Ids a = sequence(64), b = sequence(5, 1);
        f.b.reset(0);
        f.b.reset(1);
        f.b.prefill(0, std::span(a).subspan(0, 32), 0);  // step 0
        f.b.prefill(0, std::span(a).subspan(32), 0);     // step 1
        const Part prompt[] = {{.session = 1, .kind = PartKind::prompt, .ids = b, .logits = {}}};
        f.b.window(prompt);  // step 2: prompt rows only, no tick
        f.b.end_prompt(0, true, 64);
        f.b.end_prompt(1, true, 5);
        const std::int32_t t0 = sample1(f.b, 0, 0), t1 = sample1(f.b, 1, 0);
        const Part decode[] = {
            {.session = 1, .kind = PartKind::decode, .ids = std::span(&t1, 1), .logits = {}},
            {.session = 0, .kind = PartKind::decode, .ids = std::span(&t0, 1), .logits = {}}};
        f.b.window(decode);                              // step 3: one tick for the step
        f.b.prefill(2, std::span(a).subspan(0, 32), 0);  // step 4
        f.b.end_prompt(2, false, 50);                    // cancelled: no tick
        const auto r = f.b.record();
        CHECK(r.steps == 5);
        CHECK(r.ticks == 3);  // two prompts and one decode step
        REQUIRE(r.chunks.size() == 3);
        CHECK(r.chunks[0].session == 0);
        CHECK(r.chunks[1].step == 1);
        CHECK(r.chunks[1].length == 32);
        CHECK(r.chunks[2].session == 2);
        CHECK(r.chunks[2].step == 4);
        REQUIRE(r.windows.size() == 3);
        CHECK(r.windows[0].session == 1);
        CHECK(r.windows[0].step == 2);
        CHECK(r.windows[0].length == 5);
        CHECK(r.windows[1].session == 1);
        CHECK(r.windows[1].start == 5);
        CHECK(r.windows[2].session == 0);
        CHECK(r.windows[2].start == 64);
        CHECK(r.windows[2].step == 3);
        REQUIRE(r.prefills.size() == 3);
        CHECK(r.prefills[0].session == 0);
        CHECK(r.prefills[0].tokens == 64);
        CHECK(r.prefills[0].chunks == 2);
        CHECK(r.prefills[0].step == 1);
        CHECK(r.prefills[1].session == 1);
        CHECK(r.prefills[1].chunks == 0);
        CHECK(r.prefills[1].step == 2);
        CHECK(r.prefills[1].completed);
        CHECK(r.prefills[2].session == 2);
        CHECK(r.prefills[2].tokens == 50);
        CHECK(r.prefills[2].chunks == 1);
        CHECK_FALSE(r.prefills[2].completed);
        REQUIRE(r.samples.size() == 2);
        CHECK(r.samples[0].session == 0);
        CHECK(r.samples[0].step == 2);
        REQUIRE(r.reset_log.size() == 2);
        CHECK(r.reset_log[1].session == 1);
        CHECK(r.reset_log[1].after_step == 0);
        CHECK(r.resets == 2);
    }

    TEST_CASE("fake seam: each precondition throws std::invalid_argument before a step") {
        Fake f({"sessions=4", "context_length=48", "prefill.chunk_tokens=32"});
        const Ids ids = sequence(40);
        Row logits(17 * vocab);
        const auto part = [&](std::int32_t s, PartKind k, std::size_t n, bool with_logits = false) {
            return Part{
                .session = s,
                .kind = k,
                .ids = std::span(ids).subspan(0, n),
                .logits = with_logits ? std::span(logits).subspan(0, n * vocab) : std::span<float>{}};
        };
        f.b.prefill(1, std::span(ids).subspan(0, 32), 0);  // session 1 at 32
        const std::vector<std::pair<std::string, std::vector<Part>>> windows = {
            {"no parts", {}},
            {"two parts of one session", {part(0, PartKind::decode, 1), part(0, PartKind::decode, 1)}},
            {"a session out of range", {part(4, PartKind::decode, 1)}},
            {"a negative session", {part(-1, PartKind::decode, 1)}},
            {"an empty part", {part(0, PartKind::decode, 0)}},
            {"a decode part of 17", {part(0, PartKind::decode, 17)}},
            {"a score part of 17", {part(0, PartKind::score, 17, true)}},
            {"a prompt part of 33", {part(0, PartKind::prompt, 33)}},
            {"a score part without logits", {part(0, PartKind::score, 2)}},
            {"a decode part with logits", {part(0, PartKind::decode, 2, true)}},
            {"33 rows", {part(0, PartKind::prompt, 32), part(2, PartKind::decode, 1)}},
            {"past context_length", {part(1, PartKind::prompt, 17)}},
        };
        for (const auto& [name, parts] : windows) {
            CAPTURE(name);
            CHECK_THROWS_AS(f.b.window(parts), std::invalid_argument);
        }
        CHECK_THROWS_AS(f.b.prefill(0, std::span(ids).subspan(0, 33), 0), std::invalid_argument);  // over chunk_tokens
        CHECK_THROWS_AS(f.b.prefill(0, std::span(ids).subspan(0, 0), 0), std::invalid_argument);
        CHECK_THROWS_AS(f.b.prefill(4, std::span(ids).subspan(0, 1), 0), std::invalid_argument);
        CHECK_THROWS_AS(
            f.b.prefill(1, std::span(ids).subspan(0, 17), 0), std::invalid_argument);  // past context_length
        CHECK_THROWS_AS(f.b.reset(4), std::invalid_argument);
        CHECK_THROWS_AS(f.b.end_prompt(4, true, 1), std::invalid_argument);
        CHECK_THROWS_AS((void)f.b.position(-1), std::invalid_argument);
        CHECK_THROWS_AS((void)f.b.session_picks(4), std::invalid_argument);
        const SampleRow twice[] = {
            {.session = 1, .sampling = {}, .step = 0}, {.session = 1, .sampling = {}, .step = 0}};
        std::int32_t out[2];
        CHECK_THROWS_AS(f.b.sample(twice, out), std::invalid_argument);
        CHECK_THROWS_AS(f.b.sample(std::span(twice).subspan(0, 1), out), std::invalid_argument);  // 2 outputs
        CHECK(f.b.record().steps == 1);
        // At the limits: Σ 32 rows, session 1 to exactly context_length.
        const Part fits[] = {part(1, PartKind::prompt, 16), part(0, PartKind::score, 16, true)};
        f.b.window(fits);
        CHECK(f.b.record().steps == 2);
    }

    TEST_CASE("fake seam: session_picks counts a session's own rows since its reset") {
        Fake f({"sessions=2", "prefill.chunk_tokens=32"});
        const Ids ids = sequence(20);
        f.b.prefill(0, std::span(ids).subspan(0, 20), 0);
        const Part parts[] = {
            {.session = 1, .kind = PartKind::prompt, .ids = std::span(ids).subspan(0, 7), .logits = {}},
            {.session = 0, .kind = PartKind::decode, .ids = std::span(ids).subspan(0, 1), .logits = {}}};
        f.b.window(parts);
        CHECK(f.b.session_picks(0).routed_picks == 240 * 21);
        CHECK(f.b.session_picks(0).hot_picks == 120 * 21);
        CHECK(f.b.session_picks(1).routed_picks == 240 * 7);
        CHECK(f.b.counters().routed_picks == 240 * 28);
        f.b.reset(0);
        CHECK(f.b.session_picks(0).routed_picks == 0);
        CHECK(f.b.session_picks(1).hot_picks == 120 * 7);
    }

    TEST_CASE(
        "32 concurrent: ids equal alone at sessions=32 and =1; shared windows of <= 32 rows; the path invariant") {
        const std::vector<std::string> sets32{"sessions=32", "prefill.chunk_tokens=256", "fake.eos_after=-1"};
        const std::vector<std::string> sets1{"prefill.chunk_tokens=256", "fake.eos_after=-1"};
        std::vector<json> requests;
        for (std::size_t k = 0; k < 32; ++k) {
            const std::size_t n = k % 4 == 0 ? 1 + k : k % 4 == 1 ? 40 + 6 * k : k % 4 == 2 ? 257 + 23 * k : 1000 - k;
            requests.push_back(numbered(k, n, 20));
        }
        EngineHarness h(sets32);
        const Lines out = serve(h, requests);
        const auto rec = h.fake().record();
        for (std::size_t k = 0; k < 32; ++k) {
            const std::string id = id_of(k);
            CAPTURE(id);
            Lines mine;
            std::copy_if(out.begin(), out.end(), std::back_inserter(mine), [&](const json& l) {
                return l.at("id") == id && l.at("type") != "progress";
            });
            REQUIRE(mine.size() == 21);
            CHECK(mine.back().at("type") == "final");
            CHECK(mine.back().at("finish_reason") == "length");
            const Alone a32 = alone(sets32, requests[k]);
            CHECK(token_ids(out, id) == token_ids(a32.out, id));
            CHECK(token_ids(out, id) == token_ids(alone(sets1, requests[k]).out, id));
            // Path invariant: the same calls as alone (session k here, session 0 alone).
            CHECK(path(rec, static_cast<std::int32_t>(k)) == path(a32.record, 0));
        }
        std::map<std::uint64_t, std::size_t> rows;
        std::map<std::uint64_t, std::set<std::int32_t>> sessions;
        for (const auto& w : rec.windows) {
            rows[w.step] += w.length;
            sessions[w.step].insert(w.session);
        }
        CHECK(std::any_of(sessions.begin(), sessions.end(), [](const auto& e) { return e.second.size() >= 2; }));
        CHECK(std::all_of(rows.begin(), rows.end(), [](const auto& e) { return e.second <= 32; }));
        std::set<std::uint64_t> chunk_steps;
        for (const auto& c : rec.chunks) {
            CHECK(chunk_steps.insert(c.step).second);  // one session per chunk step
            CHECK_FALSE(rows.contains(c.step));
        }
        std::set<std::int32_t> slots;
        for (const auto& r : rec.reset_log) {
            CHECK(r.session < 32);
            slots.insert(r.session);
        }
        CHECK(rec.reset_log.size() == 32);
        CHECK(slots.size() == 32);  // the 32 ran at once, one session each
    }

    TEST_CASE("chunk growth at sessions=2: shared-size chunks while another request decodes, whole ones after") {
        // A decodes 4 tokens after its 10-token prompt part; B's 20,000-token prompt prefills beside it.
        const std::vector<std::string> sets{
            "sessions=2", "prefill.chunk_tokens=8192", "prefill.shared_chunk_tokens=2048", "fake.eos_after=-1"};
        json a = gen("a", {{"max_tokens", 4}});
        a["tokens"] = sequence(10);
        json b = gen("b", {{"max_tokens", 1}});
        b["tokens"] = sequence(20000, 1);
        EngineHarness h(sets);
        const Lines out = serve(h, {a, b});
        CHECK(of(out, "final", "a").at(0).at("completion_tokens") == 4);
        CHECK(of(out, "final", "b").at(0).at("prompt_tokens") == 20000);
        const auto rec = h.fake().record();
        std::uint64_t a_last = 0;  // A's last window step: its last decode row
        std::vector<std::uint64_t> a_steps;
        for (const auto& w : rec.windows) {
            if (w.session == 0) {
                a_steps.push_back(w.step);
                a_last = std::max(a_last, w.step);
            }
        }
        // A's prompt part, then a decode row at every other step: windows and chunks alternate.
        CHECK(a_steps == std::vector<std::uint64_t>{0, 2, 4, 6});
        std::vector<std::size_t> lengths;
        for (const auto& c : rec.chunks) {
            REQUIRE(c.session == 1);
            CAPTURE(c.step);
            CHECK(c.length == (c.step < a_last ? 2048 : c.step == rec.chunks.back().step ? 5664 : 8192));
            lengths.push_back(c.length);
        }
        // 3 × 2,048 while A decodes, then 8,192 and the 5,664-row tail once A's final is out.
        CHECK(lengths == std::vector<std::size_t>{2048, 2048, 2048, 8192, 5664});
        REQUIRE(rec.prefills.size() == 2);
        CHECK(rec.prefills[1].tokens == 20000);
        CHECK(rec.prefills[1].chunks == 5);
    }

    TEST_CASE("Prefill Sweep at sessions=2: shared-size chunks while another request decodes, sweeps after") {
        // A decodes 4 tokens after its 10-token prompt part; B's 40,000-token prompt prefills beside it, with sweeps of
        // up to 16,384 rows at the 2,048 chunk.
        const std::vector<std::string> sets{
            "sessions=2", "prefill.chunk_tokens=2048", "prefill.sweep_tokens=16384", "fake.eos_after=-1"};
        json a = gen("a", {{"max_tokens", 4}});
        a["tokens"] = sequence(10);
        json b = gen("b", {{"max_tokens", 1}});
        b["tokens"] = sequence(40000, 1);
        EngineHarness h(sets);
        const Lines out = serve(h, {a, b});
        CHECK(of(out, "final", "a").at(0).at("completion_tokens") == 4);
        CHECK(of(out, "final", "b").at(0).at("prompt_tokens") == 40000);
        const auto rec = h.fake().record();
        std::vector<std::uint64_t> a_steps;
        for (const auto& w : rec.windows) {
            if (w.session == 0) {
                a_steps.push_back(w.step);
            }
        }
        // A's decode rows never wait behind more than one call: windows and shared-size chunks alternate.
        CHECK(a_steps == std::vector<std::uint64_t>{0, 2, 4, 6});
        std::vector<std::size_t> lengths;
        for (const auto& c : rec.chunks) {
            REQUIRE(c.session == 1);
            CAPTURE(c.step);
            CHECK((c.step > a_steps.back() || c.length <= 2048));
            lengths.push_back(c.length);
        }
        // 3 × 2,048 while A decodes, then 33,856 alone: two sweeps of 16,384 and the 1,088-row tail.
        CHECK(lengths == std::vector<std::size_t>{2048, 2048, 2048, 16384, 16384, 1088});
        REQUIRE(rec.prefills.size() == 2);
        CHECK(rec.prefills[1].chunks == 6);
    }

    TEST_CASE("score with generates at sessions=4: pos 0-198 in order, values and ids equal alone") {
        const std::vector<std::string> sets{"sessions=4", "fake.eos_after=-1", "prefill.chunk_tokens=32"};
        const json score{{"type", "score"}, {"id", "s"}, {"tokens", sequence(200, 9)}};
        const std::vector<json> requests{numbered(0, 70, 12), score, numbered(2, 5, 30), numbered(3, 33, 9)};
        EngineHarness h(sets);
        const Lines out = serve(h, requests);
        const Lines scores = of(out, "score", "s");
        REQUIRE(scores.size() == 199);
        for (std::size_t p = 0; p < scores.size(); ++p) {
            CHECK(scores[p].at("pos") == p);
        }
        CHECK(scores == of(alone(sets, score).out, "score", "s"));
        CHECK(of(out, "final", "s").at(0).at("finish_reason") == "done");
        for (const std::size_t k : {0u, 2u, 3u}) {
            CAPTURE(k);
            CHECK(token_ids(out, id_of(k)) == token_ids(alone(sets, requests[k]).out, id_of(k)));
        }
        // The score windows shared steps with the generates.
        const auto rec = h.fake().record();
        std::map<std::uint64_t, std::size_t> parts;
        for (const auto& w : rec.windows) {
            ++parts[w.step];
        }
        CHECK(std::any_of(
            rec.windows.begin(), rec.windows.end(), [&](const auto& w) { return w.all_logits && parts[w.step] >= 2; }));
    }

    TEST_CASE("the 33rd request queues until another's final, then completes as alone") {
        const std::vector<std::string> sets{"sessions=32", "fake.eos_after=-1"};
        std::vector<json> requests;
        requests.reserve(33);
        for (std::size_t k = 0; k < 33; ++k) {
            requests.push_back(numbered(k, 3, k == 5 ? 4 : 12));  // r5 ends first
        }
        EngineHarness h(sets);
        const Lines out = serve(h, requests);
        const auto first_final =
            std::find_if(out.begin(), out.end(), [](const json& l) { return l.at("type") == "final"; });
        REQUIRE(first_final != out.end());
        CHECK(first_final->at("id") == "r5");
        const auto first_33rd = std::find_if(out.begin(), out.end(), [](const json& l) { return l.at("id") == "r32"; });
        CHECK(first_final < first_33rd);
        const auto rec = h.fake().record();
        REQUIRE(rec.reset_log.size() == 33);
        CHECK(rec.reset_log[32].session == 5);  // r5's freed slot, the lowest free
        std::uint64_t last_sample = 0;
        for (const auto& x : rec.samples) {
            if (x.session == 5 && rec.reset_log[32].after_step > x.step) {
                last_sample = std::max(last_sample, x.step);
            }
        }
        CHECK(rec.reset_log[32].after_step > last_sample);  // after r5's final's step
        CHECK(token_ids(out, "r32") == token_ids(alone(sets, requests[32]).out, "r32"));
        CHECK(of(out, "final", "r32").at(0).at("timings").at("queue_ms").get<double>() > 0);
    }

    TEST_CASE("cancel one of 32: it ends within 2 more tokens, the others as alone; a cancel in a prefill") {
        // The counts at the cancel are taken once the reader has handled it (the unknown cancel's warning), with
        // the backend hung at a later step, so the bound does not depend on how soon the threads run. r7 has 3
        // tokens after step 3.
        const std::vector<std::string> sets{"sessions=32", "fake.eos_after=-1", "fake.step_ms=5"};
        std::vector<json> requests;
        requests.reserve(32);
        for (std::size_t k = 0; k < 32; ++k) {
            requests.push_back(numbered(k, 1 + k % 3, 20));
        }
        std::vector<std::string> hang = sets;
        hang.emplace_back("fake.hang_at_step=8");
        EngineHarness h(hang);
        queue_all(h, requests);
        h.start();
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "token", "r7").size() >= 3; }));
        h.send(cancel("r7"));
        h.send(cancel("sentinel"));
        REQUIRE(h.err().wait_for([](const Lines& l) { return has_warning(l, "unknown_cancel"); }));
        const std::size_t seen = of(h.out().lines(), "token", "r7").size();
        CHECK(seen >= 3);
        h.fake().release_hang();
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const json f = of(out, "final", "r7").at(0);
        CHECK(f.at("finish_reason") == "cancel");
        CHECK(of(out, "token", "r7").size() <= seen + 2);
        CHECK(f.at("completion_tokens") == of(out, "token", "r7").size());
        const std::vector<std::string> quick{"sessions=32", "fake.eos_after=-1"};
        for (std::size_t k = 0; k < 32; ++k) {
            if (k == 7) {
                continue;
            }
            CAPTURE(k);
            CHECK(of(out, "final", id_of(k)).at(0).at("finish_reason") == "length");
            CHECK(token_ids(out, id_of(k)) == token_ids(alone(quick, requests[k]).out, id_of(k)));
        }

        // A cancel during session 1's prefill of 32 chunks, while session 0 decodes: its chunks are at the odd
        // steps, its 4th at step 7.
        EngineHarness p(
            {"sessions=4", "fake.eos_after=-1", "fake.step_ms=5", "prefill.chunk_tokens=256", "fake.hang_at_step=7"});
        json longer = numbered(1, 8192, 4);
        queue_all(p, {numbered(0, 3, 400), longer});
        p.start();
        const auto chunks_of_1 = [&] {
            const auto r = p.fake().record();
            return static_cast<std::size_t>(
                std::count_if(r.chunks.begin(), r.chunks.end(), [](const auto& c) { return c.session == 1; }));
        };
        REQUIRE(poll([&] { return chunks_of_1() >= 3; }));
        p.send(cancel("r1"));
        p.send(cancel("sentinel"));
        REQUIRE(p.err().wait_for([](const Lines& l) { return has_warning(l, "unknown_cancel"); }));
        const std::size_t chunks_at_cancel = chunks_of_1();
        CHECK(chunks_at_cancel >= 3);
        p.fake().release_hang();
        REQUIRE(p.out().wait_for([](const Lines& l) { return !of(l, "final", "r1").empty(); }));
        p.send(cancel("r0"));
        p.close();
        CHECK(p.join() == 0);
        const auto rec = p.fake().record();
        const auto prefill =
            std::find_if(rec.prefills.begin(), rec.prefills.end(), [](const auto& x) { return x.session == 1; });
        REQUIRE(prefill != rec.prefills.end());
        CHECK_FALSE(prefill->completed);
        CHECK(prefill->tokens == 8192);
        CHECK(prefill->chunks <= chunks_at_cancel + 2);
        CHECK(of(p.out().lines(), "final", "r1").at(0).at("finish_reason") == "cancel");
        CHECK(of(p.out().lines(), "token", "r1").empty());
    }

    TEST_CASE("request_stop with 32 running and 4 queued: queued finals first, all cancel, the exit save, 0") {
        EngineHarness h({"sessions=32", "fake.eos_after=-1", "fake.step_ms=5"});
        std::vector<json> requests;
        requests.reserve(36);
        for (std::size_t k = 0; k < 36; ++k) {
            requests.push_back(numbered(k, 2, 1000));
        }
        queue_all(h, requests);
        h.start();
        REQUIRE(h.out().wait_for([](const Lines& l) {
            for (std::size_t k = 0; k < 32; ++k) {
                if (of(l, "token", id_of(k)).empty()) {
                    return false;
                }
            }
            return true;
        }));
        h.engine().request_stop();
        CHECK(h.join() == 0);  // stdin still open
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 36);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(finals[i].at("id") == id_of(32 + i));
        }
        for (const json& f : finals) {
            CHECK(f.at("finish_reason") == "cancel");
        }
        // The stopping boundary's save (the 32 reached the backend) and the exit save.
        CHECK(h.fake().record().saves == 2);
    }

    TEST_CASE("request_stop during a boundary's cancels: the running requests all end at the next boundary") {
        // r15's cancel ends it at a boundary; its final calls request_stop() from inside that boundary's scan. The
        // stop takes effect whole at the next boundary, not for the requests scanned after r15 only.
        class StopOnFinal final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
                fake_.prefill(session, ids, full_from);
            }
            ttiom::engine::Counters counters() const override {
                after_counters_ = true;
                return Forwarding::counters();
            }
            // Running::final reads counters(), then its own session_picks(). Every backend call reads them too
            // (session_picks before and after it, counters() after), but session 15 is never the first of a
            // 32-request decode window, so its read right after counters() is its final's once armed.
            ttiom::engine::Picks session_picks(std::int32_t session) const override {
                const bool first = std::exchange(after_counters_, false);
                if (session == 15 && first && armed.load() && !stopped_) {
                    stopped_ = true;  // the Step Thread, inside Running::final, no lock held
                    h_.engine().request_stop();
                }
                return Forwarding::session_picks(session);
            }
            std::atomic<bool> armed{false};  // set before r15's cancel is sent

        private:
            mutable bool stopped_ = false, after_counters_ = false;
        };
        EngineHarness h({"sessions=32", "fake.eos_after=-1", "fake.step_ms=5"});
        StopOnFinal backend(h);
        std::vector<json> requests;
        requests.reserve(36);
        for (std::size_t k = 0; k < 36; ++k) {
            requests.push_back(numbered(k, 2, 1000));
        }
        queue_all(h, requests);
        h.start(&backend);
        REQUIRE(h.out().wait_for([](const Lines& l) {
            for (std::size_t k = 0; k < 32; ++k) {
                if (of(l, "token", id_of(k)).empty()) {
                    return false;
                }
            }
            return true;
        }));
        backend.armed = true;
        h.send(cancel(id_of(15)));
        CHECK(h.join() == 0);  // stdin still open
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 36);
        std::vector<std::string> expected;
        for (std::size_t k = 32; k < 36; ++k) {
            expected.push_back(id_of(k));  // the queued finals, written by request_stop() before r15's final
        }
        expected.push_back(id_of(15));
        for (std::size_t k = 0; k < 32; ++k) {
            if (k != 15) {
                expected.push_back(id_of(k));
            }
        }
        std::vector<std::string> ids;
        for (const json& f : finals) {
            ids.push_back(f.at("id").get<std::string>());
            CHECK(f.at("finish_reason") == "cancel");
        }
        std::string order;
        for (const std::string& id : ids) {
            order += id + " ";
        }
        INFO("finals: ", order);
        CHECK(ids == expected);
        // r15's boundary, the stop's boundary and the exit.
        CHECK(h.fake().record().saves == 3);
    }

    TEST_CASE("fail with 32 running and 2 queued: finals error in admission order, then the queue, then fatal") {
        const auto check_finals = [](const Lines& out, const Lines& err, const std::string& code) {
            const Lines finals = of(out, "final");
            REQUIRE(finals.size() == 34);
            for (std::size_t k = 0; k < 34; ++k) {
                CHECK(finals[k].at("id") == id_of(k));
                CHECK(finals[k].at("finish_reason") == "error");
                CHECK(finals[k].at("error").at("code") == code);
            }
            CHECK(out.back() == finals.back());
            REQUIRE_FALSE(err.empty());
            CHECK(err.back().at("type") == "fatal");
            CHECK(err.back().at("code") == code);
        };
        std::vector<json> requests;
        requests.reserve(34);
        for (std::size_t k = 0; k < 34; ++k) {
            requests.push_back(numbered(k, 2, 1000));
        }
        {
            EngineHarness h({"sessions=32", "fake.eos_after=-1", "fake.step_ms=5"});
            queue_all(h, requests);
            h.start();
            REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "token").size() >= 64; }));
            h.engine().fail(5, "step_timeout", "a step made no progress");
            CHECK(h.join() == 5);
            const Lines out = h.out().lines(), err = h.err().lines();
            check_finals(out, err, "step_timeout");
            h.engine().warning("promotion_failed", "after the fail");
            CHECK(h.out().lines().size() == out.size());
            CHECK(h.err().lines().size() == err.size());
        }
        {
            // Step 0 is the 32 prompts' shared window, step 2 a shared decode window.
            EngineHarness h({"sessions=32", "fake.eos_after=-1", "fake.throw_at_step=2"});
            queue_all(h, requests);
            h.close();
            h.start();
            CHECK(h.join() == 4);
            check_finals(h.out().lines(), h.err().lines(), "backend_error");
            CHECK(h.fake().record().save_calls == 0);
        }
    }

    TEST_CASE("saves at sessions=4: one per step at which a request ended, plus the exit save") {
        {
            EngineHarness h({"sessions=4", "fake.eos_after=-1"});
            serve(h, {numbered(0, 1, 2), numbered(1, 1, 4), numbered(2, 1, 6), numbered(3, 1, 8)});
            CHECK(h.fake().record().saves == 5);
        }
        {
            EngineHarness h({"sessions=4", "fake.eos_after=-1"});
            json rejected = gen("bad", {{"tokens", Ids{9999}}});  // the start check: no backend call
            serve(h, {numbered(0, 1, 3), rejected, numbered(1, 1, 3)});
            CHECK(of(h.out().lines(), "final", "bad").at(0).at("finish_reason") == "error");
            CHECK(h.fake().record().saves == 2);  // r0 and r1 end in the same step, then EOF
            CHECK(h.fake().record().resets == 2);
        }
    }

    TEST_CASE("stats at sessions=4: routed_picks and hot_picks of the request's own rows") {
        EngineHarness h({"sessions=4", "fake.eos_after=-1", "prefill.chunk_tokens=32"});
        const json score{{"type", "score"}, {"id", "s"}, {"tokens", sequence(50, 4)}};
        const Lines out = serve(h, {numbered(0, 70, 5), score, numbered(2, 3, 9), numbered(3, 20, 2)});
        const std::vector<std::pair<std::string, std::uint64_t>> rows{
            {"r0", 70 + 4}, {"s", 49}, {"r2", 3 + 8}, {"r3", 20 + 1}};
        for (const auto& [id, n] : rows) {
            CAPTURE(id);
            const json st = of(out, "final", id).at(0).at("stats");
            CHECK(st.at("routed_picks") == 240 * n);
            CHECK(st.at("hot_picks") == 120 * n);
        }
    }

    TEST_CASE("duplicates: a generate reusing the id of one of 4 running gets a stderr error; the 4 end normally") {
        EngineHarness h({"sessions=4", "fake.eos_after=-1", "fake.step_ms=5"});
        const std::vector<json> requests{
            numbered(0, 2, 20), numbered(1, 2, 20), numbered(2, 2, 20), numbered(3, 2, 20)};
        queue_all(h, requests);
        h.start();
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "token").size() >= 4; }));
        h.send(numbered(2, 5, 3));
        h.close();
        CHECK(h.join() == 0);
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("code") == "bad_request");
        CHECK(errors[0].at("id") == "r2");
        for (std::size_t k = 0; k < 4; ++k) {
            CAPTURE(k);
            REQUIRE(of(h.out().lines(), "final", id_of(k)).size() == 1);
            CHECK(of(h.out().lines(), "final", id_of(k))[0].at("finish_reason") == "length");
            CHECK(token_ids(h.out().lines(), id_of(k)).size() == 20);
        }
    }

    TEST_CASE("Reproducible Mode at sessions=4: greedy with seed 0, ids equal alone") {
        const std::vector<std::string> sets{"sessions=4", "reproducible=true", "fake.eos_after=-1"};
        json plain = gen("p", {{"max_tokens", 10}});
        plain["tokens"] = sequence(6, 3);
        const std::vector<json> requests{numbered(0, 9, 10), plain, numbered(2, 40, 10), numbered(3, 1, 10)};
        EngineHarness h(sets);
        const Lines out = serve(h, requests);
        std::size_t overridden = 0;
        for (const json& w : of(h.err().lines(), "warning")) {
            overridden += w.at("code") == "sampling_overridden" ? 1 : 0;
        }
        CHECK(overridden == 3);  // the numbered ones set temperature and seed
        for (const json& r : requests) {
            const std::string id = r.at("id");
            CAPTURE(id);
            CHECK(of(out, "final", id).at(0).at("seed") == 0);
            CHECK(token_ids(out, id) == token_ids(alone(sets, r).out, id));
            json greedy = r;
            greedy["temperature"] = 0;
            greedy.erase("seed");
            CHECK(token_ids(out, id) == token_ids(alone({"fake.eos_after=-1"}, greedy).out, id));
        }
    }

    TEST_CASE("sessions=1 is v1: a mixed run's FakeRecord equals the recording made before the loop changed") {
        // Recorded at 1ab65b8 (main before SCHEDULER) with TTIOM_RECORD_SESSIONS1=<path>. A: 1,000 tokens in 4
        // chunks of 256, 8 tokens (steps 0-10); S: a 200-token score in 13 windows (11-23); C: 600 tokens, cancelled
        // while its 2nd chunk (step 25) hangs: the cancel is sent once that chunk's prefill call has entered the hang,
        // past the engine's cancel checks, so the chunk always finishes first. The unknown cancel's warning shows the
        // reader has handled C's cancel. The same with the Prompt Cache on (its reads change no call) and off.
        constexpr std::uint64_t hung_step = 25;
        for (const bool off : {false, true}) {
            CAPTURE(off);
            std::vector<std::string> sets{
                "prefill.chunk_tokens=256", "fake.eos_after=-1", "fake.hang_at_step=" + std::to_string(hung_step)};
            sets.emplace_back(
                off ? "prompt_cache.host.mib=0" : "prompt_cache.min_tokens=0");  // on: every request saves
            EngineHarness h(sets);
            json a = gen("a", {{"temperature", 0}, {"max_tokens", 8}});
            a["tokens"] = sequence(1000);
            const json s{{"type", "score"}, {"id", "s"}, {"tokens", sequence(200, 1)}};
            json c = gen("c", {{"temperature", 0}, {"max_tokens", 8}});
            c["tokens"] = sequence(600, 2);
            AtHang backend(h, hung_step);
            h.start(&backend);
            h.send(a.dump() + "\n" + s.dump() + "\n" + c.dump() + "\n");
            REQUIRE(poll([&] { return backend.at_hang.load(); }));  // C's 2nd chunk is in the hang
            h.send(cancel("c"));
            h.send(cancel("sentinel"));
            REQUIRE(h.err().wait_for([](const Lines& l) {
                for (const json& e : l) {
                    if (e.at("type") == "warning" && e.at("code") == "unknown_cancel") {
                        return true;
                    }
                }
                return false;
            }));
            h.fake().release_hang();
            h.close();
            CHECK(h.join() == 0);
            const json got = v1_record(h.fake().record());
            if (const char* path = std::getenv("TTIOM_RECORD_SESSIONS1")) {
                std::ofstream(path) << got.dump(1) << "\n";
            }
            std::ifstream f(TTIOM_SOURCE_DIR "/test/data/engine/sessions1_record.json");
            REQUIRE(f.good());
            std::stringstream text;
            text << f.rdbuf();
            CHECK(got == json::parse(text.str()));
            CHECK((h.fake().record().kv_reads == 0) == off);
            CHECK(of(h.err().lines(), "ready").at(0).contains("prompt_cache") != off);
        }
    }

    TEST_CASE("a prompt cancelled in its prefill reports its prefill_ms, and breakdown other_ms stays >= 0") {
        const std::vector<std::string> sets{
            "prefill.chunk_tokens=256", "fake.step_ms=5", "fake.eos_after=-1", "perf.breakdown=true"};
        // A cancel at a boundary between chunks: end_prompt(false) at the boundary.
        {
            EngineHarness h(sets);
            json g = gen("g", {{"max_tokens", 4}});
            g["tokens"] = sequence(2000);
            h.start();
            h.send(g);
            REQUIRE(poll([&] { return h.fake().record().chunks.size() >= 2; }));
            h.send(cancel("g"));
            h.close();
            CHECK(h.join() == 0);
            const auto rec = h.fake().record();
            REQUIRE(rec.prefills.size() == 1);
            CHECK_FALSE(rec.prefills[0].completed);
            CHECK(rec.prefills[0].chunks < 8);
            check_cancelled_prefill(of(h.out().lines(), "final", "g").at(0));
        }
        // A cancel during the last chunk: caught by the check after it, before end_prompt.
        {
            std::vector<std::string> hang = sets;
            hang.emplace_back("fake.hang_at_step=1");
            EngineHarness h(hang);
            json g = gen("g", {{"max_tokens", 4}});
            g["tokens"] = sequence(512);
            h.start();
            h.send(g);
            REQUIRE(poll([&] { return !h.fake().record().chunks.empty(); }));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the second chunk has begun: it hangs
            h.send(cancel("g"));
            h.send(cancel("sentinel"));
            REQUIRE(h.err().wait_for([](const Lines& l) { return has_warning(l, "unknown_cancel"); }));
            h.fake().release_hang();
            h.close();
            CHECK(h.join() == 0);
            const auto rec = h.fake().record();
            REQUIRE(rec.prefills.size() == 1);
            CHECK_FALSE(rec.prefills[0].completed);
            check_cancelled_prefill(of(h.out().lines(), "final", "g").at(0));
            CHECK(of(h.out().lines(), "token", "g").empty());
        }
    }

    TEST_CASE("a short prompt cancelled in a shared step: its final comes after the earlier request's token") {
        EngineHarness h({"sessions=2", "fake.eos_after=-1", "fake.hang_at_step=0"});
        json a = gen("a", {{"max_tokens", 2}}), b = gen("b", {{"max_tokens", 2}});
        a["tokens"] = sequence(5);
        b["tokens"] = sequence(7, 1);
        queue_all(h, {a, b});  // both prompt parts go into step 0, which hangs
        h.start();
        REQUIRE(poll([&] { return h.fake().record().resets >= 2; }));
        h.send(cancel("b"));
        h.send(cancel("sentinel"));
        REQUIRE(h.err().wait_for([](const Lines& l) {
            return std::count_if(l.begin(), l.end(), [](const json& e) {
                       return e.at("type") == "warning" && e.at("code") == "unknown_cancel";
                   }) >= 2;
        }));
        h.fake().release_hang();
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const auto at = [&](std::string_view type, const std::string& id) {
            return std::find_if(out.begin(), out.end(), [&](const json& l) {
                return l.at("type") == type && l.contains("id") && l.at("id") == id;
            });
        };
        REQUIRE(at("final", "b") != out.end());
        CHECK(at("final", "b")->at("finish_reason") == "cancel");
        REQUIRE(at("token", "a") != out.end());
        CHECK(at("token", "a") < at("final", "b"));  // events of one step in admission order
        const auto rec = h.fake().record();
        REQUIRE(rec.windows.size() >= 2);
        CHECK(rec.windows[0].step == rec.windows[1].step);  // a and b shared step 0
    }
}
