// SPDX-License-Identifier: Apache-2.0

// The request loop against 002-ENGINE/ENGINE/REQUESTS's Spec, through Engine with FakeBackend and ByteCodec
// (support/engine_harness.hpp). Expected ids come from FakeBackend::logits with an argmax or dense::sample_logits
// computed here; expected texts from a fresh ByteCodec decoder.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <nlohmann/json.hpp>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "dense/sampling.hpp"
#include "engine/events.hpp"
#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/perf/breakdown.hpp"

using nlohmann::json;
using ttiom::engine::FakeBackend;
using ttiom::engine::Sampling;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::Forwarding;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;

namespace {

constexpr std::size_t vocab = ttiom::engine::FakeBackend::vocab;
const Sampling greedy{.temperature = 0.0f};

json gen(const std::string& id, const json& fields = json::object()) {
    json j{{"type", "generate"}, {"id", id}};
    j.update(fields);
    return j;
}

json cancel(const std::string& id) { return {{"type", "cancel"}, {"id", id}}; }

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

std::string token_text(const Lines& out, const std::string& id) {
    std::string text;
    for (const json& t : of(out, "token", id)) {
        text += t.at("text").get<std::string>();
    }
    return text;
}

std::string decode(const Ids& ids) {
    const auto d = ttiom::engine::ByteCodec().decoder();
    std::string text;
    for (const std::int32_t id : ids) {
        text += d->push(id);
    }
    return text + d->flush();
}

Ids bytes(std::string_view text) {
    Ids ids;
    for (const char c : text) {
        ids.push_back(3 + static_cast<unsigned char>(c));
    }
    return ids;
}

// n ids generated after `prompt` (salt 0): greedy as argmax with ties to the lower id, else dense::sample_logits.
Ids expected_ids(const Ids& prompt, std::size_t n, const Sampling& s, std::int64_t eos_after) {
    Ids out;
    std::int64_t p = static_cast<std::int64_t>(prompt.size()) - 1;
    std::int32_t x = prompt.back();
    std::vector<float> row(vocab);
    for (std::size_t k = 0; k < n; ++k) {
        FakeBackend::logits(0, eos_after, false, p, x, k, row);
        std::int32_t id = 0;
        if (s.temperature == 0) {
            id = static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        } else {
            const ttiom::dense::Sampling d{
                .temperature = s.temperature, .top_p = s.top_p, .top_k = s.top_k, .seed = s.seed};
            id = ttiom::dense::sample_logits(row, d, static_cast<std::int64_t>(k));
        }
        out.push_back(id);
        ++p;
        x = id;
    }
    return out;
}

bool has_final(const Lines& out, const std::string& id) { return !of(out, "final", id).empty(); }

// Serves `lines` (one write), closes stdin and returns stdout's lines; run() must return 0.
Lines serve(EngineHarness& h, const std::vector<json>& lines) {
    std::string all;
    for (const json& l : lines) {
        all += l.dump() + "\n";
    }
    h.send(all);
    h.close();
    h.start();
    CHECK(h.join() == 0);
    return h.out().lines();
}

// Records, at each save_profile, the id of the last final on stdout; returns `result`.
class SaveRecorder final : public Forwarding {
public:
    SaveRecorder(EngineHarness& h, bool result) : Forwarding(h), result_(result) {}
    bool save_profile() override {
        fake_.save_profile();
        const Lines finals = of(h_.out().lines(), "final");
        const std::lock_guard lock(mutex_);
        last_final_.push_back(finals.empty() ? "" : finals.back().at("id").get<std::string>());
        return result_;
    }
    std::vector<std::string> last_finals() const {
        const std::lock_guard lock(mutex_);
        return last_final_;
    }

private:
    bool result_;
    mutable std::mutex mutex_;
    std::vector<std::string> last_final_;
};

std::size_t count_tokens(const Lines& out) { return of(out, "token").size(); }

// Waits until pred() holds, polling; false after the timeout.
template <class Pred>
bool poll(Pred pred, std::chrono::seconds timeout = std::chrono::seconds(10)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

// The request's tier picks and the reader's bytes by class, in each phase of final.timings.breakdown and in stats.
constexpr const char* kPhaseCounts[] = {
    "routed_picks",
    "hot_picks",
    "host_picks",
    "offline_picks",
    "ssd_demand_bytes",
    "ssd_promotion_bytes",
    "ssd_prefetch_bytes",
    "ssd_fill_bytes",
    "ssd_cache_bytes"};

// final.timings.breakdown's `phase`: every field, total_ms the phase's timings value, other_ms the remainder;
// returns the phase object.
json check_phase(const json& final_line, const std::string& phase) {
    const json& t = final_line.at("timings");
    REQUIRE(t.contains("breakdown"));
    const json& p = t.at("breakdown").at(phase);
    CHECK(p.at("total_ms").get<double>() == t.at(phase + "_ms").get<double>());
    double sum = 0;
    for (const std::string_view name : ttiom::perf::kPartNames) {
        CAPTURE(name);
        REQUIRE(p.contains(std::string(name)));
        const double v = p.at(std::string(name)).get<double>();
        CHECK(v >= 0);
        sum += v;
    }
    CHECK(std::abs(p.at("other_ms").get<double>() - (p.at("total_ms").get<double>() - sum)) <= 1e-6);
    for (const char* k : {"steps", "writes", "readbacks", "replays", "demand_reads", "demand_bytes"}) {
        CAPTURE(k);
        CHECK(p.at(k).is_number_unsigned());
    }
    for (const char* k : kPhaseCounts) {
        CAPTURE(k);
        REQUIRE(p.contains(k));
        CHECK(p.at(k).is_number_unsigned());
    }
    for (const char* k :
         {"stream_reads", "stream_bytes", "stream_offline_bytes", "stream_joins", "demand_offline_bytes"}) {
        CAPTURE(k);
        CHECK(p.at(k).is_number_unsigned());
    }
    for (const char* k : {"stall_ms", "demand_queue_ms", "demand_read_ms", "stream_stall_ms", "stream_span_ms"}) {
        CAPTURE(k);
        CHECK(p.at(k).is_number());
    }
    REQUIRE(p.contains("demand_ms_p50"));  // null without demand reads
    CHECK((p.at("demand_ms_p50").is_number() || p.at("demand_ms_p50").is_null()));
    return p;
}

// For each of kPhaseCounts, the three phases sum to stats' field; with `tiers`, hot + host + offline = routed per
// phase (a backend whose picks add up: FakeBackend's do not, it has no Host Cache).
void check_phase_sums(const json& final_line, bool tiers) {
    const json& b = final_line.at("timings").at("breakdown");
    for (const char* k : kPhaseCounts) {
        CAPTURE(k);
        std::uint64_t sum = 0;
        for (const char* phase : {"prefill", "decode", "score"}) {
            sum += b.at(phase).at(k).get<std::uint64_t>();
        }
        CHECK(sum == final_line.at("stats").at(k).get<std::uint64_t>());
    }
    if (tiers) {
        for (const char* phase : {"prefill", "decode", "score"}) {
            CAPTURE(phase);
            const json& p = b.at(phase);
            CHECK(
                p.at("hot_picks").get<std::uint64_t>() + p.at("host_picks").get<std::uint64_t>() +
                    p.at("offline_picks").get<std::uint64_t>() ==
                p.at("routed_picks").get<std::uint64_t>());
        }
    }
}

// A phase's nine counts, in kPhaseCounts' order.
std::vector<std::uint64_t> phase_counts(const json& final_line, const std::string& phase) {
    const json& p = final_line.at("timings").at("breakdown").at(phase);
    std::vector<std::uint64_t> v;
    for (const char* k : kPhaseCounts) {
        v.push_back(p.at(k).get<std::uint64_t>());
    }
    return v;
}

const std::vector<std::uint64_t> kNoCounts(std::size(kPhaseCounts), 0);

double parts_ms(const json& p) {
    double sum = 0;
    for (const std::string_view name : ttiom::perf::kPartNames) {
        sum += p.at(std::string(name)).get<double>();
    }
    return sum;
}

// The texts of `id`'s token events, in order.
std::vector<std::string> texts(const Lines& out, const std::string& id) {
    std::vector<std::string> t;
    for (const json& e : of(out, "token", id)) {
        t.push_back(e.at("text").get<std::string>());
    }
    return t;
}

// The first n ids are printable ASCII bytes, one character each.
bool printable(const Ids& ids, std::size_t n) {
    return std::all_of(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n), [](std::int32_t id) {
        return id >= 3 + 32 && id < 3 + 127;
    });
}

// A request stopped at `stop`: its token texts join to the unstopped text before the stop's first occurrence, and
// no event contains the stop.
void check_trimmed(const Lines& out, const std::string& id, const std::string& unstopped, const std::string& stop) {
    const std::size_t at = unstopped.find(stop);
    REQUIRE(at != std::string::npos);
    CHECK(token_text(out, id) == unstopped.substr(0, at));
    for (const std::string& t : texts(out, id)) {
        CHECK(t.find(stop) == std::string::npos);
    }
}

}  // namespace

TEST_SUITE("requests") {
    TEST_CASE("startup: ready's fields, a request written before run is served, EOF ends with 0") {
        // FakeBackend's info() has kv_mib and cache_slots 0: these come from ModelInfo, not from constants.
        class Sized final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            ttiom::engine::ModelInfo info() const override {
                ttiom::engine::ModelInfo i = fake_.info();
                i.kv_mib = 96.5;
                i.cache_slots = 48;
                return i;
            }
        };
        EngineHarness h;
        Sized sized(h);
        h.send(gen("a", {{"tokens", bytes("hi")}, {"max_tokens", 2}}));
        h.close();
        h.start(&sized);
        CHECK(h.join() == 0);
        const Lines err = h.err().lines();
        const Lines ready = of(err, "ready");
        REQUIRE(ready.size() == 1);
        CHECK(ready[0].at("vocab") == 266);
        CHECK(ready[0].at("startup_ms").get<double>() >= 0);
        CHECK(ready[0].at("kv_mib") == 96.5);
        CHECK(ready[0].at("cache_slots") == 48);
        const Lines finals = of(h.out().lines(), "final", "a");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("finish_reason") == "length");
    }

    TEST_CASE("memory_ledger: one stderr line with the fields, type and t; FakeBackend writes none") {
        EngineHarness h;
        h.close();
        h.engine().memory_ledger({{"cap", 1073741824}, {"cap_source", "set"}, {"anonymous", 7}});
        h.start();
        CHECK(h.join() == 0);
        const Lines err = h.err().lines();
        const Lines ledger = of(err, "memory_ledger");
        REQUIRE(ledger.size() == 1);
        CHECK(ledger[0].at("cap") == 1073741824);
        CHECK(ledger[0].at("cap_source") == "set");
        CHECK(ledger[0].at("anonymous") == 7);
        CHECK(ledger[0].at("t").get<double>() >= 0);
        CHECK(ledger[0].size() == 5);
        CHECK(err.front().at("type") == "memory_ledger");  // FakeBackend wrote no other
    }

    TEST_CASE("generate: text and tokens give the same ids, pieces, recordings, stats and timings") {
        const Ids prompt = bytes("hello");
        const Ids expected = expected_ids(prompt, 8, greedy, -1);
        for (const bool as_text : {true, false}) {
            CAPTURE(as_text);
            EngineHarness h({"fake.eos_after=-1"});
            json fields{{"max_tokens", 8}, {"temperature", 0}};
            fields[as_text ? "text" : "tokens"] = as_text ? json("hello") : json(prompt);
            const Lines out = serve(h, {gen("a", fields)});
            CHECK(token_ids(out, "a") == expected);
            CHECK(token_text(out, "a") == decode(expected));
            const Lines finals = of(out, "final", "a");
            REQUIRE(finals.size() == 1);
            const json& f = finals[0];
            CHECK(f.at("finish_reason") == "length");
            CHECK(f.at("prompt_tokens") == 5);
            CHECK(f.at("completion_tokens") == 8);
            CHECK(out.back() == f);
            const auto rec = h.fake().record();
            CHECK(rec.resets == 1);
            REQUIRE(rec.prefills.size() == 1);
            CHECK(rec.prefills[0].tokens == 5);
            CHECK(rec.prefills[0].completed);
            REQUIRE(rec.windows.size() == 7);
            for (const auto& w : rec.windows) {
                CHECK(w.length == 1);
                CHECK_FALSE(w.all_logits);
            }
            const auto c = h.fake().counters();  // from 0 before the request
            const json& st = f.at("stats");
            CHECK(st.at("routed_picks") == c.routed_picks);
            CHECK(st.at("hot_picks") == c.hot_picks);
            CHECK(st.at("promotions") == c.promotions);
            CHECK(st.at("promotion_failures") == c.promotion_failures);
            CHECK(st.at("evictions") == c.evictions);
            CHECK(c.routed_picks > 0);
            check_phase_sums(f, false);
            for (const char* k :
                 {"host_picks",
                  "offline_picks",
                  "skipped_picks",
                  "substituted_picks",
                  "promotions_from_host",
                  "promotion_bytes",
                  "promotion_upload_ms",
                  "ssd_demand_bytes",
                  "ssd_promotion_bytes",
                  "ssd_prefetch_bytes",
                  "ssd_fill_bytes",
                  "ssd_cache_bytes",
                  "stall_ms"}) {
                CAPTURE(k);
                CHECK(st.at(k) == 0);  // FakeBackend has no Host Cache and no reader
            }
            for (const char* phase : {"prefill", "decode", "score"}) {
                CAPTURE(phase);
                const json p = check_phase(f, phase);
                for (const char* k :
                     {"stall_ms", "demand_reads", "demand_bytes", "demand_queue_ms", "demand_read_ms"}) {
                    CAPTURE(k);
                    CHECK(p.at(k) == 0);
                }
                CHECK(p.at("demand_ms_p50").is_null());  // no demand reads
            }
            for (const char* k :
                 {"queue_ms", "tokenize_ms", "prefill_ms", "decode_ms", "score_ms", "prefill_tok_s", "decode_tok_s"}) {
                CAPTURE(k);
                REQUIRE(f.at("timings").contains(k));
                CHECK(f.at("timings").at(k).get<double>() >= 0);
            }
            for (const json& t : of(out, "token", "a")) {
                CHECK(t.at("ms").get<double>() >= 0);
            }
        }
    }

    TEST_CASE("generate: a seed fixes the draw; without one, final.seed reproduces it") {
        const Ids prompt = bytes("seeded");
        EngineHarness h({"fake.eos_after=-1"});
        const json seeded{{"tokens", prompt}, {"max_tokens", 6}, {"temperature", 1}, {"seed", 7}};
        const json unseeded{{"tokens", prompt}, {"max_tokens", 6}, {"temperature", 1}};
        const Lines out = serve(h, {gen("a", seeded), gen("b", seeded), gen("c", unseeded)});
        const Ids expected = expected_ids(prompt, 6, {.temperature = 1, .seed = 7}, -1);
        CHECK(token_ids(out, "a") == expected);
        CHECK(token_ids(out, "b") == expected);
        CHECK(of(out, "final", "a")[0].at("seed") == 7);
        const std::uint64_t seed = of(out, "final", "c")[0].at("seed").get<std::uint64_t>();
        CHECK(token_ids(out, "c") == expected_ids(prompt, 6, {.temperature = 1, .seed = seed}, -1));
        EngineHarness again({"fake.eos_after=-1"});
        json reseeded = unseeded;
        reseeded["seed"] = seed;
        CHECK(token_ids(serve(again, {gen("c", reseeded)}), "c") == token_ids(out, "c"));
    }

    TEST_CASE("three requests in one write are served in order") {
        EngineHarness h;
        const json f{{"text", "abc"}, {"max_tokens", 3}};
        const Lines out = serve(h, {gen("r0", f), gen("r1", f), gen("r2", f)});
        std::vector<std::string> ids;
        for (const json& l : out) {
            ids.push_back(l.at("id").get<std::string>());
        }
        for (std::size_t k = 0; k + 1 < 3; ++k) {
            const std::string me = "r" + std::to_string(k), next = "r" + std::to_string(k + 1);
            const auto final_at = std::find_if(
                out.begin(), out.end(), [&](const json& l) { return l.at("type") == "final" && l.at("id") == me; });
            const auto first_next =
                std::find_if(out.begin(), out.end(), [&](const json& l) { return l.at("id") == next; });
            CHECK(final_at < first_next);
        }
        CHECK(of(out, "final").size() == 3);
    }

    TEST_CASE("cancel: a queued request ends at once, before the running one") {
        EngineHarness h({"fake.step_ms=10", "fake.eos_after=-1"});
        const Lines out = serve(
            h,
            {gen("a", {{"text", "x"}, {"max_tokens", 4}}), gen("b", {{"text", "y"}, {"max_tokens", 4}}), cancel("b")});
        const Lines finals = of(out, "final");
        REQUIRE(finals.size() == 2);
        CHECK(finals[0].at("id") == "b");
        CHECK(finals[0].at("finish_reason") == "cancel");
        CHECK(finals[0].at("completion_tokens") == 0);
        CHECK(finals[0].at("prompt_tokens") == 0);
        for (const char* phase : {"prefill", "decode", "score"}) {  // never started
            CAPTURE(phase);
            check_phase(finals[0], phase);
            CHECK(phase_counts(finals[0], phase) == kNoCounts);
        }
        CHECK(token_ids(out, "b").empty());
        CHECK(finals[1].at("id") == "a");
        CHECK(finals[1].at("finish_reason") == "length");
        CHECK(h.fake().record().resets == 1);
    }

    TEST_CASE("cancel: the running request ends within 2 tokens of the cancel") {
        EngineHarness h({"fake.step_ms=50", "fake.eos_after=-1"});
        h.start();
        h.send(gen("a", {{"text", "x"}, {"max_tokens", 1000}}));
        REQUIRE(h.out().wait_for([](const Lines& l) { return count_tokens(l) >= 1; }));
        const std::size_t before = count_tokens(h.out().lines());
        // The bound counts from when the reader handled the cancel, not from the send: a late wake of the test or
        // reader thread under load adds steps in between. The sentinel's unknown_cancel shows "a" was handled.
        h.send(cancel("a"));
        h.send(cancel("sentinel"));
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "warning").empty(); }));
        const std::size_t read_at = count_tokens(h.out().lines());
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final").empty(); }));
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        CHECK(count_tokens(out) >= before);
        CHECK(count_tokens(out) <= read_at + 2);
        const Lines warnings = of(h.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "unknown_cancel");
        CHECK(of(out, "final")[0].at("finish_reason") == "cancel");
        CHECK(of(out, "final")[0].at("completion_tokens") == count_tokens(out));
    }

    TEST_CASE("cancel: in an 8,192-token prefill of 256-token chunks it ends within 2 chunks; the next runs") {
        // Like engine_cancel's default check (002-ENGINE/ENGINE/MODEL): 50 ms per chunk, the cancel after a's first
        // chunk. The cancel follows an observed chunk, not a fixed delay: sent too early (a late wake of the Step
        // Thread under load), it would find "a" queued or in its start checks, with no prefill at all.
        EngineHarness h({"prefill.chunk_tokens=256", "fake.step_ms=50", "fake.eos_after=-1"});
        Ids prompt(8192);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(3 + i % 256);
        }
        json a = gen("a", {{"temperature", 0}, {"max_tokens", 1000}});
        a["tokens"] = prompt;
        h.start();
        h.send(a);
        REQUIRE(poll([&] { return !h.fake().record().chunks.empty(); }));
        const auto cancelled = std::chrono::steady_clock::now();
        // The bound counts from when the reader handled the cancel, not from the send: a late wake of the test or
        // reader thread under load adds chunks in between. The sentinel's unknown_cancel shows "a" was handled.
        h.send(cancel("a"));
        h.send(cancel("sentinel"));
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "warning").empty(); }));
        const std::size_t read_at = h.fake().record().chunks.size();
        REQUIRE(h.out().wait_for([](const Lines& l) { return has_final(l, "a"); }));
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cancelled).count();
        MESSAGE("final 'a' ", ms, " ms after the cancel, ", read_at, " chunks when it was read");
        h.send(gen("b", {{"text", "x"}, {"max_tokens", 1}}));
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines fa = of(out, "final", "a");
        REQUIRE(fa.size() == 1);
        CHECK(fa[0].at("finish_reason") == "cancel");
        CHECK(fa[0].at("completion_tokens") == 0);
        CHECK(of(out, "token", "a").empty());
        const Lines fb = of(out, "final", "b");
        REQUIRE(fb.size() == 1);
        CHECK(fb[0].at("finish_reason") == "length");
        CHECK(fb[0].at("completion_tokens") == 1);
        CHECK(of(out, "token", "b").size() == 1);
        // The cancel was seen inside the prefill, not after it.
        const auto prefills = h.fake().record().prefills;
        REQUIRE(prefills.size() == 2);
        CHECK(prefills[0].tokens == 8192);
        CHECK_FALSE(prefills[0].completed);
        CHECK(prefills[0].chunks >= 1);
        CHECK(prefills[0].chunks <= read_at + 2);
        CHECK(prefills[1].completed);
        const Lines warnings = of(h.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "unknown_cancel");
    }

    TEST_CASE("cancel: an unknown id gives unknown_cancel and changes nothing") {
        EngineHarness h;
        const Lines out = serve(h, {cancel("nobody"), gen("a", {{"text", "x"}, {"max_tokens", 2}})});
        const Lines warnings = of(h.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "unknown_cancel");
        REQUIRE(of(out, "final").size() == 1);
        CHECK(of(out, "final")[0].at("finish_reason") == "length");
        CHECK(of(h.err().lines(), "error").empty());
    }

    TEST_CASE("bad requests: each gets its response and the next request is served") {
        struct Row {
            std::string name, line;
            bool final;  // a final `error` too, not only the stderr `error`
            std::string code, field;
            std::vector<std::string> sets = {};
        };
        const auto g = [](const json& fields) { return gen("bad", fields).dump(); };
        const json ok{{"text", "x"}, {"max_tokens", 2}};
        std::vector<std::string> seventeen(17, "s");
        const std::vector<Row> rows = {
            {"invalid JSON", "{\"type\": \"generate\",", false, "bad_json", ""},
            {"a JSON array", "[1, 2]", false, "bad_json", ""},
            {"no id", json{{"type", "generate"}, {"text", "x"}}.dump(), false, "bad_request", "id"},
            {"an empty id", json{{"type", "generate"}, {"id", ""}, {"text", "x"}}.dump(), false, "bad_request", "id"},
            {"a 129-character id",
             json{{"type", "generate"}, {"id", std::string(129, 'i')}, {"text", "x"}}.dump(),
             false,
             "bad_request",
             "id"},
            {"a cancel with no id", json{{"type", "cancel"}}.dump(), false, "bad_request", "id"},
            {"a cancel with an extra field",
             json{{"type", "cancel"}, {"id", "x"}, {"text", "x"}}.dump(),
             false,
             "bad_request",
             "text"},
            {"unknown type", json{{"type", "embed"}, {"id", "bad"}}.dump(), true, "bad_request", "type"},
            {"unknown field", g({{"text", "x"}, {"colour", 1}}), true, "bad_request", "colour"},
            {"text and tokens", g({{"text", "x"}, {"tokens", {3}}}), true, "bad_request", "text"},
            {"neither text nor tokens", g(json::object()), true, "bad_request", "text"},
            {"empty tokens", g({{"tokens", json::array()}}), true, "bad_request", "tokens"},
            {"token id 266", g({{"tokens", {3, 266}}}), true, "bad_request", "tokens"},
            {"parts: an unknown special name",
             g({{"parts", json::array({"a", json{{"special", "<｜Foo｜>"}}})}}),
             true,
             "bad_request",
             "parts[1]"},
            {"parts: a normal token's text as a special name",
             g({{"parts", json::array({"a", json{{"special", "a"}}})}}),
             true,
             "bad_request",
             "parts[1]"},
            {"parts: only empty strings",
             g({{"parts", json::array({"", ""})}}),
             true,
             "bad_request",
             "parts: no tokens"},
            {"temperature -0.1", g({{"text", "x"}, {"temperature", -0.1}}), true, "bad_request", "temperature"},
            {"top_p 0", g({{"text", "x"}, {"top_p", 0}}), true, "bad_request", "top_p"},
            {"top_p 1.5", g({{"text", "x"}, {"top_p", 1.5}}), true, "bad_request", "top_p"},
            {"top_k -1", g({{"text", "x"}, {"top_k", -1}}), true, "bad_request", "top_k"},
            {"max_tokens 0", g({{"text", "x"}, {"max_tokens", 0}}), true, "bad_request", "max_tokens"},
            {"seed -1", g({{"text", "x"}, {"seed", -1}}), true, "bad_request", "seed"},
            {"17 stop strings", g({{"text", "x"}, {"stop", seventeen}}), true, "bad_request", "stop"},
        };
        for (const Row& row : rows) {
            CAPTURE(row.name);
            CAPTURE(row.line);
            EngineHarness h(row.sets);
            h.send(row.line + "\n");
            const Lines out = serve(h, {gen("ok", ok)});
            const Lines errors = of(h.err().lines(), "error");
            REQUIRE(errors.size() == 1);
            CHECK(errors[0].at("code") == row.code);
            CHECK(errors[0].at("message").get<std::string>().find(row.field) != std::string::npos);
            const Lines finals = of(out, "final");
            REQUIRE(finals.size() == (row.final ? 2 : 1));
            if (row.final) {
                CHECK(errors[0].at("id") == "bad");
                CHECK(finals[0].at("id") == "bad");
                CHECK(finals[0].at("finish_reason") == "error");
                CHECK(finals[0].at("error").at("code") == row.code);
                CHECK(finals[0].at("error").at("message") == errors[0].at("message"));
            }
            CHECK(finals.back().at("id") == "ok");
            CHECK(finals.back().at("finish_reason") == "length");
            CHECK(of(out, "token", "bad").empty());
            CHECK(h.fake().record().resets == 1);  // rejected requests never reach the backend
        }
    }

    TEST_CASE("parts: the same token events and prompt_tokens as the equivalent tokens or text prompt") {
        const json user{{"special", "<｜User｜>"}};
        // {parts prompt, the equivalent prompt}
        const std::vector<std::pair<json, json>> cases = {
            {{{"parts", json::array({"a", user, "b"})}}, {{"tokens", {100, 259, 101}}}},
            {{{"parts", json::array({"<｜User｜>"})}}, {{"tokens", bytes("<｜User｜>")}}},
            {{{"parts", json::array({"He", "llo"})}}, {{"text", "Hello"}}},
            {{{"parts", json::array({"Hello"})}}, {{"text", "Hello"}}},
        };
        EngineHarness h({"fake.eos_after=-1"});
        std::vector<json> lines;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            for (const auto& [prefix, prompt] : {std::pair{"p", cases[i].first}, std::pair{"r", cases[i].second}}) {
                json f{{"temperature", 0}, {"max_tokens", 5}};
                f.update(prompt);
                lines.push_back(gen(prefix + std::to_string(i), f));
            }
        }
        const Lines out = serve(h, lines);
        const auto events = [&](const std::string& id) {
            std::vector<std::pair<std::int32_t, std::string>> e;
            for (const json& t : of(out, "token", id)) {
                e.emplace_back(t.at("token").get<std::int32_t>(), t.at("text").get<std::string>());
            }
            return e;
        };
        for (std::size_t i = 0; i < cases.size(); ++i) {
            CAPTURE(cases[i].first.dump());
            const std::string p = "p" + std::to_string(i), r = "r" + std::to_string(i);
            REQUIRE(of(out, "final", p).size() == 1);
            CHECK(of(out, "final", p)[0].at("finish_reason") == "length");
            CHECK(events(p).size() == 5);
            CHECK(events(p) == events(r));
            CHECK(of(out, "final", p)[0].at("prompt_tokens") == of(out, "final", r)[0].at("prompt_tokens"));
        }
        CHECK(of(out, "final", "p1")[0].at("prompt_tokens") == 12);
        CHECK(of(out, "final", "p0")[0].at("prompt_tokens") == 3);
    }

    TEST_CASE("parts: count answers the generate's prompt_tokens, or the same bad_request") {
        const json user{{"special", "<｜User｜>"}};
        const std::vector<json> prompts = {
            json::array({"a", user, "b"}),
            json::array({"<｜User｜>"}),
            json::array({"He", "llo"}),
            json::array({"Hello"}),
            json::array({"a", json{{"special", "<｜Foo｜>"}}}),
            json::array({"a", json{{"special", "a"}}}),
            json::array({"", ""}),
        };
        EngineHarness h({"fake.eos_after=-1"});
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        std::string all;
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            all += json{{"type", "count"}, {"id", "c" + std::to_string(i)}, {"parts", prompts[i]}}.dump() + "\n";
            all += gen("g" + std::to_string(i), {{"parts", prompts[i]}, {"max_tokens", 1}}).dump() + "\n";
        }
        h.send(all);
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            CAPTURE(prompts[i].dump());
            const json c = of(out, "final", "c" + std::to_string(i)).at(0);
            const json g = of(out, "final", "g" + std::to_string(i)).at(0);
            CHECK(c.at("prompt_tokens") == g.at("prompt_tokens"));
            if (i < 4) {
                CHECK(c.at("finish_reason") == "done");
                CHECK(g.at("finish_reason") == "length");
            } else {
                CHECK(c.at("finish_reason") == "error");
                CHECK(c.at("error") == g.at("error"));
                CHECK(c.at("error").at("code") == "bad_request");
            }
        }
        CHECK(of(h.err().lines(), "error").size() == 6);  // one per rejected count and generate
    }

    TEST_CASE("special flag: on EOS token events only, absent on byte tokens") {
        {
            EngineHarness h({"fake.eos_after=2"});
            const Lines out = serve(h, {gen("a", {{"text", "x"}, {"temperature", 0}})});
            const Lines t = of(out, "token", "a");
            REQUIRE(t.size() == 3);
            CHECK_FALSE(t[0].contains("special"));
            CHECK_FALSE(t[1].contains("special"));
            CHECK(t[2].at("token") == 1);
            CHECK(t[2].at("special") == true);
        }
        {
            EngineHarness h({"fake.eos_after=0"});
            const Lines out =
                serve(h, {gen("a", {{"text", "x"}, {"temperature", 0}, {"ignore_eos", true}, {"max_tokens", 5}})});
            const Lines t = of(out, "token", "a");
            REQUIRE(t.size() == 5);
            for (const json& e : t) {
                CHECK(e.at("token") == 1);
                CHECK(e.at("special") == true);
            }
        }
        {
            // The engine passes the flag to the stop matcher: a special piece is never searched, so a stop of its
            // text never matches, and each event carries the piece whole.
            EngineHarness h({"fake.eos_after=0"});
            const Lines out = serve(
                h,
                {gen(
                    "a",
                    {{"text", "x"},
                     {"temperature", 0},
                     {"ignore_eos", true},
                     {"max_tokens", 5},
                     {"stop", {"<｜end▁of▁sentence｜>"}}})});
            const std::vector<std::string> t = texts(out, "a");
            REQUIRE(t.size() == 5);
            for (const std::string& e : t) {
                CHECK(e.ends_with("<｜end▁of▁sentence｜>"));
            }
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        }
    }

    TEST_CASE("bad requests: an arrival reject's final reports the request's seed, or one drawn at arrival") {
        EngineHarness h;
        const Lines out = serve(
            h,
            {gen("t", {{"text", "x"}, {"seed", 7}, {"temperature", -0.1}}),
             gen("u", {{"text", "x"}, {"seed", 7}, {"colour", 1}}),
             gen("d", {{"text", "x"}, {"temperature", -0.1}})});
        CHECK(of(out, "final", "t")[0].at("seed") == 7);
        CHECK(of(out, "final", "u")[0].at("seed") == 7);
        CHECK(of(out, "final", "d")[0].at("seed") != 0);  // 0 with probability 2^-64
    }

    TEST_CASE("bad requests: a duplicate of the running id gets a stderr error; that request ends normally") {
        EngineHarness h({"fake.step_ms=20", "fake.eos_after=-1"});
        h.start();
        h.send(gen("a", {{"text", "x"}, {"max_tokens", 4}}));
        REQUIRE(h.out().wait_for([](const Lines& l) { return count_tokens(l) >= 1; }));
        h.send(gen("a", {{"text", "y"}, {"max_tokens", 2}}));
        h.send(gen("ok", {{"text", "y"}, {"max_tokens", 2}}));
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("code") == "bad_request");
        CHECK(errors[0].at("id") == "a");
        REQUIRE(of(out, "final", "a").size() == 1);
        CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        CHECK(token_ids(out, "a").size() == 4);
        CHECK(of(out, "final", "ok")[0].at("finish_reason") == "length");
    }

    TEST_CASE("ending: EOS stops unless ignore_eos; max_tokens and the context give length") {
        const Ids prompt = bytes("eos");
        {
            EngineHarness h({"fake.eos_after=5"});
            const Lines out = serve(h, {gen("a", {{"tokens", prompt}, {"temperature", 0}})});
            const Ids ids = token_ids(out, "a");
            REQUIRE(ids.size() == 6);
            CHECK(ids == expected_ids(prompt, 6, greedy, 5));
            CHECK(ids.back() == 1);
            // The EOS's piece: its special text, after U+FFFD for any byte still held back.
            CHECK(of(out, "token", "a").back().at("text").get<std::string>().ends_with("<｜end▁of▁sentence｜>"));
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "stop");
            CHECK_FALSE(of(out, "final", "a")[0].contains("stop_text"));
        }
        {
            EngineHarness h({"fake.eos_after=5"});
            const Lines out = serve(
                h, {gen("a", {{"tokens", prompt}, {"temperature", 0}, {"ignore_eos", true}, {"max_tokens", 10}})});
            CHECK(token_ids(out, "a").size() == 10);
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        }
        for (const bool with_max : {false, true}) {
            CAPTURE(with_max);
            EngineHarness h({"context_length=64", "fake.eos_after=-1"});
            json f{{"tokens", bytes(std::string(60, 'p'))}, {"temperature", 0}};
            if (with_max) {
                f["max_tokens"] = 100;
            }
            const Lines out = serve(h, {gen("a", f)});
            CHECK(token_ids(out, "a").size() == 4);
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        }
    }

    TEST_CASE("ending: at context_length 131072 a 131,056-token prompt ends with length after 16 tokens") {
        // engine_128k's request at full size (LONG-CONTEXT); 131,072 tokens reach the context.
        EngineHarness h({"context_length=131072"});
        const auto prompt = [](std::size_t n) {
            Ids ids(n);
            for (std::size_t i = 0; i < n; ++i) {
                ids[i] = static_cast<std::int32_t>(3 + i % 256);
            }
            return ids;
        };
        const json f{{"temperature", 0}, {"max_tokens", 16}, {"ignore_eos", true}};
        json fits = gen("fits", f), over = gen("over", f);
        fits["tokens"] = prompt(131'056);
        over["tokens"] = prompt(131'072);
        const Lines out = serve(h, {fits, over});
        const Lines a = of(out, "final", "fits");
        REQUIRE(a.size() == 1);
        CHECK(a[0].at("finish_reason") == "length");
        CHECK(a[0].at("prompt_tokens") == 131'056);
        CHECK(a[0].at("completion_tokens") == 16);
        CHECK(of(out, "token", "fits").size() == 16);
        const Lines b = of(out, "final", "over");
        REQUIRE(b.size() == 1);
        CHECK(b[0].at("finish_reason") == "error");
        CHECK(b[0].at("error").at("code") == "context_length_exceeded");
        CHECK(b[0].at("prompt_tokens") == 131'072);
        CHECK(of(out, "token", "over").empty());
    }

    TEST_CASE("ending: a stop string spanning the 3rd and 4th tokens ends the run after the 4th") {
        // The prompt whose greedy tokens 1-4 are printable ASCII, so each piece is one character, with tokens 1-2
        // neither the stop's first character nor "never"'s, so neither is held.
        Ids prompt;
        for (char c = 'a'; c <= 'z' && prompt.empty(); ++c) {
            const Ids p = bytes(std::string("stop ") + c);
            const Ids ids = expected_ids(p, 8, greedy, -1);
            const std::string text = decode({ids.begin(), ids.begin() + 4});
            if (printable(ids, 4) && text.find(text.substr(2, 2)) == 2 &&
                text.find_first_of(std::string{text[2], 'n'}) == 2) {
                prompt = p;
            }
        }
        REQUIRE_FALSE(prompt.empty());
        const Ids ids = expected_ids(prompt, 8, greedy, -1);
        const std::string stop = decode({ids[2], ids[3]});
        EngineHarness h({"fake.eos_after=-1"});
        const Lines out = serve(
            h, {gen("a", {{"tokens", prompt}, {"temperature", 0}, {"stop", {"never", stop}}, {"max_tokens", 8}})});
        CHECK(token_ids(out, "a") == Ids(ids.begin(), ids.begin() + 4));
        CHECK(texts(out, "a") == std::vector<std::string>{decode({ids[0]}), decode({ids[1]}), "", ""});
        check_trimmed(out, "a", decode(ids), stop);
        const json f = of(out, "final", "a")[0];
        CHECK(f.at("finish_reason") == "stop");
        CHECK(f.at("stop_text") == stop);
    }

    TEST_CASE("stop: a held prefix that fails comes out with the next token, the held tail at length") {
        // Greedy tokens 1-4 printable, token 3's character not among tokens 1-2 and not token 4's; `x` a printable
        // character absent from the 8 tokens' text, so a stop of a character plus `x` is only ever held, never matched.
        Ids prompt;
        for (char c = 'a'; c <= 'z' && prompt.empty(); ++c) {
            for (char d = 'a'; d <= 'z' && prompt.empty(); ++d) {
                const Ids p = bytes(std::string("stop ") + c + d);
                const Ids ids = expected_ids(p, 8, greedy, -1);
                const std::string text = decode(ids);
                if (printable(ids, 4) && text.find(text[2]) == 2 && text[3] != text[2]) {
                    prompt = p;
                }
            }
        }
        REQUIRE_FALSE(prompt.empty());
        const Ids ids = expected_ids(prompt, 8, greedy, -1);
        const std::string text = decode(ids);
        char x = '!';
        while (text.find(x) != std::string::npos) {
            ++x;
        }
        REQUIRE(x < 127);
        {
            EngineHarness h({"fake.eos_after=-1"});
            const std::string stop = text.substr(2, 1) + x;
            const Lines out =
                serve(h, {gen("a", {{"tokens", prompt}, {"temperature", 0}, {"stop", {stop}}, {"max_tokens", 8}})});
            const std::vector<std::string> t = texts(out, "a");
            REQUIRE(t.size() == 8);
            CHECK(t[0] == decode({ids[0]}));
            CHECK(t[1] == decode({ids[1]}));
            CHECK(t[2].empty());
            CHECK(t[3] == decode({ids[2], ids[3]}));
            CHECK(token_text(out, "a") == text);
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        }
        {
            constexpr std::size_t n = 4;  // tokens 1-n are one character each
            EngineHarness h({"fake.eos_after=-1"});
            const std::string stop = text.substr(n - 1, 1) + x;
            const Lines out =
                serve(h, {gen("a", {{"tokens", prompt}, {"temperature", 0}, {"stop", {stop}}, {"max_tokens", n}})});
            CHECK(texts(out, "a").size() == n);
            CHECK(token_text(out, "a") == decode({ids.begin(), ids.begin() + n}));
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
        }
    }

    TEST_CASE("reproducible mode: greedy with seed 0, one sampling_overridden, blocking load before ready, no save") {
        EngineHarness h({"reproducible=true", "fake.eos_after=-1"});
        CHECK(h.config().get_bool("placement.profile.shipped_only"));
        CHECK(h.config().source("placement.profile.shipped_only") == ttiom::engine::Source::reproducible);
        const Ids prompt = bytes("repro");
        const Lines out = serve(
            h,
            {gen("a", {{"tokens", prompt}, {"temperature", 0.8}, {"seed", 5}, {"max_tokens", 6}}),
             gen("b", {{"tokens", prompt}, {"temperature", 0}, {"max_tokens", 6}})});
        CHECK(token_ids(out, "a") == expected_ids(prompt, 6, greedy, -1));
        CHECK(token_ids(out, "a") == token_ids(out, "b"));
        const json f = of(out, "final", "a")[0];
        CHECK(f.at("seed") == 0);
        CHECK(f.at("reproducible") == true);
        const Lines err = h.err().lines();
        const Lines warnings = of(err, "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "sampling_overridden");
        const auto rec = h.fake().record();
        CHECK(rec.initial_loads == std::vector<bool>{true});
        CHECK(rec.save_calls == 0);
        const auto at = [&](std::string_view type) {
            return std::find_if(err.begin(), err.end(), [&](const json& l) { return l.at("type") == type; });
        };
        CHECK(at("cache_loaded") < at("ready"));
        CHECK(at("ready") != err.end());
    }

    TEST_CASE("default mode: load_initial_experts without waiting, after ready") {
        EngineHarness h;
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "cache_loaded").empty(); }));
        h.close();
        CHECK(h.join() == 0);
        const Lines err = h.err().lines();
        CHECK(h.fake().record().initial_loads == std::vector<bool>{false});
        const auto at = [&](std::string_view type) {
            return std::find_if(err.begin(), err.end(), [&](const json& l) { return l.at("type") == type; });
        };
        CHECK(at("ready") < at("cache_loaded"));
        CHECK(of(err, "cache_loaded").size() == 1);
    }

    TEST_CASE("saves: after each request that reached the backend and at EOF; none for a queued cancel") {
        EngineHarness h({"fake.step_ms=20", "fake.eos_after=-1"});
        SaveRecorder rec(h, true);
        h.start(&rec);
        const json short_run{{"text", "x"}, {"max_tokens", 2}};
        h.send(
            gen("a", {{"text", "x"}, {"max_tokens", 1000}}).dump() + "\n" + gen("b", short_run).dump() + "\n" +
            gen("d", short_run).dump() + "\n" + gen("c", short_run).dump() + "\n" + cancel("d").dump() + "\n");
        REQUIRE(h.out().wait_for([](const Lines& l) { return count_tokens(l) >= 1; }));
        h.send(cancel("a"));
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "final").size() == 4; }));
        h.close();
        CHECK(h.join() == 0);
        CHECK(rec.last_finals() == std::vector<std::string>{"a", "b", "c", "c"});
        CHECK(h.fake().record().saves == 4);
        CHECK(of(h.out().lines(), "final", "d")[0].at("finish_reason") == "cancel");
        CHECK(of(h.out().lines(), "final", "a")[0].at("finish_reason") == "cancel");
        CHECK(of(h.err().lines(), "warning").empty());
    }

    TEST_CASE("saves: none for a read-only or a shipped-only profile; a failed save warns and the loop goes on") {
        for (const char* set : {"placement.profile.read_only=true", "placement.profile.shipped_only=true"}) {
            CAPTURE(set);
            EngineHarness h({set});
            serve(h, {gen("a", {{"text", "x"}, {"max_tokens", 2}})});
            CHECK(h.fake().record().save_calls == 0);
        }
        EngineHarness h;
        SaveRecorder rec(h, false);
        const json f{{"text", "x"}, {"max_tokens", 2}};
        h.send(gen("a", f).dump() + "\n" + gen("b", f).dump() + "\n");
        h.close();
        h.start(&rec);
        CHECK(h.join() == 0);
        CHECK(of(h.out().lines(), "final").size() == 2);
        const Lines warnings = of(h.err().lines(), "warning");
        CHECK(warnings.size() == 3);
        for (const json& w : warnings) {
            CHECK(w.at("code") == "profile_save_failed");
        }
    }

    TEST_CASE("fail from another thread: finals error running first, then queue order, then fatal, then silence") {
        EngineHarness h({"fake.step_ms=50", "fake.eos_after=-1"});
        h.start();
        const json f{{"text", "x"}, {"max_tokens", 1000}};
        h.send(gen("a", f).dump() + "\n" + gen("b", f).dump() + "\n" + gen("c", f).dump() + "\n");
        REQUIRE(h.out().wait_for([](const Lines& l) { return count_tokens(l) >= 1; }));
        h.engine().fail(5, "step_timeout", "a step made no progress");
        h.engine().fail(3, "startup_failed", "a later call is ignored");
        CHECK(h.join() == 5);
        const Lines out = h.out().lines();
        const Lines err = h.err().lines();
        const Lines finals = of(out, "final");
        REQUIRE(finals.size() == 3);
        CHECK(finals[0].at("id") == "a");
        CHECK(finals[1].at("id") == "b");
        CHECK(finals[2].at("id") == "c");
        for (const json& fin : finals) {
            CHECK(fin.at("finish_reason") == "error");
            CHECK(fin.at("error").at("code") == "step_timeout");
        }
        CHECK(finals[0].at("completion_tokens").get<std::size_t>() >= 1);
        CHECK(finals[0].at("completion_tokens") == token_ids(out, "a").size());
        CHECK(out.back() == finals[2]);
        REQUIRE(of(err, "fatal").size() == 1);
        CHECK(err.back().at("type") == "fatal");
        CHECK(err.back().at("code") == "step_timeout");
        h.engine().warning("promotion_failed", "after the fail");
        CHECK(h.out().lines().size() == out.size());
        CHECK(h.err().lines().size() == err.size());
        CHECK(h.fake().record().save_calls == 0);
    }

    TEST_CASE("fail while a token line is being written: the final counts exactly the token lines written") {
        // Regression: the token line was written before its count was published, so a fail() between the two
        // (the test thread seeing the line, or the watchdog) reported completion_tokens 0 after one token.
        EngineHarness h({"fake.eos_after=-1"});
        // stdout's third line, a's first token, after its progress at admission and after its one-row prompt
        h.out().slow_next_line(std::chrono::milliseconds(300), 2);
        h.start();
        h.send(gen("a", {{"text", "x"}, {"max_tokens", 1000}}));
        REQUIRE(h.out().wait_slow_started());
        h.engine().fail(5, "step_timeout", "a step made no progress");
        CHECK(h.join() == 5);
        const Lines out = h.out().lines();
        const Lines finals = of(out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("finish_reason") == "error");
        CHECK(token_ids(out, "a").size() >= 1);
        CHECK(finals[0].at("completion_tokens") == token_ids(out, "a").size());
    }

    TEST_CASE("fail before run: finals error for the queued requests and a fatal; run makes no backend call") {
        EngineHarness h;
        h.engine().start_input();
        const json f{{"text", "x"}, {"max_tokens", 2}};
        h.send(gen("a", f).dump() + "\n" + gen("b", f).dump() + "\n" + cancel("marker").dump() + "\n");
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "warning").empty(); }));  // both queued
        h.engine().fail(3, "startup_failed", "no device");
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 2);
        CHECK(finals[0].at("id") == "a");
        CHECK(finals[1].at("id") == "b");
        CHECK(finals[1].at("finish_reason") == "error");
        CHECK(of(h.err().lines(), "fatal").size() == 1);
        h.start();
        CHECK(h.join() == 3);
        CHECK(h.fake().record().initial_loads.empty());
        CHECK(h.fake().record().resets == 0);
        CHECK(of(h.err().lines(), "ready").empty());
    }

    TEST_CASE("a backend exception: finals error, fatal backend_error, exit 4, no save") {
        EngineHarness h({"fake.throw_at_step=2", "fake.step_ms=10", "fake.eos_after=-1"});
        const json f{{"text", "x"}, {"max_tokens", 10}};
        // Both queued before run(): fail() gives finals to queued requests only, not to lines still unread.
        REQUIRE(h.queue({gen("a", f), gen("b", f)}));
        h.start();
        CHECK(h.join() == 4);
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 2);
        CHECK(finals[0].at("id") == "a");
        CHECK(finals[0].at("error").at("code") == "backend_error");
        CHECK(finals[1].at("id") == "b");
        const Lines fatal = of(h.err().lines(), "fatal");
        REQUIRE(fatal.size() == 1);
        CHECK(fatal[0].at("code") == "backend_error");
        CHECK(fatal[0].at("message").get<std::string>().find("throw_at_step") != std::string::npos);
        CHECK(h.fake().record().save_calls == 0);
    }

    TEST_CASE("request_stop: the running and queued requests end with cancel, then the exit save, run returns 0") {
        EngineHarness h({"fake.step_ms=50", "fake.eos_after=-1"});
        SaveRecorder rec(h, true);
        h.start(&rec);
        const json f{{"text", "x"}, {"max_tokens", 1000}};
        h.send(gen("a", f).dump() + "\n" + gen("b", f).dump() + "\n");
        REQUIRE(h.out().wait_for([](const Lines& l) { return count_tokens(l) >= 1; }));
        h.engine().request_stop();
        CHECK(h.join() == 0);  // stdin still open
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 2);
        CHECK(finals[0].at("id") == "b");
        CHECK(finals[0].at("finish_reason") == "cancel");
        CHECK(finals[1].at("id") == "a");
        CHECK(finals[1].at("finish_reason") == "cancel");
        // One save after the cancelled running request's final (it reached the backend), one at exit.
        CHECK(h.fake().record().saves == 2);
        CHECK(rec.last_finals() == std::vector<std::string>{"a", "a"});
    }

    TEST_CASE("fail from another thread during the exit save: run returns only after the fatal is written") {
        // Regression (Review R1-1): run read the atomic `failed` and returned while fail() was still writing.
        class FailInSave final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            ~FailInSave() override {
                if (failer_.joinable()) {
                    failer_.join();
                }
            }
            FailInSave(const FailInSave&) = delete;
            FailInSave& operator=(const FailInSave&) = delete;
            bool save_profile() override {
                h_.err().slow_next_line(std::chrono::milliseconds(300));
                failer_ = std::thread([this] { h_.engine().fail(5, "step_timeout", "during the exit save"); });
                CHECK(h_.err().wait_slow_started());  // fail() is inside its fatal's write
                return fake_.save_profile();
            }

        private:
            std::thread failer_;
        };
        EngineHarness h;
        FailInSave backend(h);
        h.start(&backend);
        // The async cache_loaded and host_cache_loaded (FakeBackend's, right after it) must not be the slow line.
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "host_cache_loaded").empty(); }));
        h.close();
        CHECK(h.join() == 5);
        const Lines err = h.err().lines();
        REQUIRE(!err.empty());
        CHECK(err.back().at("type") == "fatal");
        CHECK(err.back().at("code") == "step_timeout");
    }

    TEST_CASE("fail during the prefill: the running request's final error reports its prompt length") {
        class FailInPrefill final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            bool prefill(std::span<const std::int32_t> ids, const ttiom::engine::Progress& p) override {
                h_.engine().fail(5, "step_timeout", "in the prefill");
                return fake_.prefill(ids, p);
            }
        };
        EngineHarness h;
        FailInPrefill backend(h);
        h.send(gen("a", {{"text", "hello"}, {"max_tokens", 2}}));
        h.close();
        h.start(&backend);
        CHECK(h.join() == 5);
        const Lines finals = of(h.out().lines(), "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("finish_reason") == "error");
        CHECK(finals[0].at("prompt_tokens") == 5);
        CHECK(finals[0].at("completion_tokens") == 0);
    }

    TEST_CASE("a failing stdout is handled as request_stop") {
        EngineHarness h({"fake.eos_after=-1"}, {.out_fails_after = 3});
        h.start();
        h.send(gen("a", {{"text", "x"}, {"max_tokens", 100000}}));
        CHECK(h.join() == 0);  // stdin still open
        CHECK(h.out().raw().size() == 3);
        CHECK(h.fake().record().windows.size() < 100);
    }

    TEST_CASE("layer skip: each chunk's full_from follows the plan; score never skips; the diag sums it") {
        // Tail 100 at chunk 64: a 300-token prompt is fed 64, 64, 64, 64, 44 with 300, 236, 172, 108, 44 rows left;
        // a chunk skips while 100 rows are left after it.
        const std::vector<std::size_t> skipping{64, 64, 64, 0, 0};
        Ids prompt(300);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(3 + i % 200);
        }
        for (const bool on : {true, false}) {
            CAPTURE(on);
            EngineHarness h({"prefill.chunk_tokens=64", std::string("prefill.layer_skip=") + (on ? "true" : "false")});
            Forwarding backend(h);
            backend.info_layer_skip_tail = on ? 100 : 0;  // ModelInfo::layer_skip_tail: 0 with the key off
            json a = gen("a", {{"temperature", 0}, {"max_tokens", 2}});
            a["tokens"] = prompt;
            json b = gen("b", {{"temperature", 0}, {"max_tokens", 2}});
            b["tokens"] = Ids(prompt.begin(), prompt.begin() + 100);  // P <= T: nothing skips
            h.send(a);
            h.send(b);
            h.send(json{{"type", "score"}, {"id", "s"}, {"tokens", prompt}});
            h.close();
            h.start(&backend);
            CHECK(h.join() == 0);
            // a's five chunks, then b's two (64 + 36); the score request makes no prefill call.
            std::vector<std::size_t> expected = on ? skipping : std::vector<std::size_t>(5, 0);
            expected.insert(expected.end(), {0, 0});
            CHECK(backend.full_froms == expected);
            Lines diags;
            const Lines err = h.err().lines();
            std::copy_if(err.begin(), err.end(), std::back_inserter(diags), [](const json& l) {
                return l.at("type") == "diag" && l.contains("prompt_tokens");
            });
            REQUIRE(diags.size() == 2);
            CHECK(diags[0].at("id") == "a");
            CHECK(diags[0].at("prefill_skipped_rows") == (on ? 192 : 0));
            CHECK(diags[1].at("prefill_skipped_rows") == 0);
            CHECK(of(h.out().lines(), "final", "s").size() == 1);
        }
    }

    TEST_CASE("layer skip under Prefill Sweeps: a sweep call never skips, a chunk call still does") {
        // Tail 100 at chunk 64, sweep_tokens 256. Alone, a 700-token prompt is fed as sweeps of 256, 256 and 188 rows,
        // which run every layer though the first two end before P − T (the reach of a prompt over sweep_tokens + T).
        // Beside a decoding request (sessions 2), the turns while it has parts ready are 64-row chunks, and those
        // that end at or before P − T skip. Which turns those are depends on when the reader admits it (load): every
        // call keeps the rule; host_engine_sessions' sweep-rule simulation pins the mix.
        Ids prompt(700);
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            prompt[i] = static_cast<std::int32_t>(3 + i % 200);
        }
        {
            EngineHarness h({"prefill.chunk_tokens=64", "prefill.sweep_tokens=256", "prefill.layer_skip=true"});
            Forwarding backend(h);
            backend.info_layer_skip_tail = 100;
            json a = gen("a", {{"temperature", 0}, {"max_tokens", 2}});
            a["tokens"] = prompt;
            h.send(a);
            h.close();
            h.start(&backend);
            CHECK(h.join() == 0);
            CHECK(backend.prefill_rows == std::vector<std::size_t>{256, 256, 188});
            CHECK(backend.full_froms == std::vector<std::size_t>{0, 0, 0});
            CHECK(of(h.out().lines(), "final", "a").at(0).at("finish_reason") == "length");
        }
        {
            EngineHarness h(
                {"prefill.chunk_tokens=64",
                 "prefill.sweep_tokens=256",
                 "prefill.layer_skip=true",
                 "sessions=2",
                 "fake.eos_after=-1"});
            Forwarding backend(h);
            backend.info_layer_skip_tail = 100;
            json d = gen("d", {{"temperature", 0}, {"max_tokens", 4}});
            d["tokens"] = Ids{5, 6};
            json a = gen("a", {{"temperature", 0}, {"max_tokens", 2}});
            a["tokens"] = prompt;
            h.send(a);  // session 0, the one Forwarding prefills; d at 1 feeds by parts
            h.send(d);
            h.close();
            h.start(&backend);
            CHECK(h.join() == 0);
            REQUIRE(backend.prefill_rows.size() == backend.full_froms.size());
            std::size_t at = 0, skipped = 0, sweeps = 0;
            for (std::size_t i = 0; i < backend.prefill_rows.size(); ++i) {
                const std::size_t n = backend.prefill_rows[i], from = backend.full_froms[i];
                CAPTURE(i);
                if (n > 64) {
                    CHECK(from == 0);
                    ++sweeps;
                } else {
                    CHECK(from == (at + n + 100 <= prompt.size() ? n : 0));
                }
                skipped += from;
                at += n;
            }
            CHECK(at == prompt.size());
            MESSAGE("beside a decoding request: ", sweeps, " sweeps, ", skipped, " rows skipped");
            Lines diags;
            const Lines err = h.err().lines();
            std::copy_if(err.begin(), err.end(), std::back_inserter(diags), [](const json& l) {
                return l.at("type") == "diag" && l.contains("prompt_tokens") && l.at("id") == "a";
            });
            REQUIRE(diags.size() == 1);
            CHECK(diags[0].at("prefill_skipped_rows") == skipped);
        }
    }

    TEST_CASE("stderr: t on every line, code and message on warnings and errors; promotion_failed; diag per level") {
        for (const char* level : {"info", "warning"}) {
            CAPTURE(level);
            EngineHarness h({std::string("log.level=") + level, "fake.warn_at_step=1"});
            const json f{{"text", "x"}, {"max_tokens", 3}};
            const Lines out = serve(h, {gen("a", f), gen("b", f), json{{"type", "generate"}}});
            CHECK(of(out, "final", "a")[0].at("finish_reason") == "length");
            const Lines err = h.err().lines();
            for (const json& l : err) {
                CAPTURE(l.dump());
                CHECK(l.contains("t"));
                if (l.at("type") == "warning" || l.at("type") == "error") {
                    CHECK(l.at("code").is_string());
                    CHECK(l.at("message").is_string());
                }
            }
            const Lines warnings = of(err, "warning");
            REQUIRE(warnings.size() == 1);
            CHECK(warnings[0].at("code") == "promotion_failed");
            CHECK(of(err, "error").size() == 1);
            Lines diags;
            std::copy_if(err.begin(), err.end(), std::back_inserter(diags), [](const json& l) {
                return l.at("type") == "diag" && !l.contains("perf_writes");
            });
            if (std::string_view(level) == "info") {
                CHECK(of(err, "diag").size() == 6);  // and per request a perf_writes per phase: prefill, decode
                REQUIRE(diags.size() == 2);
                CHECK(diags[0].at("id") == "a");
                CHECK(diags[0].at("prompt_tokens") == 1);
                CHECK(diags[0].at("completion_tokens") == 3);
                CHECK(diags[0].at("hot_share") == 0.5);
                CHECK(diags[0].contains("prefill_tok_s"));
                CHECK(diags[0].contains("decode_tok_s"));
            } else {
                CHECK(diags.empty());
            }
        }
    }

    TEST_CASE("breakdown: every final carries the three phases; counts per step; zeros where nothing ran") {
        EngineHarness h({"fake.eos_after=-1", "fake.step_ms=1", "prefill.chunk_tokens=32"});
        const Ids prompt(70, 7);  // 3 chunks
        const Lines out = serve(
            h,
            {gen("g", {{"tokens", prompt}, {"max_tokens", 4}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(20, 9)}},
             gen("r", {{"tokens", Ids{9999}}})});

        const json g = of(out, "final", "g").at(0);
        const json pre = check_phase(g, "prefill");
        CHECK(pre.at("steps") == 3);
        CHECK(pre.at("writes") == 3);
        CHECK(pre.at("readbacks") == 0);
        CHECK(pre.at("replays") == 0);
        CHECK(pre.at("device_a_ms").get<double>() >= 3.0);  // 3 sleeps of fake.step_ms
        CHECK(pre.at("dispatch_ms").get<double>() > 0);
        const json dec = check_phase(g, "decode");
        CHECK(dec.at("steps") == 3);      // windows after the first sample
        CHECK(dec.at("readbacks") == 4);  // one per sample, the first included
        CHECK(dec.at("device_a_ms").get<double>() >= 3.0);
        CHECK(dec.at("sampling_ms").get<double>() > 0);
        const json none = check_phase(g, "score");
        CHECK(none.at("steps") == 0);
        CHECK(none.at("total_ms") == 0.0);
        CHECK(parts_ms(none) == 0.0);
        check_phase_sums(g, false);

        const json sc = of(out, "final", "s").at(0);
        CHECK(check_phase(sc, "prefill").at("steps") == 0);
        CHECK(check_phase(sc, "decode").at("steps") == 0);
        const json score = check_phase(sc, "score");
        CHECK(score.at("steps") == 2);                     // 19 rows in windows of 16
        CHECK(score.at("sampling_ms").get<double>() > 0);  // the engine's score rows
        check_phase_sums(sc, false);

        const json r = of(out, "final", "r").at(0);  // rejected before the backend
        for (const char* phase : {"prefill", "decode", "score"}) {
            CAPTURE(phase);
            const json p = check_phase(r, phase);
            CHECK(p.at("steps") == 0);
            CHECK(p.at("other_ms") == 0.0);
            CHECK(phase_counts(r, phase) == kNoCounts);
        }
    }

    TEST_CASE("stats and breakdown: the miss path's counters as request deltas; picks, bytes and stall per phase") {
        // Totals that grow with every prefill and window call, from a non-zero start: counters() as the engine's
        // lifetime totals (other Sessions' rows included), session_picks() as this Session's since its reset, its
        // tiers adding up to routed_picks. end_prompt and sample are charged calls that change nothing.
        class Scripted final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            using Forwarding::prefill;
            using Forwarding::window;
            void reset(std::int32_t session) override {
                Forwarding::reset(session);
                own_calls_.at(static_cast<std::size_t>(session)) = 0;
                own_stall_.at(static_cast<std::size_t>(session)) = 0;
            }
            void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
                Forwarding::prefill(session, ids, full_from);
                ++own_calls_.at(static_cast<std::size_t>(session));
                own_stall_.at(static_cast<std::size_t>(session)) += prefill_step().stall_ms;
                bump(prefill_step());
            }
            void window(std::span<const ttiom::engine::Part> parts) override {
                Forwarding::window(parts);
                for (const ttiom::engine::Part& p : parts) {  // one part per Session
                    ++own_calls_.at(static_cast<std::size_t>(p.session));
                    // The step's stall split: alone the whole; shared, Session 0 a quarter and Session 1 the rest.
                    own_stall_.at(static_cast<std::size_t>(p.session)) +=
                        window_step().stall_ms * (parts.size() == 1 ? 1.0 : (p.session == 0 ? 0.25 : 0.75));
                }
                bump(window_step());
            }
            ttiom::engine::Counters counters() const override {
                ttiom::engine::Counters c = fake_.counters();
                c.host_picks = 5000 + (100 * calls_);
                c.offline_picks = 7000 + (50 * calls_);
                c.ssd_demand_bytes = 1'000'000 + (4096 * calls_);
                c.ssd_promotion_bytes = 2'000'000 + (8192 * calls_);
                c.ssd_prefetch_bytes = 3'000'000 + (16384 * calls_);
                c.ssd_fill_bytes = 4'000'000 + (32768 * calls_);
                c.ssd_cache_bytes = 6'000'000 + (131072 * calls_);
                c.promotions_from_host = 9000 + (3 * calls_);
                c.promotion_bytes = 5'000'000 + (65536 * calls_);
                c.promotion_upload_ms = 100.0 + (0.5 * static_cast<double>(calls_));
                c.skipped_picks = 11000 + calls_;  // engine-wide: finals take the session's own
                c.substituted_picks = 13000 + calls_;
                return c;
            }
            ttiom::engine::Picks session_picks(std::int32_t session) const override {
                ttiom::engine::Picks p = fake_.session_picks(session);
                const std::uint64_t own = own_calls_.at(static_cast<std::size_t>(session));
                p.host_picks = 7 * own;
                p.offline_picks = 3 * own;
                p.skipped_picks = 2 * own;
                p.substituted_picks = own;
                p.stall_ms = own_stall_.at(static_cast<std::size_t>(session));
                p.hot_picks = p.routed_picks - p.host_picks - p.offline_picks;  // ≥ 240 routed per own call
                return p;
            }
            ttiom::perf::Totals breakdown() const override { return fake_.breakdown() + extra_; }

            static ttiom::perf::Totals prefill_step() {
                ttiom::perf::Totals t;
                t.stall_ms = 2.5;
                t.stream_reads = 2;
                t.stream_bytes = 8192;
                t.stream_offline_bytes = 8192;
                t.stream_joins = 1;
                t.stream_stall_ms = 1.5;
                t.stream_span_ms = 6.0;
                t.demand_reads = 3;
                t.demand_bytes = 12288;
                t.demand_queue_ms = 0.5;
                t.demand_read_ms = 1.25;
                for (const double ms : {0.3, 0.55, 0.9}) {  // the three reads' latencies, Σ queue + read
                    t.demand_ms.add(ms);
                }
                return t;
            }
            static ttiom::perf::Totals window_step() {
                ttiom::perf::Totals t;
                t.stall_ms = 1.0;
                t.demand_reads = 1;
                t.demand_bytes = 4096;
                t.demand_offline_bytes = 4096;
                t.demand_queue_ms = 0.25;
                t.demand_read_ms = 0.75;
                t.demand_ms.add(1.0);
                t.demand_ms_uploading.add(1.0);  // submitted during an upload
                return t;
            }

        private:
            void bump(const ttiom::perf::Totals& t) {
                ++calls_;
                extra_ = extra_ + t;
            }
            std::uint64_t calls_ = 1;  // from 1: the totals start non-zero
            std::array<std::uint64_t, 2> own_calls_{};
            std::array<double, 2> own_stall_{};
            ttiom::perf::Totals extra_ = prefill_step();
        };

        EngineHarness h({"fake.eos_after=-1", "prefill.chunk_tokens=32"});
        Scripted scripted(h);
        h.send(gen("g", {{"tokens", Ids(40, 5)}, {"max_tokens", 4}}));         // 2 chunks, then 3 decode windows
        h.send(json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(20, 9)}});  // 2 score windows
        h.close();
        h.start(&scripted);
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();

        // A phase's nine counts from the script: `rows` of the request's own rows and `own` of its bumping calls,
        // `calls` bumping calls in all (every Session's) since its previous charged call, each `one` step.
        const auto expected = [](std::uint64_t rows, std::uint64_t own, std::uint64_t calls) {
            const std::uint64_t routed = 240 * rows, host = 7 * own, offline = 3 * own;
            return std::vector<std::uint64_t>{
                routed,
                routed - host - offline,
                host,
                offline,
                4096 * calls,
                8192 * calls,
                16384 * calls,
                32768 * calls,
                131072 * calls};
        };

        const auto check_final = [](const json& f, std::uint64_t calls, double stall, double own_stall) {
            const json& st = f.at("stats");
            CHECK(st.at("host_picks") == 7 * calls);
            CHECK(st.at("offline_picks") == 3 * calls);
            CHECK(st.at("skipped_picks") == 2 * calls);
            CHECK(st.at("substituted_picks") == calls);
            CHECK(st.at("ssd_demand_bytes") == 4096 * calls);
            CHECK(st.at("ssd_promotion_bytes") == 8192 * calls);
            CHECK(st.at("ssd_prefetch_bytes") == 16384 * calls);
            CHECK(st.at("ssd_fill_bytes") == 32768 * calls);
            CHECK(st.at("ssd_cache_bytes") == 131072 * calls);
            CHECK(st.at("promotions_from_host") == 3 * calls);
            CHECK(st.at("promotion_bytes") == 65536 * calls);  // lifetime deltas, as promotions
            CHECK(st.at("promotion_upload_ms").get<double>() == doctest::Approx(0.5 * static_cast<double>(calls)));
            CHECK(st.at("stall_ms").get<double>() == doctest::Approx(stall));
            CHECK(st.at("own_stall_ms").get<double>() == doctest::Approx(own_stall));
        };
        // demand_ms_p50: within 2^(1/64) of the phase's median (sample ceil(n/2)), null without demand reads.
        const auto check_p50 = [](const json& p, std::optional<double> median, const char* key = "demand_ms_p50") {
            const json& v = p.at(key);
            if (!median) {
                CHECK(v.is_null());
                return;
            }
            REQUIRE(v.is_number());
            const double tol = std::pow(2.0, 1.0 / 64) * (1 + 1e-12);
            CHECK(v.get<double>() <= *median * tol);
            CHECK(v.get<double>() >= *median / tol);
        };
        const auto check_counts = [](const json& p, std::uint64_t steps, const ttiom::perf::Totals& one) {
            CHECK(p.at("stream_reads") == one.stream_reads * steps);
            CHECK(p.at("stream_bytes") == one.stream_bytes * steps);
            CHECK(p.at("stream_offline_bytes") == one.stream_offline_bytes * steps);
            CHECK(p.at("stream_joins") == one.stream_joins * steps);
            CHECK(
                p.at("stream_stall_ms").get<double>() ==
                doctest::Approx(one.stream_stall_ms * static_cast<double>(steps)));
            CHECK(
                p.at("stream_span_ms").get<double>() ==
                doctest::Approx(one.stream_span_ms * static_cast<double>(steps)));
            CHECK(p.at("stall_ms").get<double>() == doctest::Approx(one.stall_ms * static_cast<double>(steps)));
            CHECK(p.at("demand_reads") == one.demand_reads * steps);
            CHECK(p.at("demand_bytes") == one.demand_bytes * steps);
            CHECK(p.at("demand_offline_bytes") == one.demand_offline_bytes * steps);
            CHECK(
                p.at("demand_queue_ms").get<double>() ==
                doctest::Approx(one.demand_queue_ms * static_cast<double>(steps)));
            CHECK(
                p.at("demand_read_ms").get<double>() ==
                doctest::Approx(one.demand_read_ms * static_cast<double>(steps)));
        };

        const json g = of(out, "final", "g").at(0);
        check_final(g, 5, (2 * 2.5) + (3 * 1.0), (2 * 2.5) + (3 * 1.0));       // alone: its own is the steps' whole
        check_counts(check_phase(g, "prefill"), 2, Scripted::prefill_step());  // other_ms = total - Σ parts
        check_counts(check_phase(g, "decode"), 3, Scripted::window_step());
        check_counts(check_phase(g, "score"), 0, Scripted::window_step());
        check_p50(check_phase(g, "prefill"), 0.55);  // {0.3, 0.3, 0.55, 0.55, 0.9, 0.9}: sample 3
        check_p50(check_phase(g, "decode"), 1.0);
        check_p50(check_phase(g, "score"), std::nullopt);
        check_p50(check_phase(g, "prefill"), std::nullopt, "demand_ms_p50_uploading");  // no flagged reads
        check_p50(check_phase(g, "decode"), 1.0, "demand_ms_p50_uploading");
        check_phase_sums(g, true);
        CHECK(phase_counts(g, "prefill") == expected(40, 2, 2));  // 2 chunks, then end_prompt
        CHECK(phase_counts(g, "decode") == expected(3, 3, 3));    // 4 samples and 3 windows
        CHECK(phase_counts(g, "score") == kNoCounts);

        const json sc = of(out, "final", "s").at(0);
        check_final(sc, 2, 2 * 1.0, 2 * 1.0);
        check_counts(check_phase(sc, "prefill"), 0, Scripted::prefill_step());
        check_counts(check_phase(sc, "score"), 2, Scripted::window_step());
        check_p50(check_phase(sc, "prefill"), std::nullopt);
        check_p50(check_phase(sc, "decode"), std::nullopt);
        check_p50(check_phase(sc, "score"), 1.0);
        check_p50(check_phase(sc, "score"), 1.0, "demand_ms_p50_uploading");
        check_phase_sums(sc, true);
        CHECK(phase_counts(sc, "prefill") == kNoCounts);
        CHECK(phase_counts(sc, "decode") == kNoCounts);
        CHECK(phase_counts(sc, "score") == expected(19, 2, 2));

        // Two requests in shared steps: each its own picks per phase; each step's bytes whole in both.
        EngineHarness h2({"sessions=2", "fake.eos_after=-1"});
        Scripted shared(h2);
        h2.send(gen("a", {{"tokens", Ids{5, 6, 7}}, {"max_tokens", 4}}));  // prompt parts: in a window
        h2.send(gen("b", {{"tokens", Ids{8, 9}}, {"max_tokens", 4}}));
        h2.close();
        h2.start(&shared);
        CHECK(h2.join() == 0);
        const Lines out2 = h2.out().lines();
        for (const auto& [id, prompt, share] : {std::tuple{"a", 3, 0.25}, std::tuple{"b", 2, 0.75}}) {
            CAPTURE(id);
            const json f = of(out2, "final", id).at(0);
            // The prompt part and 3 decode rows, in 4 windows shared by both: the whole steps' stall in each, its
            // own share in own_stall_ms, the two summing to the steps' 4.0.
            check_final(f, 4, 4 * 1.0, 4 * share);
            check_phase_sums(f, true);
            CHECK(phase_counts(f, "prefill") == expected(prompt, 1, 1));
            CHECK(phase_counts(f, "decode") == expected(3, 3, 3));
            CHECK(phase_counts(f, "score") == kNoCounts);
        }
    }

    TEST_CASE("breakdown: reader bytes between calls go to the next call's phase, those after the last to the last") {
        // counters() grows by itself: the Host Cache fill at reset() (before the first call) and a Promotion
        // completed before each read (between calls, and before the final's).
        class Drifting final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            void reset(std::int32_t session) override {
                Forwarding::reset(session);
                fill_ += 777;
            }
            ttiom::engine::Counters counters() const override {
                ttiom::engine::Counters c = fake_.counters();
                c.ssd_promotion_bytes = 1000 * ++reads_;
                c.ssd_fill_bytes = fill_;
                return c;
            }

        private:
            mutable std::uint64_t reads_ = 0;
            std::uint64_t fill_ = 5;
        };
        EngineHarness h({"fake.eos_after=-1", "prefill.chunk_tokens=32"});
        Drifting drifting(h);
        h.send(gen("g", {{"tokens", Ids(40, 5)}, {"max_tokens", 4}}));
        h.close();
        h.start(&drifting);
        CHECK(h.join() == 0);
        const json g = of(h.out().lines(), "final", "g").at(0);
        check_phase_sums(g, false);
        const json& b = g.at("timings").at("breakdown");
        CHECK(b.at("prefill").at("ssd_fill_bytes") == 777);        // since begin(): in the first call's phase
        CHECK(b.at("prefill").at("ssd_promotion_bytes") == 3000);  // 2 chunks and end_prompt, one read each
        CHECK(b.at("decode").at("ssd_promotion_bytes") == 8000);   // 4 samples, 3 windows and the final's read
        CHECK(b.at("decode").at("ssd_fill_bytes") == 0);
        CHECK(phase_counts(g, "score") == kNoCounts);
        CHECK(g.at("stats").at("ssd_promotion_bytes") == 11000);
    }

    // 005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES: the reader's bytes per drive, every lines read checked strictly.
    TEST_CASE("breakdown: per-drive bytes in final.stats.drives and each phase's drives sum to the ssd_* fields") {
        // Two drives whose bytes grow at each counters() read; the second's rate stays, the first's changes.
        class TwoDrives final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            ttiom::engine::Counters counters() const override {
                ttiom::engine::Counters c = fake_.counters();
                const std::uint64_t n = ++reads_;
                c.drives = {
                    {.disk = "fake0n1",
                     .demand = 100 * n,
                     .promotion = 200 * n,
                     .prefetch = 300 * n,
                     .fill = 400 * n,
                     .cache = 500 * n,
                     .rate_bps = 1e9 + static_cast<double>(n)},
                    {.disk = "fake1n1",
                     .demand = 1 * n,
                     .promotion = 2 * n,
                     .prefetch = 3 * n,
                     .fill = 4 * n,
                     .cache = 5 * n,
                     .rate_bps = 2e9}};
                c.ssd_demand_bytes = 101 * n;
                c.ssd_promotion_bytes = 202 * n;
                c.ssd_prefetch_bytes = 303 * n;
                c.ssd_fill_bytes = 404 * n;
                c.ssd_cache_bytes = 505 * n;
                return c;
            }
            std::uint64_t reads() const { return reads_; }

        private:
            mutable std::uint64_t reads_ = 0;
        };
        constexpr std::array<std::pair<const char*, const char*>, 5> kClasses = {
            {{"demand", "ssd_demand_bytes"},
             {"promotion", "ssd_promotion_bytes"},
             {"prefetch", "ssd_prefetch_bytes"},
             {"fill", "ssd_fill_bytes"},
             {"cache", "ssd_cache_bytes"}}};
        // Per class, the drives' bytes sum to the ssd_<class>_bytes beside them; each entry has exactly `keys`.
        const auto check_drives = [&](const json& at, const std::set<std::string>& keys) {
            const json& drives = at.at("drives");
            REQUIRE(drives.is_array());
            for (const json& d : drives) {
                std::set<std::string> got;
                for (const auto& item : d.items()) {
                    got.insert(item.key());
                }
                CHECK(got == keys);
            }
            for (const auto& [cls, field] : kClasses) {
                CAPTURE(cls);
                std::uint64_t sum = 0;
                for (const json& d : drives) {
                    sum += d.at(cls).get<std::uint64_t>();
                }
                CHECK(sum == at.at(field).get<std::uint64_t>());
            }
        };
        const std::set<std::string> stats_keys{"disk", "demand", "promotion", "prefetch", "fill", "cache", "rate_bps"};
        const std::set<std::string> phase_keys{"disk", "demand", "promotion", "prefetch", "fill", "cache"};

        EngineHarness h({"fake.eos_after=-1", "prefill.chunk_tokens=32"});
        TwoDrives two(h);
        h.send(gen("g", {{"tokens", Ids(40, 5)}, {"max_tokens", 4}}));
        h.send(json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(20, 9)}});
        h.close();
        h.start(&two);
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        for (const char* id : {"g", "s"}) {
            CAPTURE(id);
            const json f = of(out, "final", id).at(0);
            const json& st = f.at("stats");
            REQUIRE(st.at("drives").size() == 2);
            CHECK(st.at("drives")[0].at("disk") == "fake0n1");
            CHECK(st.at("drives")[1].at("disk") == "fake1n1");
            CHECK(st.at("drives")[1].at("rate_bps") == 2e9);
            CHECK(st.at("drives")[0].at("rate_bps").get<double>() > 1e9);  // the later read's
            CHECK(st.at("ssd_demand_bytes").get<std::uint64_t>() > 0);
            check_drives(st, stats_keys);
            check_phase_sums(f, false);
            const json& b = f.at("timings").at("breakdown");
            for (const char* phase : {"prefill", "decode", "score"}) {
                CAPTURE(phase);
                check_drives(b.at(phase), phase_keys);
            }
            // Per drive and class, the three phases sum to stats.
            for (std::size_t d = 0; d < 2; ++d) {
                for (const auto& [cls, field] : kClasses) {
                    std::uint64_t sum = 0;
                    for (const char* phase : {"prefill", "decode", "score"}) {
                        const json& pd = b.at(phase).at("drives");
                        sum += pd.size() > d ? pd[d].at(cls).get<std::uint64_t>() : 0;
                    }
                    CHECK(sum == st.at("drives")[d].at(cls).get<std::uint64_t>());
                }
            }
        }
        CHECK(two.reads() > 2);

        // FakeBackend has no drives: [] everywhere.
        EngineHarness plain({"fake.eos_after=-1"});
        const Lines none = serve(plain, {gen("p", {{"tokens", Ids{5, 6}}, {"max_tokens", 2}})});
        const json f = of(none, "final", "p").at(0);
        CHECK(f.at("stats").at("drives") == json::array());
        for (const char* phase : {"prefill", "decode", "score"}) {
            CHECK(f.at("timings").at("breakdown").at(phase).at("drives") == json::array());
        }
    }

    TEST_CASE("breakdown: perf.breakdown=false leaves every component 0, other_ms the total; counts still count") {
        EngineHarness h({"fake.eos_after=-1", "fake.step_ms=1", "perf.breakdown=false"});
        const Lines out = serve(
            h,
            {gen("g", {{"tokens", Ids{5, 6}}, {"max_tokens", 3}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(5, 9)}}});
        for (const auto& [id, phase] : {std::pair{"g", "prefill"}, {"g", "decode"}, {"s", "score"}}) {
            CAPTURE(phase);
            const json p = check_phase(of(out, "final", id).at(0), phase);
            CHECK(parts_ms(p) == 0.0);
            CHECK(p.at("other_ms").get<double>() == p.at("total_ms").get<double>());
            CHECK(p.at("total_ms").get<double>() > 0);
            CHECK(p.at("steps").get<int>() >= 1);
            CHECK(p.at("routed_picks").get<std::uint64_t>() > 0);  // the per-phase counts do not depend on the flag
        }
        check_phase_sums(of(out, "final", "g").at(0), false);
        check_phase_sums(of(out, "final", "s").at(0), false);
        CHECK(of(h.err().lines(), "diag").size() == 2);  // the request diags only: no perf_layers, no perf_writes
    }

    TEST_CASE("breakdown: one perf_writes diag per phase that ran, the writes per step by class") {
        EngineHarness h({"fake.eos_after=-1", "prefill.chunk_tokens=32"});
        serve(
            h,
            {gen("g", {{"tokens", Ids(70, 7)}, {"max_tokens", 4}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(20, 9)}}});
        Lines writes;
        const Lines err = h.err().lines();
        std::copy_if(err.begin(), err.end(), std::back_inserter(writes), [](const json& l) {
            return l.at("type") == "diag" && l.contains("perf_writes");
        });
        REQUIRE(writes.size() == 3);
        const std::vector<std::tuple<std::string, std::string, int>> want{
            {"g", "prefill", 3}, {"g", "decode", 3}, {"s", "score", 2}};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            const auto& [id, phase, steps] = want[i];
            CHECK(writes[i].at("id") == id);
            const json& w = writes[i].at("perf_writes");
            CHECK(w.at("phase") == phase);
            CHECK(w.at("steps") == steps);
            CHECK(w.at("p") == 1.0);  // the fake backend's one write per step
            for (const char* c : {"l2", "l3", "e0", "e"}) {
                CHECK(w.at(c) == 0.0);
            }
        }
    }

    TEST_CASE("breakdown: perf.sync_segments gives the startup warning and one perf_layers diag per phase") {
        EngineHarness h({"fake.eos_after=-1", "fake.step_ms=1", "perf.sync_segments=true"});
        const Lines out = serve(
            h,
            {gen("g", {{"tokens", Ids{5, 6}}, {"max_tokens", 3}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(5, 9)}}});
        const Lines err = h.err().lines();
        const Lines warnings = of(err, "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "perf_sync_segments");
        Lines layers;
        std::copy_if(err.begin(), err.end(), std::back_inserter(layers), [](const json& l) {
            return l.at("type") == "diag" && l.contains("perf_layers");
        });
        REQUIRE(layers.size() == 3);
        const std::vector<std::pair<std::string, std::string>> want{{"g", "prefill"}, {"g", "decode"}, {"s", "score"}};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            CHECK(layers[i].at("id") == want[i].first);
            const json& p = layers[i].at("perf_layers");
            CHECK(p.at("phase") == want[i].second);
            CHECK(p.at("steps").get<int>() >= 1);
            REQUIRE(p.at("a_ms").size() == 40);
            REQUIRE(p.at("b_ms").size() == 40);
            CHECK(p.at("a_ms")[0].get<double>() > 0);
            CHECK(p.at("b_ms")[39].get<double>() > 0);
            CHECK(p.at("h_ms").get<double>() > 0);
        }
        CHECK(of(layers, "diag", "g").size() == 2);
        CHECK(of(out, "final").size() == 2);
    }

    TEST_CASE("breakdown: perf.layer_events gives one perf_events diag per phase, no perf_layers") {
        EngineHarness h({"fake.eos_after=-1", "perf.layer_events=true"});
        serve(
            h,
            {gen("g", {{"tokens", Ids{5, 6}}, {"max_tokens", 3}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", Ids(5, 9)}}});
        const Lines err = h.err().lines();
        CHECK(of(err, "warning").empty());
        Lines events;
        std::copy_if(err.begin(), err.end(), std::back_inserter(events), [](const json& l) {
            CHECK_FALSE(l.contains("perf_layers"));
            return l.at("type") == "diag" && l.contains("perf_events");
        });
        REQUIRE(events.size() == 3);
        const std::vector<std::pair<std::string, std::string>> want{{"g", "prefill"}, {"g", "decode"}, {"s", "score"}};
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            CHECK(events[i].at("id") == want[i].first);
            const json& p = events[i].at("perf_events");
            CHECK(p.at("phase") == want[i].second);
            CHECK(p.at("steps").get<int>() >= 1);
            // The fake backend's event e of layer L is at e + L / 100 ms.
            REQUIRE(p.at("layers").size() == ttiom::perf::kEvents);
            const json& picks = p.at("layers").at("picks");
            REQUIRE(picks.size() == 40);
            CHECK(picks[0].get<double>() == doctest::Approx(0.0));
            CHECK(p.at("layers").at("split")[39].get<double>() == doctest::Approx(1.39));
            CHECK(p.at("median").at("a_next_enqueued").get<double>() == doctest::Approx(10.195).epsilon(1e-4));
        }
    }
}

TEST_SUITE("requests") {
    TEST_CASE("promotion_diag: the debug diag of a Promotion's Result") {
        using Status = ttiom::placement::Result::Status;
        const ttiom::PromotionReport host{
            .id = 7,
            .layer = 3,
            .expert = 41,
            .copy = true,
            .from_host = true,
            .status = Status::done,
            .duplicate = true};
        CHECK(
            ttiom::engine::detail::promotion_diag(host) == json{
                                                               {"promotion",
                                                                {{"id", 7},
                                                                 {"layer", 3},
                                                                 {"expert", 41},
                                                                 {"copy", true},
                                                                 {"source", "host"},
                                                                 {"status", "done"},
                                                                 {"duplicate", true}}}});
        const ttiom::PromotionReport ssd{
            .id = 8,
            .layer = 0,
            .expert = 2,
            .copy = false,
            .from_host = false,
            .status = Status::cancelled,
            .duplicate = false};
        const json j = ttiom::engine::detail::promotion_diag(ssd).at("promotion");
        CHECK(j.at("source") == "ssd");
        CHECK(j.at("status") == "cancelled");
        CHECK(j.at("copy") == false);
        CHECK(j.at("duplicate") == false);
        ttiom::PromotionReport failed = ssd;
        failed.status = Status::failed;
        CHECK(ttiom::engine::detail::promotion_diag(failed).at("promotion").at("status") == "failed");
    }
}
