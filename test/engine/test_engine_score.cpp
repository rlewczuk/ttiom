// SPDX-License-Identifier: Apache-2.0

// Score requests against 002-ENGINE/ENGINE/SCORE's Spec: the row math on hand-made rows (score_row), then the
// request through Engine with FakeBackend and ByteCodec (support/engine_harness.hpp). Reference values come from a
// second FakeBackend fed the same windows and a log-softmax computed here in long double.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/score.hpp"
#include "support/engine_harness.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/protocol/event.hpp"

using nlohmann::json;
using ttiom::engine::FakeBackend;
using ttiom::engine::detail::score_event;
using ttiom::engine::detail::score_row;
using ttiom::engine::detail::ScoreRow;
using ttiom::test::engine::EngineHarness;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;

namespace {

constexpr std::size_t vocab = ttiom::engine::FakeBackend::vocab;

json score(const std::string& id, const json& tokens) { return {{"type", "score"}, {"id", id}, {"tokens", tokens}}; }

json gen(const std::string& id, const json& fields) {
    json j{{"type", "generate"}, {"id", id}};
    j.update(fields);
    return j;
}

json cancel(const std::string& id) { return {{"type", "cancel"}, {"id", id}}; }

json written(const ttiom::protocol::ScoreEvent& e) { return json::parse(ttiom::protocol::serialize(e)); }

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

// n byte ids in a fixed pseudo-random order.
Ids sequence(std::size_t n) {
    Ids ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = 3 + static_cast<std::int32_t>((i * 37 + i / 7) % 256);
    }
    return ids;
}

// Serves `lines` (one write), closes stdin and returns stdout's lines; run() must return 0.
Lines serve(EngineHarness& h, const std::vector<json>& lines, ttiom::engine::Backend* backend = nullptr) {
    std::string all;
    for (const json& l : lines) {
        all += l.dump() + "\n";
    }
    h.send(all);
    h.close();
    h.start(backend);
    CHECK(h.join() == 0);
    return h.out().lines();
}

struct Quiet final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const json&) override {}
    void memory_ledger(const json&) override {}
};

// The rows of `tokens`' score request from a FakeBackend of its own with the same keys, fed the same windows.
std::vector<std::vector<float>> reference_rows(const std::vector<std::string>& sets, const Ids& tokens) {
    Quiet quiet;
    const ttiom::engine::Config config = ttiom::test::engine::fake_config(sets);
    FakeBackend fake(config, quiet);
    fake.reset();
    std::vector<std::vector<float>> rows;
    std::vector<float> buf(16 * vocab);
    for (std::size_t a = 0; a + 1 < tokens.size(); a += 16) {
        const std::size_t t = std::min<std::size_t>(16, tokens.size() - 1 - a);
        fake.window(std::span(tokens).subspan(a, t), std::span(buf).subspan(0, t * vocab));
        for (std::size_t r = 0; r < t; ++r) {
            rows.emplace_back(
                buf.begin() + static_cast<std::ptrdiff_t>(r * vocab),
                buf.begin() + static_cast<std::ptrdiff_t>((r + 1) * vocab));
        }
    }
    return rows;
}

// Checks every score event of `out` against the test's own two-pass log-softmax in long double; returns
// whether some row has a tie inside its top 64.
bool check_values(const Lines& out, const Ids& tokens, const std::vector<std::string>& sets) {
    const auto rows = reference_rows(sets, tokens);
    const Lines events = of(out, "score", "s");
    REQUIRE(events.size() == rows.size());
    bool tie = false;
    for (std::size_t p = 0; p < rows.size(); ++p) {
        CAPTURE(p);
        const std::vector<float>& row = rows[p];
        const json& e = events[p];
        long double m = -std::numeric_limits<long double>::infinity(), sum = 0;
        for (const float l : row) {
            m = std::max(m, static_cast<long double>(l));
        }
        for (const float l : row) {
            sum += std::exp(static_cast<long double>(l) - m);
        }
        const long double lse = m + std::log(sum);
        const auto logp = [&](std::int32_t id) {
            return static_cast<double>(static_cast<long double>(row[static_cast<std::size_t>(id)]) - lse);
        };
        const std::int32_t target = tokens[p + 1];
        CHECK(e.at("target") == target);
        CHECK(std::abs(e.at("logp").get<double>() - logp(target)) <= 1e-9);
        CHECK(std::abs(e.at("logp_eos").get<double>() - logp(1)) <= 1e-9);

        Ids order(vocab);  // logit descending, ties by lower id
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)];
        });
        const json& top = e.at("top");
        REQUIRE(top.size() == 64);
        for (std::size_t i = 0; i < 64; ++i) {
            CHECK(top[i][0] == order[i]);
            CHECK(std::abs(top[i][1].get<double>() - logp(order[i])) <= 1e-9);
            tie = tie ||
                  (i > 0 && row[static_cast<std::size_t>(order[i])] == row[static_cast<std::size_t>(order[i - 1])]);
        }
        CHECK(e.at("argmax") == order[0]);
        CHECK(std::abs(e.at("logp_argmax").get<double>() - logp(order[0])) <= 1e-9);

        // The exact round trip: the JSON line holds the engine's doubles.
        const ScoreRow r = score_row(row, target, 1);
        CHECK(e.at("logp").get<double>() == r.logp);
        CHECK(e.at("logp_argmax").get<double>() == r.logp_argmax);
        CHECK(e.at("logp_eos").get<double>() == r.logp_eos);
        for (std::size_t i = 0; i < 64; ++i) {
            CHECK(top[i][1].get<double>() == r.top[i].second);
        }
    }
    return tie;
}

// Forwards every call to the harness's FakeBackend and records, at each save_profile, the id of the last final
// on stdout (as test_engine_requests.cpp's SaveRecorder).
class SaveRecorder final : public ttiom::engine::Backend {
public:
    explicit SaveRecorder(EngineHarness& h) : h_(h), fake_(h.fake()) {}
    ttiom::engine::ModelInfo info() const override { return fake_.info(); }
    const ttiom::engine::Codec& codec() const override { return fake_.codec(); }
    void load_initial_experts(bool wait) override { fake_.load_initial_experts(wait); }
    void reset(std::int32_t session) override { fake_.reset(session); }
    std::int64_t position(std::int32_t session) const override { return fake_.position(session); }
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
        fake_.prefill(session, ids, full_from);
    }
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override {
        fake_.end_prompt(session, completed, prompt_tokens);
    }
    void window(std::span<const ttiom::engine::Part> parts) override { fake_.window(parts); }
    void sample(std::span<const ttiom::engine::SampleRow> rows, std::span<std::int32_t> out) override {
        fake_.sample(rows, out);
    }
    ttiom::engine::Counters counters() const override { return fake_.counters(); }
    ttiom::engine::Picks session_picks(std::int32_t session) const override { return fake_.session_picks(session); }
    bool save_profile() override {
        fake_.save_profile();
        const Lines finals = of(h_.out().lines(), "final");
        const std::lock_guard lock(mutex_);
        last_final_.push_back(finals.empty() ? "" : finals.back().at("id").get<std::string>());
        return true;
    }
    std::vector<std::string> last_finals() const {
        const std::lock_guard lock(mutex_);
        return last_final_;
    }

private:
    EngineHarness& h_;
    FakeBackend& fake_;
    mutable std::mutex mutex_;
    std::vector<std::string> last_final_;
};

}  // namespace

TEST_SUITE("score") {
    TEST_CASE("score_row: a 3-value row against hand values") {
        const std::vector<float> row{0.0f, 2.0f, 1.0f};
        const long double lse = std::log(std::exp(0.0L) + std::exp(2.0L) + std::exp(1.0L));
        const ScoreRow r = score_row(row, 2, 0);
        CHECK(r.logp == doctest::Approx(static_cast<double>(1.0L - lse)).epsilon(1e-15));
        CHECK(r.logp_eos == doctest::Approx(static_cast<double>(0.0L - lse)).epsilon(1e-15));
        CHECK(r.argmax == 1);
        CHECK(r.logp_argmax == doctest::Approx(static_cast<double>(2.0L - lse)).epsilon(1e-15));
        REQUIRE(r.top.size() == 3);
        CHECK(r.top[0].first == 1);
        CHECK(r.top[1].first == 2);
        CHECK(r.top[2].first == 0);
        CHECK(r.top[0].second == r.logp_argmax);
        CHECK(r.top[1].second == r.logp);
        CHECK(r.top[2].second == r.logp_eos);
    }

    TEST_CASE("score_row: ties by the lower id; 64 entries of a larger row") {
        std::vector<float> row(100, -1.0f);
        row[70] = 5.0f;
        row[30] = 5.0f;
        row[50] = 3.0f;
        const ScoreRow r = score_row(row, 50, 1);
        REQUIRE(r.top.size() == 64);
        CHECK(r.argmax == 30);
        CHECK(r.top[0].first == 30);
        CHECK(r.top[1].first == 70);
        CHECK(r.top[2].first == 50);
        std::vector<std::int32_t> rest;  // the -1 ties: ids 0, 1, 2, ... without 30, 50 and 70
        for (std::int32_t id = 0; rest.size() < 61; ++id) {
            if (id != 30 && id != 50 && id != 70) {
                rest.push_back(id);
            }
        }
        for (std::size_t i = 3; i < r.top.size(); ++i) {
            CHECK(r.top[i].first == rest[i - 3]);
        }
        CHECK(r.top[0].second == r.top[1].second);
    }

    TEST_CASE("score_row: a non-finite row is written as null") {
        const std::vector<float> row{1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        const ScoreRow r = score_row(row, 0, 1);
        CHECK(std::isnan(score_event("s", 0, 0, r).logp));
        CHECK(written(score_event("s", 0, 0, r)).at("logp").is_null());
        const std::vector<float> inf{1.0f, std::numeric_limits<float>::infinity()};
        CHECK(written(score_event("s", 0, 0, score_row(inf, 0, 1))).at("logp").is_null());
    }

    TEST_CASE("score_event: the fields, values as the row's doubles") {
        const std::vector<float> row{0.25f, 1.5f, -3.0f, 0.125f};
        const ScoreRow r = score_row(row, 3, 0);
        const json e = written(score_event("s", 7, 3, r));
        CHECK(e.at("type") == "score");
        CHECK(e.at("id") == "s");
        CHECK(e.at("pos") == 7);
        CHECK(e.at("target") == 3);
        CHECK(e.at("logp").get<double>() == r.logp);
        CHECK(e.at("argmax") == 1);
        CHECK(e.at("logp_argmax").get<double>() == r.logp_argmax);
        CHECK(e.at("logp_eos").get<double>() == r.logp_eos);
        REQUIRE(e.at("top").size() == 4);
        CHECK(e.at("top")[0][0] == 1);
        CHECK(e.at("top")[3][0] == 2);
        CHECK(e.at("top")[3][1].get<double>() == r.top[3].second);
    }

    TEST_CASE("windows: 1000 tokens give 999 rows in windows of 16, the last token never fed") {
        EngineHarness h;
        const Ids tokens = sequence(1000);
        const Lines out = serve(h, {score("s", tokens)});
        const Lines events = of(out, "score", "s");
        REQUIRE(events.size() == 999);
        for (std::size_t p = 0; p < events.size(); ++p) {
            CAPTURE(p);
            CHECK(events[p].at("pos") == p);
            CHECK(events[p].at("target") == tokens[p + 1]);
        }
        REQUIRE(of(out, "final").size() == 1);
        const json& f = out.back();
        CHECK(f.at("type") == "final");
        CHECK(f.at("finish_reason") == "done");
        CHECK(f.at("prompt_tokens") == 1000);
        CHECK(f.at("completion_tokens") == 0);
        CHECK(f.at("positions") == 999);
        CHECK(f.at("seed") == 0);
        CHECK(f.at("timings").at("score_ms").get<double>() > 0);
        CHECK(f.at("timings").at("decode_ms") == 0);
        const auto record = h.fake().record();
        CHECK(record.resets == 1);
        CHECK(record.ticks == 63);
        REQUIRE(record.windows.size() == 63);
        for (std::size_t w = 0; w < 63; ++w) {
            CAPTURE(w);
            CHECK(record.windows[w].start == static_cast<std::int64_t>(16 * w));
            CHECK(record.windows[w].length == (w < 62 ? 16 : 7));
            CHECK(record.windows[w].all_logits);
        }
    }

    TEST_CASE("windows: 2 tokens give one row in one window of 1; the diag counts the rows") {
        EngineHarness h;
        const Lines out = serve(h, {score("s", {3, 4})});
        REQUIRE(of(out, "score").size() == 1);
        CHECK(of(out, "score")[0].at("target") == 4);
        CHECK(of(out, "final")[0].at("positions") == 1);
        const auto record = h.fake().record();
        REQUIRE(record.windows.size() == 1);
        CHECK(record.windows[0].length == 1);
        Lines diag = of(h.err().lines(), "diag", "s");
        std::erase_if(diag, [](const json& l) { return l.contains("perf_writes"); });
        REQUIRE(diag.size() == 1);
        CHECK(diag[0].at("positions") == 1);
        CHECK(diag[0].contains("score_rows_s"));
    }

    TEST_CASE("windows: with context_length=64, 64 tokens give 63 rows and done") {
        EngineHarness h({"context_length=64"});
        const Lines out = serve(h, {score("s", sequence(64))});
        CHECK(of(out, "score").size() == 63);
        CHECK(of(out, "final")[0].at("finish_reason") == "done");
        CHECK(of(out, "final")[0].at("positions") == 63);
    }

    TEST_CASE("values: 200 tokens against the test's own log-softmax of a second FakeBackend's rows") {
        EngineHarness h;
        const Ids tokens = sequence(200);
        const Lines out = serve(h, {score("s", tokens)});
        check_values(out, tokens, {});
    }

    TEST_CASE("values: 40 tokens with fake.tie_logits; ties inside the top 64 go to the lower id") {
        const std::vector<std::string> sets{"fake.tie_logits=true"};
        EngineHarness h(sets);
        const Ids tokens = sequence(40);
        const Lines out = serve(h, {score("s", tokens)});
        CHECK(check_values(out, tokens, sets));
    }

    TEST_CASE("bad requests: each gets its response and the next score request completes") {
        struct Row {
            std::string name;
            json line;
            std::string field;
            std::vector<std::string> sets = {};
            bool started = false;  // a start-time check: the final carries positions 0
        };
        const auto with = [](const std::string& field, const json& value) {
            json j = score("bad", {3, 4, 5});
            j[field] = value;
            return j;
        };
        const std::vector<Row> rows = {
            {"1 token", score("bad", {3}), "tokens"},
            {"0 tokens", score("bad", json::array()), "tokens"},
            {"temperature", with("temperature", 0.5), "temperature"},
            {"top_p", with("top_p", 0.5), "top_p"},
            {"top_k", with("top_k", 1), "top_k"},
            {"seed", with("seed", 1), "seed"},
            {"max_tokens", with("max_tokens", 1), "max_tokens"},
            {"stop", with("stop", {"x"}), "stop"},
            {"ignore_eos", with("ignore_eos", true), "ignore_eos"},
            {"text", with("text", "x"), "text"},
            {"65 tokens with context_length=64", score("bad", sequence(65)), "tokens", {"context_length=64"}},
            {"token id 266", score("bad", {3, 266, 4}), "tokens", {}, true},
        };
        for (const Row& row : rows) {
            CAPTURE(row.name);
            EngineHarness h(row.sets);
            const Lines out = serve(h, {row.line, score("ok", {3, 4, 5})});
            const Lines errors = of(h.err().lines(), "error");
            REQUIRE(errors.size() == 1);
            CHECK(errors[0].at("code") == "bad_request");
            CHECK(errors[0].at("id") == "bad");
            CHECK(errors[0].at("message").get<std::string>().find(row.field) != std::string::npos);
            const Lines finals = of(out, "final");
            REQUIRE(finals.size() == 2);
            CHECK(finals[0].at("id") == "bad");
            CHECK(finals[0].at("finish_reason") == "error");
            CHECK(finals[0].at("error").at("code") == "bad_request");
            CHECK(finals[0].at("error").at("message") == errors[0].at("message"));
            if (row.started) {
                CHECK(finals[0].at("positions") == 0);
                CHECK(finals[0].at("seed") == 0);
            }
            CHECK(finals[1].at("id") == "ok");
            CHECK(finals[1].at("finish_reason") == "done");
            CHECK(of(out, "score", "ok").size() == 2);
            CHECK(h.fake().record().resets == 1);  // rejected requests never reach the backend
        }
    }

    TEST_CASE("cancel: a running score request stops at the next window boundary") {
        EngineHarness h({"fake.step_ms=20"});
        h.start();
        h.send(score("s", sequence(200)));
        std::size_t seen = 0;
        REQUIRE(h.out().wait_for([&](const Lines& l) {
            seen = of(l, "score").size();
            return seen >= 16;
        }));
        h.send(cancel("s"));
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const std::size_t events = of(out, "score").size();
        REQUIRE(of(out, "final").size() == 1);
        const json f = of(out, "final")[0];
        CHECK(f.at("finish_reason") == "cancel");
        const auto positions = f.at("positions").get<std::size_t>();
        CHECK(positions % 16 == 0);
        CHECK(positions == events);
        // The window running when the cancel was read, plus at most one more.
        CHECK(positions <= 16 * (seen / 16 + 2));
        CHECK(positions < 199);
        CHECK(h.fake().record().windows.size() == positions / 16);
    }

    TEST_CASE("cancel: a queued score request gets cancel with positions 0") {
        EngineHarness h({"fake.step_ms=20"});
        h.start();
        h.send(
            score("a", sequence(50)).dump() + "\n" + score("b", sequence(20)).dump() + "\n" + cancel("b").dump() +
            "\n");
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines finals = of(out, "final");
        REQUIRE(finals.size() == 2);
        CHECK(finals[0].at("id") == "b");
        CHECK(finals[0].at("finish_reason") == "cancel");
        CHECK(finals[0].at("positions") == 0);
        CHECK(finals[0].at("seed") == 0);
        CHECK(finals[1].at("id") == "a");
        CHECK(finals[1].at("finish_reason") == "done");
        CHECK(of(out, "score", "a").size() == 49);
        CHECK(of(out, "score", "b").empty());
    }

    TEST_CASE("fail: a backend error during a score request reports the rows so far; a queued one 0") {
        EngineHarness h({"fake.throw_at_step=2"});
        // Both queued before run(): fail() gives finals to queued requests only, not to lines still unread.
        REQUIRE(h.queue({score("s", sequence(100)), score("q", sequence(10))}));
        h.close();
        h.start();
        CHECK(h.join() == 4);
        const Lines out = h.out().lines();
        REQUIRE(of(out, "final").size() == 2);
        CHECK(of(out, "final", "s")[0].at("finish_reason") == "error");
        CHECK(of(out, "final", "s")[0].at("positions") == 32);
        CHECK(of(out, "final", "s")[0].at("prompt_tokens") == 100);
        CHECK(of(out, "final", "q")[0].at("finish_reason") == "error");
        CHECK(of(out, "final", "q")[0].at("positions") == 0);
        CHECK(of(out, "score", "s").size() == 32);
    }

    TEST_CASE("fail while a score line is being written: the final's positions equal the score lines written") {
        // Regression: the rows' lines were written before positions was published, so a fail() between the two
        // reported fewer positions than the score lines already on stdout.
        EngineHarness h;
        // stdout's second line, the first window's first row, after the admission's progress
        h.out().slow_next_line(std::chrono::milliseconds(300), 1);
        h.start();
        h.send(score("s", sequence(200)));
        REQUIRE(h.out().wait_slow_started());
        h.engine().fail(5, "step_timeout", "a step made no progress");
        CHECK(h.join() == 5);
        const Lines out = h.out().lines();
        const Lines finals = of(out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("finish_reason") == "error");
        CHECK(of(out, "score", "s").size() >= 1);
        REQUIRE(finals[0].contains("positions"));
        CHECK(finals[0].at("positions") == of(out, "score", "s").size());
    }

    TEST_CASE("order: a score request between two generates; a save after each final") {
        EngineHarness h;
        SaveRecorder rec(h);
        const json g{{"text", "x"}, {"max_tokens", 2}};
        const Lines out = serve(h, {gen("g1", g), score("s", sequence(40)), gen("g2", g)}, &rec);
        const auto first = [&](const std::string& id) {
            return std::find_if(out.begin(), out.end(), [&](const json& l) { return l.at("id") == id; });
        };
        const auto final_of = [&](const std::string& id) {
            return std::find_if(
                out.begin(), out.end(), [&](const json& l) { return l.at("id") == id && l.at("type") == "final"; });
        };
        REQUIRE(final_of("g1") != out.end());
        REQUIRE(final_of("s") != out.end());
        REQUIRE(final_of("g2") != out.end());
        CHECK(final_of("g1") < first("s"));
        CHECK(final_of("s") < first("g2"));
        CHECK(final_of("g2") == out.end() - 1);
        std::int64_t pos = -1;
        for (const json& e : of(out, "score", "s")) {
            CHECK(e.at("pos").get<std::int64_t>() == pos + 1);
            pos = e.at("pos").get<std::int64_t>();
        }
        CHECK(pos == 38);
        CHECK(of(out, "token", "g1").size() == 2);
        CHECK(of(out, "token", "g2").size() == 2);
        CHECK(rec.last_finals() == std::vector<std::string>{"g1", "s", "g2", "g2"});
        CHECK(h.fake().record().saves == 4);
    }
}
