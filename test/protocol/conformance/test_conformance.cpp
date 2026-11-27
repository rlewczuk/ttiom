// SPDX-License-Identifier: Apache-2.0

// The protocol conformance suite (003-SERVER/CONFORMANCE): the scenarios of its spec, each run against
// build/ttiom --fake-backend (suite conformance_ttiom) and the scripted fake engine in its default script (suite
// conformance_fake). Expected values come from the spec's table and docs/ENGINE-JSONL.md, never from the other engine;
// token texts are never compared across engines. A suite's scenarios all start on its first case, concurrently, so an
// entry lasts about as long as its longest scenario.

#include <doctest/doctest.h>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "driver.hpp"
#include "ttiom/protocol/request.hpp"
#include "ttiom/protocol/version.hpp"

using namespace ttiom::test::conformance;
namespace p = ttiom::protocol;

namespace {

const Engine& ttiom_engine() {
    static const Engine e{.name = "ttiom", .argv = {TTIOM_BIN, "--fake-backend"}};
    return e;
}
const Engine& fake_engine() {
    static const Engine e{.name = "fake", .argv = {TTIOM_FAKE_ENGINE_BIN}};
    return e;
}

constexpr double run_deadline = 20;  // s, every process's finish()

const Pred ready = has({{"type", "ready"}});

Pred final_of_id(const std::string& id) { return has({{"type", "final"}, {"id", id}}); }

// ---- the scenarios: they only record; the checks below assert ----

Outcome handshake(const Engine& e) {
    Run r(e, {"sessions=2", "context_length=4096", "input.max_line_bytes=65536"});
    (void)r.wait(Stream::err, ready, 10, "ready");
    r.close_stdin();
    return r.finish(run_deadline);
}

p::Generate gen(const std::string& id, p::Prompt prompt) {
    p::Generate g;
    g.id = id;
    g.prompt = std::move(prompt);
    g.temperature = 0;
    return g;
}
p::Generate gen(const std::string& id, const std::string& text = "hello") { return gen(id, p::Text{text}); }
// A request that runs until cancelled.
p::Generate endless(const std::string& id) {
    p::Generate g = gen(id);
    g.ignore_eos = true;
    g.max_tokens = 1000;
    return g;
}
p::Request cancel(const std::string& id) { return p::Cancel{.id = id}; }
p::Request count_of(const std::string& id, p::Prompt prompt) { return p::Count{.id = id, .prompt = std::move(prompt)}; }

Pred token_of(const std::string& id) { return has({{"type", "token"}, {"id", id}}); }

Outcome generate(const Engine& e) {
    Run r(e, {});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(gen("g1"));
        (void)r.wait(Stream::out, final_of_id("g1"), 10, "g1's final");
        p::Generate g2 = gen("g2");
        g2.max_tokens = 4;
        r.send(g2);
        (void)r.wait(Stream::out, final_of_id("g2"), 10, "g2's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

// The long generate is cancelled once the count is answered: at 100 ms a step it would run ~6 s.
Outcome count(const Engine& e) {
    Run r(e, {"context_length=64", "fake.step_ms=100"});
    const std::string long_text(64, 'x');
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(count_of("c1", p::Text{"hello"}));
        r.send(gen("g1"));
        (void)r.wait(Stream::out, final_of_id("g1"), 10, "g1's final");
        r.send(count_of("c2", p::Text{long_text}));
        r.send(gen("g2", long_text));
        (void)r.wait(Stream::out, final_of_id("g2"), 10, "g2's final");
        p::Generate g3 = endless("g3");
        r.send(g3);
        if (r.wait(Stream::out, token_of("g3"), 10, "g3's first token")) {
            r.mark("count sent");
            r.send(count_of("c3", p::Text{"hello"}));
            (void)r.wait(Stream::out, final_of_id("c3"), 10, "c3's final");
        }
        r.send(cancel("g3"));
        (void)r.wait(Stream::out, final_of_id("g3"), 10, "g3's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome bad_request(const Engine& e) {
    Run r(e, {});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(R"({"type":"generate","id":"u1","text":"hi","bogus":1})"
                   "\n");
        p::Generate neg = gen("t1");
        neg.temperature = -1;
        r.send(neg);
        // A runs ~1000 steps, so it is live when its duplicate is read (one write).
        p::Generate dup = gen("a");
        r.send_raw(p::serialize(endless("a")) + p::serialize(dup));
        (void)r.wait(Stream::err, has({{"type", "error"}, {"id", "a"}}), 10, "the duplicate's error");
        r.send(cancel("a"));
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
        r.send(gen("next"));
        (void)r.wait(Stream::out, final_of_id("next"), 10, "next's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome bad_json(const Engine& e) {
    Run r(e, {});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw("{\"type\":\n");
        r.send(gen("g"));
        (void)r.wait(Stream::out, final_of_id("g"), 10, "g's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

// A valid generate line padded with JSON whitespace before its closing brace to `bytes` bytes, without the newline.
std::string padded(const p::Generate& g, std::size_t bytes) {
    std::string line = p::serialize(g);
    line.pop_back();  // '\n'
    line.insert(line.size() - 1, bytes - line.size(), ' ');
    return line + "\n";
}

Outcome line_too_long(const Engine& e) {
    Run r(e, {"input.max_line_bytes=4096"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(padded(gen("l1"), 4096));
        r.send_raw(padded(gen("l2"), 4097));
        r.send(gen("l3"));
        (void)r.wait(Stream::out, final_of_id("l3"), 10, "l3's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome cancel_queued(const Engine& e) {
    Run r(e, {"fake.step_ms=50"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(endless("a"));
        r.send(endless("b"));
        r.send(cancel("b"));
        (void)r.wait(Stream::out, final_of_id("b"), 10, "b's final");
        r.send(cancel("a"));
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome cancel_running(const Engine& e) {
    Run r(e, {"fake.step_ms=50"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(endless("a"));
        // One wait scans the lines in order, each once: the predicate counts a's tokens.
        const Pred second = [n = 0](const json& j) mutable {
            return j.value("type", "") == "token" && j.value("id", "") == "a" && ++n == 2;
        };
        if (r.wait(Stream::out, second, 10, "a's second token")) {
            r.mark("cancel");
            r.send_raw(p::serialize(cancel("a")) + p::serialize(cancel("a")));
        }
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome cancel_at_admission(const Engine& e) {
    Run r(e, {"fake.step_ms=200"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(p::serialize(endless("a")) + p::serialize(cancel("a")));
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome cancel_unknown(const Engine& e) {
    Run r(e, {});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(cancel("nope"));
        (void)r.wait(Stream::err, has({{"type", "warning"}}), 10, "the warning");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

// UTF-8 code points of s (s is valid UTF-8: the engines' concatenated texts are).
std::vector<std::string> code_points(const std::string& s) {
    std::vector<std::string> r;
    for (std::size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        const std::size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        r.push_back(s.substr(i, n));
        i += n;
    }
    return r;
}

const std::string replacement = "\xEF\xBF\xBD";                // U+FFFD
const std::string never_matches = "\xE2\x98\x83\xE2\x98\x83";  // two snowmen, in neither engine's output alphabet

// Run 1 (id t1) gives T; S is 2 code points of T from code point 6, sliding right to the first window without U+FFFD.
// Run 2 (id t2) stops at S or at a stop that never matches.
Outcome stop_trimming(const Engine& e) {
    Run r(e, {"fake.salt=7"});
    p::Generate g = gen("t1");
    g.ignore_eos = true;
    g.max_tokens = 24;
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(g);
        // The predicate sees every line in order: it gathers run 1's texts until its final.
        std::vector<std::string> texts;
        (void)r.wait(
            Stream::out,
            [&texts](const json& j) {
                if (j.value("type", "") == "token" && j.value("id", "") == "t1") {
                    texts.push_back(j.value("text", ""));
                }
                return j.value("type", "") == "final" && j.value("id", "") == "t1";
            },
            10,
            "run 1's final");
        std::string t;
        for (const auto& x : texts) {
            t += x;
        }
        const auto cps = code_points(t);
        std::string stop;
        for (std::size_t i = 6; i + 2 <= cps.size() && stop.empty(); ++i) {
            if (cps[i] != replacement && cps[i + 1] != replacement) {
                stop = cps[i] + cps[i + 1];
            }
        }
        // The token that completes S's first occurrence: the first whose cumulative text holds it.
        std::string so_far;
        std::size_t completing = 0;
        for (; completing < texts.size(); ++completing) {
            so_far += texts[completing];
            if (so_far.find(stop) != std::string::npos) {
                break;
            }
        }
        r.note("T", t);
        r.note("S", stop);
        r.note("completing", completing);
        if (stop.empty() || t.find(never_matches) != std::string::npos) {
            r.problem("run 1's text gives no stop string: " + t);
        } else {
            g.id = "t2";
            g.stop = {stop, never_matches};
            r.send(g);
            (void)r.wait(Stream::out, final_of_id("t2"), 10, "run 2's final");
        }
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome parts_and_special(const Engine& e) {
    Run r(e, {"fake.eos_after=2"});
    const std::string eos =
        "<\xEF\xBD\x9C"
        "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(count_of("c1", p::Parts{{std::string("a" + eos + "b")}}));
        r.send(count_of("c2", p::Parts{{std::string("a"), p::Special{eos}, std::string("b")}}));
        r.send(count_of("c3", p::Text{"a" + eos + "b"}));
        r.send(count_of("c4", p::Parts{{p::Special{"<\xEF\xBD\x9Cnot_a_token\xEF\xBD\x9C>"}}}));
        r.send(gen("g", p::Parts{{std::string("hi"), p::Special{eos}, std::string("there")}}));
        (void)r.wait(Stream::out, final_of_id("g"), 10, "g's final");
    }
    r.note("eos_bytes", eos.size());
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome progress(const Engine& e) {
    Run r(e, {"prefill.chunk_tokens=32"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        p::Generate g = gen("g", std::string(100, 'x'));
        g.max_tokens = 4;
        r.send(g);
        (void)r.wait(Stream::out, final_of_id("g"), 10, "g's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome eof_drain(const Engine& e) {
    Run r(e, {});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(p::serialize(gen("a")) + p::serialize(gen("b")));
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

Outcome sigterm(const Engine& e) {
    Run r(e, {"fake.step_ms=50"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(p::serialize(endless("a")) + p::serialize(endless("b")));
        if (r.wait(Stream::out, token_of("a"), 10, "a's first token")) {
            r.mark("signal");
            r.signal(SIGTERM);
        }
    }
    return r.finish(run_deadline);
}

// The instant of the last line of either stream before the failure path's first (a final error or the fatal).
Clock::time_point before_failure(const Outcome& o) {
    Clock::time_point t{};
    for (const Line& l : o.out) {
        if (l.j.value("finish_reason", "") == "error") {
            break;
        }
        t = std::max(t, l.at);
    }
    for (const Line& l : o.err) {
        if (l.j.value("type", "") == "fatal") {
            break;
        }
        t = std::max(t, l.at);
    }
    return t;
}

Outcome failing(const Engine& e, const std::vector<std::string>& sets) {
    Run r(e, sets);
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send_raw(p::serialize(endless("a")) + p::serialize(endless("b")));
    }
    Outcome o = r.finish(run_deadline);
    o.at["before failure"] = before_failure(o);
    return o;
}

Outcome exit4(const Engine& e) { return failing(e, {"fake.throw_at_step=2"}); }
Outcome exit5(const Engine& e) { return failing(e, {"fake.hang_at_step=2", "step_timeout_ms=1000"}); }

// A hangs in its first step; once its admission's progress shows, stdout is held and 400 requests are queued in one
// write: their finals (with A's) exceed the 64 KiB pipe, so only the 5 s exit deadline ends the process.
Outcome exit5_unread(const Engine& e) {
    Run r(e, {"fake.hang_at_step=0", "step_timeout_ms=1000"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        p::Generate a = gen("a");
        a.max_tokens = 8;
        r.send(a);
        if (r.wait(Stream::out, has({{"type", "progress"}, {"id", "a"}}), 10, "a's admission progress")) {
            r.hold_stdout();
            std::string input;
            for (int k = 0; k < 400; ++k) {
                p::Generate q = gen("q" + std::to_string(k));
                q.max_tokens = 8;
                input += p::serialize(q);
            }
            r.send_raw(input);
            r.mark("written");
        }
    }
    return r.finish(run_deadline);
}

// Only what holds before and after ENGINE-MASK: "not a grammar" does not parse and has no root line, so both engines
// refuse it; the line checks of grammar are ttiom_protocol's.
Outcome grammar(const Engine& e) {
    Run r(e, {"sessions=1", "fake.step_ms=50"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        p::Generate refused = gen("g1");
        refused.grammar = "not a grammar";
        p::Generate again = gen("g1");
        again.max_tokens = 1;                                     // served in one step
        r.send_raw(p::serialize(refused) + p::serialize(again));  // the same id at once
        const Pred second = [n = 0](const json& j) mutable {
            return j.value("type", "") == "final" && j.value("id", "") == "g1" && ++n == 2;
        };
        (void)r.wait(Stream::out, second, 10, "g1's second final");
        p::Generate a = gen("a");
        a.ignore_eos = true;
        a.max_tokens = 20;
        r.send(a);
        if (r.wait(Stream::out, token_of("a"), 10, "a's first token")) {
            refused.id = "g2";
            r.send(refused);
        }
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
        r.send_raw(R"({"type":"generate","id":"b1","text":"hello","grammar":7})"
                   "\n");
        p::Generate empty = gen("b2");
        empty.grammar = "";
        p::Generate eos = gen("b3");
        eos.grammar = "root ::= \"a\"";
        eos.ignore_eos = true;
        r.send_raw(p::serialize(empty) + p::serialize(eos));
        r.send_raw(R"({"type":"count","id":"b4","text":"hello","grammar":"root ::= \"a\""})"
                   "\n");
        (void)r.wait(Stream::out, final_of_id("b4"), 10, "b4's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

// The Prompt Cache commands and generate.cache, using only what holds once the cache is on: no Entry named nope-*
// exists, and a hit never changes what a generate's lines are.
Outcome cache_off(const Engine& e) {
    Run r(e, {"sessions=1", "fake.step_ms=50"});
    if (r.wait(Stream::err, ready, 10, "ready")) {
        r.send(p::CacheStats{"k-stats"});
        r.send(p::CacheGet{.id = "k-get", .entry = "nope-1"});
        r.send(p::CacheDelete{.id = "k-delete", .entry = "nope-1"});
        r.send(p::CachePut{.id = "k-put", .entry = "nope-1", .ttl_s = p::Ttl{60}});
        r.send(p::CheckRender{.id = "k-render", .entry = "nope-1", .prompt = p::Text{"hello"}});
        r.send(p::CachePut{.id = "k-from", .entry = "x-1", .from = "nope-1"});
        (void)r.wait(Stream::out, final_of_id("k-from"), 10, "k-from's final");
        p::Generate a = gen("a");
        a.ignore_eos = true;
        a.max_tokens = 20;
        r.send(a);
        if (r.wait(Stream::out, token_of("a"), 10, "a's first token")) {
            r.send(p::CacheGet{.id = "k-live", .entry = "nope-2"});
        }
        (void)r.wait(Stream::out, final_of_id("a"), 10, "a's final");
        p::Generate c = gen("c", p::Tokens{{104, 105, 106, 107}});
        c.max_tokens = 2;
        c.cache = p::GenerateCache{
            .entry = "conf-1",
            .group = "g",
            .parent = "conf-0",
            .ttl_s = p::Ttl{},
            .history_end = 3,
            .marks = {1, 3},
            .segments = {
                p::Segment{.end = 3, .message = 0, .kind = "user"}, p::Segment{.end = 4, .kind = "tool", .tool = "t"}}};
        r.send(c);
        (void)r.wait(Stream::out, final_of_id("c"), 10, "c's final");
        r.send(p::CachePut{.id = "b-anon", .entry = "~" + std::string(32, '0'), .ttl_s = p::Ttl{5}});
        r.send(p::CachePut{.id = "b-alone", .entry = "x-2"});
        r.send_raw(R"({"type":"count","id":"b-count","text":"hello","cache":{}})"
                   "\n");
        (void)r.wait(Stream::out, final_of_id("b-count"), 10, "b-count's final");
    }
    r.close_stdin();
    return r.finish(run_deadline);
}

using Scenario = std::function<Outcome(const Engine&)>;

const std::vector<std::pair<std::string, Scenario>>& scenarios() {
    static const std::vector<std::pair<std::string, Scenario>> s = {
        {"handshake", handshake},
        {"generate", generate},
        {"count", count},
        {"bad request", bad_request},
        {"bad JSON", bad_json},
        {"line_too_long", line_too_long},
        {"cancel queued", cancel_queued},
        {"cancel running", cancel_running},
        {"cancel at admission", cancel_at_admission},
        {"cancel unknown", cancel_unknown},
        {"stop trimming", stop_trimming},
        {"parts and special", parts_and_special},
        {"progress", progress},
        {"EOF drain", eof_drain},
        {"SIGTERM", sigterm},
        {"exit 4", exit4},
        {"exit 5", exit5},
        {"exit 5, stdout unread", exit5_unread},
        {"grammar", grammar},
        {"cache_off", cache_off},
    };
    return s;
}

// The engine's Outcomes, every scenario started at once on first use.
const Outcome& result(const std::string& name, const Engine& e) {
    static std::mutex mutex;
    static std::map<std::string, std::map<std::string, std::shared_future<Outcome>>> runs;
    std::shared_future<Outcome> f;
    {
        const std::lock_guard lock(mutex);
        auto& mine = runs[e.name];
        if (mine.empty()) {
            for (const auto& [n, scenario] : scenarios()) {
                mine[n] = std::async(std::launch::async, [&e, scenario] { return scenario(e); }).share();
            }
        }
        f = mine.at(name);
    }
    const Outcome& o = f.get();
    MESSAGE(e.name << ": " << name << ": " << o.f.seconds << " s spawn to exit");
    for (const std::string& problem : o.problems) {
        FAIL_CHECK(problem);
    }
    return o;
}

// ---- the checks ----

void check_handshake(const Outcome& o) {
    REQUIRE(!o.err.empty());
    const json& config = o.err[0].j;
    CHECK(config.value("type", "") == "config");
    CHECK(config.value("protocol", 0) == p::version);
    CHECK(config["config"].value("input.max_line_bytes", 0) == 65536);
    const auto readies = select(o.err, ready);
    REQUIRE(readies.size() == 1);
    CHECK(readies[0]->j.value("sessions", 0) == 2);
    CHECK(readies[0]->j.value("context_length", 0) == 4096);
    CHECK(count(o.err, has({{"type", "cache_loaded"}})) == 1);
    CHECK(o.out.empty());
    CHECK(o.f.exit_code == 0);
}

std::string reason(const Line* final) { return final == nullptr ? "" : final->j.value("finish_reason", ""); }
std::string error_code(const Line* final) {
    return final == nullptr || !final->j.contains("error") ? "" : final->j["error"].value("code", "");
}
std::int64_t field(const Line* l, const char* key) { return l == nullptr ? -1 : l->j.value(key, std::int64_t{-1}); }
std::ptrdiff_t index_in(const std::vector<Line>& lines, const Line* l) {
    return l == nullptr ? -1 : static_cast<std::ptrdiff_t>(l - lines.data());
}
// A final whose completion_tokens counts its token lines.
void check_counted(const Outcome& o, const std::string& id) {
    CHECK_MESSAGE(field(final_of(o.out, id), "completion_tokens") == std::ssize(tokens_of(o.out, id)), id);
}
// Neither stream has an error, a warning or a fatal.
void check_quiet_stderr(const Outcome& o) {
    for (const char* type : {"error", "warning", "fatal"}) {
        CHECK_MESSAGE(count(o.err, has({{"type", type}})) == 0, type);
    }
}

void check_generate(const Outcome& o) {
    const Line* f1 = final_of(o.out, "g1");
    const Line* f2 = final_of(o.out, "g2");
    REQUIRE(f1 != nullptr);
    REQUIRE(f2 != nullptr);
    CHECK(first(o.out, has({{"type", "progress"}, {"id", "g1"}})) >= 0);
    CHECK(first(o.out, has({{"type", "progress"}, {"id", "g1"}})) < first(o.out, token_of("g1")));
    CHECK(reason(f1) == "stop");
    const auto t1 = tokens_of(o.out, "g1");
    REQUIRE(!t1.empty());
    CHECK(t1.back()->j.value("special", false));
    CHECK(t1.back()
              ->j.value("text", "")
              .ends_with("<\xEF\xBD\x9C"
                         "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"));
    CHECK(std::count_if(t1.begin(), t1.end(), [](const Line* l) { return l->j.contains("special"); }) == 1);
    CHECK(reason(f2) == "length");
    CHECK(tokens_of(o.out, "g2").size() == 4);
    check_counted(o, "g1");
    check_counted(o, "g2");
    CHECK(field(f1, "prompt_tokens") == 5);
    CHECK(field(f2, "prompt_tokens") == 5);
}

void check_count(const Outcome& o) {
    const Line* c1 = final_of(o.out, "c1");
    CHECK(reason(c1) == "done");
    CHECK(field(c1, "prompt_tokens") == 5);
    CHECK(field(c1, "prompt_tokens") == field(final_of(o.out, "g1"), "prompt_tokens"));
    for (const char* id : {"c2", "g2"}) {
        const Line* f = final_of(o.out, id);
        CHECK_MESSAGE(error_code(f) == "context_length_exceeded", id);
        CHECK_MESSAGE(field(f, "prompt_tokens") == 64, id);
    }
    CHECK(tokens_of(o.out, "g2").empty());
    const Line* c3 = final_of(o.out, "c3");
    REQUIRE(c3 != nullptr);
    CHECK(reason(c3) == "done");
    CHECK(seconds(c3->at - o.at.at("count sent")) <= seconds(bound(1)));
    CHECK(index_in(o.out, c3) < index_in(o.out, final_of(o.out, "g3")));
}

void check_bad_request(const Outcome& o) {
    for (const auto& [id, named] :
         std::vector<std::pair<std::string, std::string>>{{"u1", "bogus"}, {"t1", "temperature"}}) {
        CHECK_MESSAGE(count(o.err, has({{"type", "error"}, {"id", id}, {"code", "bad_request"}})) == 1, id);
        const Line* f = final_of(o.out, id);
        CHECK_MESSAGE(error_code(f) == "bad_request", id);
        REQUIRE(f != nullptr);
        CHECK_MESSAGE(f->j["error"].value("message", "").starts_with(named), f->text);
    }
    // The duplicate: the error only; a's one final is its own (cancel, or its end when it ran out first).
    CHECK(count(o.err, has({{"type", "error"}, {"id", "a"}, {"code", "bad_request"}})) == 1);
    CHECK(count(o.out, final_of_id("a")) == 1);
    CHECK(error_code(final_of(o.out, "a")).empty());
    const std::string next = reason(final_of(o.out, "next"));
    CHECK((next == "stop" || next == "length"));
}

bool served(const Outcome& o, const std::string& id) {
    const std::string r = reason(final_of(o.out, id));
    return r == "stop" || r == "length";
}

void check_bad_json(const Outcome& o) {
    const auto errors = select(o.err, has({{"type", "error"}}));
    REQUIRE(errors.size() == 1);
    CHECK(errors[0]->j.value("code", "") == "bad_json");
    CHECK_FALSE(errors[0]->j.contains("id"));
    CHECK(count(o.out, has({{"type", "final"}})) == 1);
    CHECK(served(o, "g"));
}

void check_line_too_long(const Outcome& o) {
    CHECK(served(o, "l1"));
    const auto errors = select(o.err, has({{"type", "error"}}));
    REQUIRE(errors.size() == 1);
    CHECK(errors[0]->j.value("code", "") == "line_too_long");
    CHECK_FALSE(errors[0]->j.contains("id"));
    CHECK(count(o.out, final_of_id("l2")) == 0);
    CHECK(served(o, "l3"));
}

void check_cancel_queued(const Outcome& o) {
    const Line* b = final_of(o.out, "b");
    CHECK(reason(b) == "cancel");
    CHECK(field(b, "completion_tokens") == 0);
    CHECK(tokens_of(o.out, "b").empty());
    CHECK(index_in(o.out, b) < index_in(o.out, final_of(o.out, "a")));
}

// One step is 50 ms: the cancel ends A within 3 steps and 0.5 s.
void check_cancel_running(const Outcome& o) {
    const Line* a = final_of(o.out, "a");
    REQUIRE(a != nullptr);
    CHECK(reason(a) == "cancel");
    const double s = seconds(a->at - o.at.at("cancel"));
    MESSAGE("cancel to final: " << s << " s");
    CHECK(s <= seconds(bound(3 * 0.05 + 0.5)));
    check_counted(o, "a");
    check_quiet_stderr(o);
}

void check_cancel_at_admission(const Outcome& o) {
    CHECK(reason(final_of(o.out, "a")) == "cancel");
    CHECK(tokens_of(o.out, "a").empty());
}

void check_cancel_unknown(const Outcome& o) {
    CHECK(count(o.err, has({{"type", "warning"}, {"code", "unknown_cancel"}})) == 1);
    CHECK(count(o.out, has({{"type", "final"}})) == 0);
}

void check_stop_trimming(const Outcome& o) {
    const std::string t = o.notes.value("T", "");
    const std::string stop = o.notes.value("S", "");
    REQUIRE(!stop.empty());
    MESSAGE("T = " << t << ", S = " << stop);
    const Line* f = final_of(o.out, "t2");
    REQUIRE(f != nullptr);
    CHECK(reason(f) == "stop");
    CHECK(f->j.value("stop_text", "") == stop);
    CHECK(text_of(o.out, "t2") == t.substr(0, t.find(stop)));
    const auto lines = tokens_of(o.out, "t2");
    CHECK(lines.size() == o.notes.value("completing", std::size_t{0}) + 1);
    // Each line's text extends a prefix of T: a held line is empty, no line repeats or reorders text.
    std::string so_far;
    for (const Line* l : lines) {
        so_far += l->j.value("text", "");
        CHECK_MESSAGE(t.starts_with(so_far), l->text);
    }
    check_counted(o, "t2");
}

void check_parts_and_special(const Outcome& o) {
    const std::int64_t eos_bytes = o.notes.value("eos_bytes", 0);
    CHECK(field(final_of(o.out, "c1"), "prompt_tokens") == 2 + eos_bytes);
    CHECK(field(final_of(o.out, "c2"), "prompt_tokens") == 3);
    CHECK(field(final_of(o.out, "c3"), "prompt_tokens") == 3);
    for (const char* id : {"c1", "c2", "c3"}) {
        CHECK_MESSAGE(reason(final_of(o.out, id)) == "done", id);
    }
    CHECK(error_code(final_of(o.out, "c4")) == "bad_request");
    CHECK(count(o.err, has({{"type", "error"}, {"id", "c4"}, {"code", "bad_request"}})) == 1);
    CHECK(reason(final_of(o.out, "g")) == "stop");
    const auto tokens = tokens_of(o.out, "g");
    REQUIRE(tokens.size() == 3);  // fake.eos_after 2: two plain tokens, then the EOS
    CHECK_FALSE(tokens[0]->j.contains("special"));
    CHECK_FALSE(tokens[1]->j.contains("special"));
    CHECK(tokens[2]->j.value("special", false));
}

void check_progress(const Outcome& o) {
    const auto lines = select(o.out, has({{"type", "progress"}, {"id", "g"}}));
    REQUIRE(lines.size() == 1 + (100 + 31) / 32);
    std::int64_t before = 0;
    for (const Line* l : lines) {
        CHECK(field(l, "prefilled") >= before);
        before = field(l, "prefilled");
    }
    const Line* f = final_of(o.out, "g");
    CHECK(field(lines.back(), "prefilled") == 100);
    CHECK(field(lines.back(), "prompt_tokens") == 100);
    CHECK(field(f, "prompt_tokens") == 100);
    CHECK(index_in(o.out, lines.back()) < first(o.out, token_of("g")));
}

void check_eof_drain(const Outcome& o) {
    CHECK(served(o, "a"));
    CHECK(served(o, "b"));
    CHECK(o.f.exit_code == 0);
    CHECK(count(o.err, has({{"type", "fatal"}})) == 0);
}

void check_sigterm(const Outcome& o) {
    const Line* a = final_of(o.out, "a");
    const Line* b = final_of(o.out, "b");
    CHECK(reason(a) == "cancel");
    CHECK(reason(b) == "cancel");
    CHECK(index_in(o.out, b) < index_in(o.out, a));
    CHECK(o.f.exit_code == 0);
    const double s = seconds(o.f.exited - o.at.at("signal"));
    MESSAGE("signal to exit: " << s << " s");
    CHECK(s <= seconds(bound(2)));
    CHECK(count(o.err, has({{"type", "fatal"}})) == 0);
}

void check_failure(const Outcome& o, const char* code, int exit_code) {
    CHECK(o.f.exit_code == exit_code);
    const Line* a = final_of(o.out, "a");
    const Line* b = final_of(o.out, "b");
    CHECK(error_code(a) == code);
    CHECK(error_code(b) == code);
    CHECK(index_in(o.out, a) < index_in(o.out, b));
    CHECK(index_in(o.out, b) == std::ssize(o.out) - 1);  // nothing after on stdout
    check_counted(o, "a");
    REQUIRE(!o.err.empty());
    CHECK(o.err.back().j.value("type", "") == "fatal");
    CHECK(o.err.back().j.value("code", "") == code);
}

void check_exit4(const Outcome& o) { check_failure(o, "backend_error", 4); }

void check_exit5(const Outcome& o) {
    check_failure(o, "step_timeout", 5);
    const double s = seconds(o.f.exited - o.at.at("before failure"));
    MESSAGE("last line before the hang to exit: " << s << " s");
    CHECK(s <= seconds(bound(2.5)));
}

void check_exit5_unread(const Outcome& o) {
    CHECK(o.f.exit_code == 5);
    const double s = seconds(o.f.exited - o.at.at("written"));
    MESSAGE("write to exit: " << s << " s");
    CHECK(s <= seconds(bound(1 + 5 + 1.5)));
    // A's admission progress was read before the write; everything after it is what the held pipe held, read after
    // the exit: finals error, in arrival order.
    std::vector<std::string> ids{"a"};
    for (int k = 0; k < 400; ++k) {
        ids.push_back("q" + std::to_string(k));
    }
    std::size_t next = 0;
    for (const Line& l : o.out) {
        if (l.at < o.at.at("written") && l.j.value("type", "") == "progress") {
            continue;
        }
        CHECK_MESSAGE(l.at >= o.f.exited, l.text);
        CHECK_MESSAGE(l.j.value("type", "") == "final", l.text);
        CHECK_MESSAGE(l.j.value("finish_reason", "") == "error", l.text);
        REQUIRE(next < ids.size());
        CHECK(l.j.value("id", "") == ids[next++]);
    }
    MESSAGE(next << " finals read after the exit");
    CHECK(next >= 2);          // finals were read from the held pipe: A's and a queued request's at least
    CHECK(next < ids.size());  // the pipe filled: the deadline, not the finals, ended the process
    const auto fatal = last(o.err, has({{"type", "fatal"}}));
    CHECK((fatal == -1 || fatal == std::ssize(o.err) - 1));
}

// The refusal of § Grammars: a final error unsupported_grammar for 5 prompt tokens, and nothing else for its id before
// it (no progress, token or stderr error).
void check_refused(const Outcome& o, const std::string& id) {
    CAPTURE(id);
    const auto finals = select(o.out, final_of_id(id));
    REQUIRE(!finals.empty());
    const Line* f = finals[0];
    CHECK(reason(f) == "error");
    CHECK(error_code(f) == "unsupported_grammar");
    CHECK(field(f, "prompt_tokens") == 5);
    CHECK(field(f, "completion_tokens") == 0);
    for (std::ptrdiff_t i = 0; i < index_in(o.out, f); ++i) {
        const json& j = o.out[static_cast<std::size_t>(i)].j;
        CHECK_MESSAGE(j.value("id", "") != id, o.out[static_cast<std::size_t>(i)].text);
    }
    CHECK(count(o.err, has({{"type", "error"}, {"id", id}})) == 0);
}

void check_grammar(const Outcome& o) {
    check_refused(o, "g1");
    const auto g1 = select(o.out, final_of_id("g1"));
    REQUIRE(g1.size() == 2);
    const std::string again = reason(g1[1]);
    CHECK((again == "stop" || again == "length"));
    check_refused(o, "g2");
    CHECK(tokens_of(o.out, "g2").empty());
    CHECK(index_in(o.out, final_of(o.out, "g2")) < index_in(o.out, final_of(o.out, "a")));
    CHECK(reason(final_of(o.out, "a")) == "length");
    for (const auto& [id, message] : std::vector<std::pair<std::string, std::string>>{
             {"b1", "grammar: "},
             {"b2", "grammar: "},
             {"b3", "grammar: not with ignore_eos"},
             {"b4", "grammar: unknown field"}}) {
        CAPTURE(id);
        const Line* f = final_of(o.out, id);
        REQUIRE(f != nullptr);
        CHECK(error_code(f) == "bad_request");
        CHECK(f->j["error"].value("message", "").starts_with(message));
    }
}

void check_cache_off(const Outcome& o) {
    const Line* stats = final_of(o.out, "k-stats");
    REQUIRE(stats != nullptr);
    CHECK(reason(stats) == "done");
    REQUIRE(stats->j.contains("result"));
    CHECK(stats->j["result"].is_object());
    CHECK(stats->j["result"]["enabled"].is_boolean());
    for (const char* id : {"k-get", "k-delete", "k-put", "k-render", "k-from", "k-live"}) {
        CAPTURE(id);
        CHECK(reason(final_of(o.out, id)) == "error");
        CHECK(error_code(final_of(o.out, id)) == "unknown_entry");
        CHECK(count(o.err, has({{"type", "error"}, {"id", id}})) == 0);
    }
    CHECK(index_in(o.out, final_of(o.out, "k-live")) < index_in(o.out, final_of(o.out, "a")));
    CHECK(reason(final_of(o.out, "a")) == "length");
    CHECK(served(o, "c"));
    const auto progress = select(o.out, has({{"type", "progress"}, {"id", "c"}}));
    REQUIRE(!progress.empty());
    for (const Line* l : progress) {
        CHECK(l->j.value("session", std::int64_t{-1}) == 0);
    }
    for (const Line* f : select(o.out, has({{"type", "final"}}))) {
        CHECK_MESSAGE(f->j.contains("cached_tokens"), f->text);
    }
    for (const auto& [id, named] : std::vector<std::pair<std::string, std::string>>{
             {"b-anon", "entry: "}, {"b-alone", "from: "}, {"b-count", "cache: "}}) {
        CAPTURE(id);
        const Line* f = final_of(o.out, id);
        REQUIRE(f != nullptr);
        CHECK(error_code(f) == "bad_request");
        CHECK(f->j["error"].value("message", "").starts_with(named));
    }
}

}  // namespace

// One case per scenario in each suite; the case name names the engine.
#define CONFORMANCE_CASE(name, check)                                                                            \
    TEST_CASE("ttiom: " name* doctest::test_suite("conformance_ttiom")) { check(result(name, ttiom_engine())); } \
    TEST_CASE("fake: " name* doctest::test_suite("conformance_fake")) { check(result(name, fake_engine())); }

CONFORMANCE_CASE("handshake", check_handshake)

CONFORMANCE_CASE("generate", check_generate)
CONFORMANCE_CASE("count", check_count)
CONFORMANCE_CASE("bad request", check_bad_request)
CONFORMANCE_CASE("bad JSON", check_bad_json)
CONFORMANCE_CASE("line_too_long", check_line_too_long)
CONFORMANCE_CASE("cancel queued", check_cancel_queued)
CONFORMANCE_CASE("cancel running", check_cancel_running)
CONFORMANCE_CASE("cancel at admission", check_cancel_at_admission)
CONFORMANCE_CASE("cancel unknown", check_cancel_unknown)
CONFORMANCE_CASE("stop trimming", check_stop_trimming)
CONFORMANCE_CASE("parts and special", check_parts_and_special)
CONFORMANCE_CASE("progress", check_progress)
CONFORMANCE_CASE("EOF drain", check_eof_drain)
CONFORMANCE_CASE("SIGTERM", check_sigterm)
CONFORMANCE_CASE("exit 4", check_exit4)
CONFORMANCE_CASE("exit 5", check_exit5)
CONFORMANCE_CASE("exit 5, stdout unread", check_exit5_unread)
CONFORMANCE_CASE("grammar", check_grammar)
CONFORMANCE_CASE("cache_off", check_cache_off)
