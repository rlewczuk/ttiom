// SPDX-License-Identifier: Apache-2.0

// The batch checks (002-ENGINE/BATCH/TESTS spec § The four checks): the committed prompt set, the timed writer, the
// stream checker, the token comparison and the four case bodies. One body serves both the model entries
// (test_engine_batch.cpp, 32 sessions on the device) and host_engine_batch (8 sessions on --fake-backend), so the
// host run catches harness bugs before a 30-min device run.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model_run.hpp"
#include "subprocess.hpp"

namespace ttiom::test::engine::batch {

using Clock = Subprocess::Clock;
using Ids = std::vector<std::int32_t>;

struct PromptSet {
    std::vector<Ids> prompts;
    std::vector<double> start_s;
};

// The first field of `sha256sum path`: the repository has no C++ sha256 (plan decision 6).
inline std::string sha256_of(const std::filesystem::path& path) {
    Subprocess s({"/usr/bin/sha256sum", path.string()});
    s.close_stdin();
    const Subprocess::Finished f = s.finish(Clock::now() + std::chrono::seconds(60));
    if (f.exit_code != 0 || f.out.empty() || f.out[0].text.size() < 64) {
        throw std::runtime_error("sha256sum " + path.string() + " failed");
    }
    return f.out[0].text.substr(0, 64);
}

// python/src/ttiom/eval/data/batch-prompts.json under source_dir, checked against spec § Prompts' formula and the
// sha256 of speed-prompt.ids.json beside it; prompt i is BOS, then ids[1 + offset .. offset + tokens - 1].
inline PromptSet read_prompt_set(const std::filesystem::path& source_dir) {
    const std::filesystem::path data = source_dir / "python" / "src" / "ttiom" / "eval" / "data";
    const std::filesystem::path ids_path = data / "speed-prompt.ids.json";
    const nlohmann::json set = nlohmann::json::parse(std::ifstream(data / "batch-prompts.json"));
    if (set.at("version") != "v1") {
        throw std::runtime_error("batch-prompts.json: version " + set.at("version").dump());
    }
    if (set.at("sha256") != sha256_of(ids_path)) {
        throw std::runtime_error("batch-prompts.json: its sha256 is not speed-prompt.ids.json's");
    }
    const nlohmann::json ids = nlohmann::json::parse(std::ifstream(ids_path)).at("ids");
    const nlohmann::json& entries = set.at("prompts");
    if (entries.size() != 32) {
        throw std::runtime_error("batch-prompts.json: " + std::to_string(entries.size()) + " prompts");
    }
    PromptSet r;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const auto tokens = entries[i].at("tokens").get<std::size_t>();
        const auto offset = entries[i].at("offset").get<std::size_t>();
        if (tokens != 100 + 1900 * ((13 * i) % 32) / 31 || offset != (1021 * i) % (8193 - tokens) ||
            entries[i].at("start_s").get<double>() != static_cast<double>(i)) {
            throw std::runtime_error("batch-prompts.json: entry " + std::to_string(i) + " is not the formula's");
        }
        Ids p{0};
        for (std::size_t j = 1 + offset; j < offset + tokens; ++j) {
            p.push_back(ids.at(j).get<std::int32_t>());
        }
        r.prompts.push_back(std::move(p));
        r.start_s.push_back(static_cast<double>(i));
    }
    return r;
}

// --- the stream checker

struct Expect {
    std::size_t prompt_tokens = 0;
    int min_tokens = 0, max_tokens = 0;  // the token events and completion_tokens, within [min, max]
    std::string finish_reason;
};
using Expected = std::map<std::string, Expect>;

// The errors of a run's stdout lines against `expected`: every id known, token events only before its one final,
// as many as its completion_tokens and within the range, its prompt_tokens and finish_reason. The engine's id-less
// `busy` liveness lines, which may come between any two lines, are skipped, as a driver does (docs/ENGINE-JSONL.md).
inline std::vector<std::string> check_streams(const std::vector<nlohmann::json>& out, const Expected& expected) {
    std::vector<std::string> errors;
    std::map<std::string, int> tokens;
    std::map<std::string, nlohmann::json> finals;
    for (const nlohmann::json& j : out) {
        const std::string id = j.value("id", ""), type = j.value("type", "");
        if (type == "busy" && !j.contains("id")) {
            continue;
        }
        if (!expected.contains(id)) {
            errors.push_back("unknown id: " + j.dump());
        } else if (finals.contains(id)) {
            errors.push_back(id + ": a " + (type + " after its final"));
        } else if (type == "token") {
            ++tokens[id];
        } else if (type == "progress") {
            if (tokens[id] > 0) {
                errors.push_back(id + ": a progress after its first token");
            }
        } else if (type == "final") {
            finals[id] = j;
        } else {
            errors.push_back(id + ": unexpected line " + j.dump());
        }
    }
    for (const auto& [id, e] : expected) {
        const auto f = finals.find(id);
        if (f == finals.end()) {
            errors.push_back(id + ": no final");
            continue;
        }
        const nlohmann::json& fin = f->second;
        const int n = tokens[id];
        if (fin.value("completion_tokens", -1) != n) {
            errors.push_back(
                id + ": " + std::to_string(n) + " token events, completion_tokens " +
                fin.value("completion_tokens", nlohmann::json()).dump());
        }
        if (n < e.min_tokens || n > e.max_tokens) {
            errors.push_back(
                id + ": " + std::to_string(n) + " tokens, expected " + std::to_string(e.min_tokens) + "-" +
                std::to_string(e.max_tokens));
        }
        if (fin.value("prompt_tokens", std::size_t{0}) != e.prompt_tokens) {
            errors.push_back(
                id + ": prompt_tokens " + fin.value("prompt_tokens", nlohmann::json()).dump() + ", expected " +
                std::to_string(e.prompt_tokens));
        }
        if (fin.value("finish_reason", "") != e.finish_reason) {
            errors.push_back(
                id + ": finish_reason " + fin.value("finish_reason", "") + ", expected " + e.finish_reason);
        }
    }
    return errors;
}

// The first index at which a and b differ (the shorter length when one is a prefix of the other).
inline std::optional<std::size_t> first_difference(const Ids& a, const Ids& b) {
    const auto [ia, ib] = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
    if (ia == a.end() && ib == b.end()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(ia - a.begin());
}

// --- the rig and the timed writer

// One configuration of the four bodies: the model's (32 sessions, spec counts) or the host's (8 on the fake).
struct Rig {
    std::string name;                     // the kept lines' directory prefix
    std::vector<std::string> args;        // the engine's, sessions included
    std::vector<std::string> repro_args;  // added for batch_repro (reproducible=true)
    std::vector<Ids> prompts{};
    std::vector<double> start_s{};
    int tokens = 0;         // batch_concurrent and batch_repro
    int short_tokens = 0;   // batch_queue and batch_cancel
    int cancel_after = 0;   // batch_cancel: the cancel follows this many tokens of the cancelled request
    int cancel_tokens = 0;  // batch_cancel: the cancelled request's max_tokens (0: short_tokens)
    std::size_t cancel_index = 7;
    std::size_t b_engines = 2;        // batch_repro's run B
    bool parallel_runs = false;       // batch_repro: run A's and B's engines at once, in threads (host only)
    std::chrono::seconds timeout{0};  // per engine
    // batch_repro: run A's own args after the others (its routing trace); with c_args, a run C of every request one
    // at a time in one engine at args, repro_args then c_args, whose ids and cache_slots must equal A's (its config
    // may differ); each_run, if set, sees every run's EngineRun with its name ('A', 'B' for each of B's engines, 'C').
    std::vector<std::string> a_args{};
    std::vector<std::string> c_args{};
    std::function<void(const EngineRun&, char)> each_run{};
};

inline std::string rid(std::size_t k) { return "r" + std::to_string(k); }

inline nlohmann::json generate(const std::string& id, const Ids& prompt, int max_tokens) {
    return {
        {"type", "generate"},
        {"id", id},
        {"tokens", prompt},
        {"max_tokens", max_tokens},
        {"temperature", 0},
        {"ignore_eos", true}};
}

// The stdout lines read so far while the engine runs, each parsed once.
struct Watch {
    std::vector<nlohmann::json> lines;
    std::map<std::string, int> tokens;
    std::set<std::string> finished;
};

// Pumps the child's stdout into w until done() holds (checked after each line) or until; false at until.
inline bool pump_until(Subprocess& p, Watch& w, const std::function<bool()>& done, Clock::time_point until) {
    if (done()) {
        return true;
    }
    std::size_t i = 0;
    return p
        .wait_line(
            Subprocess::Stream::out,
            [&](const std::string& t) {
                if (i++ < w.lines.size()) {
                    return false;  // parsed by an earlier call
                }
                nlohmann::json j = nlohmann::json::parse(t, nullptr, false);
                if (j.is_object()) {
                    const std::string id = j.value("id", "");
                    if (j.value("type", "") == "token") {
                        ++w.tokens[id];
                    } else if (j.value("type", "") == "final") {
                        w.finished.insert(id);
                    }
                }
                w.lines.push_back(std::move(j));
                return done();
            },
            until)
        .has_value();
}

inline bool wait_cache_loaded(Subprocess& p, Clock::time_point until) {
    return p
        .wait_line(
            Subprocess::Stream::err,
            [](const std::string& t) {
                const nlohmann::json j = nlohmann::json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == "cache_loaded";
            },
            until)
        .has_value();
}

// Once the cache is loaded, writes requests[k] start_s[k] seconds after the first write, pumping stdout meanwhile;
// returns when each was written.
inline std::vector<Clock::time_point> write_timed(
    Subprocess& p,
    Watch& w,
    const std::vector<nlohmann::json>& requests,
    const std::vector<double>& start_s,
    Clock::time_point until) {
    std::vector<Clock::time_point> at;
    if (!wait_cache_loaded(p, until)) {
        return at;
    }
    const Clock::time_point t0 = Clock::now();
    for (std::size_t k = 0; k < requests.size(); ++k) {
        const auto due = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(start_s.at(k)));
        pump_until(p, w, [] { return false; }, std::min(due, until));
        at.push_back(Clock::now());
        p.write(requests[k].dump() + "\n");
    }
    return at;
}

inline bool all_finished(const Watch& w, std::size_t n) { return w.finished.size() == n; }

// exit 0, no failure event, every line a strict protocol line, and a valid stream for every id.
inline void check_run(const EngineRun& r, const Expected& expected) {
    CHECK(r.exit_code == 0);
    for (const std::string& problem : r.strict_problems) {
        CHECK_MESSAGE(false, problem);
    }
    for (const auto& j : r.err) {
        const std::string type = j.value("type", "");
        CHECK_MESSAGE((type != "fatal" && type != "error" && type != "startup_failed"), j.dump());
    }
    for (const std::string& e : check_streams(r.out, expected)) {
        CHECK_MESSAGE(false, e);
    }
}

// The index in r.out of the first final, or of the first line of `id`; r.out.size() when none.
inline std::size_t first_final(const EngineRun& r) {
    for (std::size_t i = 0; i < r.out.size(); ++i) {
        if (r.out[i].value("type", "") == "final") {
            return i;
        }
    }
    return r.out.size();
}
inline std::size_t first_line_of(const EngineRun& r, const std::string& id) {
    for (std::size_t i = 0; i < r.out.size(); ++i) {
        if (r.out[i].value("id", "") == id) {
            return i;
        }
    }
    return r.out.size();
}

// The 32 (or 8) requests of every body, all greedy with ignore_eos.
inline std::vector<nlohmann::json> requests_of(const Rig& rig, int max_tokens) {
    std::vector<nlohmann::json> r;
    r.reserve(rig.prompts.size());
    for (std::size_t k = 0; k < rig.prompts.size(); ++k) {
        r.push_back(generate(rid(k), rig.prompts[k], max_tokens));
    }
    return r;
}

inline Expected expect_all(const Rig& rig, int tokens) {
    Expected e;
    for (std::size_t k = 0; k < rig.prompts.size(); ++k) {
        e[rid(k)] = {
            .prompt_tokens = rig.prompts[k].size(),
            .min_tokens = tokens,
            .max_tokens = tokens,
            .finish_reason = "length"};
    }
    return e;
}

// One engine serving the requests at their start_s, run until every final.
inline EngineRun run_timed(
    const Rig& rig,
    const std::vector<std::string>& args,
    const std::vector<nlohmann::json>& requests,
    const RunDir& dir,
    std::vector<Clock::time_point>& written) {
    return run_engine(args, {}, dir, rig.timeout, {.before_requests = [&](Subprocess& p) {
                          const auto until = Clock::now() + rig.timeout;
                          Watch w;
                          written = write_timed(p, w, requests, rig.start_s, until);
                          pump_until(p, w, [&] { return all_finished(w, requests.size()); }, until);
                      }});
}

// --- the four bodies

// batch_concurrent: every request at its start_s, even ones greedy, odd ones sampled; every final length; the last
// request written before the first final (all in flight); the ids' tokens interleave.
inline void concurrent(const Rig& rig) {
    const std::size_t n = rig.prompts.size();
    std::vector<nlohmann::json> requests = requests_of(rig, rig.tokens);
    for (std::size_t k = 1; k < n; k += 2) {
        requests[k]["temperature"] = 0.7;
        requests[k]["top_p"] = 0.9;
        requests[k]["seed"] = k;
    }
    const KeptRunDir kept(rig.name + "-concurrent");
    std::vector<Clock::time_point> written;
    const EngineRun r = run_timed(rig, rig.args, requests, kept.dir, written);
    check_run(r, expect_all(rig, rig.tokens));
    REQUIRE(written.size() == n);
    const std::size_t f = first_final(r);
    REQUIRE(f < r.out.size());
    CHECK_MESSAGE(written.back() < r.out_at[f], "the first final came before the last request was written");
    std::size_t changes = 0;
    std::string last;
    for (const auto& j : r.of("token", false)) {
        const std::string id = j.value("id", "");
        changes += !last.empty() && id != last ? 1 : 0;
        last = id;
    }
    CHECK_MESSAGE(
        changes >= n, "the ids' tokens do not interleave: ", changes, " changes");  // n - 1 if each runs alone
    MESSAGE(rig.name, " concurrent: ", r.seconds, " s");
}

// batch_queue: the n requests at their start_s, then one more (prompt 0, id q) once every one has its first token;
// q is written while all n run, has no line before the first final of the n, and has queue_ms > 0.
inline void queue(const Rig& rig) {
    const std::size_t n = rig.prompts.size();
    const std::vector<nlohmann::json> requests = requests_of(rig, rig.short_tokens);
    const KeptRunDir kept(rig.name + "-queue");
    Clock::time_point q_written{};
    bool all_tokened = false;
    const EngineRun r = run_engine(rig.args, {}, kept.dir, rig.timeout, {.before_requests = [&](Subprocess& p) {
                                       const auto until = Clock::now() + rig.timeout;
                                       Watch w;
                                       write_timed(p, w, requests, rig.start_s, until);
                                       all_tokened = pump_until(p, w, [&] { return w.tokens.size() == n; }, until);
                                       q_written = Clock::now();
                                       p.write(generate("q", rig.prompts[0], rig.short_tokens).dump() + "\n");
                                       pump_until(p, w, [&] { return all_finished(w, n + 1); }, until);
                                   }});
    Expected e = expect_all(rig, rig.short_tokens);
    e["q"] = e[rid(0)];
    check_run(r, e);
    CHECK(all_tokened);
    const std::size_t f = first_final(r);
    REQUIRE(f < r.out.size());
    CHECK_MESSAGE(q_written < r.out_at[f], "a request had ended before q was written: q did not queue");
    CHECK_MESSAGE(first_line_of(r, "q") > f, "q has a line before the first final");
    CHECK(r.out[f].value("id", "") != "q");
    const nlohmann::json fq = r.final_of("q");
    REQUIRE(fq.is_object());
    const double queue_ms = fq.at("timings").at("queue_ms").get<double>();
    CHECK(queue_ms > 0);
    MESSAGE(rig.name, " queue: q queued ", queue_ms, " ms; ", r.seconds, " s");
}

// batch_cancel: the n requests at their start_s; a cancel of request cancel_index after its cancel_after-th token
// ends it with cancel and cancel_after <= completion_tokens < cancel_tokens (its max_tokens); the others end length.
inline void cancel(const Rig& rig) {
    const std::size_t n = rig.prompts.size();
    const std::string victim = rid(rig.cancel_index);
    const int victim_tokens = rig.cancel_tokens > 0 ? rig.cancel_tokens : rig.short_tokens;
    std::vector<nlohmann::json> requests = requests_of(rig, rig.short_tokens);
    requests[rig.cancel_index]["max_tokens"] = victim_tokens;
    const KeptRunDir kept(rig.name + "-cancel");
    bool reached = false;
    const EngineRun r =
        run_engine(rig.args, {}, kept.dir, rig.timeout, {.before_requests = [&](Subprocess& p) {
                       const auto until = Clock::now() + rig.timeout;
                       Watch w;
                       write_timed(p, w, requests, rig.start_s, until);
                       reached = pump_until(p, w, [&] { return w.tokens[victim] >= rig.cancel_after; }, until);
                       p.write(nlohmann::json{{"type", "cancel"}, {"id", victim}}.dump() + "\n");
                       pump_until(p, w, [&] { return all_finished(w, n); }, until);
                   }});
    Expected e = expect_all(rig, rig.short_tokens);
    e[victim] = {
        .prompt_tokens = rig.prompts[rig.cancel_index].size(),
        .min_tokens = rig.cancel_after,
        .max_tokens = victim_tokens - 1,
        .finish_reason = "cancel"};
    check_run(r, e);
    CHECK(reached);
    MESSAGE(rig.name, " cancel: ", victim, " ended after ", token_ids(r, victim).size(), " tokens; ", r.seconds, " s");
}

// The config event's fields that must agree between two engines of one configuration: config without the learned
// profile's path (each run has its own; unused in Reproducible Mode, plan decision 4), config and source without the
// routing trace's (run A's own), and build.
inline nlohmann::json comparable_config(const EngineRun& r) {
    const std::vector<nlohmann::json> c = r.of("config");
    if (c.size() != 1) {
        return {};
    }
    nlohmann::json j = {{"config", c[0].at("config")}, {"source", c[0].at("source")}, {"build", c[0].at("build")}};
    j["config"].erase("placement.profile.learned");
    j["config"].erase("placement.trace");
    j["source"].erase("placement.trace");
    return j;
}

inline nlohmann::json cache_slots(const EngineRun& r) {
    const std::vector<nlohmann::json> ready = r.of("ready");
    return ready.size() == 1 ? ready[0].at("cache_slots") : nlohmann::json();
}

// batch_repro: run A serves every request concurrently (at start_s), run B the same requests one at a time, each
// written after the previous final, in b_engines fresh engines of the same configuration; each id's tokens in A
// equal those in B, and the engines' config events and cache_slots are equal. With c_args, run C (Rig). Returns run
// A's cache_slots.
inline nlohmann::json repro(const Rig& rig) {
    const std::size_t n = rig.prompts.size();
    std::vector<std::string> args = rig.args;
    args.insert(args.end(), rig.repro_args.begin(), rig.repro_args.end());
    const std::vector<nlohmann::json> requests = requests_of(rig, rig.tokens);

    const KeptRunDir kept_a(rig.name + "-repro-a");
    std::optional<EngineRun> run_a;
    const auto start_a = [&] {
        std::vector<std::string> a = args;
        a.insert(a.end(), rig.a_args.begin(), rig.a_args.end());
        std::vector<Clock::time_point> written;
        run_a = run_timed(rig, a, requests, kept_a.dir, written);
    };

    // Requests [from, to) one at a time, each written after the previous final, in one fresh engine.
    const auto alone =
        [&](const std::vector<std::string>& at, const std::string& name, std::size_t from, std::size_t to) {
            const KeptRunDir kept(rig.name + "-repro-" + name);
            return run_engine(at, {}, kept.dir, rig.timeout, {.before_requests = [&](Subprocess& p) {
                                  const auto until = Clock::now() + rig.timeout;
                                  Watch w;
                                  if (!wait_cache_loaded(p, until)) {
                                      return;
                                  }
                                  for (std::size_t k = from; k < to; ++k) {
                                      p.write(requests[k].dump() + "\n");
                                      if (!pump_until(p, w, [&] { return w.finished.contains(rid(k)); }, until)) {
                                          return;
                                      }
                                  }
                              }});
        };
    const std::size_t per = (n + rig.b_engines - 1) / rig.b_engines;
    std::vector<std::optional<EngineRun>> b(rig.b_engines);
    const auto run_b = [&](std::size_t e) {
        b[e] = alone(args, "b" + std::to_string(e), e * per, std::min(n, (e + 1) * per));
    };
    std::optional<EngineRun> c;
    const auto run_c = [&] {
        std::vector<std::string> at = args;
        at.insert(at.end(), rig.c_args.begin(), rig.c_args.end());
        c = alone(at, "c", 0, n);
    };
    if (rig.parallel_runs) {
        std::vector<std::thread> threads;
        threads.reserve(2 + rig.b_engines);
        threads.emplace_back(start_a);
        for (std::size_t e = 0; e < rig.b_engines; ++e) {
            threads.emplace_back(run_b, e);
        }
        if (!rig.c_args.empty()) {
            threads.emplace_back(run_c);
        }
        for (auto& t : threads) {
            t.join();
        }
    } else {
        start_a();
        for (std::size_t e = 0; e < rig.b_engines; ++e) {
            run_b(e);
        }
        if (!rig.c_args.empty()) {
            run_c();
        }
    }
    REQUIRE(run_a.has_value());
    const EngineRun& a = *run_a;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    check_run(a, expect_all(rig, rig.tokens));
    if (rig.each_run) {
        rig.each_run(a, 'A');
    }

    // A run alone of requests [from, to) against A: its streams, ids and cache_slots, and with `config` its config.
    const auto against_a = [&](const EngineRun& r, char name, std::size_t from, std::size_t to, bool config) {
        Expected exp;
        for (std::size_t k = from; k < to; ++k) {
            exp[rid(k)] = expect_all(rig, rig.tokens).at(rid(k));
        }
        check_run(r, exp);
        if (config) {
            CHECK(comparable_config(r) == comparable_config(a));
        }
        CHECK(cache_slots(r) == cache_slots(a));
        for (const auto& [id, _] : exp) {
            const auto d = first_difference(token_ids(a, id), token_ids(r, id));
            CHECK_MESSAGE(!d.has_value(), id, ": the tokens of A and this run first differ at index ", d.value_or(0));
        }
        if (rig.each_run) {
            rig.each_run(r, name);
        }
    };
    CHECK_FALSE(comparable_config(a).is_null());
    for (std::size_t e = 0; e < rig.b_engines; ++e) {
        CAPTURE(e);
        REQUIRE(b[e].has_value());
        against_a(*b[e], 'B', e * per, std::min(n, (e + 1) * per), true);  // NOLINT(bugprone-unchecked-optional-access)
    }
    if (!rig.c_args.empty()) {
        INFO("run C");
        REQUIRE(c.has_value());
        against_a(*c, 'C', 0, n, false);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }
    MESSAGE(rig.name, " repro: A ", a.seconds, " s, cache_slots ", cache_slots(a).dump());
    for (std::size_t e = 0; e < rig.b_engines; ++e) {
        if (const auto& run = b[e]) {
            MESSAGE(rig.name, " repro: B", e, " ", run->seconds, " s");
        }
    }
    if (c) {
        MESSAGE(rig.name, " repro: C ", c->seconds, " s");
    }
    return cache_slots(a);
}

}  // namespace ttiom::test::engine::batch
