// SPDX-License-Identifier: Apache-2.0

// The engine's protocol 4 against 003-SERVER/ENGINE-PROTOCOL's Spec and docs/ENGINE-JSONL.md, through Engine with
// FakeBackend and ByteCodec (support/engine_harness.hpp), every line read checked strictly. Expected values come
// from the doc's tables and from ByteCodec's one token per byte.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <mutex>
#include <set>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "support/engine_harness.hpp"
#include "engine/prompt_check.hpp"
#include "support/forwarding.hpp"
#include "support/grammar.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/protocol/request.hpp"

using nlohmann::json;
using ttiom::engine::detail::check_prompt;
using ttiom::engine::detail::PromptCheck;
using ttiom::test::engine::check_refusal;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::Forwarding;
using ttiom::test::engine::grammar_refusal;
using ttiom::test::engine::TestCodec;
using Lines = std::vector<json>;

namespace {

json gen(const std::string& id, const json& fields) {
    json j{{"type", "generate"}, {"id", id}};
    j.update(fields);
    return j;
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

// Sends `lines` (one write), closes stdin, runs to EOF on `backend` (the FakeBackend when null); run() returns 0.
void serve(EngineHarness& h, const std::vector<json>& lines, ttiom::engine::Backend* backend = nullptr) {
    std::string all;
    for (const json& l : lines) {
        all += l.dump() + "\n";
    }
    h.send(all);
    h.close();
    h.start(backend);
    CHECK(h.join() == 0);
}

// Sends `text` as is, closes stdin, runs to EOF on the FakeBackend; run() returns 0.
void serve_raw(EngineHarness& h, const std::string& text) {
    h.send(text);
    h.close();
    h.start();
    CHECK(h.join() == 0);
}

// Polls `done` every 2 ms; false after 10 s.
bool poll(const std::function<bool()>& done) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

// n byte tokens of 'a'.
json tokens(std::size_t n) { return std::vector<std::int32_t>(n, 3 + 'a'); }

// One final error context_length_exceeded with prompt_tokens n and the doc's message.
void check_exceeded(const Lines& finals, std::int64_t n, std::int64_t limit = 64) {
    REQUIRE(finals.size() == 1);
    CHECK(finals[0].at("finish_reason") == "error");
    CHECK(finals[0].at("prompt_tokens") == n);
    CHECK(finals[0].at("completion_tokens") == 0);
    CHECK(finals[0].at("error").at("code") == "context_length_exceeded");
    CHECK(
        finals[0].at("error").at("message") ==
        "prompt: " + std::to_string(n) + " tokens reach the context of " + std::to_string(limit));
}

// A grammar GRAMMAR refuses.
const std::string bad_grammar = "not a grammar";

// Forwarding at any session count, recording the threads of its prefill and window calls: the Step Thread's.
class StepThreads final : public Forwarding {
public:
    using Forwarding::Forwarding;
    using Forwarding::prefill;
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
        record();
        fake_.prefill(session, ids, full_from);
    }
    void window(std::span<const ttiom::engine::Part> parts) override {
        record();
        fake_.window(parts);
    }
    std::set<std::thread::id> threads() const {
        const std::lock_guard lock(mutex_);
        return threads_;
    }

private:
    void record() {
        const std::lock_guard lock(mutex_);
        threads_.insert(std::this_thread::get_id());
    }
    mutable std::mutex mutex_;
    std::set<std::thread::id> threads_;
};

// How many of `ids` encoded on one of `threads`.
std::size_t on(const std::vector<std::thread::id>& ids, const std::set<std::thread::id>& threads) {
    return static_cast<std::size_t>(
        std::count_if(ids.begin(), ids.end(), [&](std::thread::id t) { return threads.contains(t); }));
}

}  // namespace

TEST_SUITE("protocol") {
    TEST_CASE("ready: the protocol version, sessions and context_length the effective values") {
        EngineHarness h({"sessions=4", "context_length=4096"});
        Forwarding backend(h);
        backend.info_sessions = 2;
        backend.info_max_context = 1024;
        serve(h, {}, &backend);
        const Lines ready = of(h.err().lines(), "ready");
        REQUIRE(ready.size() == 1);
        CHECK(ready[0].at("protocol") == 4);
        CHECK(ready[0].at("sessions") == 2);
        CHECK(ready[0].at("context_length") == 1024);
    }

    TEST_CASE(
        "context_length_exceeded: 64 tokens at context_length 64, as tokens and as text; a final only; 63 served") {
        EngineHarness h({"context_length=64"});
        serve(
            h,
            {gen("t64", {{"tokens", tokens(64)}, {"max_tokens", 1}}),
             gen("x64", {{"text", std::string(64, 'a')}, {"max_tokens", 1}}),
             gen("t63", {{"tokens", tokens(63)}, {"max_tokens", 1}}),
             gen("x63", {{"text", std::string(63, 'a')}, {"max_tokens", 1}})});
        const Lines out = h.out().lines();
        for (const std::string id : {"t64", "x64"}) {
            CAPTURE(id);
            check_exceeded(of(out, "final", id), 64);
            CHECK(of(out, "progress", id).empty());
            CHECK(of(out, "token", id).empty());
        }
        for (const std::string id : {"t63", "x63"}) {
            CAPTURE(id);
            const Lines served = of(out, "final", id);
            REQUIRE(served.size() == 1);
            CHECK(served[0].at("finish_reason") == "length");
            CHECK(served[0].at("prompt_tokens") == 63);
        }
        CHECK(of(h.err().lines(), "error").empty());  // context_length_exceeded is a final only
        // The rejected two never reach the backend: two admissions, each a reset or a restore at R > 0.
        const auto record = h.fake().record();
        CHECK(
            record.resets +
                std::count_if(
                    record.restore_log.begin(), record.restore_log.end(), [](const auto& r) { return r.R > 0; }) ==
            2);
    }

    TEST_CASE("encode errors: an encoder exception is a final bad_request; the next request is served; exit 0 at EOF") {
        EngineHarness h;
        TestCodec codec;
        Forwarding backend(h);
        backend.codec_override = &codec;
        serve(
            h,
            {gen("bad", {{"text", "x" + codec.throw_on}, {"max_tokens", 1}}),
             gen("ok", {{"text", "hi"}, {"max_tokens", 1}})},
            &backend);  // serve() checks the exit code 0
        const Lines out = h.out().lines();
        const Lines bad = of(out, "final", "bad");
        REQUIRE(bad.size() == 1);
        CHECK(bad[0].at("finish_reason") == "error");
        CHECK(bad[0].at("error").at("code") == "bad_request");
        CHECK(bad[0].at("error").at("message") == "text: TestCodec: the throw marker");
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("id") == "bad");
        CHECK(of(h.err().lines(), "fatal").empty());
        REQUIRE(of(out, "final", "ok").size() == 1);
        CHECK(of(out, "final", "ok")[0].at("finish_reason") == "length");
    }

    TEST_CASE("count before the Codec is handed: a final bad_request, prompt_tokens 0, and its stderr error") {
        EngineHarness h;
        h.engine().start_input();  // the reader alone: run() not called
        h.send(json{{"type", "count"}, {"id", "c"}, {"text", "hello"}});
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "c").empty(); }));
        const json f = of(h.out().lines(), "final", "c").at(0);
        CHECK(f.at("finish_reason") == "error");
        CHECK(f.at("error").at("code") == "bad_request");
        CHECK(f.at("error").at("message") == "count: the engine is not ready");
        CHECK(f.at("prompt_tokens") == 0);
        CHECK(f.at("seed") == 0);
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("id") == "c");
        CHECK(errors[0].at("code") == "bad_request");
    }

    TEST_CASE("count after ready: prompt_tokens as the generate's, text and tokens; N >= L context_length_exceeded") {
        EngineHarness h({"context_length=64"});
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        const json text{{"text", "hello world"}}, ids{{"tokens", tokens(9)}};
        const auto count = [](const std::string& id, const json& prompt) {
            json j{{"type", "count"}, {"id", id}};
            j.update(prompt);
            return j;
        };
        std::string all;
        for (const json& l :
             {count("ct", text),
              count("ci", ids),
              count("c64", {{"tokens", tokens(64)}}),
              count("x64", {{"text", std::string(64, 'a')}}),
              gen("gt", {{"text", "hello world"}, {"max_tokens", 1}}),
              gen("gi", {{"tokens", tokens(9)}, {"max_tokens", 1}})}) {
            all += l.dump() + "\n";
        }
        h.send(all);
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        for (const auto& [c, g] : {std::pair{"ct", "gt"}, std::pair{"ci", "gi"}}) {
            CAPTURE(c);
            const json f = of(out, "final", c).at(0);
            CHECK(f.at("finish_reason") == "done");
            CHECK(f.at("prompt_tokens") == of(out, "final", g).at(0).at("prompt_tokens"));
            CHECK(f.at("completion_tokens") == 0);
            CHECK(f.at("seed") == 0);
            CHECK(f.at("timings").at("queue_ms") == 0.0);
            CHECK(f.at("timings").at("prefill_ms") == 0.0);
            CHECK(f.at("stats").at("routed_picks") == 0);
            for (const auto& [phase, p] : f.at("timings").at("breakdown").items()) {  // the nine counts too
                CAPTURE(phase);
                for (const char* k :
                     {"routed_picks",
                      "hot_picks",
                      "host_picks",
                      "offline_picks",
                      "ssd_demand_bytes",
                      "ssd_promotion_bytes",
                      "ssd_prefetch_bytes",
                      "ssd_fill_bytes",
                      "ssd_cache_bytes"}) {
                    CAPTURE(k);
                    CHECK(p.at(k) == 0);
                }
            }
        }
        CHECK(of(out, "final", "ct").at(0).at("prompt_tokens") == 11);
        check_exceeded(of(out, "final", "c64"), 64);
        check_exceeded(of(out, "final", "x64"), 64);
        CHECK(of(h.err().lines(), "error").empty());
        for (const std::string id : {"ct", "ci", "c64", "x64"}) {  // no diag follows a count's final
            CAPTURE(id);
            CHECK(of(h.err().lines(), "diag", id).empty());
        }
    }

    TEST_CASE("count during Reproducible Mode's blocking load, before ready: a final bad_request") {
        // FakeBackend's load, made to block until released.
        class SlowLoad final : public Forwarding {
        public:
            using Forwarding::Forwarding;
            void load_initial_experts(bool wait) override {
                {
                    std::unique_lock lock(mutex_);
                    entered_ = true;
                    cv_.notify_all();
                    cv_.wait(lock, [this] { return released_; });
                }
                Forwarding::load_initial_experts(wait);
            }
            bool wait_entered() {
                std::unique_lock lock(mutex_);
                return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
            }
            void release() {
                {
                    const std::lock_guard lock(mutex_);
                    released_ = true;
                }
                cv_.notify_all();
            }

        private:
            std::mutex mutex_;
            std::condition_variable cv_;
            bool entered_ = false, released_ = false;
        };
        EngineHarness h({"reproducible=true"});
        SlowLoad backend(h);
        h.start(&backend);
        REQUIRE(backend.wait_entered());
        h.send(json{{"type", "count"}, {"id", "c"}, {"text", "hello"}});
        const bool answered = h.out().wait_for([](const Lines& l) { return !of(l, "final", "c").empty(); });
        backend.release();
        h.close();
        CHECK(h.join() == 0);
        REQUIRE(answered);
        const json f = of(h.out().lines(), "final", "c").at(0);
        CHECK(f.at("error").at("code") == "bad_request");
        CHECK(f.at("error").at("message") == "count: the engine is not ready");
        const Lines err = h.err().lines();
        const auto ready = std::find_if(err.begin(), err.end(), [](const json& e) { return e.at("type") == "ready"; });
        const auto error = std::find_if(err.begin(), err.end(), [](const json& e) { return e.at("type") == "error"; });
        CHECK(error < ready);  // the count was answered before ready was written
    }

    TEST_CASE("run() waits out a count's encode before it returns, so the Codec outlives it") {
        EngineHarness h;
        TestCodec codec;
        Forwarding backend(h);
        backend.codec_override = &codec;
        h.start(&backend);
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        h.send(json{{"type", "count"}, {"id", "c"}, {"text", "x" + codec.block_on}});
        REQUIRE(codec.wait_entered());
        h.engine().request_stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK_FALSE(h.returned());  // serve() has stopped; the revoke waits for the encode
        codec.release();
        CHECK(h.join() == 0);
        CHECK(h.out().wait_for([](const Lines& l) { return !of(l, "final", "c").empty(); }));
        CHECK(of(h.out().lines(), "final", "c").at(0).at("finish_reason") == "done");
    }

    TEST_CASE("count during a 2 s step: its final within 0.5 s, no diag; a cancel of its id is unknown_cancel") {
        EngineHarness h({"fake.step_ms=2000"});
        h.start();
        h.send(gen("g", {{"text", "hi"}, {"max_tokens", 1}}));
        REQUIRE(poll([&] { return h.fake().record().steps >= 1; }));  // inside g's first step
        const auto sent = std::chrono::steady_clock::now();
        h.send(json{{"type", "count"}, {"id", "c"}, {"text", "hello"}});
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "c").empty(); }));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
        MESSAGE("count final " << s << " s after its line");
        CHECK(s <= 0.5);
        CHECK(of(h.out().lines(), "final", "g").empty());  // the step was still running
        h.send(json{{"type", "cancel"}, {"id", "c"}});
        h.send(json{{"type", "cancel"}, {"id", "g"}});
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        CHECK(of(out, "final", "c").at(0).at("prompt_tokens") == 5);
        CHECK(of(out, "final", "g").at(0).at("finish_reason") == "cancel");
        const Lines warnings = of(h.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "unknown_cancel");
        CHECK(warnings[0].at("message").get<std::string>().find("cancel of c:") == 0);
        CHECK(of(h.err().lines(), "diag", "c").empty());
    }

    TEST_CASE("progress: 0 at admission, then after each call that fed prompt rows, all before the first token") {
        struct Row {
            std::vector<std::string> sets;
            std::size_t n;
            std::vector<std::int64_t> prefilled;
        };
        for (const Row& row :
             {Row{{"prefill.chunk_tokens=256"}, 1024, {0, 256, 512, 768, 1024}}, Row{{"sessions=2"}, 20, {0, 20}}}) {
            CAPTURE(row.n);
            EngineHarness h(row.sets);
            serve(h, {gen("g", {{"tokens", tokens(row.n)}, {"max_tokens", 2}})});
            const Lines out = h.out().lines();
            std::vector<std::int64_t> prefilled;
            bool token_seen = false;
            for (const json& l : out) {
                if (l.at("type") == "token") {
                    token_seen = true;
                } else if (l.at("type") == "progress") {
                    CHECK_FALSE(token_seen);
                    CHECK(l.at("id") == "g");
                    CHECK(l.at("prompt_tokens") == row.n);
                    prefilled.push_back(l.at("prefilled").get<std::int64_t>());
                }
            }
            CHECK(prefilled == row.prefilled);
            CHECK(of(out, "token", "g").size() == 2);
        }
    }

    TEST_CASE("progress: a score request writes one, prefilled 0 and prompt_tokens N, before its first score line") {
        EngineHarness h;
        serve(h, {json{{"type", "score"}, {"id", "s"}, {"tokens", tokens(40)}}});
        const Lines out = h.out().lines();
        const Lines progress = of(out, "progress", "s");
        REQUIRE(progress.size() == 1);
        CHECK(progress[0].at("prefilled") == 0);
        CHECK(progress[0].at("prompt_tokens") == 40);
        REQUIRE(!out.empty());
        CHECK(out.front() == progress[0]);
        CHECK(of(out, "score", "s").size() == 39);
    }

    TEST_CASE("cancel after admission: a request cancelled during its start checks ends with no backend call") {
        EngineHarness h;  // sessions 1: B is admitted once A has ended
        TestCodec codec;
        Forwarding backend(h);
        backend.codec_override = &codec;
        // Read before the Codec is handed, so B is encoded at its admission, on the Step Thread.
        REQUIRE(h.queue(
            {gen("A", {{"text", "hi"}, {"max_tokens", 2}}),
             gen("B", {{"text", "b" + codec.block_on}, {"max_tokens", 2}})}));
        h.start(&backend);
        REQUIRE(codec.wait_entered());  // B admitted, inside its encode
        const auto before = h.fake().record();
        h.send(json{{"type", "cancel"}, {"id", "B"}});
        h.send(json{{"type", "cancel"}, {"id", "unknown"}});
        REQUIRE(h.err().wait_for([](const Lines& l) {  // B's cancel is read: the sentinel's and unknown's warnings
            return of(l, "warning").size() == 2;
        }));
        codec.release();
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines b = of(out, "final", "B");
        REQUIRE(b.size() == 1);
        CHECK(b[0].at("finish_reason") == "cancel");
        CHECK(b[0].at("completion_tokens") == 0);
        CHECK(of(out, "final", "A").at(0).at("finish_reason") == "length");
        const auto after = h.fake().record();
        CHECK(after.resets == before.resets);  // no reset, chunk or window for B's session
        CHECK(after.chunks.size() == before.chunks.size());
        CHECK(after.windows.size() == before.windows.size());
    }

    TEST_CASE("arrival: generates written after ready encode on the reader, never on the Step Thread") {
        EngineHarness h({"sessions=2"});
        TestCodec codec;
        StepThreads backend(h);
        backend.codec_override = &codec;
        h.start(&backend);
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        std::string all;
        for (const json& l :
             {gen("a", {{"text", "hello"}, {"max_tokens", 2}}),
              gen("b", {{"text", "world"}, {"max_tokens", 2}}),
              json{{"type", "count"}, {"id", "c"}, {"text", "hi"}},
              gen("d", {{"text", "again"}, {"max_tokens", 2}})}) {
            all += l.dump() + "\n";
        }
        h.send(all);
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        for (const std::string id : {"a", "b", "d"}) {
            CAPTURE(id);
            REQUIRE(of(out, "final", id).size() == 1);
            CHECK(of(out, "final", id).at(0).at("finish_reason") == "length");
            CHECK(of(out, "final", id).at(0).at("prompt_tokens") == 5);
        }
        CHECK(of(out, "final", "c").at(0).at("finish_reason") == "done");
        const auto encodes = codec.encode_threads();
        CHECK(encodes.size() == 4);
        REQUIRE_FALSE(backend.threads().empty());
        CHECK(on(encodes, backend.threads()) == 0);
    }

    TEST_CASE("arrival fallback: a generate read before the Codec is handed is encoded at admission, and served") {
        EngineHarness h;
        TestCodec codec;
        StepThreads backend(h);
        backend.codec_override = &codec;
        REQUIRE(h.queue({gen("f", {{"text", "hello"}, {"max_tokens", 2}})}));
        h.close();
        h.start(&backend);
        CHECK(h.join() == 0);
        const Lines f = of(h.out().lines(), "final", "f");
        REQUIRE(f.size() == 1);
        CHECK(f[0].at("finish_reason") == "length");
        CHECK(f[0].at("prompt_tokens") == 5);
        const auto encodes = codec.encode_threads();
        REQUIRE(encodes.size() == 1);
        CHECK(on(encodes, backend.threads()) == 1);
    }

    TEST_CASE(
        "arrival: N >= L during a 2 s step is ended by the reader within 0.5 s, queue_ms 0, no progress or diag") {
        EngineHarness h({"context_length=64", "fake.step_ms=2000", "log.level=info"});
        h.start();
        h.send(gen("g", {{"text", "hi"}, {"max_tokens", 1}}));
        REQUIRE(poll([&] { return h.fake().record().steps >= 1; }));  // inside g's first step
        const auto sent = std::chrono::steady_clock::now();
        h.send(gen("x", {{"text", std::string(64, 'a')}, {"max_tokens", 1}}));
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "x").empty(); }));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
        MESSAGE("final " << s << " s after its line");
        CHECK(s <= 0.5);
        CHECK(of(h.out().lines(), "final", "g").empty());  // the step was still running
        h.send(json{{"type", "cancel"}, {"id", "g"}});
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines x = of(out, "final", "x");
        check_exceeded(x, 64);
        CHECK(x[0].at("timings").at("queue_ms") == 0.0);
        CHECK(x[0].at("timings").at("tokenize_ms").get<double>() > 0.0);
        CHECK(of(out, "progress", "x").empty());
        CHECK(of(h.err().lines(), "diag", "x").empty());
        CHECK(of(h.err().lines(), "error").empty());
    }

    TEST_CASE("arrival: tokenize_ms is the encode's, and queue_ms starts after it") {
        EngineHarness h;
        TestCodec codec;
        Forwarding backend(h);
        backend.codec_override = &codec;
        h.start(&backend);
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        h.send(gen("t", {{"text", "x" + codec.block_on}, {"max_tokens", 1}}));
        REQUIRE(codec.wait_entered());
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        codec.release();
        h.close();
        CHECK(h.join() == 0);
        const Lines t = of(h.out().lines(), "final", "t");
        REQUIRE(t.size() == 1);
        CHECK(t[0].at("finish_reason") == "length");
        CHECK(t[0].at("timings").at("tokenize_ms").get<double>() >= 200.0);
        CHECK(t[0].at("timings").at("queue_ms").get<double>() < 200.0);  // an idle engine admits it at once
    }

    TEST_CASE("arrival: request_stop() during a generate's encode on the reader gives it one final, cancel") {
        EngineHarness h;
        TestCodec codec;
        Forwarding backend(h);
        backend.codec_override = &codec;
        h.start(&backend);
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        h.send(gen("s", {{"text", "x" + codec.block_on}, {"max_tokens", 1}}));
        REQUIRE(codec.wait_entered());
        h.engine().request_stop();
        codec.release();
        CHECK(h.join() == 0);
        const Lines s = of(h.out().lines(), "final", "s");
        REQUIRE(s.size() == 1);
        CHECK(s[0].at("finish_reason") == "cancel");
        CHECK(s[0].at("completion_tokens") == 0);
        CHECK(h.fake().record().resets == 0);
    }

    TEST_CASE("check_prompt: ids, codes, messages and tokenize_ms") {
        const ttiom::engine::ByteCodec bytes;
        const ttiom::engine::ModelInfo info{
            .vocab = ttiom::engine::FakeBackend::vocab,
            .bos = 0,
            .eos = 1,
            .max_context = 1 << 20,
            .kv_mib = 0,
            .cache_slots = 0};
        using ttiom::protocol::ErrorCode;
        const auto text = [](std::string t) { return ttiom::protocol::Prompt{ttiom::protocol::Text{std::move(t)}}; };
        const auto ids = [](std::vector<std::int32_t> v) {
            return ttiom::protocol::Prompt{ttiom::protocol::Tokens{std::move(v)}};
        };

        PromptCheck c = check_prompt(text("ab"), bytes, info, 64);
        CHECK_FALSE(c.rejection);
        CHECK(c.ids == std::vector<std::int32_t>{3 + 'a', 3 + 'b'});
        CHECK(c.tokenize_ms >= 0);
        c = check_prompt(ids({5, 6, 7}), bytes, info, 64);
        CHECK_FALSE(c.rejection);
        CHECK(c.ids == std::vector<std::int32_t>{5, 6, 7});
        CHECK(c.tokenize_ms == 0);

        const auto rejected = [](const PromptCheck& p, ErrorCode code, const std::string& message, std::int64_t n) {
            REQUIRE(p.rejection);
            CHECK(p.rejection->code == code);
            CHECK(p.rejection->message == message);
            CHECK(p.rejection->prompt_tokens == n);
        };
        rejected(check_prompt(text(""), bytes, info, 64), ErrorCode::bad_request, "text: no tokens", 0);
        rejected(
            check_prompt(ids({5, 266}), bytes, info, 64),
            ErrorCode::bad_request,
            "tokens: id 266 is outside the vocabulary of 266",
            0);
        rejected(
            check_prompt(text(std::string(64, 'a')), bytes, info, 64),
            ErrorCode::context_length_exceeded,
            "prompt: 64 tokens reach the context of 64",
            64);
        rejected(
            check_prompt(ids(std::vector<std::int32_t>(65, 5)), bytes, info, 64),
            ErrorCode::context_length_exceeded,
            "prompt: 65 tokens reach the context of 64",
            65);
        CHECK_FALSE(check_prompt(text(std::string(63, 'a')), bytes, info, 64).rejection);
        const TestCodec throwing;
        rejected(
            check_prompt(text(throwing.throw_on), throwing, info, 64),
            ErrorCode::bad_request,
            "text: TestCodec: the throw marker",
            0);
    }

    TEST_CASE("check_prompt: parts concatenate string runs, name specials, and reject unknown names") {
        using ttiom::protocol::ErrorCode;
        using ttiom::protocol::Part;
        using ttiom::protocol::Special;
        const ttiom::engine::ByteCodec bytes;
        const ttiom::engine::ModelInfo info{
            .vocab = ttiom::engine::FakeBackend::vocab,
            .bos = 0,
            .eos = 1,
            .max_context = 1 << 20,
            .kv_mib = 0,
            .cache_slots = 0};
        const auto parts = [](std::vector<Part> v) {
            return ttiom::protocol::Prompt{ttiom::protocol::Parts{std::move(v)}};
        };

        PromptCheck c = check_prompt(parts({"a", Special{"<｜User｜>"}, "b", "c"}), bytes, info, 64);
        CHECK_FALSE(c.rejection);
        CHECK(c.ids == std::vector<std::int32_t>{3 + 'a', 259, 3 + 'b', 3 + 'c'});
        CHECK(c.tokenize_ms >= 0);
        c = check_prompt(parts({"<think>x", Special{"</think>"}}), bytes, info, 64);
        CHECK_FALSE(c.rejection);
        std::vector<std::int32_t> expected = bytes.encode_plain("<think>x");  // the text stays bytes
        expected.push_back(264);
        CHECK(c.ids == expected);

        const auto rejected = [](const PromptCheck& p, ErrorCode code, const std::string& message) {
            REQUIRE(p.rejection);
            CHECK(p.rejection->code == code);
            CHECK(p.rejection->message == message);
            CHECK(p.rejection->prompt_tokens == 0);
        };
        rejected(
            check_prompt(parts({"a", Special{"<｜Foo｜>"}}), bytes, info, 64),
            ErrorCode::bad_request,
            "parts[1]: \"<｜Foo｜>\" is not a special token");
        rejected(
            check_prompt(parts({Special{"a"}}), bytes, info, 64),
            ErrorCode::bad_request,
            "parts[0]: \"a\" is not a special token");
        rejected(check_prompt(parts({"", ""}), bytes, info, 64), ErrorCode::bad_request, "parts: no tokens");
        rejected(check_prompt(parts({}), bytes, info, 64), ErrorCode::bad_request, "parts: no tokens");
        rejected(
            check_prompt(parts({Special{"<｜User｜>"}, "x", "y\xff"}), bytes, info, 64),
            ErrorCode::bad_request,
            "parts[1]: ByteCodec::encode_plain: invalid UTF-8 at byte 2");
        c = check_prompt(parts({std::string(63, 'a'), Special{"<｜User｜>"}}), bytes, info, 64);
        REQUIRE(c.rejection);
        const auto& r = *c.rejection;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(r.code == ErrorCode::context_length_exceeded);
        CHECK(r.prompt_tokens == 64);
    }

    TEST_CASE("line cap: at 4096, a 4097-byte line is one error line_too_long, no id, no final; 4096 bytes are read") {
        EngineHarness h({"input.max_line_bytes=4096"});
        const auto padded = [](const std::string& id, std::size_t bytes) {
            std::string line = gen(id, {{"text", "hi"}, {"max_tokens", 1}}).dump();
            line.insert(line.size() - 1, std::string(bytes - line.size() - 6, ' '));  // spaces before the brace
            line.insert(line.size() - 1, ",\"x\":1");  // an unknown field: a bad_request that names the id
            REQUIRE(line.size() == bytes);
            return line;
        };
        serve_raw(
            h,
            padded("over", 4097) + "\n" + padded("at", 4096) + "\n" +
                gen("ok", {{"text", "hi"}, {"max_tokens", 1}}).dump() + "\n");
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 2);
        CHECK(errors[0].at("code") == "line_too_long");
        CHECK_FALSE(errors[0].contains("id"));
        CHECK(errors[0].at("message") == "line over input.max_line_bytes (4096 bytes): skipped");
        CHECK(errors[1].at("code") == "bad_request");  // the 4096-byte line was read whole
        CHECK(errors[1].at("id") == "at");
        const Lines out = h.out().lines();
        CHECK(of(out, "final", "over").empty());
        REQUIRE(of(out, "final", "ok").size() == 1);
        CHECK(of(out, "final", "ok")[0].at("finish_reason") == "length");
    }

    TEST_CASE("grammar after ready: refused on the reader after its prompt checks, never live") {
        EngineHarness h({"context_length=64", "log.level=info"});
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        const std::string grammar = bad_grammar;
        std::string all;
        for (const json& l :
             {gen("g", {{"text", "hello"}, {"seed", 7}, {"grammar", grammar}}),
              gen("g", {{"text", "hello"}, {"max_tokens", 1}}),  // the same id at once, without grammar
              gen("long", {{"text", std::string(64, 'a')}, {"grammar", grammar}}),
              gen("vocab", {{"tokens", {300}}, {"seed", 9}, {"grammar", grammar}})}) {
            all += l.dump() + "\n";
        }
        h.send(all);
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines(), err = h.err().lines();
        const Lines g = of(out, "final", "g");
        REQUIRE(g.size() == 2);
        CHECK(g[0].at("error").at("code") == "unsupported_grammar");
        CHECK(g[0].at("seed") == 7);
        CHECK(g[1].at("finish_reason") == "length");    // served: the refusal left its id free
        REQUIRE(of(out, "progress", "g").size() >= 1);  // the served one's
        check_refusal({g[0]}, {}, "g", 5, grammar_refusal(bad_grammar));
        CHECK(of(err, "error", "g").empty());
        // The prompt checks come first, written as admission writes them.
        check_exceeded(of(out, "final", "long"), 64);
        CHECK(of(err, "error", "long").empty());
        const Lines vocab = of(out, "final", "vocab");
        REQUIRE(vocab.size() == 1);
        CHECK(vocab[0].at("error").at("code") == "bad_request");
        CHECK(vocab[0].at("seed") == 9);
        CHECK(of(err, "error", "vocab").size() == 1);
        for (const std::string id : {"long", "vocab"}) {
            CAPTURE(id);
            CHECK(of(out, "progress", id).empty());
            CHECK(of(err, "diag", id).empty());
        }
        CHECK(of(err, "diag", "g").size() >= 1);  // the served one's: diags are on
    }

    TEST_CASE(
        "grammar read before ready: refused at admission after its prompt checks, no step, no progress, no diag") {
        EngineHarness h({"context_length=64", "log.level=info"});
        REQUIRE(h.queue(
            {gen("r", {{"text", "hello"}, {"grammar", bad_grammar}, {"seed", 3}}),
             gen("long", {{"text", std::string(64, 'a')}, {"grammar", "root ::= \"a\""}}),
             gen("n", {{"text", "hi"}, {"max_tokens", 1}})}));
        h.close();
        h.start();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines(), err = h.err().lines();
        check_refusal(out, err, "r", 5, grammar_refusal(bad_grammar), true);
        CHECK(of(out, "final", "r").at(0).at("seed") == 3);
        check_exceeded(of(out, "final", "long"), 64);
        CHECK(of(out, "final", "n").at(0).at("finish_reason") == "length");
        CHECK(of(err, "diag", "n").size() >= 1);  // an ordinary request's diag is still written
        CHECK(h.fake().record().resets == 1);     // only n reached the backend
    }

    TEST_CASE("grammar during a 0.9 s step: its refusal within 0.5 s, before the running request's final") {
        EngineHarness h({"fake.step_ms=900", "log.level=info"});
        h.start();
        h.send(gen("A", {{"text", "hi"}, {"max_tokens", 1}}));
        REQUIRE(poll([&] { return h.fake().record().steps >= 1; }));  // inside A's first step
        const auto sent = std::chrono::steady_clock::now();
        h.send(gen("r", {{"text", "hello"}, {"grammar", bad_grammar}}));
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "r").empty(); }));
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sent).count();
        MESSAGE("refusal " << s << " s after its line");
        CHECK(s <= 0.5);
        CHECK(of(h.out().lines(), "final", "A").empty());
        h.send(json{{"type", "cancel"}, {"id", "A"}});
        h.close();
        CHECK(h.join() == 0);
        check_refusal(h.out().lines(), h.err().lines(), "r", 5, grammar_refusal(bad_grammar));
    }
}

namespace {

json command(const std::string& type, const std::string& id, const json& fields = json::object()) {
    json j{{"type", type}, {"id", id}};
    j.update(fields);
    return j;
}

// One of each command, ids "k-<type>"; check_render's prompt over the 64-token context.
Lines commands() {
    return {
        command("cache.stats", "k-stats"),
        command("cache.get", "k-get", {{"entry", "nope"}}),
        command("cache.put", "k-put", {{"entry", "nope"}, {"ttl_s", 60}}),
        command("cache.delete", "k-delete", {{"entry", "nope"}}),
        command("cache.check_render", "k-check_render", {{"entry", "nope"}, {"tokens", tokens(100)}})};
}

// The off state's stats result (docs/ENGINE-JSONL.md § Prompt Cache).
const json off_stats = json::parse(R"({"enabled":false,"ns":null,
    "tiers":{"device":{"sessions":0},"host":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0},
             "ssd":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0,"dirs":[]}},
    "counters":{"lookups":0,"hits":0,"matched_tokens":0,"cached_tokens":0,"stored_tokens":0,"evictions":0,
                "evicted_bytes":0},
    "entries":[]})");

}  // namespace

TEST_SUITE("protocol") {
    // PROTOCOL's off state (006-CACHE/PROTOCOL spec § Engine): run with the Prompt Cache off, prompt_cache.host.mib=0.
    TEST_CASE("cache commands before ready: a final bad_request each, with its stderr error") {
        EngineHarness h({"prompt_cache.host.mib=0"});
        h.engine().start_input();  // the reader alone: run() not called
        for (const json& c : commands()) {
            h.send(c);
        }
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "final").size() == 5; }));
        for (const json& c : commands()) {
            const std::string id = c.at("id");
            CAPTURE(id);
            const json f = of(h.out().lines(), "final", id).at(0);
            CHECK(f.at("finish_reason") == "error");
            CHECK(f.at("error").at("code") == "bad_request");
            CHECK(f.at("error").at("message") == c.at("type").get<std::string>() + ": the engine is not ready");
            CHECK(f.at("seed") == 0);
            CHECK(of(h.err().lines(), "error", id).size() == 1);
        }
    }

    TEST_CASE("cache commands after ready: stats off, unknown_entry for the other four, no stderr error") {
        EngineHarness h({"context_length=64", "prompt_cache.host.mib=0"});
        Lines lines = commands();
        lines.push_back(command("cache.put", "k-from", {{"entry", "x"}, {"from", "nope"}}));
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        for (const json& c : lines) {
            h.send(c);
        }
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const json stats = of(out, "final", "k-stats").at(0);
        CHECK(stats.at("finish_reason") == "done");
        CHECK(stats.at("result") == off_stats);
        for (const std::string id : {"k-get", "k-put", "k-delete", "k-check_render", "k-from"}) {
            CAPTURE(id);
            const Lines f = of(out, "final", id);
            REQUIRE(f.size() == 1);
            CHECK(f[0].at("finish_reason") == "error");
            CHECK(f[0].at("error").at("code") == "unknown_entry");
            CHECK(
                f[0].at("error").at("message") == (id == "k-from" ? "from: no Cache Entry" : "entry: no Cache Entry"));
            CHECK(!f[0].contains("result"));
        }
        for (const json& f : of(out, "final")) {
            CHECK(f.at("prompt_tokens") == 0);
            CHECK(f.at("completion_tokens") == 0);
            CHECK(f.at("cached_tokens") == 0);
            CHECK(f.at("seed") == 0);
        }
        CHECK(of(h.err().lines(), "error").empty());
        CHECK(of(h.err().lines(), "diag", "k-stats").empty());
    }

    TEST_CASE("a cache command during a step: its final first, its id free again at once; a live id is stderr only") {
        EngineHarness h({"fake.step_ms=300", "prompt_cache.host.mib=0"});
        h.start();
        h.send(gen("g", {{"text", "hi"}, {"max_tokens", 1}}));
        REQUIRE(poll([&] { return h.fake().record().steps >= 1; }));  // inside g's first step
        h.send(command("cache.get", "k", {{"entry", "e"}}));
        h.send(command("cache.stats", "k"));
        h.send(command("cache.stats", "g"));  // g is live
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "final", "k").size() == 2; }));
        CHECK(of(h.out().lines(), "final", "g").empty());  // the step was still running
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines k = of(out, "final", "k");
        CHECK(k.at(0).at("error").at("code") == "unknown_entry");
        CHECK(k.at(1).at("finish_reason") == "done");
        const Lines g = of(out, "final", "g");
        REQUIRE(g.size() == 1);
        CHECK(g[0].at("finish_reason") == "length");
        const Lines errors = of(h.err().lines(), "error");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("id") == "g");
        CHECK(errors[0].at("code") == "bad_request");
    }

    TEST_CASE("a generate with cache is served as one without") {
        EngineHarness h({"prompt_cache.host.mib=0"});
        const json fields{{"tokens", tokens(6)}, {"max_tokens", 4}, {"temperature", 0}};
        json with = gen("with", fields);
        with["cache"] = {
            {"entry", "chat-1"},
            {"group", "g"},
            {"parent", "chat-0"},
            {"ttl_s", nullptr},
            {"history_end", 4},
            {"marks", {2, 4}},
            {"segments", {{{"end", 4}, {"kind", "user"}}, {{"end", 6}, {"message", 1}, {"kind", "tool"}}}}};
        serve(h, {gen("without", fields), with});
        const Lines out = h.out().lines();
        const auto texts = [&](const std::string& id) {
            std::vector<json> t;
            for (const json& l : of(out, "token", id)) {
                t.push_back(l.at("token"));
            }
            return t;
        };
        CHECK(texts("with") == texts("without"));
        const json a = of(out, "final", "with").at(0), b = of(out, "final", "without").at(0);
        CHECK(a.at("finish_reason") == b.at("finish_reason"));
        CHECK(a.at("prompt_tokens") == 6);
        CHECK(a.at("completion_tokens") == b.at("completion_tokens"));
        CHECK(!a.contains("cache"));
        CHECK(of(h.err().lines(), "error").empty());
    }

    TEST_CASE("progress carries the Session's index, every final cached_tokens 0, ready no prompt_cache") {
        EngineHarness h({"sessions=2", "fake.step_ms=20", "prompt_cache.host.mib=0"});
        serve(
            h,
            {gen("a", {{"text", "hello"}, {"max_tokens", 3}}),
             gen("b", {{"text", "world"}, {"max_tokens", 3}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", tokens(4)}}});
        const Lines out = h.out().lines();
        std::set<std::int64_t> sessions;
        for (const json& p : of(out, "progress")) {
            sessions.insert(p.at("session").get<std::int64_t>());
        }
        CHECK(sessions == std::set<std::int64_t>{0, 1});
        CHECK(of(out, "progress", "a").at(0).at("session") == 0);
        CHECK(of(out, "progress", "b").at(0).at("session") == 1);
        REQUIRE(of(out, "final").size() == 3);
        for (const json& f : of(out, "final")) {
            CHECK(f.at("cached_tokens") == 0);
        }
        const Lines ready = of(h.err().lines(), "ready");
        REQUIRE(ready.size() == 1);
        CHECK(!ready[0].contains("prompt_cache"));
    }
}
