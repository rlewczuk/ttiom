// SPDX-License-Identifier: Apache-2.0

// Grammars in the engine (003-SERVER/CONSTRAINED-DECODING/ENGINE-MASK): the compile on the reader and at admission,
// and masked generation, through Engine with FakeBackend and ByteCodec (support/engine_harness.hpp), against
// docs/ENGINE-JSONL.md § Grammars. Expected refusals and the output's validity come from ttiom_grammar over a
// Vocabulary built from ByteCodec's table (support/grammar.hpp), not from the engine's own state.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "support/grammar.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/engine/fake_backend.hpp"

using nlohmann::json;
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

// Waits for `ready` after start(), so the next lines are read with the Vocabulary known.
void start_ready(EngineHarness& h, ttiom::engine::Backend* backend = nullptr) {
    h.start(backend);
    REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
}

void send_all(EngineHarness& h, const std::vector<json>& lines) {
    std::string all;
    for (const json& l : lines) {
        all += l.dump() + "\n";
    }
    h.send(all);
}

const std::string unparsable = "not a grammar";
const std::string unknown_special = "root ::= \"a\" <\"<｜tool▁calls▁begin｜>\">";  // no such special in ByteCodec

std::vector<std::int32_t> token_ids(const Lines& out, const std::string& id) {
    std::vector<std::int32_t> ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

// The output's text: every token's but EOS's (its special text).
std::string text_of(const Lines& out, const std::string& id) {
    std::string text;
    for (const json& t : of(out, "token", id)) {
        if (t.at("token") != 1) {
            text += t.at("text").get<std::string>();
        }
    }
    return text;
}

json final_of(const Lines& out, const std::string& id) {
    const Lines f = of(out, "final", id);
    REQUIRE(f.size() == 1);
    return f[0];
}

// Serves `lines` on a fresh fake engine with `sets` and returns its stdout lines.
Lines run_fake(const std::vector<std::string>& sets, const std::vector<json>& lines) {
    EngineHarness h(sets);
    serve(h, lines);
    return h.out().lines();
}

constexpr std::int32_t eos = 1;
std::int32_t byte(char c) { return 3 + static_cast<unsigned char>(c); }

}  // namespace

TEST_SUITE("grammar") {
    TEST_CASE("refused on the reader: GRAMMAR's message, § Grammars' fields, no backend call; then served") {
        REQUIRE_FALSE(grammar_refusal(unparsable).empty());
        REQUIRE_FALSE(grammar_refusal(unknown_special).empty());
        EngineHarness h({"context_length=64", "log.level=info"});
        start_ready(h);
        send_all(
            h,
            {gen("syntax", {{"text", "hello"}, {"grammar", unparsable}, {"seed", 4}}),
             gen("special", {{"text", "hi"}, {"grammar", unknown_special}})});
        REQUIRE(h.out().wait_for([](const Lines& l) { return of(l, "final").size() == 2; }));
        const auto record = h.fake().record();
        CHECK(record.prefills.empty());
        CHECK(record.windows.empty());
        CHECK(record.samples.empty());
        CHECK(record.resets == 0);
        send_all(
            h,
            {gen("long", {{"text", std::string(64, 'a')}, {"grammar", "root ::= \"a\""}}),
             gen("next", {{"text", "hi"}, {"max_tokens", 2}})});
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines(), err = h.err().lines();
        check_refusal(out, err, "syntax", 5, grammar_refusal(unparsable));
        CHECK(of(out, "final", "syntax").at(0).at("seed") == 4);
        check_refusal(out, err, "special", 2, grammar_refusal(unknown_special));
        const Lines long_final = of(out, "final", "long");
        REQUIRE(long_final.size() == 1);
        CHECK(long_final[0].at("error").at("code") == "context_length_exceeded");
        const Lines next = of(out, "final", "next");
        REQUIRE(next.size() == 1);
        CHECK(next[0].at("finish_reason") == "length");
        CHECK(next[0].at("completion_tokens") == 2);
    }

    TEST_CASE("compiled on the reader: a refusal behind a running request comes while its step is held") {
        EngineHarness h({"fake.hang_at_step=0"});  // the first step, A's prefill, blocks until released
        start_ready(h);
        h.send(gen("A", {{"text", "hi"}, {"max_tokens", 1}}));
        h.send(gen("r", {{"text", "hello"}, {"grammar", unparsable}}));
        const bool refused = h.out().wait_for([](const Lines& l) { return !of(l, "final", "r").empty(); });
        CHECK(h.fake().record().steps == 0);  // still inside step 0
        CHECK(of(h.out().lines(), "final", "A").empty());
        h.fake().release_hang();
        h.close();
        CHECK(h.join() == 0);
        REQUIRE(refused);
        check_refusal(h.out().lines(), h.err().lines(), "r", 5, grammar_refusal(unparsable));
        CHECK(of(h.out().lines(), "final", "A").at(0).at("finish_reason") == "length");
    }

    TEST_CASE("request_stop() during the reader's checks of a valid grammar: run() waits, then its cancel final") {
        EngineHarness h;
        TestCodec codec;  // blocks the reader inside the generate's checks, before its compile
        Forwarding backend(h);
        backend.codec_override = &codec;
        start_ready(h, &backend);
        h.send(gen("g", {{"text", "x" + codec.block_on}, {"grammar", "root ::= \"a\""}, {"max_tokens", 4}}));
        REQUIRE(codec.wait_entered());
        h.engine().request_stop();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        CHECK_FALSE(h.returned());  // serve() has stopped; the revoke waits for the checks and the compile
        codec.release();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const Lines finals = of(out, "final", "g");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("finish_reason") == "cancel");
        CHECK(finals[0].at("completion_tokens") == 0);
        CHECK(of(out, "token", "g").empty());
        CHECK(h.fake().record().prefills.empty());
    }

    TEST_CASE("read before the hand-off: compiled at admission, the same tokens as after ready") {
        const std::string grammar = "root ::= [a-z]+ \".\"";
        const json request = gen("g", {{"text", "hello"}, {"grammar", grammar}, {"seed", 5}, {"max_tokens", 6}});
        const std::vector<std::string> sets = {"fake.eos_after=-1"};
        EngineHarness before(sets);
        REQUIRE(before.queue({request, gen("bad", {{"text", "hello"}, {"grammar", unparsable}})}));
        before.close();
        before.start();
        CHECK(before.join() == 0);
        const Lines out = before.out().lines();
        check_refusal(out, before.err().lines(), "bad", 5, grammar_refusal(unparsable), true);
        CHECK(of(out, "final", "g").at(0).at("timings").at("grammar_ms").get<double>() > 0.0);

        EngineHarness after(sets);
        start_ready(after);
        after.send(request);
        after.close();
        CHECK(after.join() == 0);
        const std::vector<std::int32_t> tokens = token_ids(out, "g");
        CHECK(tokens.size() == 6);
        CHECK(tokens == token_ids(after.out().lines(), "g"));
    }

    TEST_CASE("fake.special_logit 30: an unconstrained greedy request's first token is 259") {
        const Lines out = run_fake(
            {"fake.special_logit=30", "fake.eos_after=-1"},
            {gen("u", {{"text", "hi"}, {"temperature", 0}, {"max_tokens", 1}})});
        CHECK(token_ids(out, "u") == std::vector<std::int32_t>{259});
    }

    TEST_CASE("EOS rule: allowed in an accepting state, forced when nothing else is") {
        const json exact = gen("ab", {{"text", "hi"}, {"grammar", "root ::= \"ab\""}, {"seed", 3}});
        for (const char* eos_after : {"fake.eos_after=0", "fake.eos_after=-1"}) {
            CAPTURE(eos_after);
            const Lines out = run_fake({eos_after}, {exact});
            CHECK(token_ids(out, "ab") == std::vector<std::int32_t>{byte('a'), byte('b'), eos});
            CHECK(text_of(out, "ab") == "ab");
            const json f = final_of(out, "ab");
            CHECK(f.at("completion_tokens") == 3);
            CHECK(f.at("finish_reason") == "stop");
        }
        const Lines out =
            run_fake({"fake.eos_after=3"}, {gen("a", {{"text", "hi"}, {"grammar", "root ::= \"a\"+"}, {"seed", 3}})});
        CHECK(token_ids(out, "a") == std::vector<std::int32_t>{byte('a'), byte('a'), byte('a'), eos});
        CHECK(text_of(out, "a") == "aaa");
        CHECK(final_of(out, "a").at("finish_reason") == "stop");
    }

    TEST_CASE("the output follows the grammar: alternatives, a repetition, a class and </think>") {
        const std::string grammar = "root ::= ( \"x\" | \"y\" [a-z] ) ( <\"</think>\"> | \"-\" ) [0-9]+";
        const ttiom::grammar::Vocabulary vocabulary = ttiom::test::engine::byte_vocabulary();
        const ttiom::grammar::Grammar compiled = ttiom::grammar::compile(grammar, vocabulary);
        const ttiom::engine::ByteCodec codec;
        std::vector<json> lines;
        for (int seed = 1; seed <= 8; ++seed) {
            lines.push_back(
                gen("s" + std::to_string(seed),
                    {{"text", "go"}, {"grammar", grammar}, {"seed", seed}, {"temperature", 1}}));
        }
        const Lines out = run_fake({"fake.special_logit=0", "fake.eos_after=8"}, lines);
        int thinks = 0;
        for (int seed = 1; seed <= 8; ++seed) {
            const std::string id = "s" + std::to_string(seed);
            CAPTURE(id);
            CHECK(final_of(out, id).at("finish_reason") == "stop");
            const std::vector<std::int32_t> ids = token_ids(out, id);
            REQUIRE_FALSE(ids.empty());
            CHECK(ids.back() == eos);
            ttiom::grammar::Matcher m(compiled);
            for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
                CAPTURE(i);
                const std::string bytes = codec.token_bytes(ids[i]);
                CHECK((codec.is_special(ids[i]) ? m.accept_special(bytes) : m.accept_bytes(bytes)));
            }
            CHECK(m.accepting());
            thinks += std::count(ids.begin(), ids.end(), 264) > 0 ? 1 : 0;  // </think>
        }
        CHECK(thinks >= 1);
    }

    TEST_CASE("parse-stack cap: refused at the start, pruned mid-request with one grammar_pruned warning") {
        // GRAMMAR's r-002 R2-1 at n = 30: 2^30 stacks at the start.
        std::string chain = "root ::= a0\n";
        for (int i = 0; i < 30; ++i) {
            const std::string next = "a" + std::to_string(i + 1);
            chain += 'a';
            chain += std::to_string(i);
            chain += " ::= ";
            chain += next;
            chain += " \"x\" | ";
            chain += next;
            chain += " \"y\"\n";
        }
        chain += "a30 ::= \"z\"\n";
        const std::string refusal = grammar_refusal(chain);
        CHECK(refusal.find("4096") != std::string::npos);
        {
            EngineHarness h({});
            serve(h, {gen("cap", {{"text", "hi"}, {"grammar", chain}})});
            check_refusal(h.out().lines(), h.err().lines(), "cap", 2, refusal, true);
            CHECK(h.fake().record().samples.empty());
            CHECK(h.fake().record().prefills.empty());
        }
        // 12 forced doubling levels (4096 stacks after 11 tokens, not capped), then e: the 12th token caps the set
        // whatever the fake samples (plan decision 3).
        std::string deep = "root ::= d0\n";
        for (int i = 0; i < 12; ++i) {
            const std::string next = "d" + std::to_string(i + 1);
            deep += 'd';
            deep += std::to_string(i);
            deep += " ::= \"(\" ";
            deep += next;
            deep += " \")\" \"x\" | \"(\" ";
            deep += next;
            deep += " \")\" \"y\"\n";
        }
        deep += "d12 ::= e\ne ::= \"(\" e \")\" \"x\" | \"(\" e \")\" \"y\" | \"z\"\n";
        EngineHarness h({"fake.eos_after=0"});
        serve(
            h,
            {gen("deep", {{"text", "go"}, {"grammar", deep}, {"seed", 3}, {"temperature", 1}, {"max_tokens", 512}})});
        const Lines out = h.out().lines();
        const Lines warnings = of(h.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "grammar_pruned");
        CHECK(warnings[0].at("message").get<std::string>().starts_with("deep: "));
        CHECK(final_of(out, "deep").at("finish_reason") == "stop");
        const std::vector<std::int32_t> ids = token_ids(out, "deep");
        REQUIRE(ids.size() > 12);
        CHECK(ids.back() == eos);
        const ttiom::grammar::Grammar compiled = ttiom::grammar::compile(deep, ttiom::test::engine::byte_vocabulary());
        ttiom::grammar::Matcher m(compiled);
        const ttiom::engine::ByteCodec codec;
        for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
            CAPTURE(i);
            REQUIRE(m.accept_bytes(codec.token_bytes(ids[i])));
        }
        CHECK(m.accepting());
        CHECK(m.pruned());
    }

    TEST_CASE("other ends: a stop string inside the grammar's output, max_tokens") {
        const Lines out = run_fake(
            {"fake.eos_after=-1"},
            {gen("stop", {{"text", "hi"}, {"grammar", "root ::= \"hello world\""}, {"stop", {"o w"}}}),
             gen("len", {{"text", "hi"}, {"grammar", "root ::= \"abcde\""}, {"max_tokens", 2}})});
        const json stop = final_of(out, "stop");
        CHECK(stop.at("finish_reason") == "stop");
        CHECK(stop.at("stop_text") == "o w");
        CHECK(text_of(out, "stop") == "hell");
        const json len = final_of(out, "len");
        CHECK(len.at("finish_reason") == "length");
        CHECK(len.at("completion_tokens") == 2);
        CHECK(token_ids(out, "len") == std::vector<std::int32_t>{byte('a'), byte('b')});
    }

    TEST_CASE("same seed and grammar: the same tokens twice, and alone or beside others at sessions 4") {
        const std::vector<std::string> sets = {"sessions=4", "fake.eos_after=-1"};
        const std::vector<json> requests = {
            gen("c1", {{"text", "one"}, {"grammar", "root ::= [a-z]+"}, {"seed", 11}, {"max_tokens", 12}}),
            gen("c2",
                {{"text", "two"}, {"grammar", "root ::= ( \"cat\" | \"dog\" )+"}, {"seed", 12}, {"max_tokens", 12}}),
            gen("c3", {{"text", "three"}, {"grammar", "root ::= [0-9a-f]+ \"!\""}, {"seed", 13}, {"max_tokens", 12}}),
            gen("u", {{"text", "four"}, {"seed", 14}, {"max_tokens", 12}})};

        // c1 twice in one engine.
        EngineHarness twice(sets);
        start_ready(twice);
        json again = requests[0];
        again["id"] = "c1b";
        twice.send(requests[0]);
        REQUIRE(twice.out().wait_for([](const Lines& l) { return !of(l, "final", "c1").empty(); }));
        twice.send(again);
        twice.close();
        CHECK(twice.join() == 0);
        const Lines t = twice.out().lines();
        CHECK(token_ids(t, "c1").size() == 12);
        CHECK(token_ids(t, "c1") == token_ids(t, "c1b"));
        CHECK(text_of(t, "c1") == text_of(t, "c1b"));

        const Lines together = run_fake(sets, requests);
        for (const json& r : requests) {
            const std::string id = r.at("id");
            CAPTURE(id);
            const Lines alone = run_fake(sets, {r});
            CHECK(token_ids(together, id).size() == 12);
            CHECK(token_ids(together, id) == token_ids(alone, id));
        }
    }

    TEST_CASE("Reproducible Mode: a masked argmax, the same in two runs and as T 0 seed 0") {
        const std::string grammar = "root ::= [a-z]+";
        const json asks =
            gen("r", {{"text", "hi"}, {"grammar", grammar}, {"temperature", 1}, {"seed", 7}, {"max_tokens", 8}});
        const std::vector<std::string> repro = {"reproducible=true", "fake.eos_after=-1"};
        EngineHarness first(repro);
        serve(first, {asks});
        const Lines a = first.out().lines();
        const Lines warnings = of(first.err().lines(), "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].at("code") == "sampling_overridden");
        const Lines b = run_fake(repro, {asks});
        const Lines greedy = run_fake(
            {"fake.eos_after=-1"},
            {gen("r", {{"text", "hi"}, {"grammar", grammar}, {"temperature", 0}, {"seed", 0}, {"max_tokens", 8}})});
        CHECK(token_ids(a, "r").size() == 8);
        CHECK(token_ids(a, "r") == token_ids(b, "r"));
        CHECK(token_ids(a, "r") == token_ids(greedy, "r"));
        for (const std::int32_t id : token_ids(a, "r")) {
            CHECK((id >= byte('a') && id <= byte('z')));
        }
    }

    TEST_CASE("timings: grammar_ms and mask_ms with a grammar, 0 without, and in a fail() final") {
        const Lines out = run_fake(
            {"fake.eos_after=-1"},
            {gen("c", {{"text", "hi"}, {"grammar", "root ::= [a-z]+"}, {"max_tokens", 4}}),
             gen("u", {{"text", "hi"}, {"max_tokens", 4}})});
        const json c = final_of(out, "c").at("timings");
        CHECK(c.at("grammar_ms").get<double>() > 0.0);
        CHECK(c.at("mask_ms").get<double>() > 0.0);
        const json u = final_of(out, "u").at("timings");
        CHECK(u.at("grammar_ms") == 0.0);
        CHECK(u.at("mask_ms") == 0.0);

        EngineHarness h({"fake.throw_at_step=3", "fake.eos_after=-1"});
        REQUIRE(h.queue({gen("f", {{"text", "hi"}, {"grammar", "root ::= [a-z]+"}, {"max_tokens", 10}})}));
        h.start();
        CHECK(h.join() == 4);
        const json f = final_of(h.out().lines(), "f");
        CHECK(f.at("error").at("code") == "backend_error");
        CHECK(f.at("completion_tokens") == 3);
        CHECK(f.at("timings").at("grammar_ms").get<double>() > 0.0);
        CHECK(f.at("timings").at("mask_ms").get<double>() > 0.0);
    }

    TEST_CASE("a masked id from the backend: the failure path, fatal backend_error, exit 4") {
        class Bos final : public Forwarding {  // samples BOS, which no grammar allows
        public:
            using Forwarding::Forwarding;
            void sample(std::span<const ttiom::engine::SampleRow> rows, std::span<std::int32_t> out) override {
                fake_.sample(rows, out);
                std::fill(out.begin(), out.end(), 0);
            }
        };
        EngineHarness h;
        Bos backend(h);
        start_ready(h, &backend);
        h.send(gen("m", {{"text", "hi"}, {"grammar", "root ::= [a-z]+"}}));
        h.close();
        CHECK(h.join() == 4);
        CHECK(final_of(h.out().lines(), "m").at("error").at("code") == "backend_error");
        const Lines fatal = of(h.err().lines(), "fatal");
        REQUIRE(fatal.size() == 1);
        CHECK(fatal[0].at("code") == "backend_error");
        CHECK(fatal[0].at("message").get<std::string>().find("masked id 0") != std::string::npos);
    }
}
