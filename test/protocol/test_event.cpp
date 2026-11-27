// SPDX-License-Identifier: Apache-2.0

// The events of docs/ENGINE-JSONL.md § stdout and § stderr: round trips, the tolerances of the tolerant mode against
// the strict mode, wrong JSON types, and serialize()'s rules.

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

using nlohmann::json;
using namespace ttiom::protocol;

const BadLine* bad(const std::variant<BadLine, Event>& p) { return std::get_if<BadLine>(&p); }

template <class E>
E as(std::string_view line, Mode mode = Mode::tolerant) {
    const auto p = parse_event(line, mode);
    const auto* e = std::get_if<Event>(&p);
    REQUIRE_MESSAGE(e, line, " ", bad(p) ? bad(p)->message : "");
    const auto* x = std::get_if<E>(e);
    REQUIRE_MESSAGE(x, line);
    return *x;
}

// Accepted tolerant (as E), a BadLine strict naming `field`.
template <class E>
E tolerated(std::string_view line, std::string_view field) {
    E e = as<E>(line);
    const auto p = parse_event(line, Mode::strict);
    REQUIRE_MESSAGE(bad(p), line);
    CHECK_MESSAGE(bad(p)->field == field, line, " ", bad(p)->message);
    CHECK(bad(p)->message.rfind(std::string(field) + ": ", 0) == 0);
    return e;
}

// A BadLine in both modes, naming `field`.
void rejected(std::string_view line, std::string_view field) {
    for (Mode m : {Mode::tolerant, Mode::strict}) {
        const auto p = parse_event(line, m);
        REQUIRE_MESSAGE(bad(p), line);
        CHECK_MESSAGE(bad(p)->field == field, line, " ", bad(p)->message);
    }
}

Timings timings() {
    return Timings{
        .queue_ms = 1.5,
        .tokenize_ms = 0.25,
        .prefill_ms = 3,
        .decode_ms = 4,
        .score_ms = 0,
        .prefill_tok_s = 1000.5,
        .decode_tok_s = 20,
        .grammar_ms = 0.5,
        .mask_ms = 0.125,
        .breakdown = json{{"prefill", {{"steps", 1}, {"total_ms", 3.0}}}}};
}

const json stats{
    {"routed_picks", 10}, {"hot_picks", 5}, {"promotions", 0}, {"promotion_failures", 0}, {"evictions", 1}};

}  // namespace

TEST_CASE("every event type round-trips strictly through its stream") {
    const std::vector<std::pair<Event, Stream>> events{
        {TokenEvent{.id = "r1", .token = 7, .text = "Hi", .ms = 0.5}, Stream::out},
        {TokenEvent{.id = "r1", .token = 1, .text = "<｜end▁of▁sentence｜>", .ms = 101.52, .special = true},
         Stream::out},
        {ScoreEvent{
             .id = "s1",
             .pos = 3,
             .target = 9,
             .logp = -1.25,
             .argmax = 4,
             .logp_argmax = -0.5,
             .logp_eos = -9,
             .top = {{4, -0.5}, {9, -1.25}}},
         Stream::out},
        {ProgressEvent{.id = "r1", .prompt_tokens = 5000, .prefilled = 2048}, Stream::out},
        {BusyEvent{.ms = 10000.5}, Stream::out},
        {FinalEvent{
             .id = "r1",
             .finish_reason = FinishReason::stop,
             .prompt_tokens = 5,
             .completion_tokens = 4,
             .seed = 18446744073709551615u,
             .reproducible = true,
             .timings = timings(),
             .stats = stats,
             .stop_text = "\n\n"},
         Stream::out},
        {FinalEvent{
             .id = "s1",
             .finish_reason = FinishReason::done,
             .prompt_tokens = 5,
             .positions = 4,
             .timings = timings(),
             .stats = stats},
         Stream::out},
        {FinalEvent{
             .id = "c2",
             .finish_reason = FinishReason::error,
             .prompt_tokens = 150000,
             .stats = stats,
             .error =
                 FinalError{ErrorCode::context_length_exceeded, "prompt: 150000 tokens reach the context of 131072"}},
         Stream::out},
        {ConfigEvent{
             .t = 0.003949362,
             .protocol = 2,
             .version = "0.0.1",
             .build = {{"ttiom_commit", "abc"}, {"ttiom_dirty", false}},
             .config = {{"sessions", 1}, {"input.max_line_bytes", 8388608}},
             .source = {{"sessions", "default"}},
             .hardware = json{{"cores", 16}, {"cap", 163840}, {"row", "16c-top"}}},
         Stream::err},
        {MemoryLedgerEvent{.t = 1, .body = {{"cap", 100}, {"cap_source", "set"}, {"entries", json::array()}}},
         Stream::err},
        {ReadyEvent{
             .t = 36.18,
             .protocol = 2,
             .startup_ms = 36180.4,
             .kv_mib = 728.6455078125,
             .cache_slots = 589,
             .vocab = 129280,
             .sessions = 1,
             .context_length = 131072},
         Stream::err},
        {CacheLoadedEvent{.t = 2, .ms = 10.5, .experts = 589, .failed = 1}, Stream::err},
        {HostCacheLoadedEvent{.t = 162.2, .ms = 146362.2, .experts = 15360, .bytes = 149091778560, .failed = 0},
         Stream::err},
        {WarningEvent{.t = 0.2, .code = "unknown_cancel", .message = "cancel of r0"}, Stream::err},
        {WarningEvent{
             .t = 0.3,
             .code = "grammar_pruned",
             .message = "r1: the grammar's parse stacks reached 4096; some continuations are no longer allowed"},
         Stream::err},
        {ErrorEvent{.t = 12.004, .code = ErrorCode::line_too_long, .message = "line over"}, Stream::err},
        {ErrorEvent{.t = 1, .code = ErrorCode::bad_request, .message = "temperature: negative", .id = "r9"},
         Stream::err},
        {FatalEvent{.t = 3, .code = ErrorCode::step_timeout, .message = "a backend call did not return"}, Stream::err},
        {DiagEvent{.t = 0.23, .id = "r1", .body = {{"hot_share", 0.5}, {"prompt_tokens", 5}}}, Stream::err},
        {DiagEvent{.t = 0.1, .body = {{"source", "stdout"}, {"text", "tt-metal says"}}}, Stream::err},
    };
    for (const auto& [e, stream] : events) {
        const std::string line = serialize(e);
        CHECK(line.back() == '\n');
        const auto p = parse_event(line, Mode::strict, stream);
        REQUIRE_MESSAGE(std::holds_alternative<Event>(p), line, " ", bad(p) ? bad(p)->message : "");
        CHECK_MESSAGE(std::get<Event>(p) == e, line);
        CHECK(std::get<Event>(parse_event(line)) == e);
    }
}

TEST_CASE("serialize writes t only on stderr events, special only when true, and keys sorted") {
    CHECK(
        serialize(TokenEvent{.id = "a", .token = 1, .text = "x", .ms = 2}) ==
        R"({"id":"a","ms":2.0,"text":"x","token":1,"type":"token"})"
        "\n");
    CHECK(json::parse(serialize(TokenEvent{.id = "a", .special = true}))["special"] == true);
    CHECK(!json::parse(serialize(ProgressEvent{.id = "a"})).contains("t"));
    CHECK(!json::parse(serialize(FinalEvent{.id = "a", .finish_reason = FinishReason::cancel})).contains("t"));
    CHECK(
        serialize(WarningEvent{.t = 1.5, .code = "anything", .message = "m"}) ==
        R"({"code":"anything","message":"m","t":1.5,"type":"warning"})"
        "\n");
    CHECK(
        json::parse(serialize(DiagEvent{.t = 1, .id = "r", .body = {{"x", 1}}})) ==
        json{{"type", "diag"}, {"t", 1.0}, {"id", "r"}, {"x", 1}});
    CHECK(
        json::parse(serialize(MemoryLedgerEvent{.t = 1, .body = {{"cap", 1}}})) ==
        json{{"type", "memory_ledger"}, {"t", 1.0}, {"cap", 1}});
    CHECK(json::parse(serialize(TokenEvent{.id = "a", .text = "\xc3"}))["text"] == "\xef\xbf\xbd");
}

TEST_CASE("busy: id-less on stdout, no t; strict rejects an unknown field or stderr") {
    CHECK(
        serialize(BusyEvent{.ms = 1200}) == R"({"ms":1200.0,"type":"busy"})"
                                            "\n");
    CHECK(as<BusyEvent>(R"({"type":"busy","ms":600.25})", Mode::strict).ms == 600.25);
    CHECK(tolerated<BusyEvent>(R"({"type":"busy","ms":1,"x":2})", "x").ms == 1);
    CHECK(bad(parse_event(R"({"type":"busy","ms":1})", Mode::strict, Stream::err)) != nullptr);
    rejected(R"({"type":"busy","ms":"1"})", "ms");
}

TEST_CASE("serialize throws for an unknown enum and for an UnknownEvent") {
    CHECK_THROWS_AS(serialize(FinalEvent{.id = "a"}), std::invalid_argument);
    CHECK_THROWS_AS(serialize(ErrorEvent{.t = 1, .message = "m"}), std::invalid_argument);
    CHECK_THROWS_AS(serialize(FatalEvent{.t = 1, .message = "m"}), std::invalid_argument);
    CHECK_THROWS_AS(
        serialize(FinalEvent{.id = "a", .finish_reason = FinishReason::error, .error = FinalError{}}),
        std::invalid_argument);
    CHECK_THROWS_AS(serialize(UnknownEvent{.type = "x", .object = {{"type", "x"}}}), std::invalid_argument);
}

TEST_CASE("tolerant accepts what strict rejects") {
    SUBCASE("an unknown type is an UnknownEvent") {
        const auto u = tolerated<UnknownEvent>(R"({"type":"heartbeat","t":1,"n":2})", "type");
        CHECK(u.type == "heartbeat");
        CHECK(u.object == json{{"type", "heartbeat"}, {"t", 1}, {"n", 2}});
    }
    SUBCASE("unknown fields are ignored, nested ones too") {
        CHECK(
            tolerated<ProgressEvent>(
                R"({"type":"progress","id":"r","prompt_tokens":5,"prefilled":0,"session":1,"slot":1})", "slot") ==
            ProgressEvent{.id = "r", .prompt_tokens = 5, .session = 1});
        const auto f = tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"cancel","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":1,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,
                "score_ms":0,"prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{},"new_ms":3},"stats":{}})",
            "timings.new_ms");
        CHECK(f.timings.queue_ms == 1);
        tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"cancel","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":1,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,
                "score_ms":0,"prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{}},"stats":{},"reused_tokens":4})",
            "reused_tokens");
    }
    SUBCASE("a final without mask_ms: strict names it, tolerant reads 0") {
        const auto f = tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"stop","prompt_tokens":1,"completion_tokens":1,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":0,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,
                "score_ms":0,"prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":2,"breakdown":{}},"stats":{}})",
            "timings.mask_ms");
        CHECK(f.timings.grammar_ms == 2);
        CHECK(f.timings.mask_ms == 0);
    }
    SUBCASE("missing fields take 0, empty or absent") {
        CHECK(
            tolerated<TokenEvent>(R"({"type":"token","id":"r","token":3,"text":"a"})", "ms") ==
            TokenEvent{.id = "r", .token = 3, .text = "a"});
        CHECK(
            tolerated<ReadyEvent>(
                R"({"type":"ready","protocol":2,"startup_ms":1,"kv_mib":0,"cache_slots":0,
                                        "vocab":259,"sessions":1,"context_length":4096})",
                "t")
                .vocab == 259);
        const auto f = tolerated<FinalEvent>(R"({"type":"final","id":"r","finish_reason":"length"})", "prompt_tokens");
        CHECK(f == FinalEvent{.id = "r", .finish_reason = FinishReason::length});
        tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"cancel","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":1},"stats":{}})",
            "timings.tokenize_ms");
        CHECK(
            tolerated<ConfigEvent>(R"({"type":"config","t":0,"protocol":2,"version":"x"})", "build").build ==
            json::object());
        tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"error","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":0,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,
                "score_ms":0,"prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{}},"stats":{},"error":{"code":"backend_error"}})",
            "error.message");
    }
    SUBCASE("an unknown enum string becomes unknown") {
        CHECK(
            tolerated<FinalEvent>(R"({"type":"final","id":"r","finish_reason":"paused"})", "finish_reason")
                .finish_reason == FinishReason::unknown);
        CHECK(
            tolerated<ErrorEvent>(R"({"type":"error","t":1,"code":"oops","message":"m"})", "code").code ==
            ErrorCode::unknown);
        CHECK(
            tolerated<FatalEvent>(R"({"type":"fatal","t":1,"code":"oops","message":"m"})", "code").code ==
            ErrorCode::unknown);
        CHECK(
            tolerated<WarningEvent>(R"({"type":"warning","t":1,"code":"new_warning","message":"m"})", "code").code ==
            "new_warning");
        const auto f = tolerated<FinalEvent>(
            R"({"type":"final","id":"r","finish_reason":"error","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,
                "reproducible":false,"timings":{"queue_ms":0,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,
                "score_ms":0,"prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{}},"stats":{},
                "error":{"code":"oops","message":"m"}})",
            "error.code");
        CHECK(f.error == FinalError{ErrorCode::unknown, "m"});
    }
    SUBCASE("special present but not true") {
        CHECK(!tolerated<TokenEvent>(
                   R"({"type":"token","id":"r","token":3,"text":"a","ms":1,"special":false})", "special")
                   .special);
    }
    SUBCASE("stop_text without stop, error without error, error missing on error") {
        const std::string head =
            R"({"type":"final","id":"r","prompt_tokens":0,"completion_tokens":0,"cached_tokens":0,"seed":0,"reproducible":false,)"
            R"("timings":{"queue_ms":0,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,"score_ms":0,)"
            R"("prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{}},"stats":{},)";
        CHECK(as<FinalEvent>(head + R"("finish_reason":"stop","stop_text":"x"})", Mode::strict).stop_text == "x");
        CHECK(as<FinalEvent>(head + R"("finish_reason":"stop"})", Mode::strict).stop_text == std::nullopt);
        CHECK(
            tolerated<FinalEvent>(head + R"("finish_reason":"length","stop_text":"x"})", "stop_text").stop_text == "x");
        tolerated<FinalEvent>(
            head + R"("finish_reason":"done","error":{"code":"bad_request","message":"m"}})", "error");
        tolerated<FinalEvent>(head + R"("finish_reason":"error"})", "error");
    }
    SUBCASE("an event of the other stream, with a Stream given") {
        const std::string token = R"({"type":"token","id":"r","token":3,"text":"a","ms":1})";
        const std::string ready =
            R"({"type":"ready","t":1,"protocol":2,"startup_ms":1,"kv_mib":0,"cache_slots":0,"vocab":259,"sessions":1,"context_length":4096})";
        CHECK(std::holds_alternative<Event>(parse_event(token, Mode::strict, Stream::out)));
        CHECK(std::holds_alternative<Event>(parse_event(ready, Mode::strict, Stream::err)));
        CHECK(std::holds_alternative<Event>(parse_event(token, Mode::strict)));
        CHECK(std::holds_alternative<Event>(parse_event(token, Mode::tolerant, Stream::err)));
        const auto p = parse_event(token, Mode::strict, Stream::err);
        REQUIRE(bad(p));
        CHECK(bad(p)->field == "type");
        REQUIRE(bad(parse_event(ready, Mode::strict, Stream::out)));
        REQUIRE(bad(parse_event(R"({"type":"diag","t":1,"x":1})", Mode::strict, Stream::out)));
    }
}

TEST_CASE("a wrong JSON type is a BadLine in both modes") {
    rejected("not json", "");
    rejected("[1]", "");
    rejected(R"({"id":"r"})", "type");
    rejected(R"({"type":5})", "type");
    rejected(R"({"type":"token","id":"r","token":"3"})", "token");
    rejected(R"({"type":"token","id":"r","token":3.0})", "token");
    rejected(R"({"type":"token","id":"r","token":2147483648})", "token");
    rejected(R"({"type":"token","id":"r","ms":"1"})", "ms");
    rejected(R"({"type":"token","id":"r","text":null})", "text");
    rejected(R"({"type":"token","id":"r","special":1})", "special");
    rejected(R"({"type":"token","token":1})", "id");
    rejected(R"({"type":"progress","id":7})", "id");
    rejected(R"({"type":"final","finish_reason":"done"})", "id");
    rejected(R"({"type":"score","id":"s","top":[[1]]})", "top[0]");
    rejected(R"({"type":"score","id":"s","top":[[1,0.5],[2.5,0.1]]})", "top[1]");
    rejected(R"({"type":"score","id":"s","top":{}})", "top");
    rejected(R"({"type":"final","id":"r","finish_reason":7})", "finish_reason");
    rejected(R"({"type":"final","id":"r","seed":-1})", "seed");
    rejected(R"({"type":"final","id":"r","positions":"4"})", "positions");
    rejected(R"({"type":"final","id":"r","reproducible":0})", "reproducible");
    rejected(R"({"type":"final","id":"r","timings":[]})", "timings");
    rejected(R"({"type":"final","id":"r","timings":{"breakdown":[]}})", "timings.breakdown");
    rejected(R"({"type":"final","id":"r","stats":1})", "stats");
    rejected(R"({"type":"final","id":"r","error":"bad"})", "error");
    rejected(R"({"type":"final","id":"r","stop_text":1})", "stop_text");
    rejected(R"({"type":"config","t":"0"})", "t");
    rejected(R"({"type":"config","t":0,"config":[]})", "config");
    rejected(R"({"type":"error","t":0,"code":"bad_json","message":"m","id":1})", "id");
    rejected(R"({"type":"diag","t":0,"id":null})", "id");
    rejected(R"({"type":"ready","t":0,"vocab":1.5})", "vocab");
    rejected(R"({"type":"warning","t":0,"code":1})", "code");
}

TEST_CASE("per-request ids: optional on error and diag, empty allowed elsewhere") {
    CHECK(as<ErrorEvent>(R"({"type":"error","t":1,"code":"bad_json","message":"m"})", Mode::strict).id == std::nullopt);
    CHECK(
        as<DiagEvent>(R"({"type":"diag","t":1,"source":"stderr","text":"x"})", Mode::strict) ==
        DiagEvent{.t = 1, .body = {{"source", "stderr"}, {"text", "x"}}});
    CHECK(as<DiagEvent>(R"({"type":"diag","id":"r"})").t == 0);
}

TEST_CASE("config_int and the four accessors") {
    const ConfigEvent c{
        .config = {
            {"sessions", 2},
            {"context_length", 4096},
            {"step_timeout_ms", 120000},
            {"input.max_line_bytes", 8388608},
            {"log.level", "info"},
            {"x.float", 1.5},
            {"x.huge", 18446744073709551615u},
            {"x.negative", -3}}};
    CHECK(sessions(c) == 2);
    CHECK(context_length(c) == 4096);
    CHECK(step_timeout_ms(c) == 120000);
    CHECK(max_line_bytes(c) == 8388608);
    CHECK(config_int(c, "x.negative") == -3);
    CHECK(config_int(c, "log.level") == std::nullopt);
    CHECK(config_int(c, "x.float") == std::nullopt);
    CHECK(config_int(c, "x.huge") == std::nullopt);
    CHECK(config_int(c, "missing") == std::nullopt);
    CHECK(sessions(ConfigEvent{}) == std::nullopt);
}

namespace {

SegmentAt segment_at(std::int64_t index) {
    return SegmentAt{.index = index, .start = 10 * index, .end = 10 * index + 10, .kind = "user"};
}

}  // namespace

TEST_CASE("the Prompt Cache fields and cache_break round-trip strictly") {
    const std::vector<std::pair<Event, Stream>> events{
        {ProgressEvent{
             .id = "r",
             .prompt_tokens = 900,
             .prefilled = 512,
             .session = 1,
             .cache = ProgressCache{.matched_tokens = 520, .cached_tokens = 512, .tier = Tier::ssd, .restore_ms = 8.5}},
         Stream::out},
        {ProgressEvent{.id = "r", .prompt_tokens = 9, .cache = ProgressCache{.matched_tokens = 0}}, Stream::out},
        {FinalEvent{
             .id = "r",
             .finish_reason = FinishReason::stop,
             .prompt_tokens = 900,
             .completion_tokens = 3,
             .cached_tokens = 512,
             .timings = timings(),
             .stats = stats,
             .cache =
                 FinalCache{.entry = "chat-1", .dropped_tokens = 4, .stored_tokens = 391, .expires_at = 1795000000}},
         Stream::out},
        {FinalEvent{
             .id = "k",
             .finish_reason = FinishReason::done,
             .timings = timings(),
             .stats = stats,
             .cache = FinalCache{},
             .result = json{{"entry", "e"}, {"freed_bytes", 0}}},
         Stream::out},
        {ReadyEvent{
             .t = 1,
             .protocol = 4,
             .sessions = 2,
             .context_length = 4096,
             .prompt_cache = json{{"ns", "0123456789abcdef0123456789abcdef"}, {"device", {{"sessions", 1}}}}},
         Stream::err},
        {CacheBreakEvent{
             .t = 3.5,
             .id = "r",
             .kind = "break",
             .entry = "chat-1",
             .reference = "chat-1",
             .offset = 40,
             .matched_tokens = 40,
             .cached_tokens = 32,
             .dropped_tokens = 60,
             .point = BreakPoint{.position = 32, .kind = "segment"},
             .generated_span = Span{.start = 30, .end = 100},
             .before = "Hello \xc3\xa9",
             .old_side =
                 BreakSide{
                     .tokens = 100,
                     .segment = SegmentAt{.index = 2, .start = 30, .end = 100, .message = 3, .kind = "assistant"},
                     .segments = {segment_at(0), segment_at(1)},
                     .token_offset = 10,
                     .char_offset = 31,
                     .after = "old"},
             .new_side = BreakSide{.tokens = 120, .after = "new"},
             .dumps = Dumps{.old_dump = "/tmp/o.txt", .new_dump = "/tmp/n.txt", .diff = "/tmp/d.txt"}},
         Stream::err},
        {CacheBreakEvent{.t = 1, .id = "r", .kind = "miss", .reference = "~00"}, Stream::err},
    };
    for (const auto& [e, stream] : events) {
        const std::string line = serialize(e);
        const auto p = parse_event(line, Mode::strict, stream);
        REQUIRE_MESSAGE(std::holds_alternative<Event>(p), line, " ", bad(p) ? bad(p)->message : "");
        CHECK_MESSAGE(std::get<Event>(p) == e, line);
    }
    const json b = json::parse(serialize(std::get<CacheBreakEvent>(events[5].first)));
    CHECK(b["old"]["segment"]["kind"] == "assistant");
    CHECK(b["dumps"] == json{{"old", "/tmp/o.txt"}, {"new", "/tmp/n.txt"}, {"diff", "/tmp/d.txt"}});
    CHECK(!json::parse(serialize(ReadyEvent{})).contains("prompt_cache"));
    CHECK(json::parse(serialize(FinalEvent{.id = "a", .finish_reason = FinishReason::cancel}))["cached_tokens"] == 0);
    CHECK(json::parse(serialize(ProgressEvent{.id = "a"}))["session"] == 0);
}

TEST_CASE("Tier names the three Tiers, anything else is unknown") {
    for (Tier t : {Tier::device, Tier::host, Tier::ssd}) {
        CHECK(parse_tier(name(t)) == t);
    }
    CHECK(name(Tier::ssd) == "ssd");
    CHECK(parse_tier("missing") == Tier::unknown);
    CHECK_THROWS_AS(
        serialize(ProgressEvent{.id = "r", .cache = ProgressCache{.tier = Tier::unknown}}), std::invalid_argument);
}

TEST_CASE("strict against tolerant for the Prompt Cache fields") {
    const std::string final_head =
        R"({"type":"final","id":"r","prompt_tokens":0,"completion_tokens":0,"seed":0,"reproducible":false,)"
        R"("timings":{"queue_ms":0,"tokenize_ms":0,"prefill_ms":0,"decode_ms":0,"score_ms":0,)"
        R"("prefill_tok_s":0,"decode_tok_s":0,"grammar_ms":0,"mask_ms":0,"breakdown":{}},"stats":{},)";
    SUBCASE("a progress without session, a final without cached_tokens: tolerant reads 0") {
        CHECK(
            tolerated<ProgressEvent>(R"({"type":"progress","id":"r","prompt_tokens":5,"prefilled":0})", "session")
                .session == 0);
        CHECK(tolerated<FinalEvent>(final_head + R"("finish_reason":"cancel"})", "cached_tokens").cached_tokens == 0);
        CHECK(
            as<FinalEvent>(final_head + R"("finish_reason":"cancel","cached_tokens":3})", Mode::strict).cached_tokens ==
            3);
    }
    SUBCASE("a result that is not an object, or without done") {
        const std::string head = final_head + R"("cached_tokens":0,)";
        CHECK(
            as<FinalEvent>(head + R"("finish_reason":"done","result":{"a":1}})", Mode::strict).result ==
            json{{"a", 1}});
        rejected(head + R"("finish_reason":"done","result":[1]})", "result");
        rejected(head + R"("finish_reason":"done","result":null})", "result");
        CHECK(
            tolerated<FinalEvent>(head + R"("finish_reason":"stop","result":{}})", "result").result == json::object());
    }
    SUBCASE("an unknown tier") {
        const auto p = tolerated<ProgressEvent>(
            R"({"type":"progress","id":"r","prompt_tokens":5,"prefilled":5,"session":0,
                "cache":{"matched_tokens":5,"cached_tokens":5,"tier":"tape","restore_ms":1}})",
            "cache.tier");
        CHECK(p.cache->tier == Tier::unknown);  // NOLINT(bugprone-unchecked-optional-access)
    }
    SUBCASE("a nested cache field missing: tolerant reads 0 or absent") {
        const auto p = tolerated<ProgressEvent>(
            R"({"type":"progress","id":"r","prompt_tokens":5,"prefilled":5,"session":0,"cache":{"matched_tokens":5}})",
            "cache.cached_tokens");
        CHECK(p.cache == ProgressCache{.matched_tokens = 5});
        const auto f = tolerated<FinalEvent>(
            final_head + R"("cached_tokens":0,"finish_reason":"stop","cache":{"stored_tokens":2}})",
            "cache.dropped_tokens");
        CHECK(f.cache == FinalCache{.stored_tokens = 2});
    }
    SUBCASE("a cache_break kind") {
        const std::string tail =
            R"("t":1,"id":"r","reference":"e","offset":0,"matched_tokens":0,"cached_tokens":0,"dropped_tokens":0,)"
            R"("before":"","old":{"tokens":0,"segments":[],"token_offset":0,"char_offset":0,"after":""},)"
            R"("new":{"tokens":0,"segments":[],"token_offset":0,"char_offset":0,"after":""}})";
        for (std::string_view kind : {"break", "branch", "miss"}) {
            CHECK(
                as<CacheBreakEvent>(
                    R"({"type":"cache_break","kind":")" + std::string(kind) + "\"," + tail, Mode::strict)
                    .kind == kind);
        }
        CHECK(tolerated<CacheBreakEvent>(R"({"type":"cache_break","kind":"fork",)" + tail, "kind").kind == "fork");
        rejected(
            R"({"type":"cache_break","kind":"miss","t":1,"id":"r","new":{"segments":[{"index":"0"}]}})",
            "new.segments[0].index");
        CHECK(bad(parse_event(R"({"type":"cache_break","kind":"miss",)" + tail, Mode::strict, Stream::out)) != nullptr);
    }
    SUBCASE("ready without prompt_cache is the cache off") {
        CHECK(
            as<ReadyEvent>(
                R"({"type":"ready","t":1,"protocol":4,"startup_ms":1,"kv_mib":0,"cache_slots":0,"vocab":259,"sessions":1,"context_length":4096})",
                Mode::strict)
                .prompt_cache == std::nullopt);
        rejected(R"({"type":"ready","prompt_cache":true})", "prompt_cache");
    }
}
