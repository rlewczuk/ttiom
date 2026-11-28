// SPDX-License-Identifier: Apache-2.0

// cache_break detection at a generate's admission (006-CACHE/BREAK-LOG/BREAK-DETECT) through Engine with FakeBackend
// in process (support/engine_harness.hpp). ByteCodec is one id per byte (3 + b) and one per special, so every
// expected position, offset and excerpt comes from the test's own texts.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <sys/stat.h>

#include <filesystem>

#include "support/engine_harness.hpp"
#include "support/patch.hpp"
#include "temp_dir.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/protocol/event.hpp"

using nlohmann::json;
using ttiom::test::TempDir;
using ttiom::test::engine::apply_diff;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::read_file;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;

namespace {

std::string letters(std::size_t n, std::size_t salt = 0) {
    std::string s(n, 'a');
    for (std::size_t k = 0; k < n; ++k) {
        s[k] = static_cast<char>('a' + ((k * 7 + salt) % 26));
    }
    return s;
}

Ids ids_of(std::string_view text) {
    Ids ids;
    for (const char c : text) {
        ids.push_back(3 + static_cast<std::int32_t>(static_cast<unsigned char>(c)));
    }
    return ids;
}

// ByteCodec's decode of ids [begin, end), clamped to the ids.
std::string decode(const Ids& ids, std::size_t begin, std::size_t end) {
    static const ttiom::engine::ByteCodec codec;
    const auto d = codec.decoder();
    std::string out;
    for (std::size_t k = begin; k < std::min(end, ids.size()); ++k) {
        out += d->push(ids[k]);
    }
    return out + d->flush();
}

json gen(const std::string& id, const json& fields) {
    json j{{"type", "generate"}, {"id", id}, {"max_tokens", 1}, {"temperature", 0}};
    j.update(fields);
    return j;
}

json tokens(const std::string& text, std::optional<std::string> entry = std::nullopt) {
    json j{{"tokens", ids_of(text)}};
    if (entry) {
        j["cache"] = {{"entry", *entry}};
    }
    return j;
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

const std::vector<std::string> base{"fake.eos_after=-1", "fake.step_ms=0", "prompt_cache.host.mib=64"};

std::vector<std::string> with(std::vector<std::string> extra) {
    std::vector<std::string> out = base;
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

// A harness serving requests one at a time: each is sent after the previous final.
struct Live {
    std::unique_ptr<EngineHarness> h;
    explicit Live(const std::vector<std::string>& sets) : h(std::make_unique<EngineHarness>(sets)) { h->start(); }
    json run(const json& request) {
        const std::string id = request.at("id");
        h->send(request);
        REQUIRE(h->out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
        const Lines f = of(h->out().lines(), "final", id);
        REQUIRE(f.size() == 1);
        return f[0];
    }
    // A request's Entry head: its prompt, then the ids it sampled (the token events').
    Ids head(Ids prompt, const std::string& id) const {
        for (const json& t : of(h->out().lines(), "token", id)) {
            prompt.push_back(t.at("token").get<std::int32_t>());
        }
        return prompt;
    }
    Lines breaks(const std::string& id = "") const { return of(h->err().lines(), "cache_break", id); }
    json admission(const std::string& id) const {
        const Lines p = of(h->out().lines(), "progress", id);
        REQUIRE_FALSE(p.empty());
        return p[0];
    }
    // The request's only cache_break, typed by ttiom_protocol's strict parse, written before its admission progress.
    json the_break(const std::string& id) const {
        const std::vector<std::string> err = h->err().raw(), out = h->out().raw();
        std::optional<std::size_t> e, p;
        for (std::size_t i = 0; i < err.size(); ++i) {
            const json j = json::parse(err[i]);
            if (j.at("type") == "cache_break" && j.at("id") == id) {
                CHECK_FALSE(e);
                e = i;
            }
        }
        for (std::size_t i = 0; i < out.size() && !p; ++i) {
            const json j = json::parse(out[i]);
            if (j.at("type") == "progress" && j.at("id") == id) {
                p = i;
            }
        }
        REQUIRE(e);
        REQUIRE(p);
        CHECK(h->err().arrival(*e) <= h->out().arrival(*p));
        const auto parsed = ttiom::protocol::parse_event(err[*e], ttiom::protocol::Mode::strict);
        REQUIRE(std::holds_alternative<ttiom::protocol::Event>(parsed));
        CHECK(std::holds_alternative<ttiom::protocol::CacheBreakEvent>(std::get<ttiom::protocol::Event>(parsed)));
        return json::parse(err[*e]);
    }
    void close() {
        h->close();
        CHECK(h->join() == 0);
    }
};

// The counts every event carries, against the request's admission progress.
void check_counts(
    const json& e, const json& progress, std::int64_t old_tokens, std::int64_t new_tokens, std::int64_t D) {
    CHECK(e.at("offset") == D);
    CHECK(e.at("old").at("tokens") == old_tokens);
    CHECK(e.at("new").at("tokens") == new_tokens);
    CHECK(e.at("dropped_tokens") == old_tokens - D);
    CHECK(e.at("matched_tokens") == progress.at("cache").at("matched_tokens"));
    CHECK(e.at("cached_tokens") == progress.at("cache").at("cached_tokens"));
}

// A parts prompt whose every item is one segment entry of generate.cache.segments.
struct Item {
    std::string text;  // a special's text when special
    bool special = false;
    std::optional<std::int64_t> message;
    std::string kind;
    std::optional<std::string> tool{};
};

struct Built {
    json fields;            // parts and cache.segments
    std::vector<json> map;  // the expected SegmentAt per entry
    std::string flat;       // the prompt, a special as one '\x01'
};

Built build(const std::vector<Item>& items, const std::string& entry) {
    Built b;
    json parts = json::array(), segments = json::array();
    std::int64_t at = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        const std::int64_t n = it.special ? 1 : static_cast<std::int64_t>(it.text.size());
        parts.push_back(it.special ? json{{"special", it.text}} : json(it.text));
        b.flat += it.special ? std::string(1, '\x01') : it.text;
        json seg{{"end", i + 1}, {"kind", it.kind}};
        json want{{"index", i}, {"start", at}, {"end", at + n}, {"kind", it.kind}};
        if (it.message) {
            seg["message"] = *it.message;
            want["message"] = *it.message;
        }
        if (it.tool) {
            seg["tool"] = *it.tool;
            want["tool"] = *it.tool;
        }
        segments.push_back(seg);
        b.map.push_back(want);
        at += n;
    }
    b.fields = {{"parts", parts}, {"cache", {{"entry", entry}, {"segments", segments}}}};
    return b;
}

json entries(const std::vector<json>& map, std::size_t first, std::size_t last) {  // [first, last)
    return json(std::vector<json>(
        map.begin() + static_cast<std::ptrdiff_t>(first), map.begin() + static_cast<std::ptrdiff_t>(last)));
}

// The 40-tool prompt: a header, (with `system`) a system message 0, a tools entry and 40 tool_schema entries (on
// message 0, or none without `system`), a user message, the generation prompt. `edit`: tool 5's bytes from 10 on.
std::vector<Item> tool_items(bool system, bool edit) {
    std::vector<Item> items{{.text = "<｜begin▁of▁sentence｜>", .special = true, .kind = "header"}};
    const std::optional<std::int64_t> tools_message = system ? std::optional<std::int64_t>(0) : std::nullopt;
    if (system) {
        items.push_back({.text = letters(200, 1), .message = 0, .kind = "system"});
    }
    items.push_back({.text = "## Tools\n", .message = tools_message, .kind = "tools"});
    for (int t = 0; t < 40; ++t) {
        std::string schema = letters(30, static_cast<std::size_t>(t + 2));
        if (edit && t == 5) {
            schema.replace(10, 20, std::string(20, 'Z'));
        }
        items.push_back(
            {.text = schema, .message = tools_message, .kind = "tool_schema", .tool = "t" + std::to_string(t)});
    }
    items.push_back({.text = letters(100, 9), .message = system ? 1 : 0, .kind = "user"});
    items.push_back({.text = "<｜Assistant｜>", .special = true, .kind = "generation_prompt"});
    return items;
}

// The dump tests' prompt: a header, system message 0, a user message 1 whose 101st byte is `at100`, the generation
// prompt; the break between two such prompts is at 1 + 1,000 + 100.
std::vector<Item> dump_items(char at100) {
    return {
        {.text = "<｜begin▁of▁sentence｜>", .special = true, .kind = "header"},
        {.text = letters(1000, 1), .message = 0, .kind = "system"},
        {.text = letters(100, 2) + std::string(1, at100) + letters(99, 5), .message = 1, .kind = "user"},
        {.text = "<｜Assistant｜>", .special = true, .kind = "generation_prompt"}};
}

// The expected marked text of a dump file, from text pieces: a marker ends the current line when it is not empty.
struct Marked {
    std::string text;
    Marked& put(std::string_view piece) {
        text += piece;
        return *this;
    }
    Marked& mark(const std::string& label, std::int64_t at) {
        if (!text.empty() && text.back() != '\n') {
            text += '\n';
        }
        text += "⟦" + label + " @" + std::to_string(at) + "⟧\n";
        return *this;
    }
    std::string done() const { return text.empty() || text.back() == '\n' ? text : text + '\n'; }
};

// dump_items(at100)'s marked text with the break at 1,101, then `tail` after the generation prompt.
std::string dump_text(char at100, std::string_view tail) {
    const std::vector<Item> items = dump_items(at100);
    return Marked{}
        .mark("header", 0)
        .put(items[0].text)
        .mark("system m=0", 1)
        .put(items[1].text)
        .mark("user m=1", 1001)
        .put(items[2].text.substr(0, 100))
        .mark("break", 1101)
        .put(items[2].text.substr(100))
        .mark("generation_prompt", 1201)
        .put(items[3].text)
        .put(tail)
        .done();
}

unsigned mode_of(const std::string& path) {
    struct stat st{};
    REQUIRE(::stat(path.c_str(), &st) == 0);
    return st.st_mode & 0777U;
}

// The event's three paths, of the form <dir>/<YYYYMMDDTHHMMSS.mmmZ>-<name>{.old,.new,.diff}.txt.
std::vector<std::string> dump_paths(const json& e, const std::string& dir, const std::string& name) {
    REQUIRE(e.contains("dumps"));
    const json& d = e.at("dumps");
    std::vector<std::string> paths;
    for (const auto& [key, suffix] : {std::pair("old", "old"), std::pair("new", "new"), std::pair("diff", "diff")}) {
        const std::string path = d.at(key).get<std::string>();
        CAPTURE(path);
        CHECK(path.rfind(dir + "/", 0) == 0);
        const std::string file = path.substr(dir.size() + 1);
        CHECK(std::regex_match(
            file, std::regex(R"(\d{8}T\d{6}\.\d{3}Z-)" + name + R"(\.)" + std::string(suffix) + R"(\.txt)")));
        paths.push_back(path);
    }
    return paths;
}

}  // namespace

TEST_SUITE("cache_break") {
    TEST_CASE("Detection: 100 dropped tokens give none; 101 give one break, before the admission progress") {
        Live live(base);
        const std::string A = letters(1200);
        live.run(gen("a", tokens(A, "c")));                                // its head: A and one sampled token, 1,201
        const std::string B1 = A.substr(0, 1101) + std::string(200, 'Z');  // drops 100 of them
        live.run(gen("b1", tokens(B1, "c")));
        CHECK(live.breaks().empty());
        const Ids old = live.head(ids_of(B1), "b1");
        REQUIRE(old.size() == 1302);
        const std::string B2 = B1.substr(0, 1201) + std::string(200, 'Y');  // drops 101 of B1's head
        live.run(gen("b2", tokens(B2, "c")));
        live.close();
        CHECK(live.breaks().size() == 1);
        const json e = live.the_break("b2");
        check_counts(e, live.admission("b2"), 1302, 1401, 1201);
        CHECK(e.at("kind") == "break");
        CHECK(e.at("entry") == "c");
        CHECK(e.at("reference") == "c");
        CHECK(e.at("cached_tokens") == 1200);  // the in-place cut: D = 1,201 down to an even ring position
        CHECK(e.at("point") == json{{"position", 1200}, {"kind", "resident"}});
        CHECK_FALSE(e.contains("generated_span"));
        CHECK(e.at("before") == B2.substr(1101, 100));
        // No cache.segments: no segment, offsets from 0.
        for (const char* side : {"old", "new"}) {
            CAPTURE(side);
            CHECK_FALSE(e.at(side).contains("segment"));
            CHECK(e.at(side).at("segments") == json::array());
            CHECK(e.at(side).at("token_offset") == 1201);
            CHECK(e.at(side).at("char_offset") == 1201);
        }
        CHECK(e.at("old").at("after") == decode(old, 1201, 1401));
        CHECK(e.at("new").at("after") == B2.substr(1201, 200));
    }

    TEST_CASE("No event: an empty store, a count, a retry (strict prefix) and a prompt under min_tokens") {
        Live live(base);
        const std::string A = letters(1400);
        live.run(gen("a", tokens(A, "c")));  // empty store
        live.run(json{{"type", "count"}, {"id", "n"}, {"tokens", ids_of(A.substr(0, 900) + std::string(500, 'Z'))}});
        live.run(gen("retry", tokens(A.substr(0, 1100), "c")));                         // drops 300, nothing differs
        live.run(gen("small", tokens(A.substr(0, 700) + std::string(200, 'Z'), "c")));  // 900 < 1,024
        live.close();
        CHECK(live.breaks().empty());
    }

    TEST_CASE("break_tokens 0: one dropped token is a break") {
        Live live(with({"prompt_cache.log.break_tokens=0"}));
        const std::string A = letters(1200);
        live.run(gen("a", tokens(A, "c")));
        const Ids old = live.head(ids_of(A), "a");
        REQUIRE(old.size() == 1201);
        const char other = old.back() == 3 + 'Z' ? 'Y' : 'Z';  // anything but A's sampled token
        live.run(gen("b", tokens(A + other, "c")));
        live.close();
        const json e = live.the_break("b");
        check_counts(e, live.admission("b"), 1201, 1201, 1200);
        CHECK(e.at("kind") == "break");
        CHECK(e.at("old").at("after") == decode(old, 1200, 1201));
        CHECK(e.at("new").at("after") == std::string(1, other));
    }

    TEST_CASE("Kinds: a new Entry sharing A's mark point is a branch; so is an anonymous one, with no entry") {
        Live live(base);
        const std::string A = letters(1400);
        live.run(gen("a", {{"tokens", ids_of(A)}, {"cache", {{"entry", "a"}, {"marks", {700}}}}}));
        live.run(gen("f", tokens(letters(1200, 3))));  // takes the Session: the match comes from the store
        const std::string B = A.substr(0, 1000) + std::string(300, 'Z');
        live.run(gen("b", tokens(B, "b")));
        const std::string C = A.substr(0, 1000) + std::string(300, 'X');
        live.run(gen("anon", tokens(C)));
        live.close();
        const json e = live.the_break("b");
        check_counts(e, live.admission("b"), 1401, 1300, 1000);
        CHECK(e.at("kind") == "branch");
        CHECK(e.at("entry") == "b");
        CHECK(e.at("reference") == "a");
        CHECK(e.at("cached_tokens") == 700);
        CHECK(e.at("point") == json{{"position", 700}, {"kind", "mark"}});
        const json anon = live.the_break("anon");
        CHECK(anon.at("kind") == "branch");
        CHECK_FALSE(anon.contains("entry"));
        CHECK(anon.at("offset") == 1000);
        CHECK(anon.at("cached_tokens").get<std::int64_t>() > 0);
    }

    TEST_CASE("Kinds: a new Entry sharing one Cache Block and no point under it is a miss") {
        Live live(base);
        const std::string A = letters(1100);
        live.run(gen("a", tokens(A, "a")));
        live.run(gen("f", tokens(letters(1200, 3))));
        const std::string B = A.substr(0, 600) + std::string(600, 'Z');
        live.run(gen("m", tokens(B, "m")));
        live.close();
        const json e = live.the_break("m");
        check_counts(e, live.admission("m"), 1101, 1200, 600);
        CHECK(e.at("kind") == "miss");
        CHECK(e.at("entry") == "m");
        CHECK(e.at("reference") == "a");
        CHECK(e.at("cached_tokens") == 0);
        CHECK_FALSE(e.contains("point"));
    }

    TEST_CASE("Facts: a break in a user message with 2- and 3-byte UTF-8 before it; its entries and the next one") {
        // Part b's first 50 bytes: 5 × é (2 bytes), 5 × € (3 bytes), 25 ASCII: 35 code points.
        const std::string head = std::string("ééééé") + "€€€€€" + letters(25, 4);
        REQUIRE(head.size() == 50);
        const auto items = [&](char at50) {
            return std::vector<Item>{
                {.text = "<｜begin▁of▁sentence｜>", .special = true, .kind = "header"},
                {.text = letters(600, 1), .message = 0, .kind = "system"},
                {.text = letters(300, 2), .message = 1, .kind = "user"},
                {.text = head + std::string(1, at50) + letters(249, 5), .message = 1, .kind = "user"},
                {.text = letters(200, 6), .message = 2, .kind = "content"},
                {.text = "<｜Assistant｜>", .special = true, .kind = "generation_prompt"}};
        };
        const Built a = build(items('q'), "c"), b = build(items('Z'), "c");
        Live live(base);
        live.run(gen("a", a.fields));
        live.run(gen("b", b.fields));
        live.close();
        const json e = live.the_break("b");
        const std::int64_t D = 1 + 600 + 300 + 50;
        check_counts(e, live.admission("b"), 1403, 1402, D);
        CHECK(e.at("kind") == "break");
        CHECK_FALSE(e.contains("generated_span"));
        CHECK(e.at("before") == b.flat.substr(D - 100, 100));
        for (const auto& [side, built] : {std::pair("old", &a), std::pair("new", &b)}) {
            CAPTURE(side);
            const json& s = e.at(side);
            CHECK(s.at("segment") == built->map[3]);
            CHECK(s.at("segment").at("index") == 3);  // the entry's index in generate.cache.segments
            CHECK(s.at("segments") == entries(built->map, 2, 5));
            CHECK(s.at("token_offset") == 50);
            CHECK(s.at("char_offset") == 35);
            CHECK(s.at("after") == built->flat.substr(static_cast<std::size_t>(D), 200));
        }
    }

    TEST_CASE("Facts: a break in a 40-tool system message lists all 40 tool_schema entries and the next one") {
        const Built a = build(tool_items(true, false), "c"), b = build(tool_items(true, true), "c");
        Live live(base);
        live.run(gen("a", a.fields));
        live.run(gen("b", b.fields));
        live.close();
        const json e = live.the_break("b");
        const std::int64_t D = 1 + 200 + 9 + (5 * 30) + 10;
        check_counts(e, live.admission("b"), 1512, 1511, D);
        for (const auto& [side, built] : {std::pair("old", &a), std::pair("new", &b)}) {
            CAPTURE(side);
            CHECK(e.at(side).at("segment") == built->map[8]);                // header, system, tools, t0..t4, t5
            CHECK(e.at(side).at("segments") == entries(built->map, 1, 44));  // message 0, then the user entry
            CHECK(e.at(side).at("token_offset") == 10);
        }
    }

    // R1-1 of BREAK-CAUSE's review: with no system message the template puts the request's tools on no message.
    TEST_CASE("Facts: 40 tools on no message: the whole tools run and the next entry, never the header") {
        const Built a = build(tool_items(false, false), "c"), b = build(tool_items(false, true), "c");
        Live live(base);
        live.run(gen("a", a.fields));
        live.run(gen("b", b.fields));
        live.close();
        const json e = live.the_break("b");
        const std::int64_t D = 1 + 9 + (5 * 30) + 10;
        check_counts(e, live.admission("b"), 1312, 1311, D);
        for (const auto& [side, built] : {std::pair("old", &a), std::pair("new", &b)}) {
            CAPTURE(side);
            CHECK(e.at(side).at("segment") == built->map[7]);
            CHECK(e.at(side).at("segments") == entries(built->map, 1, 43));  // tools, 40 schemas, user
        }
    }

    TEST_CASE("Facts: a break in A's generated span: old.segment generated from P, generated_span {P, old.tokens}") {
        Live live(with({"prompt_cache.log.break_tokens=0"}));
        const std::string A = letters(1200), G = "The generated reply.";
        std::vector<Item> items;  // A's map: three user messages, so the generated entry's index is 3
        for (std::int64_t m = 0; m < 3; ++m) {
            items.push_back({A.substr(static_cast<std::size_t>(m) * 400, 400), false, m, "user"});
        }
        json fa = build(items, "g").fields;
        fa["grammar"] = "root ::= \"" + G + "\"";
        fa["max_tokens"] = 64;
        const json final_a = live.run(gen("a", fa));
        REQUIRE(final_a.at("completion_tokens").get<std::size_t>() >= G.size());
        const std::string B = A + G.substr(0, 5) + std::string(100, 'Z');
        live.run(gen("b", tokens(B, "g")));
        live.close();
        const json e = live.the_break("b");
        const json& old = e.at("old");
        const Ids ids = live.head(ids_of(A), "a");  // A's prompt, G, its EOS
        const auto head = static_cast<std::int64_t>(ids.size());
        CHECK(decode(ids, 1200, 1200 + G.size()) == G);
        check_counts(e, live.admission("b"), head, 1305, 1205);
        CHECK(e.at("generated_span") == json{{"start", 1200}, {"end", head}});
        const json generated{{"index", 3}, {"start", 1200}, {"end", head}, {"kind", "generated"}};  // A's map length
        CHECK(old.at("segment") == generated);
        CHECK(old.at("segments") == json::array({generated}));
        CHECK(old.at("token_offset") == 5);
        CHECK(old.at("char_offset") == 5);
        CHECK(old.at("after") == decode(ids, 1205, 1405));
        CHECK_FALSE(e.at("new").contains("segment"));
        CHECK(e.at("new").at("token_offset") == 1205);
        CHECK(e.at("new").at("after") == std::string(100, 'Z'));
    }

    TEST_CASE("Dumps: both sides' marked texts, the diff applies, modes 0700/0600; names per break and Entry") {
        const TempDir tmp;
        const std::string dir = tmp.path("logs/dumps");
        Live live(with({"prompt_cache.log.dir=" + dir}));
        const Built a = build(dump_items('q'), "c"), b = build(dump_items('Z'), "c");
        live.run(gen("a", a.fields));
        live.run(gen("b", b.fields));
        live.run(gen("a2", a.fields));  // against b's head: a second break of Entry c
        live.close();
        const json e = live.the_break("b");
        CHECK(e.at("offset") == 1101);
        const std::vector<std::string> paths = dump_paths(e, dir, "c");
        const std::string old_text = read_file(paths[0]), new_text = read_file(paths[1]);
        Ids a_prompt = ids_of(a.flat);
        a_prompt.front() = 0;   // <｜begin▁of▁sentence｜>
        a_prompt.back() = 260;  // <｜Assistant｜>
        const Ids head = live.head(a_prompt, "a");
        REQUIRE(head.size() == 1203);
        CHECK(old_text == dump_text('q', decode(head, 1202, 1203)));
        CHECK(new_text == dump_text('Z', ""));
        const std::optional<std::string> applied = apply_diff(old_text, read_file(paths[2]));
        REQUIRE(applied);
        CHECK(*applied == new_text);
        CHECK(mode_of(tmp.path("logs")) == 0700);
        CHECK(mode_of(dir) == 0700);
        for (const std::string& path : paths) {
            CHECK(mode_of(path) == 0600);
        }
        const std::vector<std::string> again = dump_paths(live.the_break("a2"), dir, "c(-2)?");
        CHECK(again[0] != paths[0]);
        CHECK(std::filesystem::exists(again[2]));
        CHECK(of(live.h->err().lines(), "warning").empty());
    }

    TEST_CASE("Dumps: a generated-span break marks generated at P; an entry with / and : and an anonymous one") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        Live live(with({"prompt_cache.log.break_tokens=0", "prompt_cache.log.dir=" + dir}));
        const std::string A = letters(1200), G = "The generated reply.";
        std::vector<Item> items;
        for (std::int64_t m = 0; m < 3; ++m) {
            items.push_back({A.substr(static_cast<std::size_t>(m) * 400, 400), false, m, "user"});
        }
        json fa = build(items, "a/b:c").fields;
        fa["grammar"] = "root ::= \"" + G + "\"";
        fa["max_tokens"] = 64;
        live.run(gen("a", fa));
        const std::string B = A + G.substr(0, 5) + std::string(100, 'Z');
        live.run(gen("b", tokens(B, "a/b:c")));
        live.run(gen("anon", tokens(A + "X")));  // a branch against b's head, no entry
        live.close();
        const std::vector<std::string> paths = dump_paths(live.the_break("b"), dir, "a_b_c");
        const Ids head = live.head(ids_of(A), "a");
        Marked old_text;
        for (std::size_t m = 0; m < 3; ++m) {
            old_text.mark("user m=" + std::to_string(m), static_cast<std::int64_t>(m) * 400).put(items[m].text);
        }
        old_text.mark("generated", 1200).put(G.substr(0, 5)).mark("break", 1205).put(decode(head, 1205, head.size()));
        CHECK(read_file(paths[0]) == old_text.done());
        CHECK(read_file(paths[1]) == Marked{}.put(B.substr(0, 1205)).mark("break", 1205).put(B.substr(1205)).done());
        const std::optional<std::string> applied = apply_diff(read_file(paths[0]), read_file(paths[2]));
        REQUIRE(applied);
        CHECK(*applied == read_file(paths[1]));
        dump_paths(live.the_break("anon"), dir, "anon");
    }

    TEST_CASE("Dumps: without prompt_cache.log.dir the event has no dumps") {
        Live live(base);
        const Built a = build(dump_items('q'), "c"), b = build(dump_items('Z'), "c");
        live.run(gen("a", a.fields));
        live.run(gen("b", b.fields));
        live.close();
        CHECK_FALSE(live.the_break("b").contains("dumps"));
    }

    TEST_CASE("Dumps: a dir under a regular file is one cache_dump_failed per break; the requests end with stop") {
        const TempDir tmp;
        tmp.write("plain-file", "");
        const std::string dir = tmp.path("plain-file/dumps");
        Live live({"fake.eos_after=0", "fake.step_ms=0", "prompt_cache.host.mib=64", "prompt_cache.log.dir=" + dir});
        json fa = build(dump_items('q'), "c").fields, fb = build(dump_items('Z'), "c").fields;
        fa["max_tokens"] = fb["max_tokens"] = 4;
        live.run(gen("a", fa));
        const json final_b = live.run(gen("b", fb));
        const json final_a2 = live.run(gen("a2", fa));
        live.close();
        CHECK(final_b.at("finish_reason") == "stop");
        CHECK(final_a2.at("finish_reason") == "stop");
        Lines warnings = of(live.h->err().lines(), "warning");
        std::erase_if(warnings, [](const json& w) { return w.at("code") != "cache_dump_failed"; });
        REQUIRE(warnings.size() == 2);
        for (const auto& [w, id] : {std::pair(warnings[0], "b"), std::pair(warnings[1], "a2")}) {
            const std::vector<std::string> paths = dump_paths(live.the_break(id), dir, "c(-2)?");
            CHECK(w.at("message") == paths[0] + ": mkdir " + dir + ": Not a directory");
        }
    }

    TEST_CASE("Dumps: three breaks then EOF at once: all nine files are there after the engine returns") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        Live live(with({"prompt_cache.log.dir=" + dir}));
        const std::string A = letters(1300);
        live.run(gen("a", tokens(A, "c")));
        for (int k = 0; k < 3; ++k) {
            live.h->send(
                gen("b" + std::to_string(k),
                    tokens(A.substr(0, 1000) + std::string(300, static_cast<char>('P' + k)), "c")));
        }
        live.close();
        REQUIRE(live.breaks().size() == 3);
        std::size_t files = 0;
        for (int k = 0; k < 3; ++k) {
            for (const std::string& path : dump_paths(live.the_break("b" + std::to_string(k)), dir, "c(-[23])?")) {
                CHECK(std::filesystem::exists(path));
                ++files;
            }
        }
        CHECK(files == 9);
        CHECK(std::distance(std::filesystem::directory_iterator(dir), std::filesystem::directory_iterator{}) == 9);
    }
}
