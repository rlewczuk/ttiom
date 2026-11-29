// SPDX-License-Identifier: Apache-2.0

// cache.check_render (006-CACHE/RENDER-CHECK/CHECK-ENGINE) through Engine with FakeBackend in process
// (support/engine_harness.hpp). ByteCodec is one id per byte (3 + b), and a literal grammar forces each turn's
// generation, so every expected position, count and excerpt comes from the test's own texts.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/render_check.hpp"
#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "support/patch.hpp"
#include "support/poll.hpp"
#include "temp_dir.hpp"
#include "ttiom/engine/codec.hpp"

using nlohmann::json;
using ttiom::test::TempDir;
using ttiom::test::engine::apply_diff;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::Forwarding;
using ttiom::test::engine::poll;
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

Ids concat(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Ids slice(const Ids& ids, std::int64_t begin, std::int64_t end) {
    return {ids.begin() + begin, ids.begin() + std::min<std::int64_t>(end, std::ssize(ids))};
}

// ByteCodec's decode of ids [begin, end), clamped to the ids.
std::string decode(const Ids& ids, std::int64_t begin, std::int64_t end) {
    static const ttiom::engine::ByteCodec codec;
    const auto d = codec.decoder();
    std::string out;
    for (std::int64_t k = std::max<std::int64_t>(0, begin); k < std::min<std::int64_t>(end, std::ssize(ids)); ++k) {
        out += d->push(ids[static_cast<std::size_t>(k)]);
    }
    return out + d->flush();
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

std::optional<std::size_t> index_of(const Lines& lines, std::string_view type, const std::string& id) {
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].at("type") == type && lines[i].contains("id") && lines[i].at("id") == id) {
            return i;
        }
    }
    return std::nullopt;
}

const std::vector<std::string> base{
    "fake.eos_after=-1", "fake.step_ms=0", "sessions=1", "prompt_cache.host.mib=64", "prompt_cache.min_tokens=64"};

std::vector<std::string> with(std::vector<std::string> extra) {
    std::vector<std::string> out = base;
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

constexpr std::string_view generated = "Done.";  // every turn's forced reply, then EOS

// One finished turn bound to an Entry: its head (prompt, the generated ids, EOS), H and P.
struct Turn {
    std::string id;
    Ids head;
    std::int64_t H = 0, P = 0;
    std::int64_t F() const { return std::ssize(head) - 1; }  // the KV rows: EOS is never fed
    Ids rendered() const { return slice(head, H, std::ssize(head)); }
};

// The FakeBackend, but once armed its next window (a decode step) is held until open(); then it runs, or throws the
// DeviceError of a failed step.
class Gate final : public Forwarding {
public:
    using Forwarding::Forwarding;
    using Forwarding::window;
    void arm(bool fail) {
        const std::lock_guard lock(mutex_);
        armed_ = true;
        fail_ = fail;
    }
    bool wait_held() {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return held_; });
    }
    void open() {
        {
            const std::lock_guard lock(mutex_);
            opened_ = true;
        }
        cv_.notify_all();
    }
    void window(std::span<const ttiom::engine::Part> parts) override {
        bool fail = false;
        {
            std::unique_lock lock(mutex_);
            if (armed_) {
                armed_ = false;
                held_ = true;
                cv_.notify_all();
                cv_.wait(lock, [this] { return opened_; });
                fail = fail_;
            }
        }
        if (fail) {
            throw ttiom::engine::DeviceError("the gate's failed step");
        }
        Forwarding::window(parts);
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool armed_ = false, fail_ = false, held_ = false, opened_ = false;
};

// A harness serving requests one at a time: each is sent after the previous final.
struct Live {
    std::unique_ptr<EngineHarness> h;
    std::unique_ptr<Gate> gate;  // the backend, when the case holds a step
    std::optional<int> exit;
    explicit Live(const std::vector<std::string>& sets, bool gated = false) :
        h(std::make_unique<EngineHarness>(sets)), gate(gated ? std::make_unique<Gate>(*h) : nullptr) {
        h->start(gate.get());
        REQUIRE(h->err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
    }
    ~Live() {
        if (!exit) {
            CHECK(finish() == 0);
        }
    }
    // Ends the input and waits for run(): its exit code.
    int finish() {
        h->close();
        exit = h->join();
        return *exit;
    }
    Live(const Live&) = delete;
    Live& operator=(const Live&) = delete;

    // The id's next final: a check reuses its turn's id (docs/ENGINE-JSONL.md § Ids), so the `seen`-th one.
    json wait_final(const std::string& id) {
        const std::size_t n = ++seen[id];
        REQUIRE(h->out().wait_for([&](const Lines& out) { return of(out, "final", id).size() >= n; }));
        const Lines f = of(h->out().lines(), "final", id);
        REQUIRE(f.size() == n);
        return f[n - 1];
    }
    json run(const json& request) {
        h->send(request);
        return wait_final(request.at("id"));
    }
    std::map<std::string, std::size_t> seen;  // finals waited for, by id
    // A generate of parts [history, trailer] bound to `entry`, history_end 1, forced to `generated` then EOS.
    // Without `history_end`, H is P.
    static json turn_line(
        const std::string& id,
        const std::string& entry,
        const std::string& history,
        const std::string& trailer,
        bool history_end = true) {
        json line{
            {"type", "generate"},
            {"id", id},
            {"parts", {history, trailer}},
            {"max_tokens", 64},
            {"temperature", 0},
            {"grammar", "root ::= \"" + std::string(generated) + "\""},
            {"cache",
             {{"entry", entry},
              {"segments", {{{"end", 1}, {"message", 0}, {"kind", "user"}}, {{"end", 2}, {"kind", "trailer"}}}}}}};
        if (history_end) {
            line["cache"]["history_end"] = 1;
        }
        return line;
    }
    Turn turn(
        const std::string& id,
        const std::string& entry,
        const std::string& history,
        const std::string& trailer,
        bool history_end = true) {
        const json f = run(turn_line(id, entry, history, trailer, history_end));
        REQUIRE(f.at("finish_reason") == "stop");
        Turn t{.id = id, .head = ids_of(history + trailer), .H = std::ssize(history)};
        t.P = std::ssize(t.head);
        if (!history_end) {
            t.H = t.P;
        }
        for (const json& e : of(h->out().lines(), "token", id)) {
            t.head.push_back(e.at("token").get<std::int32_t>());
        }
        REQUIRE(decode(t.head, t.P, t.P + std::ssize(generated)) == generated);
        REQUIRE(std::ssize(t.head) == t.P + std::ssize(generated) + 1);
        return t;
    }
    // An unrelated anonymous generate: it takes Session 0 at sessions 1.
    void other(const std::string& id, std::size_t salt = 9) {
        run(
            {{"type", "generate"},
             {"id", id},
             {"tokens", ids_of(letters(100, salt))},
             {"max_tokens", 2},
             {"temperature", 0}});
    }
    static json check_line(const std::string& id, const std::string& entry, const json& prompt) {
        json j{{"type", "cache.check_render"}, {"id", id}, {"entry", entry}};
        j.update(prompt);
        return j;
    }
    json check(const std::string& id, const std::string& entry, const json& prompt) {
        return run(check_line(id, entry, prompt));
    }
    // The check's result, which must be done.
    json result(const std::string& id, const std::string& entry, const json& prompt) {
        const json f = check(id, entry, prompt);
        CAPTURE(f.dump());
        REQUIRE(f.at("finish_reason") == "done");
        CHECK(f.at("prompt_tokens") == 0);
        return f.at("result");
    }
    json get(const std::string& entry) {
        const json f = run({{"type", "cache.get"}, {"id", "get-" + std::to_string(gets++)}, {"entry", entry}});
        REQUIRE(f.at("finish_reason") == "done");
        return f.at("result");
    }
    json points(const std::string& entry) { return get(entry).at("points"); }
    std::uint64_t kv_reads() const { return h->fake().record().kv_reads; }
    int gets = 0;
};

json tokens(const Ids& ids) { return {{"tokens", ids}}; }

// The render with id k (from H) replaced by another one.
Ids changed_at(Ids render, std::int64_t k) {
    render.at(static_cast<std::size_t>(k)) = ids_of("#").front();
    return render;
}

bool has_point(const json& points, std::int64_t position, std::string_view kind) {
    return std::any_of(points.begin(), points.end(), [&](const json& p) {
        return p.at("position") == position && p.at("kind") == kind;
    });
}

bool has_any_point(const json& points, std::int64_t position) {
    return std::any_of(points.begin(), points.end(), [&](const json& p) { return p.at("position") == position; });
}

// Holds the Step Thread inside a decode step of an anonymous generate g (the gate armed to fail or not), then has
// the reader queue the check k behind it: a cancel sentinel's warning shows the reader has read every line before it.
void hold_with_check(Live& live, bool fail, const Turn& a) {
    live.gate->arm(fail);
    live.h->send(
        {{"type", "generate"},
         {"id", "g"},
         {"tokens", ids_of(letters(100, 9))},
         {"max_tokens", 8},
         {"temperature", 0}});
    REQUIRE(live.gate->wait_held());
    live.h->send(Live::check_line("k", "e", tokens(changed_at(a.rendered(), 10))));
    live.h->send(json{{"type", "cancel"}, {"id", "sentinel"}});
    REQUIRE(live.h->err().wait_for([](const Lines& l) {
        return std::any_of(l.begin(), l.end(), [](const json& e) {
            return e.at("type") == "warning" && e.at("code") == "unknown_cancel";
        });
    }));
    CHECK(of(live.h->out().lines(), "final", "k").empty());  // queued for the held Step Thread
}

// The excerpts of a mismatch at D against the head and the render (both from the test's own ids).
void check_excerpts(const json& r, const Turn& t, const Ids& render, std::int64_t D) {
    CHECK(r.at("result") == "mismatch");
    CHECK(r.at("start") == t.H);
    CHECK(r.at("offset") == D - t.H);
    CHECK(r.at("old").at("tokens") == std::ssize(t.head) - t.H);
    CHECK(r.at("new").at("tokens") == std::ssize(render));
    CHECK(r.at("before") == decode(t.head, D - 100, D));
    CHECK(r.at("old").at("after") == decode(t.head, D, D + 200));
    CHECK(r.at("new").at("after") == decode(render, D - t.H, D - t.H + 200));
}

const std::string trailer = "Hi \xc3\xa9\xe2\x82\xac there, go on.";  // "Hi é€ there, go on.": 5 bytes in 2 code points

}  // namespace

TEST_SUITE("render_check") {
    // ---- Compare ----

    TEST_CASE("Compare: the exact render matches; every mismatch field is null and nothing is read or saved") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        const json points = live.points("e");
        const std::uint64_t reads = live.kv_reads();
        const json r = live.result("a", "e", tokens(a.rendered()));
        const json want{
            {"entry", "e"},
            {"result", "match"},
            {"start", a.H},
            {"offset", nullptr},
            {"before", nullptr},
            {"old", {{"tokens", std::ssize(a.head) - a.H}, {"after", nullptr}}},
            {"new",
             {{"tokens", std::ssize(a.head) - a.H}, {"after", nullptr}, {"part", nullptr}, {"char_offset", nullptr}}},
            {"point", nullptr},
            {"point_status", nullptr}};
        CHECK(r == want);
        CHECK(live.kv_reads() == reads);
        CHECK(live.points("e") == points);
    }

    TEST_CASE("Compare: a mismatch at a chosen token; before and after at D < 100 and at D >= 100, capped at 200") {
        Live live(base);
        SUBCASE("D < 100") {
            const Turn a = live.turn("a", "e", letters(60), trailer);  // P 82, over min_tokens
            const Ids render = changed_at(a.rendered(), 7);
            check_excerpts(live.result("a", "e", tokens(render)), a, render, a.H + 7);
        }
        SUBCASE("D >= 100, both afters over 200 ids") {
            const Turn a = live.turn("a", "e", letters(300), letters(400, 3));
            const Ids render = concat(changed_at(a.rendered(), 150), ids_of(letters(100, 5)));
            const json r = live.result("a", "e", tokens(render));
            check_excerpts(r, a, render, a.H + 150);
            CHECK(r.at("before").get<std::string>().size() == 100);
            CHECK(r.at("old").at("after").get<std::string>().size() == 200);
            CHECK(r.at("new").at("after").get<std::string>().size() == 200);
        }
        SUBCASE("the render ends early: D at its end") {
            const Turn a = live.turn("a", "e", letters(120), trailer);
            const Ids render = slice(a.rendered(), 0, 10);
            const json r = live.result("a", "e", tokens(render));
            check_excerpts(r, a, render, a.H + 10);
            CHECK(r.at("new").at("after") == "");
        }
    }

    TEST_CASE("Compare: new.part and new.char_offset in code points, across parts and past the render's end") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        const auto part_of = [&](const json& parts) {
            const json r = live.result("a", "e", {{"parts", parts}});
            return std::pair(r.at("new").at("part"), r.at("new").at("char_offset"));
        };
        // "Hi é€ " is 9 bytes, 6 code points; then 't' becomes 'T'.
        std::string t2 = trailer;
        t2[9] = 'T';
        CHECK(part_of({t2, std::string(generated)}) == std::pair(json(0), json(6)));
        CHECK(part_of({trailer, "Dxne."}) == std::pair(json(1), json(1)));
        CHECK(part_of({trailer, "", "Do", "ne!"}) == std::pair(json(3), json(2)));  // the empty part holds no token
        CHECK(live.result("a", "e", {{"text", t2 + std::string(generated)}}).at("new").at("part") == 0);  // one part
        CHECK(live.result("a", "e", {{"text", t2 + std::string(generated)}}).at("new").at("char_offset") == 6);
        // Without the EOS: D at the render's end, past every part.
        const json r = live.result("a", "e", {{"parts", {trailer, std::string(generated)}}});
        CHECK(r.at("offset") == std::ssize(trailer) + std::ssize(generated));
        CHECK(r.at("new").at("part") == 2);
        CHECK(r.at("new").at("char_offset") == 0);
    }

    TEST_CASE("Compare: a parts prompt whose tokens do not map to its items: new.part and new.char_offset are null") {
        // boundary_positions gives no boundaries for such a prompt (a tokenizer that normalizes): the starts are empty.
        const ttiom::engine::ByteCodec codec;
        const Ids head = ids_of("hello world"), render = ids_of("hello there");
        const auto f = ttiom::engine::detail::compare_render(head, 0, render, {});
        CHECK(f.D == 6);
        CHECK_FALSE(f.part);
        const json r = ttiom::engine::detail::render_answer("e", head, 0, render, f, "saved", 6, std::nullopt, codec);
        CHECK(r.at("offset") == 6);
        CHECK(r.at("new").at("after") == "there");
        CHECK(r.at("new").at("part") == nullptr);
        CHECK(r.at("new").at("char_offset") == nullptr);
    }

    // ---- Stale and errors ----

    TEST_CASE("Stale: an earlier turn's id, an unrelated id, and an Entry deleted after the reader's check") {
        SUBCASE("ids") {
            Live live(base);
            const Turn a = live.turn("a", "e", letters(120), trailer);
            const json stale{{"entry", "e"}, {"result", "stale"}};
            CHECK(live.result("zz", "e", tokens(a.rendered())) == stale);
            const Turn a2 = live.turn("a2", "e", letters(120, 1), trailer);  // a second turn of e
            CHECK(live.result("a", "e", tokens(a.rendered())) == stale);
            CHECK(live.result("a2", "e", tokens(a2.rendered())).at("result") == "match");
            live.turn("b", "f", letters(120, 4), trailer);  // another Entry's turn: e's record stays
            CHECK(live.result("a2", "e", tokens(a2.rendered())).at("result") == "match");
        }
        SUBCASE("deleted while the Step Thread is inside a step") {
            Live live(with({"fake.step_ms=200"}));
            const Turn a = live.turn("a", "e", letters(120), trailer);
            const std::uint64_t s0 = live.h->fake().record().steps;
            live.h->send(Live::turn_line("g", "f", letters(120, 4), trailer));
            REQUIRE(poll([&] { return live.h->fake().record().steps > s0; }));
            live.h->send(Live::check_line("k", "e", tokens(a.rendered())));
            const json d = live.run({{"type", "cache.delete"}, {"id", "d"}, {"entry", "e"}});
            CHECK(d.at("finish_reason") == "done");
            CHECK(of(live.h->out().lines(), "final", "k").empty());  // answered at the next boundary
            const json k = live.wait_final("k");
            CHECK(k.at("finish_reason") == "done");
            CHECK(k.at("result") == json{{"entry", "e"}, {"result", "stale"}});
            live.wait_final("g");
        }
    }

    TEST_CASE("Errors: unknown_entry with no stderr error; bad parts a bad_request with its stderr error") {
        Live live(base);
        live.turn("a", "e", letters(120), trailer);
        const json u = live.check("a", "x", tokens(ids_of("ab")));
        CHECK(u.at("finish_reason") == "error");
        CHECK(u.at("error") == json{{"code", "unknown_entry"}, {"message", "entry: no Cache Entry"}});
        CHECK_FALSE(u.contains("result"));
        CHECK(of(live.h->err().lines(), "error").empty());
        const json b = live.check("b", "e", {{"parts", {"ok", {{"special", "<nope>"}}}}});
        CHECK(b.at("finish_reason") == "error");
        CHECK(b.at("error").at("code") == "bad_request");
        CHECK(b.at("prompt_tokens") == 0);
        const Lines errors = of(live.h->err().lines(), "error", "b");
        REQUIRE(errors.size() == 1);
        CHECK(errors[0].at("code") == "bad_request");
        CHECK(errors[0].at("message") == b.at("error").at("message"));
    }

    TEST_CASE("Idle: a check sent to an idle Step Thread is answered with no further line; EOF right after one too") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        live.h->send(Live::check_line("a", "e", tokens(changed_at(a.rendered(), 10))));
        CHECK(live.wait_final("a").at("result").at("point_status") == "saved");
        live.h->send(Live::check_line("a", "e", tokens(a.rendered())));
        live.h->close();
        CHECK(live.wait_final("a").at("result").at("result") == "match");
    }

    // ---- Stop and failure: one final for every check ----

    TEST_CASE("Stop: request_stop() with a check queued behind a held step: the check's one final is cancel") {
        Live live(base, true);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        hold_with_check(live, false, a);
        live.h->engine().request_stop();
        live.gate->open();
        CHECK(live.finish() == 0);
        const Lines k = of(live.h->out().lines(), "final", "k");
        REQUIRE(k.size() == 1);
        CHECK(k[0].at("finish_reason") == "cancel");
        CHECK_FALSE(k[0].contains("result"));
        CHECK(of(live.h->out().lines(), "final", "g").size() == 1);
    }

    TEST_CASE("Failure: a failed step with a check queued behind it: the check's one final is the exit's error") {
        Live live(base, true);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        hold_with_check(live, true, a);
        live.gate->open();
        CHECK(live.finish() == 4);
        const Lines k = of(live.h->out().lines(), "final", "k");
        REQUIRE(k.size() == 1);
        CHECK(k[0].at("finish_reason") == "error");
        CHECK(k[0].at("error").at("code") == "backend_error");
        CHECK(k[0].at("prompt_tokens") == 0);
        CHECK_FALSE(k[0].contains("result"));
        const Lines g = of(live.h->out().lines(), "final", "g");
        REQUIRE(g.size() == 1);
        CHECK(g[0].at("error").at("code") == "backend_error");
        const Lines fatal = of(live.h->err().lines(), "fatal");
        REQUIRE(fatal.size() == 1);
        CHECK(fatal[0].at("code") == "backend_error");
    }

    // ---- Point at D ----

    TEST_CASE("Point: an even D is saved at D, an odd one at D - 1; a generate of the head's first D ids gets it") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);  // H 120
        SUBCASE("even") {
            const std::uint64_t reads = live.kv_reads();
            const json r = live.result("a", "e", tokens(changed_at(a.rendered(), 10)));
            CHECK(r.at("point_status") == "saved");
            CHECK(r.at("point") == a.H + 10);
            CHECK(live.kv_reads() > reads);
            CHECK(has_point(live.points("e"), a.H + 10, "render"));
            // Session 0 reused first, so only the host Tier's render point can serve the next prompt.
            live.other("x");
            const json g = live.run(
                {{"type", "generate"},
                 {"id", "g"},
                 {"tokens", concat(slice(a.head, 0, a.H + 10), ids_of(letters(30, 2)))},
                 {"max_tokens", 1},
                 {"temperature", 0}});
            CHECK(g.at("cached_tokens") == a.H + 10);
        }
        SUBCASE("odd") {
            const json r = live.result("a", "e", tokens(changed_at(a.rendered(), 11)));
            CHECK(r.at("offset") == 11);
            CHECK(r.at("point_status") == "saved");
            CHECK(r.at("point") == a.H + 10);
            CHECK(has_point(live.points("e"), a.H + 10, "render"));
            live.other("x");
            const json g = live.run(
                {{"type", "generate"},
                 {"id", "g"},
                 {"tokens", concat(slice(a.head, 0, a.H + 11), ids_of(letters(30, 2)))},
                 {"max_tokens", 1},
                 {"temperature", 0}});
            CHECK(g.at("cached_tokens") == a.H + 10);
        }
    }

    TEST_CASE("Point: exists at D = H, at D = F, at D - 1 = H, and where the point is already there") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        const json points = live.points("e");
        const std::uint64_t reads = live.kv_reads();
        const auto check = [&](const Ids& render, std::int64_t point) {
            const json r = live.result("a", "e", tokens(render));
            CHECK(r.at("result") == "mismatch");
            CHECK(r.at("point_status") == "exists");
            CHECK(r.at("point") == point);
        };
        check(changed_at(a.rendered(), 0), a.H);
        check(changed_at(a.rendered(), 1), a.H);  // odd: D - 1 = H
        check(changed_at(a.rendered(), a.F() - a.H), a.F());
        check(concat(a.rendered(), ids_of("more")), a.F());  // D past F
        CHECK(live.kv_reads() == reads);
        CHECK(live.points("e") == points);
        live.result("a", "e", tokens(changed_at(a.rendered(), 20)));
        check(changed_at(a.rendered(), 21), a.H + 20);
    }

    TEST_CASE("Point: an odd H (the prompt_end point) and an odd F: a check at D = H or D = F gives exists there") {
        // letters(121) gives H 121 (F 148), letters(120) gives F 147 (H 120): each of H and F once at an odd position.
        for (const std::size_t n : {std::size_t{121}, std::size_t{120}}) {
            CAPTURE(n);
            Live live(base);
            const Turn a = live.turn("a", "e", letters(n), trailer);
            REQUIRE(has_any_point(live.points("e"), a.H));
            const json points = live.points("e");
            const std::uint64_t reads = live.kv_reads();
            for (const std::int64_t D : {a.H, a.F()}) {
                CAPTURE(D);
                const json r = live.result("a", "e", tokens(changed_at(a.rendered(), D - a.H)));
                CHECK(r.at("point_status") == "exists");
                CHECK(r.at("point") == D);
            }
            CHECK(live.kv_reads() == reads);
            CHECK(live.points("e") == points);
        }
    }

    TEST_CASE("Point: with no history_end H is P, where the Entry holds no point: a check at D = H saves one there") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer, false);  // P 142
        REQUIRE_FALSE(has_any_point(live.points("e"), a.H));
        const json r = live.result("a", "e", tokens(changed_at(a.rendered(), 0)));
        CHECK(r.at("start") == a.P);
        CHECK(r.at("offset") == 0);
        CHECK(r.at("point_status") == "saved");
        CHECK(r.at("point") == a.H);
        CHECK(has_point(live.points("e"), a.H, "render"));
    }

    TEST_CASE(
        "Point: dropped when the host Tier has no room: no point, the save warning, the Entry's points unchanged") {
        // A running generate on Session 1 holds its mark points uncommitted, so no eviction makes room in 1 MiB; each
        // of them is smaller than the render point (fewer rows past its Block).
        Live live(with({"sessions=2", "prompt_cache.host.mib=1", "fake.step_ms=2"}));
        const Turn a = live.turn("a", "e", letters(120), trailer);
        json marks = json::array();
        for (int b = 64; b < 124; b += 2) {
            marks.push_back(b);
        }
        live.h->send(
            {{"type", "generate"},
             {"id", "g"},
             {"tokens", ids_of(letters(200, 3))},
             {"max_tokens", 1000},
             {"temperature", 0},
             {"cache", {{"marks", marks}}}});
        REQUIRE(live.h->out().wait_for([](const Lines& l) { return !of(l, "token", "g").empty(); }));
        const json points = live.points("e");
        const std::int64_t D = a.F() - 2;  // in the reach of a Session with several KV sets (~33 after decode)
        const json r = live.result("a", "e", tokens(changed_at(a.rendered(), D - a.H)));
        CHECK(r.at("result") == "mismatch");
        CHECK(r.at("point_status") == "dropped");
        CHECK(r.at("point") == nullptr);
        CHECK(live.points("e") == points);
        const Lines warnings = of(live.h->err().lines(), "warning");
        CHECK(std::any_of(warnings.begin(), warnings.end(), [&](const json& w) {
            return w.at("code") == "prompt_cache_save_failed" &&
                   w.at("message").get<std::string>().find("the render point at " + std::to_string(D - D % 2)) !=
                       std::string::npos;
        }));
        live.h->send(json{{"type", "cancel"}, {"id", "g"}});
        CHECK(live.wait_final("g").at("finish_reason") == "cancel");
    }

    TEST_CASE("Point: out_of_reach below point_reach and session_reused after another Request read or save nothing") {
        SUBCASE("out_of_reach") {
            Live live(base);
            const Turn a = live.turn("a", "e", letters(100), letters(2300, 1));  // P - H over the ring's 2,048
            const json points = live.points("e");
            const std::uint64_t reads = live.kv_reads();
            const json r = live.result("a", "e", tokens(changed_at(a.rendered(), 2)));
            CHECK(r.at("point_status") == "out_of_reach");
            CHECK(r.at("point") == nullptr);
            CHECK(live.kv_reads() == reads);
            CHECK(live.points("e") == points);
            // In reach near the end of the same turn.
            CHECK(live.result("a", "e", tokens(changed_at(a.rendered(), 2200))).at("point_status") == "saved");
        }
        SUBCASE("session_reused") {
            Live live(base);
            const Turn a = live.turn("a", "e", letters(120), trailer);
            live.other("x");
            const json points = live.points("e");
            const std::uint64_t reads = live.kv_reads();
            const json r = live.result("a", "e", tokens(changed_at(a.rendered(), 10)));
            CHECK(r.at("point_status") == "session_reused");
            CHECK(r.at("point") == nullptr);
            CHECK(live.kv_reads() == reads);
            CHECK(live.points("e") == points);
        }
    }

    // ---- Order ----

    TEST_CASE("Order: a check and a generate for the same Session on one write: the check runs first") {
        Live live(base);
        const Turn a = live.turn("a", "e", letters(120), trailer);
        const json b{
            {"type", "generate"},
            {"id", "b"},
            {"tokens", ids_of(letters(100, 9))},
            {"max_tokens", 2},
            {"temperature", 0}};
        live.h->send(Live::check_line("a", "e", tokens(changed_at(a.rendered(), 10))).dump() + "\n" + b.dump() + "\n");
        const json k = live.wait_final("a");
        live.wait_final("b");
        CHECK(k.at("result").at("point_status") == "saved");
        const Lines out = live.h->out().lines();
        std::optional<std::size_t> check_at;
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (out[i].at("type") == "final" && out[i].at("id") == "a" && out[i].contains("result")) {
                check_at = i;
            }
        }
        const std::optional<std::size_t> progress = index_of(out, "progress", "b");
        REQUIRE(check_at);
        REQUIRE(progress);
        CHECK(*check_at < *progress);
    }

    // ---- Dumps ----

    TEST_CASE("Dumps: a mismatch writes <time>-<entry>-render.{old,new,diff}.txt; the diff applies; the marks") {
        const TempDir tmp;
        const std::string dir = tmp.path("d");
        Live live(with({"prompt_cache.log.dir=" + dir}));
        const Turn a = live.turn("a", "e", letters(120), trailer);
        CHECK_FALSE(live.result("a", "e", tokens(a.rendered())).contains("dumps"));  // a match writes none
        const Ids render = changed_at(a.rendered(), 10);
        const json r = live.result("a", "e", tokens(render));
        REQUIRE(r.contains("dumps"));
        std::vector<std::string> paths;
        for (const char* key : {"old", "new", "diff"}) {
            const std::string path = r.at("dumps").at(key);
            CAPTURE(path);
            CHECK(path.rfind(dir + "/", 0) == 0);
            CHECK(std::regex_match(
                path.substr(dir.size() + 1),
                std::regex(R"(\d{8}T\d{6}\.\d{3}Z-e-render\.)" + std::string(key) + R"(\.txt)")));
            paths.push_back(path);
        }
        REQUIRE(poll([&] { return !read_file(paths[2]).empty(); }));
        const std::string old_text = read_file(paths[0]), new_text = read_file(paths[1]);
        const std::string P = std::to_string(a.P), H = std::to_string(a.H);
        CHECK(old_text.find("⟦user m=0 @0⟧") != std::string::npos);
        CHECK(old_text.find("⟦trailer @" + H + "⟧") != std::string::npos);
        CHECK(old_text.find("⟦generated @" + P + "⟧") != std::string::npos);
        CHECK(new_text.find("⟦user m=0 @0⟧") != std::string::npos);
        CHECK(new_text.find("⟦render @" + H + "⟧") != std::string::npos);
        CHECK(new_text.find("⟦trailer") == std::string::npos);
        const std::optional<std::string> applied = apply_diff(old_text, read_file(paths[2]));
        REQUIRE(applied);
        CHECK(*applied == new_text);
        CHECK(of(live.h->err().lines(), "warning").empty());
    }
}
