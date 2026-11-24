// SPDX-License-Identifier: Apache-2.0

// Constrained output end to end on build/ttiom --fake-backend (003-SERVER/CONSTRAINED-DECODING/FAKE-RUNS): each case
// sends its Requests one after another through ttiom-server at temperature 1 and checks every output against its
// Output Constraint: the finish, the server's warnings, the engine's tokens against a Matcher of the sent grammar,
// the JSON content against the schema (json_schema_check, the test's own validator) and the tool arguments.
//
// The fake model's logits are a hash of (salt, position, previous token): bytes in −8..8, `fake.markup_logit` on
// `<`, `/`, `"` and ｜DSML｜, `fake.special_logit` on the other specials (here only </think> is ever allowed), EOS +30
// from `fake.eos_after` tokens on, allowed only where the grammar accepts.
//
// The keys' defaults (struct Keys) and why; a case's other values, with their reasons and its largest
// completion_tokens (over seeds 1–20; for J4, over 120 engine-drawn seeds; for T8, the tail over 5,000 seeds of its
// grammar and keys), sit at the case:
// - markup 10: in JSON, `"` ends strings and keys, so strings stay short and the object closes; in DSML, `<`, `/`
//   and ｜DSML｜ open the calls block and its invoke and parameter loops, and close them.
// - special -30 in chat mode (no special is ever allowed); 5 in thinking mode: </think> comes, ending the reasoning,
//   but never as its first token, so reasoning is non-empty in every seed.
// - eos_after 1: EOS as soon as the grammar first accepts (the JSON object or a forced calls block closes).
// - salt 0.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../grammar/vocab.hpp"
#include "e2e_helpers.hpp"
#include "json_schema_check.hpp"
#include "run_fixture.hpp"
#include "ttiom/grammar/grammar.hpp"

using nlohmann::json;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::schema_violation;
using ttiom::test::server::wait_healthy;
namespace tg = ttiom::grammar;

namespace {

const std::string model_id = "deepseek-v4.1-flash";
constexpr int eos_id = ttiom::test::grammar::byte_eos;
constexpr int dsml_id = 265;

// The seeds 1..20 of the CC rows, and the number of R Requests. The keys are tuned so the rows' "at least one seed"
// conditions hold over all 20 (fewer seeds fail some: T1 has no >= 2-invoke block within seeds 1-5).
constexpr int n_seeds = 20;

// ---- Schema S and the tools A, B, C ----

const json schema_s = json::parse(R"({
  "$defs": {
    "item": {"type": "object",
             "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}},
             "required": ["sku"], "additionalProperties": false}
  },
  "type": "object",
  "properties": {
    "status": {"type": "string", "enum": ["open", "closed"]},
    "owner": {"type": "object",
              "properties": {"name": {"type": "string"},
                             "level": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
              "required": ["name"]},
    "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
    "score": {"type": ["number", "null"]}
  },
  "required": ["status", "items"],
  "additionalProperties": false
})");

// name → parameters. A: strings only (string="true"); B: integer, number, boolean, enum, array of strings
// (string="false"); C: a nested object through $ref.
const std::vector<std::pair<std::string, json>> tools_abc = {
    {"find_text",
     json::parse(R"({"type": "object", "properties": {"query": {"type": "string"}, "lang": {"type": "string"}}})")},
    {"set_level", json::parse(R"({"type": "object", "properties": {
        "count": {"type": "integer"}, "ratio": {"type": "number"}, "on": {"type": "boolean"},
        "mode": {"type": "string", "enum": ["fast", "slow"]},
        "tags": {"type": "array", "items": {"type": "string"}}}})")},
    {"make_plan", json::parse(R"({"type": "object",
        "$defs": {"step": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
                           "additionalProperties": false}},
        "properties": {"step": {"$ref": "#/$defs/step"}}})")},
};
const std::string tool_a = "find_text", tool_b = "set_level", tool_c = "make_plan";

json cc_tools() {
    json t = json::array();
    for (const auto& [name, params] : tools_abc) {
        t.push_back({{"type", "function"}, {"function", {{"name", name}, {"parameters", params}}}});
    }
    return t;
}
json r_tools() {
    json t = json::array();
    for (const auto& [name, params] : tools_abc) {
        t.push_back({{"type", "function"}, {"name", name}, {"parameters", params}});
    }
    return t;
}
const json* tool_params(const std::string& name) {
    for (const auto& [n, p] : tools_abc) {
        if (n == name) {
            return &p;
        }
    }
    return nullptr;
}

// ---- Requests ----

struct Req {
    std::string path;
    json body;
    int max_tokens = 0;
};

// A Chat Completions Request at temperature 1 with seed `seed`; thinking enabled or disabled.
Req cc(int seed, bool thinking, int max_tokens, const json& extra) {
    json b{
        {"model", model_id},
        {"messages", {{{"role", "user"}, {"content", "Answer."}}}},
        {"temperature", 1},
        {"seed", seed},
        {"max_tokens", max_tokens},
        {"thinking", {{"type", thinking ? "enabled" : "disabled"}}}};
    b.merge_patch(extra);
    return {"/v1/chat/completions", b, max_tokens};
}
// A Responses Request in chat mode; no seed (Responses has none: the engine draws it).
Req r(int max_tokens, const json& extra) {
    json b{
        {"model", model_id},
        {"input", "Answer."},
        {"temperature", 1},
        {"max_output_tokens", max_tokens},
        {"reasoning", {{"effort", "none"}}}};
    b.merge_patch(extra);
    return {"/v1/responses", b, max_tokens};
}
const json json_schema_cc = {
    {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "s"}, {"schema", schema_s}}}}}};

// ---- One output, as the client and the engine saw it ----

struct Call {
    std::string name;
    std::string arguments;
};

struct Out {
    bool r = false;  // Responses
    int max_tokens = 0;
    int status = 0;
    json body;  // the response
    std::string finish;
    std::string content;
    std::optional<std::string> reasoning;
    std::vector<Call> calls;
    std::int64_t completion_tokens = -1;
    json generate;                   // the sent generate line
    std::vector<int> ids;            // its token lines
    json final;                      // its final line
    std::set<std::string> warnings;  // the codes carrying the response id
};

void read_response(Out& o) {
    if (o.status != 200) {
        return;
    }
    if (!o.r) {
        const json& c = o.body["choices"][0];
        o.finish = c.value("finish_reason", "");
        const json& m = c["message"];
        o.content = m["content"].is_string() ? m["content"].get<std::string>() : "";
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            o.reasoning = m["reasoning_content"].get<std::string>();
        }
        for (const json& t : m.value("tool_calls", json::array())) {
            o.calls.push_back({t["function"]["name"], t["function"]["arguments"]});
        }
        o.completion_tokens = o.body["usage"]["completion_tokens"];
        return;
    }
    o.finish = o.body.value("status", "");
    for (const json& item : o.body["output"]) {
        if (item["type"] == "message") {
            for (const json& p : item["content"]) {
                if (p["type"] == "output_text") {
                    o.content += p["text"].get<std::string>();
                }
            }
        } else if (item["type"] == "function_call") {
            o.calls.push_back({item["name"], item["arguments"]});
        } else if (item["type"] == "reasoning") {
            o.reasoning = std::string();
            for (const json& p : item["content"]) {
                *o.reasoning += p.value("text", "");
            }
        }
    }
    o.completion_tokens = o.body["usage"]["output_tokens"];
}

// The case's keys as engine.set entries, one fixed set for all its seeds; the defaults are the shared values (header).
struct Keys {
    double markup = 10;
    double special = -30;
    int eos_after = 1;
    int salt = 0;
    std::vector<std::string> sets() const {
        return {
            "fake.markup_logit=" + json(markup).dump(),
            "fake.special_logit=" + json(special).dump(),
            "fake.eos_after=" + std::to_string(eos_after),
            "fake.salt=" + std::to_string(salt)};
    }
};

// Sends the Requests one after another to one ttiom-server on build/ttiom --fake-backend, then pairs each with its
// generate, token and final lines (the i-th generate is the i-th Request's: they are sequential) and its warnings.
std::vector<Out> run(const Keys& keys, const std::vector<Req>& reqs) {
    InProcess s(
        {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.traffic=all"}, keys.sets(), false);
    wait_healthy(s.port());
    std::vector<Out> outs;
    for (const Req& q : reqs) {
        Out o;
        o.r = q.path == "/v1/responses";
        o.max_tokens = q.max_tokens;
        const auto resp = roundtrip(s.port(), request("POST", q.path, q.body.dump()), std::chrono::seconds(60));
        o.status = resp.status;
        o.body = json::parse(resp.body, nullptr, false);
        read_response(o);
        outs.push_back(std::move(o));
    }
    // The log once (InProcess::logs parses the whole buffer at each call).
    std::vector<json> generates;
    std::map<std::string, std::vector<int>> tokens;
    std::map<std::string, json> finals;
    std::multimap<std::string, std::string> warnings;  // response id → code
    int fallbacks = 0;
    std::istringstream in(s.log_text());
    for (std::string line; std::getline(in, line);) {
        const json j = json::parse(line);
        if (j["type"] == "warning") {
            if (j["code"] == "grammar_fallback") {
                ++fallbacks;
            }
            if (j.contains("id") && j["id"].is_string()) {
                warnings.emplace(j["id"], j["code"]);
            }
            continue;
        }
        if (j["type"] != "engine_traffic") {
            continue;
        }
        const json q = json::parse(j["line"].get<std::string>(), nullptr, false);
        if (!q.is_object()) {
            continue;
        }
        const std::string t = q.value("type", "");
        if (j["dir"] == "in" && t == "generate") {
            generates.push_back(q);
        } else if (j["dir"] == "out" && t == "token") {
            tokens[q["id"]].push_back(q["token"]);
        } else if (j["dir"] == "out" && t == "final") {
            finals[q["id"]] = q;
        }
    }
    CHECK(fallbacks == 0);
    REQUIRE(generates.size() == outs.size());
    for (std::size_t i = 0; i < outs.size(); ++i) {
        Out& o = outs[i];
        o.generate = generates[i];
        const std::string id = o.generate["id"];
        o.ids = tokens[id];
        o.final = finals[id];
        const std::string rid = o.body.is_object() ? o.body.value("id", "") : "";
        for (auto [a, b] = warnings.equal_range(rid); a != b; ++a) {
            o.warnings.insert(a->second);
        }
    }
    return outs;
}

// ---- The per-output checks ----

const tg::Vocabulary& vocabulary() {
    static const tg::Vocabulary v(ttiom::test::grammar::byte_tokens(), eos_id);
    return v;
}

// The first id the grammar refuses (every id before a final EOS accepted, accepting() at EOS, EOS last), or nullopt.
std::optional<std::size_t> grammar_match(const std::string& grammar, const std::vector<int>& ids) {
    static std::map<std::string, tg::Grammar> compiled;
    auto g = compiled.find(grammar);
    if (g == compiled.end()) {
        g = compiled.emplace(grammar, tg::compile(grammar, vocabulary())).first;
    }
    tg::Matcher m(g->second);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == eos_id) {
            return i + 1 == ids.size() && m.accepting() ? std::nullopt : std::optional(i);
        }
        if (!m.accept(ids[i])) {
            return i;
        }
    }
    return ids.size();
}

// Every tool call: a known name, its arguments a JSON object of that tool's properties, each value valid.
void check_calls(const Out& o) {
    for (const Call& c : o.calls) {
        CAPTURE(c.name);
        CAPTURE(c.arguments);
        const json* params = tool_params(c.name);
        REQUIRE(params);
        const json args = json::parse(c.arguments, nullptr, false);
        REQUIRE(args.is_object());
        for (const auto& [k, v] : args.items()) {
            CAPTURE(k);
            REQUIRE((*params)["properties"].contains(k));
            json prop = (*params)["properties"][k];
            if (params->contains("$defs") && prop.is_object()) {
                prop["$defs"] = (*params)["$defs"];  // the property's $ref points into its tool's root
            }
            const auto why = schema_violation(prop, v);
            CHECK_MESSAGE(!why, *why);  // NOLINT(bugprone-unchecked-optional-access): only read when set
        }
    }
}

const std::set<std::string> request_warnings = {
    "dsml_malformed", "tool_not_allowed", "extra_tool_call_dropped", "bad_json_parameter", "response_format_invalid"};

// The checks every output gets (spec § Per-output checks).
void check_output(const Out& o) {
    CAPTURE(o.body.dump());
    REQUIRE(o.status == 200);
    if (o.r) {
        CHECK(o.finish == "completed");
    } else {
        CHECK((o.finish == "stop" || o.finish == "tool_calls"));
    }
    for (const std::string& w : o.warnings) {
        CHECK_MESSAGE(!request_warnings.contains(w), w);
    }
    REQUIRE(o.generate.contains("grammar"));
    const auto bad = grammar_match(o.generate["grammar"], o.ids);
    CHECK_MESSAGE(!bad, "token " << bad.value_or(0) << " of " << o.ids.size() << " refused");
    CHECK(o.completion_tokens == o.final.value("completion_tokens", -1));
    CHECK(o.completion_tokens <= o.max_tokens / 2);
    check_calls(o);
}

std::int64_t largest(const std::vector<Out>& outs) {
    std::int64_t m = 0;
    for (const Out& o : outs) {
        m = std::max(m, o.completion_tokens);
    }
    return m;
}

void check_json_content(const Out& o, const json& schema) {
    CAPTURE(o.content);
    const json v = json::parse(o.content, nullptr, false);
    REQUIRE(!v.is_discarded());
    const auto why = schema_violation(schema, v);
    CHECK_MESSAGE(!why, *why);  // NOLINT(bugprone-unchecked-optional-access): only read when set
}

// Schema S's alternatives an output takes (the grammar's branches): each must come in some seed.
void count_alternatives(std::map<std::string, int>& n, const std::string& content) {
    const json v = json::parse(content, nullptr, false);
    if (!v.is_object()) {
        return;
    }
    ++n["status " + v.value("status", std::string())];
    if (v.contains("owner") && v["owner"].contains("level")) {
        ++n[v["owner"]["level"].is_string() ? "level string" : "level integer"];
    }
    if (v.contains("score")) {
        ++n[v["score"].is_null() ? "score null" : "score number"];
    }
    ++n[v["items"].empty() ? "items empty" : "items non-empty"];
    for (const json& it : v["items"]) {
        ++n[it.contains("qty") ? "qty present" : "qty absent"];
    }
}
const std::vector<std::string> alternatives = {
    "status open",
    "status closed",
    "level string",
    "level integer",
    "score number",
    "score null",
    "items empty",
    "items non-empty",
    "qty present",
    "qty absent"};
void check_alternatives(const std::map<std::string, int>& n) {
    std::ostringstream all;
    for (const auto& [a, c] : n) {
        all << a << " " << c << "; ";
    }
    MESSAGE(all.str());
    for (const std::string& a : alternatives) {
        CHECK_MESSAGE(n.contains(a), a);
    }
}

}  // namespace

TEST_SUITE("constrained_e2e") {
    TEST_CASE("J1: json_object content parses as an object") {
        // The shared keys. Largest completion_tokens 67 (of 1,024).
        const Keys k;
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 2048, {{"response_format", {{"type", "json_object"}}}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            check_output(o);
            check_json_content(o, json{{"type", "object"}});
        }
        // The matcher bites: a stream without its EOS, or with a first byte outside the grammar, is refused.
        std::vector<int> ids = outs[0].ids;
        ids.pop_back();
        CHECK(grammar_match(outs[0].generate["grammar"], ids) == ids.size());
        ids = outs[0].ids;
        ids[0] = 3 + 'x';
        CHECK(grammar_match(outs[0].generate["grammar"], ids) == 0);
        MESSAGE("J1 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("J2: json_schema S content validates against S") {
        // salt 26: every alternative of S comes in some seed, here and in J3 (with salt 0, `level` is never an
        // integer). Largest completion_tokens 165 (of 1,024).
        const Keys k{.salt = 26};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 2048, json_schema_cc));
        }
        std::map<std::string, int> alts;
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            count_alternatives(alts, o.content);
            check_output(o);
            check_json_content(o, schema_s);
        }
        check_alternatives(alts);
        MESSAGE("J2 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("J3: thinking, json_schema S: reasoning non-empty and unconstrained, content valid") {
        // special 5 (thinking mode). salt 26: as J2 (with salt 0, `score` is never null). eos_after counts the
        // reasoning too, so EOS is on once content starts. Largest completion_tokens 2,529 (of 8,192).
        const Keys k{.special = 5, .salt = 26};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, true, 16384, json_schema_cc));
        }
        std::map<std::string, int> alts;
        const auto outs = run(k, reqs);
        int not_json = 0;
        for (const Out& o : outs) {
            count_alternatives(alts, o.content);
            check_output(o);
            check_json_content(o, schema_s);
            REQUIRE(o.reasoning);
            CHECK(!o.reasoning->empty());                    // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            not_json += json::accept(*o.reasoning) ? 0 : 1;  // NOLINT(bugprone-unchecked-optional-access)
        }
        CHECK(not_json >= 1);
        check_alternatives(alts);
        MESSAGE("J3 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("J4: Responses text.format json_schema S validates against S") {
        // The shared keys. Largest completion_tokens 241 (of 4,096).
        const Keys k;
        std::vector<Req> reqs;
        reqs.reserve(n_seeds);
        for (int i = 0; i < n_seeds; ++i) {
            reqs.push_back(
                r(8192, {{"text", {{"format", {{"type", "json_schema"}, {"name", "s"}, {"schema", schema_s}}}}}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            check_output(o);
            check_json_content(o, schema_s);
        }
        MESSAGE("J4 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T1: tools A, B, C, auto: content, then at most one calls block") {
        // eos_after 20: EOS from token 20 on; it gives 10 seeds with no call, 10 with one, 4 with >= 2 invokes.
        // Largest completion_tokens 1,899 (of 4,096).
        const Keys k{.eos_after = 20};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 8192, {{"tools", cc_tools()}}));
        }
        const auto outs = run(k, reqs);
        int none = 0, some = 0, multi = 0;
        for (const Out& o : outs) {
            check_output(o);
            none += o.calls.empty() ? 1 : 0;
            some += o.calls.empty() ? 0 : 1;
            multi += o.calls.size() >= 2 ? 1 : 0;
        }
        CHECK(none >= 1);
        CHECK(some >= 1);
        CHECK(multi >= 1);
        MESSAGE(
            "T1 no call " << none << ", a call " << some << ", >= 2 invokes " << multi << "; largest completion_tokens "
                          << largest(outs));
    }

    TEST_CASE("T2: thinking, tools A, B, C, auto") {
        // special 5 (thinking mode). eos_after 1000: it counts reasoning tokens too, so content gets 1000 minus the
        // reasoning; with less, no seed reaches a calls block. Largest completion_tokens 4,793 (of 8,192).
        const Keys k{.special = 5, .eos_after = 1000};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, true, 16384, {{"tools", cc_tools()}}));
        }
        const auto outs = run(k, reqs);
        int none = 0, some = 0, multi = 0;
        for (const Out& o : outs) {
            check_output(o);
            REQUIRE(o.reasoning);
            CHECK(!o.reasoning->empty());  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            none += o.calls.empty() ? 1 : 0;
            some += o.calls.empty() ? 0 : 1;
            multi += o.calls.size() >= 2 ? 1 : 0;
        }
        CHECK(none >= 1);
        CHECK(some >= 1);
        CHECK(multi >= 1);
        MESSAGE(
            "T2 no call " << none << ", a call " << some << ", >= 2 invokes " << multi << "; largest completion_tokens "
                          << largest(outs));
    }

    TEST_CASE("T3: allowed_tools {A, C}, auto: only A or C") {
        // eos_after 40: later EOS than T1, so more seeds reach a calls block (17 of 20). Largest 1,647 (of 4,096).
        const Keys k{.eos_after = 40};
        const json choice = {
            {"type", "allowed_tools"},
            {"allowed_tools",
             {{"mode", "auto"},
              {"tools",
               {{{"type", "function"}, {"function", {{"name", tool_a}}}},
                {{"type", "function"}, {"function", {{"name", tool_c}}}}}}}}};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 8192, {{"tools", cc_tools()}, {"tool_choice", choice}}));
        }
        const auto outs = run(k, reqs);
        int some = 0;
        for (const Out& o : outs) {
            check_output(o);
            for (const Call& c : o.calls) {
                CHECK((c.name == tool_a || c.name == tool_c));
            }
            some += o.calls.empty() ? 0 : 1;
        }
        CHECK(some >= 1);
        MESSAGE("T3 a call " << some << "; largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T4: tool_choice none: no calls, no DSML token") {
        // eos_after 40: as T3, where most seeds call, so a DSML token would show if the grammar let one through.
        // Largest completion_tokens 43 (of 4,096).
        const Keys k{.eos_after = 40};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 8192, {{"tools", cc_tools()}, {"tool_choice", "none"}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            check_output(o);
            CHECK(o.calls.empty());
            CHECK(!o.body["choices"][0]["message"].contains("tool_calls"));
            CHECK(std::find(o.ids.begin(), o.ids.end(), dsml_id) == o.ids.end());
        }
        MESSAGE("T4 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T5: parallel_tool_calls false: at most one invoke") {
        // eos_after 40: as T3 (16 of 20 seeds call). Largest completion_tokens 996 (of 4,096).
        const Keys k{.eos_after = 40};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, false, 8192, {{"tools", cc_tools()}, {"parallel_tool_calls", false}}));
        }
        const auto outs = run(k, reqs);
        int some = 0;
        for (const Out& o : outs) {
            check_output(o);  // no extra_tool_call_dropped: the block held at most one invoke
            CHECK(o.calls.size() <= 1);
            some += o.calls.empty() ? 0 : 1;
        }
        CHECK(some >= 1);
        MESSAGE("T5 a call " << some << "; largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T6: thinking, required: a call in every seed") {
        // special 5 (thinking mode). max_tokens 32,768, since the longest output, 7,378 (mostly reasoning), is over
        // half of 16,384. Largest completion_tokens 7,378 (of 16,384).
        const Keys k{.special = 5};
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(cc(seed, true, 32768, {{"tools", cc_tools()}, {"tool_choice", "required"}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            check_output(o);
            REQUIRE(o.reasoning);
            CHECK(!o.reasoning->empty());  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(!o.calls.empty());
        }
        MESSAGE("T6 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T7: named tool B: the first call is B") {
        // The shared keys. Largest completion_tokens 1,324 (of 4,096).
        const Keys k;
        std::vector<Req> reqs;
        for (int seed = 1; seed <= n_seeds; ++seed) {
            reqs.push_back(
                cc(seed,
                   false,
                   8192,
                   {{"tools", cc_tools()}, {"tool_choice", {{"type", "function"}, {"function", {{"name", tool_b}}}}}}));
        }
        const auto outs = run(k, reqs);
        for (const Out& o : outs) {
            check_output(o);
            REQUIRE(!o.calls.empty());
            CHECK(o.calls[0].name == tool_b);
        }
        MESSAGE("T7 largest completion_tokens " << largest(outs));
    }

    TEST_CASE("T8: Responses, tools A, B, C, auto: T1's grammar") {
        // eos_after 100: late EOS, so a call comes in ~97 % of Requests (>= 95 %). max_output_tokens 32,768: the
        // engine-drawn seeds' lengths have an exponential tail (scale ~494 tokens past 1,000; over 5,000 seeds the
        // largest was 3,887, one run saw 4,258) that reaches half of 8,192 in ~0.5 % of runs, half of 32,768 in ~1e-13.
        const Keys k{.eos_after = 100};
        std::vector<Req> reqs{cc(1, false, 8192, {{"tools", cc_tools()}})};  // T1's Request, for its grammar
        for (int i = 0; i < n_seeds; ++i) {
            reqs.push_back(r(32768, {{"tools", r_tools()}}));
        }
        const auto outs = run(k, reqs);
        int some = 0;
        for (std::size_t i = 0; i < outs.size(); ++i) {
            const Out& o = outs[i];
            check_output(o);
            if (i > 0) {
                CHECK(o.generate["grammar"] == outs[0].generate["grammar"]);
                some += o.calls.empty() ? 0 : 1;
            }
        }
        CHECK(some >= 1);
        MESSAGE("T8 a call " << some << " of " << n_seeds << "; largest completion_tokens " << largest(outs));
    }
}
