// SPDX-License-Identifier: Apache-2.0

#include "script.hpp"

#include <algorithm>
#include <csignal>
#include <limits>
#include <stdexcept>
#include <utility>
#include <variant>

#include "ttiom/protocol/event.hpp"

namespace ttiom::fake {

namespace {

[[noreturn]] void bad(const std::string& path, const std::string& reason) {
    throw std::invalid_argument(path + ": " + reason);
}

// One JSON object's fields, each read once; unknown fields are an error.
class Fields {
public:
    Fields(const json& j, std::string path) : j_(j), path_(std::move(path)) {
        if (!j.is_object()) {
            bad(path_, "not an object");
        }
    }
    std::string at(const std::string& key) const { return path_.empty() ? key : path_ + "." + key; }
    const json* get(const std::string& key) {
        seen_.push_back(key);
        const auto it = j_.find(key);
        return it == j_.end() ? nullptr : &*it;
    }
    std::optional<std::int64_t> integer(
        const std::string& key, std::int64_t min, std::int64_t max = std::numeric_limits<std::int64_t>::max()) {
        const json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_number_integer() || v->get<std::int64_t>() < min || v->get<std::int64_t>() > max) {
            bad(at(key),
                max == std::numeric_limits<std::int64_t>::max()
                    ? "not an integer >= " + std::to_string(min)
                    : "not an integer in [" + std::to_string(min) + ", " + std::to_string(max) + "]");
        }
        return v->get<std::int64_t>();
    }
    std::optional<bool> boolean(const std::string& key) {
        const json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_boolean()) {
            bad(at(key), "not a boolean");
        }
        return v->get<bool>();
    }
    std::optional<std::string> string(const std::string& key) {
        const json* v = get(key);
        if (v == nullptr) {
            return std::nullopt;
        }
        if (!v->is_string()) {
            bad(at(key), "not a string");
        }
        return v->get<std::string>();
    }
    bool stdout_stream(const std::string& key, bool fallback) {
        const auto s = string(key);
        if (!s) {
            return fallback;
        }
        if (*s != "stdout" && *s != "stderr") {
            bad(at(key), "not stdout or stderr");
        }
        return *s == "stdout";
    }
    void done() const {
        for (const auto& item : j_.items()) {
            if (std::find(seen_.begin(), seen_.end(), item.key()) == seen_.end()) {
                bad(at(item.key()), "unknown field");
            }
        }
    }

private:
    const json& j_;
    std::string path_;
    std::vector<std::string> seen_;
};

std::string item(const std::string& path, std::size_t i) { return path + "[" + std::to_string(i) + "]"; }

const json& array(const json& v, const std::string& path) {
    if (!v.is_array()) {
        bad(path, "not an array");
    }
    return v;  // NOLINT(bugprone-return-const-ref-from-parameter): every caller passes an lvalue it holds
}

int signal_number(const std::string& name, const std::string& path) {
    static const std::vector<std::pair<std::string, int>> names = {
        {"SIGKILL", SIGKILL},
        {"SIGSEGV", SIGSEGV},
        {"SIGABRT", SIGABRT},
        {"SIGBUS", SIGBUS},
        {"SIGILL", SIGILL},
        {"SIGFPE", SIGFPE},
        {"SIGTERM", SIGTERM},
        {"SIGINT", SIGINT},
        {"SIGHUP", SIGHUP},
        {"SIGQUIT", SIGQUIT},
        {"SIGUSR1", SIGUSR1},
    };
    for (const auto& [n, s] : names) {
        if (n == name) {
            return s;
        }
    }
    bad(path, "unknown signal " + name);
}

std::size_t special_index(const std::string& name, const std::string& path) {
    const auto& list = specials();
    const auto it = std::find(list.begin(), list.end(), name);
    if (it == list.end()) {
        bad(path, "not a special token: " + name);
    }
    return static_cast<std::size_t>(it - list.begin());
}

// A cache_break's fields (rule field or action): an object that, with type, t and id added, is a strict cache_break.
void check_cache_break(const json& b, const std::string& path) {
    if (!b.is_object()) {
        bad(path, "not an object");
    }
    json line = b;
    line["type"] = "cache_break";
    line["t"] = 0.0;
    line["id"] = "x";
    const auto parsed = protocol::parse_event(line.dump(), protocol::Mode::strict, protocol::Stream::err);
    if (const auto* e = std::get_if<protocol::BadLine>(&parsed)) {
        bad(path, (e->field.empty() ? "" : e->field + ": ") + e->message);
    }
}

Action parse_action(const json& j, const std::string& path) {
    Fields f(j, path);
    Action a;
    const json* at = f.get("at");
    if (at == nullptr) {
        bad(f.at("at"), "missing");
    }
    if (at->is_number_integer() && at->get<std::int64_t>() >= 0) {
        a.at = Action::At::tokens;
        a.after = at->get<std::int64_t>();
    } else if (*at == "admission") {
        a.at = Action::At::admission;
    } else if (*at == "final") {
        a.at = Action::At::final;
    } else {
        bad(f.at("at"), "not \"admission\", \"final\" or an integer >= 0");
    }
    int kinds = 0;
    if (const json* e = f.get("exit")) {
        ++kinds;
        a.kind = Action::Kind::exit;
        Fields x(*e, f.at("exit"));
        const auto code = x.integer("code", 0);
        if (!code || !(*code == 0 || (*code >= 2 && *code <= 5))) {
            bad(x.at("code"), "not 0 or 2-5");
        }
        a.code = static_cast<int>(*code);
        a.finals = x.boolean("finals").value_or(true);
        a.fatal = x.boolean("fatal").value_or(true);
        x.done();
    }
    if (const json* s = f.get("signal")) {
        ++kinds;
        a.kind = Action::Kind::signal;
        if (!s->is_string()) {
            bad(f.at("signal"), "not a string");
        }
        a.signo = signal_number(s->get<std::string>(), f.at("signal"));
    }
    if (const json* h = f.get("hang")) {
        ++kinds;
        a.kind = Action::Kind::hang;
        Fields x(*h, f.at("hang"));
        const auto scope = x.string("scope").value_or("step");
        if (scope != "step" && scope != "all") {
            bad(x.at("scope"), "not step or all");
        }
        a.hang_all = scope == "all";
        a.watchdog = x.boolean("watchdog").value_or(false);
        x.done();
    }
    if (const json* e = f.get("emit")) {
        ++kinds;
        a.kind = Action::Kind::emit;
        Fields x(*e, f.at("emit"));
        a.to_stdout = x.stdout_stream("stream", true);
        const json* line = x.get("line");
        if (line == nullptr || !line->is_object()) {
            bad(x.at("line"), "not an object");
        }
        a.line = *line;
        x.done();
    }
    if (const json* r = f.get("raw")) {
        ++kinds;
        a.kind = Action::Kind::raw;
        Fields x(*r, f.at("raw"));
        a.to_stdout = x.stdout_stream("stream", true);
        const auto text = x.string("text");
        if (!text || text->find('\n') != std::string::npos) {
            bad(x.at("text"), "not a one-line string");
        }
        a.text = *text;
        a.repeat = x.integer("repeat", 1).value_or(1);
        x.done();
    }
    if (const auto ms = f.integer("sleep_ms", 0)) {
        ++kinds;
        a.kind = Action::Kind::sleep;
        a.sleep_ms = *ms;
    }
    if (const json* b = f.get("cache_break")) {
        ++kinds;
        a.kind = Action::Kind::cache_break;
        check_cache_break(*b, f.at("cache_break"));
        a.line = *b;
    }
    if (kinds != 1) {
        bad(path, "not exactly one of exit, signal, hang, emit, raw, sleep_ms, cache_break");
    }
    f.done();
    return a;
}

ScriptToken parse_token(const json& j, const std::string& path) {
    ScriptToken t;
    if (j.is_string()) {
        t.text = j.get<std::string>();
        return t;
    }
    Fields f(j, path);
    const auto text = f.string("text");
    const auto special = f.string("special");
    if (text.has_value() == special.has_value()) {
        bad(path, "not exactly one of text and special");
    }
    if (special) {
        const std::size_t index = special_index(*special, f.at("special"));
        t.text = *special;
        t.special = true;
        t.token = static_cast<std::int32_t>(index);
    } else {
        t.text = *text;
    }
    if (const auto id = f.integer("token", 0, std::numeric_limits<std::int32_t>::max())) {
        t.token = static_cast<std::int32_t>(*id);
    }
    t.ms = f.integer("ms", 0);
    f.done();
    return t;
}

// A command rule takes when.index, times, error, final and delay_ms; a cache.check_render rule also when.contains.
void check_command_rule(const json& j, const Fields& f, const std::string& type) {
    for (const auto& item : j.items()) {
        const std::string& key = item.key();
        if (key != "type" && key != "when" && key != "times" && key != "error" && key != "final" && key != "delay_ms") {
            bad(f.at(key), "not on a " + type + " rule");
        }
    }
    const auto when = j.find("when");
    if (when == j.end() || !when->is_object()) {
        return;
    }
    for (const auto& item : when->items()) {
        const std::string& key = item.key();
        if (key != "index" && !(key == "contains" && type == "cache.check_render")) {
            bad(f.at("when") + "." + key, "not on a " + type + " rule");
        }
    }
}

Rule parse_rule(const json& j, const std::string& path) {
    Fields f(j, path);
    Rule r;
    if (const auto type = f.string("type")) {
        const bool command = std::find(command_types.begin(), command_types.end(), *type) != command_types.end();
        if (*type != "generate" && *type != "count" && !command) {
            bad(f.at("type"), "not generate, count or a cache command");
        }
        r.type = *type;
        if (command) {
            check_command_rule(j, f, r.type);
        }
    }
    const bool count = r.type == "count";
    if (const json* when = f.get("when")) {
        Fields w(*when, f.at("when"));
        r.contains = w.string("contains");
        r.index = w.integer("index", 0);
        r.grammar = w.boolean("grammar");
        if (r.grammar && r.type != "generate") {
            bad(w.at("grammar"), "not on a " + r.type + " rule");
        }
        w.done();
    }
    r.times = f.integer("times", 0);
    r.prompt_tokens = f.integer("prompt_tokens", 0);
    if (const json* e = f.get("error")) {
        Fields x(*e, f.at("error"));
        const auto code = x.string("code");
        const auto c = protocol::parse_error_code(code.value_or(""));
        if (c == protocol::ErrorCode::unknown) {
            bad(x.at("code"), "not an error code");
        }
        r.error = ScriptError{c, x.string("message").value_or("scripted error")};
        x.done();
    }
    if (const json* g = f.get("refuse_grammar")) {
        Fields x(*g, f.at("refuse_grammar"));
        r.refuse_grammar = x.string("message");
        if (!r.refuse_grammar) {
            bad(x.at("message"), "missing");
        }
        x.done();
        if (count) {
            bad(f.at("refuse_grammar"), "not on a count rule");
        }
        if (r.grammar == false) {
            bad(f.at("refuse_grammar"), "not with when.grammar false");
        }
    }
    r.delay_ms = f.integer("delay_ms", 0).value_or(0);
    r.prefill_ms = f.integer("prefill_ms", 0);
    r.progress = f.integer("progress", 1);
    if (const json* tokens = f.get("tokens")) {
        std::vector<ScriptToken> list;
        const json& a = array(*tokens, f.at("tokens"));
        for (std::size_t i = 0; i < a.size(); ++i) {
            ScriptToken t = parse_token(a[i], item(f.at("tokens"), i));
            if (!t.token) {
                t.token = static_cast<std::int32_t>(1000 + i);
            }
            list.push_back(std::move(t));
        }
        r.tokens = std::move(list);
    }
    r.token_ms = f.integer("token_ms", 0);
    if (const json* fin = f.get("final")) {
        if (!fin->is_object()) {
            bad(f.at("final"), "not an object");
        }
        r.final = *fin;
    }
    if (const json* c = f.get("cache")) {
        if (r.type != "generate") {
            bad(f.at("cache"), "not on a " + r.type + " rule");
        }
        Fields x(*c, f.at("cache"));
        r.cached_tokens = x.integer("cached_tokens", 0).value_or(0);
        r.cache = *c;
    }
    if (const json* b = f.get("cache_break")) {
        if (r.type != "generate") {
            bad(f.at("cache_break"), "not on a " + r.type + " rule");
        }
        check_cache_break(*b, f.at("cache_break"));
        r.cache_break = *b;
    }
    if (const json* actions = f.get("actions")) {
        const json& a = array(*actions, f.at("actions"));
        for (std::size_t i = 0; i < a.size(); ++i) {
            r.actions.push_back(parse_action(a[i], item(f.at("actions"), i)));
        }
    }
    f.done();
    return r;
}

Startup parse_startup(const json& j, const std::string& path) {
    Fields f(j, path);
    Startup s;
    if (const json* lines = f.get("before_config")) {
        const json& a = array(*lines, f.at("before_config"));
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::string p = item(f.at("before_config"), i);
            RawLine line;
            if (a[i].is_string()) {
                line.text = a[i].get<std::string>();
            } else {
                Fields x(a[i], p);
                line.to_stdout = x.stdout_stream("stream", false);
                line.text = x.string("text").value_or("");
                x.done();
            }
            if (line.text.find('\n') != std::string::npos) {
                bad(p, "not one line");
            }
            s.before_config.push_back(std::move(line));
        }
    }
    s.protocol = f.integer("protocol", 0);
    if (const json* ms = f.get("ready_ms")) {
        if (ms->is_null()) {
            s.never_ready = true;
        } else if (ms->is_number_integer() && ms->get<std::int64_t>() >= 0) {
            s.ready_ms = ms->get<std::int64_t>();
        } else {
            bad(f.at("ready_ms"), "not null or an integer >= 0");
        }
    }
    if (const json* ready = f.get("ready")) {
        Fields x(*ready, f.at("ready"));
        for (const char* key : {"sessions", "context_length", "vocab", "cache_slots", "protocol"}) {
            if (const auto v = x.integer(key, 1)) {
                s.ready[key] = *v;
            }
        }
        if (const json* v = x.get("prompt_cache")) {
            if (!v->is_object()) {
                bad(x.at("prompt_cache"), "not an object");
            }
            s.ready["prompt_cache"] = *v;
        }
        for (const char* key : {"kv_mib", "startup_ms"}) {
            if (const json* v = x.get(key)) {
                if (!v->is_number()) {
                    bad(x.at(key), "not a number");
                }
                s.ready[key] = *v;
            }
        }
        x.done();
    }
    if (const json* e = f.get("exit")) {
        Fields x(*e, f.at("exit"));
        const auto code = x.integer("code", 0);
        if (!code || (*code != 2 && *code != 3)) {
            bad(x.at("code"), "not 2 or 3");
        }
        s.exit = StartupExit{
            static_cast<int>(*code),
            x.boolean("after_config").value_or(true),
            x.string("message").value_or("scripted startup exit")};
        x.done();
    }
    s.ignore_sigterm = f.boolean("ignore_sigterm").value_or(false);
    s.ignore_eof = f.boolean("ignore_eof").value_or(false);
    f.done();
    return s;
}

}  // namespace

const std::vector<std::string>& specials() {
    static const std::vector<std::string> list = {
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜▁pad▁｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜System｜>",
        "<｜latest_reminder｜>",
        "<think>",
        "</think>",
        "｜DSML｜",
        "<｜deepseek_image｜>",
        "<｜action｜>",
        "<｜title｜>",
        "<｜query｜>",
        "<｜authority｜>",
        "<｜domain｜>",
        "<｜read_url｜>",
    };
    return list;
}

json boot_script(const json& script, std::int64_t boot) {
    if (!script.is_object()) {
        bad("", "not an object");
    }
    const auto it = script.find("boots");
    if (it == script.end()) {
        return script;
    }
    if (script.size() != 1) {
        bad("boots", "not the only field");
    }
    if (!it->is_array() || it->empty()) {
        bad("boots", "not a non-empty array");
    }
    const auto n = static_cast<std::size_t>(std::min<std::int64_t>(boot, static_cast<std::int64_t>(it->size()) - 1));
    return (*it)[n];
}

Script parse_script(const json& j) {
    Fields f(j, "");
    Script s;
    if (const json* startup = f.get("startup")) {
        s.startup = parse_startup(*startup, "startup");
    }
    if (const json* rules = f.get("rules")) {
        const json& a = array(*rules, "rules");
        for (std::size_t i = 0; i < a.size(); ++i) {
            s.rules.push_back(parse_rule(a[i], item("rules", i)));
        }
    }
    f.done();
    return s;
}

}  // namespace ttiom::fake
