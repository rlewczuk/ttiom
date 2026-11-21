// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/output_parser.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "chat/python_json.hpp"

// The parser is a state machine over the flagged-token stream (spec: 003-SERVER/OUTPUT-PARSER § States and
// markers). Each token becomes a plain prefix plus one flag; a DSML flag can start a pending marker: the held `<` or
// `</`, the flagged `｜DSML｜` and its plain tail up to `>`, judged against the markers valid in the current state.
namespace ttiom::chat {
namespace {

constexpr std::string_view k_think_end = "</think>";
constexpr std::string_view k_eos = "<｜end▁of▁sentence｜>";
constexpr std::string_view k_dsml = "｜DSML｜";
constexpr std::size_t k_max_tail = 1024;

constexpr std::string_view k_invoke_head = " invoke name=\"";
constexpr std::string_view k_param_head = " parameter name=\"";

enum class Flag : std::uint8_t { none, think_end, eos, dsml, other };
enum class State : std::uint8_t { reasoning, content, block, invoke, value, raw };
enum class Disposition : std::uint8_t { returned, not_allowed, dropped };

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}
// t is a prefix of p.
bool is_prefix(std::string_view t, std::string_view p) { return t.size() <= p.size() && starts_with(p, t); }

std::string escape(std::string_view s) {  // the JSON string body, as Python's json.dumps(ensure_ascii=False)
    std::string q = detail::to_json(ordered_json(std::string(s)));
    return q.substr(1, q.size() - 2);
}
std::string quote(std::string_view s) { return detail::to_json(ordered_json(std::string(s))); }

std::string_view trim(std::string_view s) {
    while (!s.empty() && is_space(s.front())) {
        s.remove_prefix(1);
    }
    while (!s.empty() && is_space(s.back())) {
        s.remove_suffix(1);
    }
    return s;
}

// A complete marker, from its tail (the text after the flagged token, `>` excluded).
struct Marker {
    enum class Kind : std::uint8_t { calls, invoke, parameter } kind;
    bool close;
    std::string name;
    bool string = true;
};

std::optional<Marker> parse_marker(bool close, std::string_view tail) {
    using K = Marker::Kind;
    if (tail == " calls") {
        return Marker{K::calls, close, {}};
    }
    if (close) {
        if (tail == " invoke") {
            return Marker{K::invoke, true, {}};
        }
        if (tail == " parameter") {
            return Marker{K::parameter, true, {}};
        }
        return std::nullopt;
    }
    if (starts_with(tail, k_invoke_head)) {
        const std::string_view rest = tail.substr(k_invoke_head.size());
        if (rest.empty() || rest.back() != '"') {
            return std::nullopt;
        }
        return Marker{K::invoke, false, std::string(rest.substr(0, rest.size() - 1))};
    }
    if (starts_with(tail, k_param_head)) {
        std::string_view rest = tail.substr(k_param_head.size());
        bool string = true;
        if (ends_with(rest, "\" string=\"true\"")) {
            rest.remove_suffix(std::string_view("\" string=\"true\"").size());
        } else if (ends_with(rest, "\" string=\"false\"")) {
            rest.remove_suffix(std::string_view("\" string=\"false\"").size());
            string = false;
        } else if (!rest.empty() && rest.back() == '"') {
            rest.remove_suffix(1);
        } else {
            return std::nullopt;
        }
        return Marker{K::parameter, false, std::string(rest), string};
    }
    return std::nullopt;
}

// Whether an incomplete tail (no `>` yet) can still become one of the markers of a state: a fixed marker while the
// tail is a prefix of it, a named one while the tail is a prefix of its head or starts with it.
bool could_open_calls(std::string_view t) { return is_prefix(t, " calls"); }
bool could_open_named(std::string_view t, std::string_view head) { return is_prefix(t, head) || starts_with(t, head); }

}  // namespace

struct OutputParser::Impl {
    ParserOptions opt;
    ParseSummary sum;
    std::vector<OutputEvent>* out = nullptr;
    std::size_t out_start = 0;  // the first event of the current push or finish (merging stops there)

    std::string held;  // content: trailing whitespace and an optional `<`; block, invoke, value: a trailing `<`/`</`

    struct Pending {
        bool close;
        std::string lead;  // `<`/`</` (with any held whitespace in content), the part before the flagged DSML
        std::string tail;  // the plain text after it so far

        std::string text() const { return lead + std::string(k_dsml) + tail; }
    };
    std::optional<Pending> pending;

    // The fallback texts of § Filtering and malformed DSML.
    std::string fallback;          // from the block opener (or the last invoke close, or the current invoke opener)
    std::string invoke_raw;        // the current invoke, from its opener
    bool closed_any = false;       // an invoke of this block closed
    State state = State::content;  // next to the small fields: no padding

    // The current invoke.
    Disposition disposition = Disposition::returned;
    std::string invoke_name;
    int index = -1;
    std::string args;
    std::set<std::string> params;
    bool call_open = false;  // CallStart sent, CallDone not yet
    bool forced_start = false;

    // The current parameter value.
    bool value_string = true;
    std::string value_prefix;  // `{"k": ` or `, "k": `
    bool value_sent = false;
    std::string value;  // string="false": the whole value

    explicit Impl(ParserOptions o) : opt(std::move(o)) {
        switch (opt.start.kind) {
            case Start::Kind::reasoning: state = State::reasoning; break;
            case Start::Kind::content: state = State::content; break;
            case Start::Kind::calls: state = State::block; break;
            case Start::Kind::invoke:
                state = State::invoke;
                invoke_name = opt.start.tool;
                forced_start = true;
                break;
        }
    }

    // --- output -------------------------------------------------------------------------------------------------

    void emit(OutputEvent e) {
        auto& v = *out;
        if (v.size() > out_start) {
            auto& last = v.back();
            if (auto* a = std::get_if<ContentDelta>(&e); a && std::holds_alternative<ContentDelta>(last)) {
                std::get<ContentDelta>(last).text += a->text;
                return;
            }
            if (auto* a = std::get_if<ReasoningDelta>(&e); a && std::holds_alternative<ReasoningDelta>(last)) {
                std::get<ReasoningDelta>(last).text += a->text;
                return;
            }
            if (auto* a = std::get_if<ArgsDelta>(&e)) {
                if (auto* b = std::get_if<ArgsDelta>(&last); b && b->index == a->index) {
                    b->text += a->text;
                    return;
                }
            }
        }
        v.push_back(std::move(e));
    }
    void content(std::string_view t) {
        if (!t.empty()) {
            emit(ContentDelta{std::string(t)});
        }
    }
    void reasoning(std::string_view t) {
        if (!t.empty()) {
            emit(ReasoningDelta{std::string(t)});
        }
    }
    void warn(std::string code, std::string detail) { emit(Warning{std::move(code), std::move(detail)}); }
    void send_args(std::string_view t) {
        if (t.empty() || disposition != Disposition::returned) {
            return;
        }
        args += t;
        emit(ArgsDelta{index, std::string(t)});
    }

    void begin(std::vector<OutputEvent>& o) {
        out = &o;
        out_start = o.size();
        if (forced_start) {
            forced_start = false;
            start_call(invoke_name, /*check=*/false);
        }
    }

    bool in_block() const { return state == State::block || state == State::invoke || state == State::value; }
    void add_raw(std::string_view t) {
        if (!in_block()) {
            return;
        }
        fallback += t;
        if (state == State::invoke || state == State::value) {
            invoke_raw += t;
        }
    }

    // --- token input ----------------------------------------------------------------------------------------------

    void push(const protocol::TokenEvent& tok) {
        std::string_view text = tok.text;
        Flag flag = Flag::none;
        if (tok.special) {
            if (ends_with(text, k_think_end)) {
                flag = Flag::think_end;
            } else if (ends_with(text, k_eos)) {
                flag = Flag::eos;
            } else if (ends_with(text, k_dsml)) {
                flag = Flag::dsml;
            } else {
                flag = Flag::other;
            }
        }
        if (state == State::reasoning && flag != Flag::think_end) {
            ++sum.reasoning_tokens;
        }
        std::string_view special;
        if (flag == Flag::think_end || flag == Flag::eos || flag == Flag::dsml) {
            const std::size_t n = flag == Flag::think_end ? k_think_end.size()
                                  : flag == Flag::eos     ? k_eos.size()
                                                          : k_dsml.size();
            special = text.substr(text.size() - n);
            plain(text.substr(0, text.size() - n));
        } else if (flag == Flag::none) {
            plain(text);
            return;
        } else {
            special = text;
        }
        switch (flag) {
            case Flag::eos: return;  // dropped everywhere
            case Flag::think_end:
                if (state == State::reasoning) {
                    state = State::content;
                    return;
                }
                flagged_text(special);
                return;
            case Flag::dsml: dsml(); return;
            default: flagged_text(special); return;
        }
    }

    // A flagged token that is text of the current state (and breaks a pending marker's tail).
    void flagged_text(std::string_view t) {
        if (pending) {
            rule_out("a flagged token inside a DSML marker");
        }
        switch (state) {
            case State::reasoning: reasoning(t); return;
            case State::raw: content(t); return;
            case State::content:
                content(held);
                held.clear();
                content(t);
                return;
            case State::block:
            case State::invoke:
                add_raw(t);
                malformed("text between tags");
                return;
            case State::value:
                add_raw(t);
                value_text(held + std::string(t));
                held.clear();
                return;
        }
    }

    void dsml() {
        if (pending) {
            rule_out("a flagged token inside a DSML marker");
        }
        switch (state) {
            case State::reasoning: reasoning(k_dsml); return;
            case State::raw: content(k_dsml); return;
            case State::content:
                if (!held.empty() && held.back() == '<') {
                    open_pending(false, std::exchange(held, {}));
                } else {
                    content(held);
                    held.clear();
                    content(k_dsml);
                    warn("dsml_malformed", "DSML outside a calls opener in content");
                }
                return;
            case State::block:
            case State::invoke:
                add_raw(k_dsml);
                if (held == "<" || held == "</") {
                    const bool close = held == "</";
                    open_pending(close, std::exchange(held, {}));
                } else {
                    malformed("DSML that is not a marker in a calls block");
                }
                return;
            case State::value:
                add_raw(k_dsml);
                if (held == "</") {
                    open_pending(true, std::exchange(held, {}));
                } else {
                    value_text(held + std::string(k_dsml));
                }
                held.clear();
                return;
        }
    }

    void open_pending(bool close, std::string lead) { pending = Pending{close, std::move(lead), {}}; }

    void plain(std::string_view s) {
        while (!s.empty()) {
            if (!pending) {
                state_text(s);
                return;
            }
            const char c = s.front();
            s.remove_prefix(1);
            pending->tail += c;
            if (state != State::value) {
                add_raw(std::string_view(&c, 1));  // a value's tail: at its close or re-fed
            }
            if (c == '>') {
                complete_pending();
            } else if (pending->tail.size() > k_max_tail || !tail_viable()) {
                rule_out("not a valid DSML marker");
            }
            if (state == State::raw) {
                content(s);
                return;
            }
        }
    }

    bool tail_viable() const {
        if (!pending) {
            throw std::logic_error("OutputParser: no pending marker");
        }
        const std::string_view t = pending->tail;
        const bool close = pending->close;
        switch (state) {
            case State::content: return !close && could_open_calls(t);
            case State::value: return close && is_prefix(t, " parameter");
            case State::block:
            case State::invoke:  // any marker, so that the reason names a misplaced one
                if (close) {
                    return is_prefix(t, " calls") || is_prefix(t, " invoke") || is_prefix(t, " parameter");
                }
                return could_open_calls(t) || could_open_named(t, k_invoke_head) || could_open_named(t, k_param_head);
            default: return false;
        }
    }

    // The pending marker is not one: content and value take its text, a calls block is malformed.
    void rule_out(const char* reason) {
        if (!pending) {
            throw std::logic_error("OutputParser: no pending marker");
        }
        Pending p = std::move(*pending);
        pending.reset();
        switch (state) {
            case State::content:
                content(p.lead);
                content(k_dsml);
                warn("dsml_malformed", "DSML outside a calls opener in content");
                plain(p.tail);
                return;
            case State::value:
                value_text(p.lead + std::string(k_dsml));
                plain(p.tail);
                return;
            default: malformed(reason); return;
        }
    }

    void complete_pending() {
        if (!pending) {
            throw std::logic_error("OutputParser: no pending marker");
        }
        const std::string tail = pending->tail.substr(0, pending->tail.size() - 1);
        const auto m = parse_marker(pending->close, tail);
        using K = Marker::Kind;
        switch (state) {
            case State::content:
                if (m && !m->close && m->kind == K::calls) {
                    fallback = pending->text();  // the block opener with its dropped whitespace
                    pending.reset();
                    closed_any = false;
                    state = State::block;
                    return;
                }
                rule_out("not a calls opener");
                return;
            case State::value:
                if (m && m->close && m->kind == K::parameter) {
                    add_raw(pending->tail);
                    pending.reset();
                    end_value();
                    return;
                }
                rule_out("not a parameter close");
                return;
            case State::block:
                if (m && !m->close && m->kind == K::invoke) {
                    const std::string text = pending->text();
                    pending.reset();
                    invoke_raw = text;
                    if (closed_any) {
                        fallback = text;
                    }
                    state = State::invoke;
                    start_call(m->name, /*check=*/true);
                    return;
                }
                if (m && m->close && m->kind == K::calls) {
                    pending.reset();
                    state = State::content;
                    fallback.clear();
                    return;
                }
                pending.reset();
                if (m && m->kind == K::parameter && !m->close) {
                    malformed("a parameter outside an invoke");
                } else if (m && m->close) {
                    malformed("a close that does not match");
                } else {
                    malformed("not a valid DSML marker");
                }
                return;
            case State::invoke:
                if (m && !m->close && m->kind == K::parameter) {
                    pending.reset();
                    if (params.count(m->name)) {
                        malformed("duplicate parameter name \"" + m->name + "\"");
                        return;
                    }
                    start_value(m->name, m->string);
                    return;
                }
                if (m && m->close && m->kind == K::invoke) {
                    pending.reset();
                    end_invoke();
                    return;
                }
                pending.reset();
                if (m && m->close) {
                    malformed("a close that does not match");
                } else {
                    malformed("not a valid DSML marker");
                }
                return;
            default: pending.reset(); return;
        }
    }

    // Plain text with no marker pending.
    void state_text(std::string_view s) {
        switch (state) {
            case State::reasoning: reasoning(s); return;
            case State::raw: content(s); return;
            case State::content: {
                std::string buf = std::move(held);
                buf += s;
                std::size_t cut = buf.size();
                if (cut > 0 && buf[cut - 1] == '<') {
                    --cut;
                }
                while (cut > 0 && is_space(buf[cut - 1])) {
                    --cut;
                }
                held = buf.substr(cut);
                buf.resize(cut);
                content(buf);
                return;
            }
            case State::block:
            case State::invoke:
                for (std::size_t i = 0; i < s.size(); ++i) {
                    const char c = s[i];
                    add_raw(std::string_view(&c, 1));
                    if (held.empty() && is_space(c)) {
                        continue;
                    }
                    if (held.empty() && c == '<') {
                        held = "<";
                    } else if (held == "<" && c == '/') {
                        held = "</";
                    } else {
                        held.clear();
                        malformed("text between tags");
                        content(s.substr(i + 1));
                        return;
                    }
                }
                return;
            case State::value: {
                add_raw(s);
                std::string buf = std::move(held);
                buf += s;
                held.clear();
                if (ends_with(buf, "</")) {
                    held = "</";
                } else if (ends_with(buf, "<")) {
                    held = "<";
                }
                buf.resize(buf.size() - held.size());
                value_text(buf);
                return;
            }
        }
    }

    // --- calls ----------------------------------------------------------------------------------------------------

    void start_call(const std::string& qualified, bool check) {
        invoke_name = qualified;
        params.clear();
        args.clear();
        if (check && opt.allowed_tools && !opt.allowed_tools->count(qualified)) {
            disposition = Disposition::not_allowed;
            return;
        }
        if (check && opt.single_call && index >= 0) {  // a call was returned already
            disposition = Disposition::dropped;
            warn("extra_tool_call_dropped", qualified);
            return;
        }
        disposition = Disposition::returned;
        ++index;
        call_open = true;
        const std::size_t sep = qualified.find("::");
        if (sep == std::string::npos) {
            emit(CallStart{index, qualified, ""});
        } else {
            emit(CallStart{index, qualified.substr(sep + 2), qualified.substr(0, sep)});
        }
    }

    void end_invoke() {
        if (disposition == Disposition::returned) {
            send_args(params.empty() ? "{}" : "}");
            emit(CallDone{index, args, true});
            call_open = false;
            ++sum.complete_calls;
        } else if (disposition == Disposition::not_allowed) {
            content(invoke_raw);
            warn("tool_not_allowed", invoke_name);
        }
        disposition = Disposition::returned;
        invoke_raw.clear();
        fallback.clear();
        closed_any = true;
        state = State::block;
    }

    void start_value(const std::string& key, bool string) {
        value_prefix = (params.empty() ? "{" : ", ") + quote(key) + ": ";
        params.insert(key);
        value_string = string;
        value_sent = false;
        value.clear();
        state = State::value;
    }

    void value_text(std::string_view t) {
        if (t.empty()) {
            return;
        }
        if (!value_string) {
            value += t;
            return;
        }
        if (!value_sent) {
            send_args(value_prefix + "\"" + escape(t));
            value_sent = true;
        } else {
            send_args(escape(t));
        }
    }

    void end_value() {
        if (value_string) {
            send_args(value_sent ? std::string("\"") : value_prefix + "\"\"");
        } else {
            const std::string_view v = trim(value);
            if (nlohmann::json::accept(v)) {
                send_args(value_prefix + std::string(v));
            } else {
                if (disposition == Disposition::returned) {
                    warn("bad_json_parameter", invoke_name);
                }
                send_args(value_prefix + quote(v));
            }
        }
        state = State::invoke;
    }

    // --- malformed ------------------------------------------------------------------------------------------------

    void malformed(const std::string& reason, bool warning = true) {
        if (call_open) {
            emit(CallDone{index, args, false});
            call_open = false;
        }
        pending.reset();
        held.clear();
        state = State::raw;
        content(fallback);
        fallback.clear();
        invoke_raw.clear();
        sum.malformed = true;
        if (warning) {
            warn("dsml_malformed", reason);
        }
    }

    void finish(bool length) {
        if (pending && (state == State::content || state == State::value)) {
            rule_out("the stream ended");
        }
        if (state == State::value) {
            value_text(held);
            held.clear();
        }
        if (in_block()) {
            malformed("the stream ended inside a calls block", !length);
        }
        if (state == State::content) {
            content(held);
            held.clear();
        }
    }
};

OutputParser::OutputParser(ParserOptions o) : impl_(std::make_unique<Impl>(std::move(o))) {}
OutputParser::~OutputParser() = default;
OutputParser::OutputParser(OutputParser&&) noexcept = default;
OutputParser& OutputParser::operator=(OutputParser&&) noexcept = default;

void OutputParser::push(const protocol::TokenEvent& tok, std::vector<OutputEvent>& out) {
    impl_->begin(out);
    impl_->push(tok);
}

void OutputParser::finish(bool length, std::vector<OutputEvent>& out) {
    impl_->begin(out);
    impl_->finish(length);
}

const ParseSummary& OutputParser::summary() const { return impl_->sum; }

}  // namespace ttiom::chat
