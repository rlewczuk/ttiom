// SPDX-License-Identifier: Apache-2.0

#include "server/chat_completions.hpp"

#include <algorithm>
#include <ctime>
#include <memory>
#include <mutex>
#include <random>
#include <utility>

#include "server/held_response.hpp"
#include "server/http_error.hpp"
#include "server/scheduler.hpp"

namespace ttiom::server::chat_completions {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;

namespace {

std::string dump(const ordered_json& j) { return j.dump(-1, ' ', false, ordered_json::error_handler_t::replace); }

// ---- request parsing ----

struct Fail {
    gen::ApiError error;
};

[[noreturn]] void invalid(const std::string& param, const std::string& message) {
    throw Fail{gen::invalid_value(param, param + ": " + message)};
}
[[noreturn]] void unsupported(const std::string& code, const std::string& param, const std::string& message) {
    throw Fail{{400, "invalid_request_error", code, param, message, std::nullopt}};
}

std::string at(const std::string& base, std::string_view key) {
    return base.empty() ? std::string(key) : base + "." + std::string(key);
}
std::string at(const std::string& base, std::size_t i) { return base + "[" + std::to_string(i) + "]"; }

// A field's value; nullptr when absent or null.
const ordered_json* field(const ordered_json& o, std::string_view key) {
    const auto it = o.find(key);
    return it == o.end() || it->is_null() ? nullptr : &*it;
}

std::optional<std::string> string_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_string()) {
        invalid(at(base, key), "must be a string");
    }
    return v->get<std::string>();
}
std::string required_string(const ordered_json& o, std::string_view key, const std::string& base) {
    auto s = string_of(o, key, base);
    if (!s) {
        invalid(at(base, key), "is required");
    }
    return std::move(*s);
}
std::optional<bool> bool_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_boolean()) {
        invalid(at(base, key), "must be a boolean");
    }
    return v->get<bool>();
}
std::optional<double> number_of(const ordered_json& o, std::string_view key) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_number()) {
        invalid(std::string(key), "must be a number");
    }
    return v->get<double>();
}
std::optional<std::int64_t> integer_of(const ordered_json& o, std::string_view key) {
    const ordered_json* v = field(o, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (!v->is_number_integer()) {
        invalid(std::string(key), "must be an integer");
    }
    return v->get<std::int64_t>();
}
const ordered_json* object_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v != nullptr && !v->is_object()) {
        invalid(at(base, key), "must be an object");
    }
    return v;
}
const ordered_json& required_object(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = object_of(o, key, base);
    if (v == nullptr) {
        invalid(at(base, key), "is required");
    }
    return *v;
}
const ordered_json* array_of(const ordered_json& o, std::string_view key, const std::string& base) {
    const ordered_json* v = field(o, key);
    if (v != nullptr && !v->is_array()) {
        invalid(at(base, key), "must be an array");
    }
    return v;
}

std::optional<gen::Role> role_of(std::string_view s) {
    if (s == "system") {
        return gen::Role::system;
    }
    if (s == "developer") {
        return gen::Role::developer;
    }
    if (s == "user") {
        return gen::Role::user;
    }
    if (s == "assistant") {
        return gen::Role::assistant;
    }
    if (s == "tool") {
        return gen::Role::tool;
    }
    return std::nullopt;
}

// Text parts (and refusal in assistant content) joined with no separator (ds4's rule).
std::string content_of(const ordered_json& c, const std::string& path, bool assistant) {
    if (c.is_string()) {
        return c.get<std::string>();
    }
    if (!c.is_array()) {
        invalid(path, "must be a string or an array of content parts");
    }
    std::string out;
    for (std::size_t j = 0; j < c.size(); ++j) {
        const std::string p = at(path, j);
        const ordered_json& part = c[j];
        if (!part.is_object()) {
            invalid(p, "must be an object");
        }
        const std::string type = required_string(part, "type", p);
        if (type == "text") {
            out += required_string(part, "text", p);
        } else if (type == "refusal" && assistant) {
            out += required_string(part, "refusal", p);
        } else if (type == "image_url" || type == "input_audio" || type == "file") {
            unsupported("unsupported_value", at(p, "type"), "Content parts of type " + type + " are not supported.");
        } else {
            invalid(at(p, "type"), "unknown content part type " + type);
        }
    }
    return out;
}

std::vector<gen::ToolCall> tool_calls_of(const ordered_json& calls, const std::string& path) {
    std::vector<gen::ToolCall> out;
    for (std::size_t j = 0; j < calls.size(); ++j) {
        const std::string p = at(path, j);
        const ordered_json& c = calls[j];
        if (!c.is_object()) {
            invalid(p, "must be an object");
        }
        gen::ToolCall call;
        call.id = required_string(c, "id", p);
        const std::string type = required_string(c, "type", p);
        if (type == "function") {
            const ordered_json& f = required_object(c, "function", p);
            call.name = required_string(f, "name", at(p, "function"));
            call.arguments = required_string(f, "arguments", at(p, "function"));
        } else if (type == "custom") {
            const ordered_json& f = required_object(c, "custom", p);
            call.name = required_string(f, "name", at(p, "custom"));
            call.arguments = required_string(f, "input", at(p, "custom"));
            call.custom = true;
        } else {
            invalid(at(p, "type"), "unknown tool call type " + type);
        }
        out.push_back(std::move(call));
    }
    return out;
}

gen::Message message_of(const ordered_json& m, const std::string& p) {
    if (!m.is_object()) {
        invalid(p, "must be an object");
    }
    const std::string role = required_string(m, "role", p);
    const auto r = role_of(role);
    if (!r) {
        invalid(at(p, "role"), "unsupported role " + role);
    }
    gen::Message out;
    out.role = *r;
    const bool assistant = *r == gen::Role::assistant;
    if (const ordered_json* c = field(m, "content")) {
        out.content = content_of(*c, at(p, "content"), assistant);
    } else if (!assistant) {
        invalid(at(p, "content"), "is required");
    }
    if (assistant) {
        if (const ordered_json* calls = array_of(m, "tool_calls", p)) {
            out.tool_calls = tool_calls_of(*calls, at(p, "tool_calls"));
        }
        if (auto reasoning = string_of(m, "reasoning_content", p)) {
            out.reasoning = std::move(*reasoning);
        } else if (auto alt = string_of(m, "reasoning", p)) {
            out.reasoning = std::move(*alt);
        }
    }
    if (*r == gen::Role::tool) {
        out.tool_call_id = required_string(m, "tool_call_id", p);
    }
    return out;
}

void tools_of(const ordered_json& tools, WireRequest& w) {
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const std::string p = at("tools", i);
        const ordered_json& t = tools[i];
        if (!t.is_object()) {
            invalid(p, "must be an object");
        }
        const std::string type = required_string(t, "type", p);
        gen::Tool tool;
        if (type == "function") {
            const ordered_json& f = required_object(t, "function", p);
            const std::string fp = at(p, "function");
            tool.name = required_string(f, "name", fp);
            tool.description = string_of(f, "description", fp).value_or("");
            if (const ordered_json* params = object_of(f, "parameters", fp)) {
                tool.parameters = *params;
            }
        } else if (type == "custom") {
            const ordered_json& f = required_object(t, "custom", p);
            const std::string fp = at(p, "custom");
            tool.name = required_string(f, "name", fp);
            tool.description = string_of(f, "description", fp).value_or("");
            tool.custom = true;
        } else {
            w.dropped_tools.push_back(type);
            continue;
        }
        w.request.tools.push_back(std::move(tool));
    }
}

// A {type: function|custom, function|custom: {name}} object's name.
std::string named_tool(const ordered_json& o, const std::string& p, bool unsupported_type) {
    const std::string type = required_string(o, "type", p);
    if (type != "function" && type != "custom") {
        if (unsupported_type) {
            unsupported("unsupported_tool", "tool_choice", "tool_choice of type " + type + " is not supported.");
        }
        invalid(at(p, "type"), "unknown tool type " + type);
    }
    return required_string(required_object(o, type, p), "name", at(p, type));
}

gen::ToolChoice tool_choice_of(const ordered_json& c) {
    gen::ToolChoice out;
    using Kind = gen::ToolChoice::Kind;
    if (c.is_string()) {
        const std::string s = c.get<std::string>();
        if (s == "auto") {
            out.kind = Kind::auto_;
        } else if (s == "none") {
            out.kind = Kind::none;
        } else if (s == "required") {
            out.kind = Kind::required;
        } else {
            invalid("tool_choice", "must be auto, none, required or an object");
        }
        return out;
    }
    if (!c.is_object()) {
        invalid("tool_choice", "must be a string or an object");
    }
    const std::string type = required_string(c, "type", "tool_choice");
    if (type == "allowed_tools") {
        const ordered_json& a = required_object(c, "allowed_tools", "tool_choice");
        const std::string ap = "tool_choice.allowed_tools";
        const std::string mode = required_string(a, "mode", ap);
        if (mode != "auto" && mode != "required") {
            invalid(at(ap, "mode"), "must be auto or required");
        }
        const ordered_json* tools = array_of(a, "tools", ap);
        if (tools == nullptr) {
            invalid(at(ap, "tools"), "is required");
        }
        out.kind = Kind::allowed;
        out.allowed_required = mode == "required";
        for (std::size_t k = 0; k < tools->size(); ++k) {
            const std::string tp = at(at(ap, "tools"), k);
            if (!(*tools)[k].is_object()) {
                invalid(tp, "must be an object");
            }
            out.allowed.push_back(named_tool((*tools)[k], tp, false));
        }
        return out;
    }
    out.kind = Kind::named;
    out.name = named_tool(c, "tool_choice", true);
    return out;
}

gen::ResponseFormat response_format_of(const ordered_json& f) {
    gen::ResponseFormat out;
    using Kind = gen::ResponseFormat::Kind;
    const std::string type = required_string(f, "type", "response_format");
    if (type == "text") {
        out.kind = Kind::text;
    } else if (type == "json_object") {
        out.kind = Kind::json_object;
    } else if (type == "json_schema") {
        out.kind = Kind::json_schema;
        const std::string p = "response_format.json_schema";
        const ordered_json& s = required_object(f, "json_schema", "response_format");
        out.name = required_string(s, "name", p);
        out.description = string_of(s, "description", p).value_or("");
        if (const ordered_json* schema = object_of(s, "schema", p)) {
            out.schema = *schema;
        }
        out.strict = bool_of(s, "strict", p).value_or(false);
    } else {
        invalid("response_format.type", "must be text, json_object or json_schema");
    }
    return out;
}

WireRequest parse(const ordered_json& b) {
    WireRequest w;
    gen::Request& r = w.request;

    w.model = required_string(b, "model", "");
    r.model = w.model;

    const ordered_json* messages = array_of(b, "messages", "");
    if (messages == nullptr) {
        invalid("messages", "is required");
    }
    for (std::size_t i = 0; i < messages->size(); ++i) {
        r.messages.push_back(message_of((*messages)[i], at("messages", i)));
    }

    if (const ordered_json* tools = array_of(b, "tools", "")) {
        tools_of(*tools, w);
    }
    if (const ordered_json* c = field(b, "tool_choice")) {
        r.tool_choice = tool_choice_of(*c);
    }
    r.parallel_tool_calls = bool_of(b, "parallel_tool_calls", "");

    if (auto e = string_of(b, "reasoning_effort", "")) {
        r.effort = gen::parse_effort(*e);
        if (!r.effort) {
            invalid("reasoning_effort", "must be none, minimal, low, medium, high, xhigh, max or ultra");
        }
    }
    if (const ordered_json* t = object_of(b, "thinking", "")) {
        const std::string type = required_string(*t, "type", "thinking");
        if (type != "enabled" && type != "disabled") {
            invalid("thinking.type", "must be enabled or disabled");
        }
        r.thinking = type == "enabled";
    }

    const auto max_completion = integer_of(b, "max_completion_tokens");
    const auto max_tokens = integer_of(b, "max_tokens");
    w.max_completion_tokens = max_completion.has_value();
    r.max_tokens = max_completion ? max_completion : max_tokens;

    r.temperature = number_of(b, "temperature");
    r.top_p = number_of(b, "top_p");
    const auto presence = number_of(b, "presence_penalty");
    const auto frequency = number_of(b, "frequency_penalty");
    const ordered_json* bias = object_of(b, "logit_bias", "");
    r.penalties = presence.value_or(0) != 0 || frequency.value_or(0) != 0 || (bias != nullptr && !bias->empty());

    if (const ordered_json* stop = field(b, "stop")) {
        if (stop->is_string()) {
            r.stop.push_back(stop->get<std::string>());
        } else if (stop->is_array()) {
            for (std::size_t k = 0; k < stop->size(); ++k) {
                if (!(*stop)[k].is_string()) {
                    invalid(at("stop", k), "must be a string");
                }
                r.stop.push_back((*stop)[k].get<std::string>());
            }
        } else {
            invalid("stop", "must be a string or an array of strings");
        }
    }
    if (const auto seed = integer_of(b, "seed")) {
        r.seed = static_cast<std::uint64_t>(*seed);
    }
    if (const ordered_json* f = object_of(b, "response_format", "")) {
        r.response_format = response_format_of(*f);
    }

    r.stream = bool_of(b, "stream", "").value_or(false);
    if (const ordered_json* o = object_of(b, "stream_options", "")) {
        w.include_usage = r.stream && bool_of(*o, "include_usage", "stream_options").value_or(false);
    }

    if (const auto n = integer_of(b, "n")) {
        if (*n < 1) {
            invalid("n", "must be at least 1");
        }
        if (*n > 1) {
            unsupported("unsupported_value", "n", "Only n = 1 is supported.");
        }
    }
    if (bool_of(b, "logprobs", "").value_or(false)) {
        unsupported("unsupported_value", "logprobs", "logprobs are not supported.");
    }
    if (integer_of(b, "top_logprobs").value_or(0) > 0) {
        unsupported("unsupported_value", "top_logprobs", "top_logprobs are not supported.");
    }
    if (field(b, "audio") != nullptr) {
        unsupported("unsupported_parameter", "audio", "Audio output is not supported.");
    }
    if (const ordered_json* m = array_of(b, "modalities", "")) {
        for (std::size_t k = 0; k < m->size(); ++k) {
            if (!(*m)[k].is_string()) {
                invalid(at("modalities", k), "must be a string");
            }
        }
        if (*m != ordered_json::array({"text"})) {
            unsupported("unsupported_value", "modalities", "Only the text modality is supported.");
        }
    }
    return w;
}

// ---- responses ----

ordered_json tool_call_fragment(int index) { return ordered_json{{"index", index}}; }

}  // namespace

std::variant<WireRequest, gen::ApiError> parse_request(std::string_view body) {
    const ordered_json b = ordered_json::parse(body, nullptr, false);
    if (b.is_discarded() || !b.is_object()) {
        return gen::ApiError{
            400,
            "invalid_request_error",
            "invalid_value",
            std::nullopt,
            b.is_discarded() ? "The body is not valid JSON." : "The body must be a JSON object.",
            std::nullopt};
    }
    try {
        return parse(b);
    } catch (const Fail& f) {
        return f.error;
    }
}

gen::ApiError wire_error(gen::ApiError error, const WireRequest& wire) {
    if (error.param == "max_tokens" && wire.max_completion_tokens) {
        error.param = "max_completion_tokens";
    }
    return error;
}

ordered_json usage_json(const gen::Usage& u) {
    return {
        {"prompt_tokens", u.prompt},
        {"completion_tokens", u.completion},
        {"total_tokens", u.prompt + u.completion},
        {"prompt_tokens_details", {{"cached_tokens", u.cached}}},
        {"completion_tokens_details", {{"reasoning_tokens", u.reasoning}}}};
}

// ---- ChunkStream ----

ChunkStream::ChunkStream(std::string id, std::int64_t created, std::string model, bool include_usage) :
    id_(std::move(id)), model_(std::move(model)), created_(created), include_usage_(include_usage) {}

ordered_json ChunkStream::head() const {
    return {{"id", id_}, {"object", "chat.completion.chunk"}, {"created", created_}, {"model", model_}};
}

std::string ChunkStream::chunk(ordered_json delta, std::optional<std::string_view> finish) {
    ordered_json j = head();
    ordered_json choice{{"index", 0}};
    if (!finish && !role_sent_) {  // the first output chunk carries the role
        role_sent_ = true;
        ordered_json d{{"role", "assistant"}};
        for (auto it = delta.begin(); it != delta.end(); ++it) {
            d[it.key()] = *it;
        }
        delta = std::move(d);
    }
    choice["delta"] = std::move(delta);
    choice["logprobs"] = nullptr;
    choice["finish_reason"] = finish ? ordered_json(*finish) : ordered_json(nullptr);
    j["choices"] = ordered_json::array({std::move(choice)});
    if (include_usage_) {
        j["usage"] = nullptr;
    }
    return dump(j);
}

std::optional<std::string> ChunkStream::reasoning(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }
    return chunk({{"reasoning_content", text}});
}

std::optional<std::string> ChunkStream::content(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }
    return chunk({{"content", text}});
}

std::optional<std::string> ChunkStream::tool_call_start(const gen::ToolCallStart& s) {
    if (s.custom) {
        custom_.push_back({s.index, s.call_id, s.name});
        return std::nullopt;
    }
    ordered_json f = tool_call_fragment(s.index);
    f["id"] = s.call_id;
    f["type"] = "function";
    f["function"] = {{"name", s.name}, {"arguments", ""}};
    return chunk({{"tool_calls", ordered_json::array({std::move(f)})}});
}

std::optional<std::string> ChunkStream::tool_call_arguments(int index, std::string_view delta) {
    const auto held = [index](const Held& h) { return h.index == index; };
    if (delta.empty() || std::any_of(custom_.begin(), custom_.end(), held)) {
        return std::nullopt;
    }
    ordered_json f = tool_call_fragment(index);
    f["function"] = {{"arguments", delta}};
    return chunk({{"tool_calls", ordered_json::array({std::move(f)})}});
}

std::optional<std::string> ChunkStream::tool_call_done(int index, std::string_view input) {
    for (auto it = custom_.begin(); it != custom_.end(); ++it) {
        if (it->index == index) {
            ordered_json f = tool_call_fragment(index);
            f["id"] = it->id;
            f["type"] = "custom";
            f["custom"] = {{"name", it->name}, {"input", input}};
            custom_.erase(it);
            return chunk({{"tool_calls", ordered_json::array({std::move(f)})}});
        }
    }
    return std::nullopt;
}

std::vector<std::string> ChunkStream::finish(gen::Finish finish, const gen::Usage& usage) {
    std::vector<std::string> out{chunk(ordered_json::object(), gen::name(finish))};
    if (include_usage_) {
        ordered_json j = head();
        j["choices"] = ordered_json::array();
        j["usage"] = usage_json(usage);
        out.push_back(dump(j));
    }
    return out;
}

std::optional<std::string> ChunkStream::keepalive(std::int64_t prompt_tokens) const {
    if (!include_usage_) {
        return std::nullopt;
    }
    ordered_json j = head();
    j["choices"] = ordered_json::array();
    j["usage"] = {{"prompt_tokens", prompt_tokens}, {"completion_tokens", 0}, {"total_tokens", prompt_tokens}};
    return dump(j);
}

std::string ChunkStream::error(const gen::ApiError& e) {
    return dump(
        error_object(e.type, e.code, e.param ? std::optional<std::string_view>(*e.param) : std::nullopt, e.message));
}

// ---- Completion ----

Completion::Call* Completion::call(int index) {
    for (Call& c : calls_) {
        if (c.index == index) {
            return &c;
        }
    }
    return nullptr;
}

void Completion::tool_call_start(const gen::ToolCallStart& s) {
    calls_.push_back({s.index, s.call_id, s.name, "", s.custom, false});
}

void Completion::tool_call_arguments(int index, std::string_view delta) {
    if (Call* c = call(index)) {
        c->arguments += delta;
    }
}

void Completion::tool_call_done(int index, std::string_view input) {
    if (Call* c = call(index)) {
        c->done = true;
        if (c->custom) {
            c->arguments = input;
        }
    }
}

std::string Completion::body(
    std::string_view id,
    std::int64_t created,
    std::string_view model,
    gen::Finish finish,
    const gen::Usage& usage,
    bool thinking) const {
    ordered_json calls = ordered_json::array();
    for (const Call& c : calls_) {
        if (!c.done) {
            continue;  // an incomplete call (length) is left out
        }
        ordered_json j{{"id", c.id}};
        if (c.custom) {
            j["type"] = "custom";
            j["custom"] = {{"name", c.name}, {"input", c.arguments}};
        } else {
            j["type"] = "function";
            j["function"] = {{"name", c.name}, {"arguments", c.arguments.empty() ? "{}" : c.arguments}};
        }
        calls.push_back(std::move(j));
    }
    ordered_json message{{"role", "assistant"}};
    message["content"] = content_.empty() && !calls.empty() ? ordered_json(nullptr) : ordered_json(content_);
    if (thinking) {
        message["reasoning_content"] = reasoning_;
    }
    if (!calls.empty()) {
        message["tool_calls"] = std::move(calls);
    }
    message["refusal"] = nullptr;
    ordered_json choice{
        {"index", 0}, {"message", std::move(message)}, {"logprobs", nullptr}, {"finish_reason", gen::name(finish)}};
    return dump(
        {{"id", id},
         {"object", "chat.completion"},
         {"created", created},
         {"model", model},
         {"choices", ordered_json::array({std::move(choice)})},
         {"usage", usage_json(usage)}});
}

// ---- the route ----

namespace {

ErrorReply reply_of(const gen::ApiError& e) {
    ErrorReply r{e.status, e.type, e.code, e.param, e.message, {}};
    if (e.retry_after_s) {
        r.headers.emplace_back("Retry-After", std::to_string(*e.retry_after_s));
    }
    return r;
}

class Ids {
public:
    std::string next() {
        static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        std::string id = "chatcmpl-";
        const std::lock_guard lock(mutex_);
        std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
        for (int i = 0; i < 24; ++i) {
            id += alphabet[pick(rng_)];
        }
        return id;
    }

private:
    std::mutex mutex_;
    std::mt19937_64 rng_{std::random_device{}()};
};

class StreamSink : public gen::Sink {
public:
    StreamSink(Response& r, ChunkStream chunks, const WireRequest& wire) :
        r_(r), chunks_(std::move(chunks)), wire_(wire) {}

    bool headers() override { return r_.headers_sent() || r_.start_sse(); }
    bool keepalive(std::int64_t n) override {
        const auto k = chunks_.keepalive(n);
        return k ? r_.sse_event(*k) : r_.sse_comment("keep-alive");
    }
    bool reasoning(std::string_view t) override { return send(chunks_.reasoning(t)); }
    bool content(std::string_view t) override { return send(chunks_.content(t)); }
    bool tool_call_start(const gen::ToolCallStart& s) override { return send(chunks_.tool_call_start(s)); }
    bool tool_call_arguments(int i, std::string_view d) override { return send(chunks_.tool_call_arguments(i, d)); }
    bool tool_call_done(int i, std::string_view input) override { return send(chunks_.tool_call_done(i, input)); }
    void finish(gen::Finish f, const gen::Usage& u) override {
        if (!headers()) {
            return;
        }
        for (const std::string& c : chunks_.finish(f, u)) {
            if (!r_.sse_event(c)) {
                return;
            }
        }
        if (r_.sse_event("[DONE]")) {
            r_.finish();
        }
    }
    void error(const gen::ApiError& e, bool) override {
        const gen::ApiError w = wire_error(e, wire_);
        if (!r_.headers_sent()) {
            send_error(r_, reply_of(w));
            return;
        }
        r_.access().error_code = w.code;
        if (r_.sse_event(ChunkStream::error(w))) {
            r_.finish();
        }
        r_.abort();  // after finish: only the close
    }

private:
    bool send(const std::optional<std::string>& payload) { return !payload || r_.sse_event(*payload); }

    Response& r_;
    ChunkStream chunks_;
    const WireRequest& wire_;
};

class HeldSink : public gen::Sink {
public:
    HeldSink(Response& r, const WireRequest& wire) : held_(r), wire_(wire) {}

    bool headers() override { return held_.on_headers_due(); }
    bool keepalive(std::int64_t) override { return held_.on_keepalive_due(); }
    bool reasoning(std::string_view t) override {
        completion.reasoning(t);
        return true;
    }
    bool content(std::string_view t) override {
        completion.content(t);
        return true;
    }
    bool tool_call_start(const gen::ToolCallStart& s) override {
        completion.tool_call_start(s);
        return true;
    }
    bool tool_call_arguments(int i, std::string_view d) override {
        completion.tool_call_arguments(i, d);
        return true;
    }
    bool tool_call_done(int i, std::string_view input) override {
        completion.tool_call_done(i, input);
        return true;
    }
    void finish(gen::Finish f, const gen::Usage& u) override {
        finished = f;
        usage = u;
    }
    void error(const gen::ApiError& e, bool) override { held_.fail(reply_of(wire_error(e, wire_))); }

    Completion completion;
    std::optional<gen::Finish> finished;
    gen::Usage usage;
    HeldResponse& held() { return held_; }

private:
    HeldResponse held_;
    const WireRequest& wire_;
};

}  // namespace

void add_routes(Router& router, gen::Generation& generation, Log& log) {
    auto ids = std::make_shared<Ids>();
    router.add("POST", "/v1/chat/completions", [&generation, &log, ids](const Request& q, Response& r) {
        const std::int64_t created = std::time(nullptr);
        const std::string id = ids->next();
        auto parsed = parse_request(q.body);
        if (const auto* e = std::get_if<gen::ApiError>(&parsed)) {
            log.write(
                Level::info,
                {{"type", "request_error"},
                 {"code", e->code},
                 {"status", e->status},
                 {"message", e->message},
                 {"id", id}});
            send_error(r, reply_of(*e));
            return;
        }
        WireRequest& w = std::get<WireRequest>(parsed);
        for (const std::string& type : w.dropped_tools) {
            log.write(Level::debug, {{"type", "tool_dropped"}, {"tool_type", type}, {"id", id}});
        }
        w.request.log_id = id;
        if (w.request.stream) {
            StreamSink sink(r, ChunkStream(id, created, w.model, w.include_usage), w);
            generation.generate(w.request, sink, &r, &r.access());
            return;
        }
        HeldSink sink(r, w);
        const gen::Outcome o = generation.generate(w.request, sink, &r, &r.access());
        if (sink.finished) {
            sink.held().finish(sink.completion.body(id, created, w.model, *sink.finished, sink.usage, o.thinking));
        }
    });
}

}  // namespace ttiom::server::chat_completions
