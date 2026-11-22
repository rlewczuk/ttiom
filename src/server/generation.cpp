// SPDX-License-Identifier: Apache-2.0

#include "server/generation.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <sstream>
#include <utility>

#include "server/json_fence.hpp"
#include "ttiom/chat/output_parser.hpp"
#include "ttiom/chat/template.hpp"

namespace ttiom::server::generation {

namespace p = ttiom::protocol;
using nlohmann::ordered_json;

namespace {

constexpr std::array<std::pair<std::string_view, Effort>, 8> effort_names{{
    {"none", Effort::none},
    {"minimal", Effort::minimal},
    {"low", Effort::low},
    {"medium", Effort::medium},
    {"high", Effort::high},
    {"xhigh", Effort::xhigh},
    {"max", Effort::max},
    {"ultra", Effort::ultra},
}};

int effort_value(Effort e) {
    switch (e) {
        case Effort::none: return 0;
        case Effort::minimal:
        case Effort::low: return 50;
        case Effort::medium:
        case Effort::high:
        case Effort::xhigh: return 75;
        case Effort::max:
        case Effort::ultra: return 100;
    }
    return 75;
}

std::string number_text(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

chat::Role chat_role(Role r) {
    switch (r) {
        case Role::system:
        case Role::developer: return chat::Role::system;
        case Role::user: return chat::Role::user;
        case Role::assistant: return chat::Role::assistant;
        case Role::tool: return chat::Role::tool;
    }
    return chat::Role::user;
}

ordered_json custom_parameters(const std::string& description) {
    ordered_json input{{"type", "string"}};
    if (!description.empty()) {
        input["description"] = description;
    }
    return {
        {"type", "object"},
        {"properties", {{"input", std::move(input)}}},
        {"required", ordered_json::array({"input"})}};
}

ordered_json chat_tool(const Tool& t) {
    ordered_json f{{"name", t.name}};
    if (!t.description.empty()) {
        f["description"] = t.description;
    }
    if (t.custom) {
        f["parameters"] = custom_parameters(t.description);
    } else if (!t.parameters.is_null()) {
        f["parameters"] = t.parameters;
    }
    return {{"type", "function"}, {"function", std::move(f)}};
}

chat::Message chat_message(const Message& m) {
    chat::Message out{chat_role(m.role)};
    out.content = {chat::Block{chat::Block::Kind::text, m.content}};
    if (m.role == Role::assistant) {
        out.reasoning = m.reasoning;
        for (const ToolCall& c : m.tool_calls) {
            out.tool_calls.push_back(
                chat::ToolCall{c.id, c.name, "", c.custom ? ordered_json{{"input", c.arguments}}.dump() : c.arguments});
        }
    }
    out.tool_call_id = m.tool_call_id;
    return out;
}

// A custom call's input from its buffered arguments: the string `input`, else the raw text.
std::string custom_input(const std::string& arguments) {
    const auto j = nlohmann::json::parse(arguments, nullptr, false);
    if (j.is_object()) {
        if (const auto it = j.find("input"); it != j.end() && it->is_string()) {
            return it->get<std::string>();
        }
    }
    return arguments;
}

// L from the engine's context_length_exceeded message, "prompt: N tokens reach the context of L"
// (docs/ENGINE-JSONL.md § Error codes): the final carries no other copy of it.
int context_from_message(const std::string& message) {
    const std::string_view marker = "context of ";
    const std::size_t at = message.rfind(marker);
    if (at == std::string::npos) {
        return 0;
    }
    try {
        return std::stoi(message.substr(at + marker.size()));
    } catch (const std::exception&) {
        return 0;
    }
}

ApiError context_error(int context_length, std::int64_t prompt_tokens) {
    return {
        400,
        "invalid_request_error",
        "context_length_exceeded",
        "messages",
        "This model's maximum context length is " + std::to_string(context_length) +
            " tokens. However, your messages resulted in " + std::to_string(prompt_tokens) +
            " tokens. Please reduce the length of the messages.",
        std::nullopt};
}

}  // namespace

std::optional<Effort> parse_effort(std::string_view s) {
    for (const auto& [n, e] : effort_names) {
        if (n == s) {
            return e;
        }
    }
    return std::nullopt;
}

std::string_view name(Finish f) {
    switch (f) {
        case Finish::stop: return "stop";
        case Finish::length: return "length";
        case Finish::tool_calls: return "tool_calls";
    }
    return "stop";
}

// ---- errors ----

ApiError model_not_found(std::string_view model) {
    return {
        404,
        "invalid_request_error",
        "model_not_found",
        "model",
        "The model `" + std::string(model) + "` does not exist or you do not have access to it.",
        std::nullopt};
}

ApiError invalid_value(std::string param, std::string message) {
    return {400, "invalid_request_error", "invalid_value", std::move(param), std::move(message), std::nullopt};
}

ApiError api_error(const Failure& f) {
    if (f.kind == Failure::Kind::context_length_exceeded) {
        if (f.prompt_tokens) {
            return context_error(f.context_length, *f.prompt_tokens);
        }
        return {
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
            "This model's maximum context length is " + std::to_string(f.context_length) +
                " tokens. However, your messages resulted in a prompt line of " + std::to_string(f.line_bytes) +
                " bytes, over the engine's limit of " + std::to_string(f.max_line_bytes) +
                " bytes. Please reduce the length of the messages.",
            std::nullopt};
    }
    const ErrorReply r = error_for(f);
    return {r.status, r.type, r.code, r.param, r.message, 10};
}

ApiError api_error(const p::FinalEvent& f) {
    const p::ErrorCode code = f.error ? f.error->code : p::ErrorCode::unknown;
    const std::string message = f.error ? f.error->message : "finish_reason " + std::string(p::name(f.finish_reason));
    switch (code) {
        case p::ErrorCode::context_length_exceeded:
            return context_error(context_from_message(message), f.prompt_tokens);
        case p::ErrorCode::backend_error:
        case p::ErrorCode::step_timeout:
        case p::ErrorCode::startup_failed:
            return {
                503,
                "server_error",
                "engine_restarting",
                std::nullopt,
                "The engine failed (" + std::string(p::name(code)) + ": " + message + "); retry later.",
                10};
        default:
            return {
                500,
                "server_error",
                "internal_error",
                std::nullopt,
                "The engine rejected the request (" + std::string(p::name(code)) + ": " + message + ").",
                std::nullopt};
    }
}

// ---- Generation ----

Generation::Generation(const Config& config, Scheduler& scheduler, Log& log) :
    config_(config),
    scheduler_(scheduler),
    log_(log),
    log_text_(config.get_string("log.traffic") != "off"),
    rng_(std::random_device{}()) {}

std::variant<Prepared, ApiError> Generation::prepare(const Request& r) const {
    // Model.
    if (r.model) {
        const std::vector<std::string> aliases = config_.get_strings("model.aliases");
        if (*r.model != config_.get_string("model.id") &&
            std::find(aliases.begin(), aliases.end(), *r.model) == aliases.end()) {
            return model_not_found(*r.model);
        }
    }

    // Validation.
    if (r.messages.empty()) {
        return invalid_value("messages", "messages must not be empty");
    }
    std::set<std::string> tool_names;
    for (const Tool& t : r.tools) {
        if (!tool_names.insert(t.name).second) {
            return invalid_value("tools", "two tools are named " + t.name);
        }
    }
    const ToolChoice& choice = r.tool_choice;
    if (choice.kind == ToolChoice::Kind::allowed) {
        for (const std::string& n : choice.allowed) {
            if (!tool_names.contains(n)) {
                return invalid_value("tool_choice", "allowed_tools names an undeclared tool: " + n);
            }
        }
    }
    std::vector<std::string> stop;
    std::copy_if(
        r.stop.begin(), r.stop.end(), std::back_inserter(stop), [](const std::string& s) { return !s.empty(); });
    if (stop.size() > p::max_stop_strings) {
        return invalid_value(
            "stop",
            "at most " + std::to_string(p::max_stop_strings) + " stop strings are allowed, got " +
                std::to_string(stop.size()));
    }
    if (r.max_tokens && *r.max_tokens < 1) {
        return invalid_value("max_tokens", "max_tokens must be at least 1, got " + std::to_string(*r.max_tokens));
    }
    if (r.temperature && !(*r.temperature >= 0 && *r.temperature <= 2)) {
        return invalid_value("temperature", "temperature must be within [0, 2], got " + number_text(*r.temperature));
    }
    if (r.top_p && !(*r.top_p >= 0 && *r.top_p <= 1)) {
        return invalid_value("top_p", "top_p must be within [0, 1], got " + number_text(*r.top_p));
    }

    // Mode and effort.
    const Effort default_effort = parse_effort(config_.get_string("defaults.effort")).value_or(Effort::high);
    bool thinking = false;
    Effort effort = default_effort;
    if (r.thinking) {
        thinking = *r.thinking;
        if (r.effort && *r.effort != Effort::none) {
            effort = *r.effort;
        }
    } else if (r.effort) {
        thinking = *r.effort != Effort::none;
        effort = *r.effort;
    } else {
        thinking = config_.get_bool("defaults.thinking");
    }
    const bool forced = choice.kind == ToolChoice::Kind::required || choice.kind == ToolChoice::Kind::named ||
                        (choice.kind == ToolChoice::Kind::allowed && choice.allowed_required);
    if (forced && thinking) {
        thinking = false;
        log_.write(Level::debug, {{"type", "forced_chat_mode"}, {"id", r.log_id}});
    }

    Prepared out;
    out.thinking = thinking;
    out.effort = thinking ? effort_value(effort) : 0;
    p::Generate& g = out.generate;

    // Sampling.
    const double default_t = config_.get_number("defaults.temperature");
    const double default_p = config_.get_number("defaults.top_p");
    double temperature = r.temperature.value_or(default_t);
    double top_p = r.top_p.value_or(default_p);
    if (thinking && config_.get_bool("sampling.thinking_overrides")) {
        temperature = default_t;
        top_p = std::max(top_p, 0.95);
    }
    if (top_p == 0) {  // the engine takes (0, 1]
        temperature = 0;
        top_p = 1;
    }
    g.temperature = temperature;
    g.top_p = top_p;
    if (r.penalties) {
        log_.write(Level::debug, {{"type", "penalties_ignored"}, {"id", r.log_id}});
    }

    // max_tokens, stop, seed.
    if (r.max_tokens) {
        g.max_tokens = *r.max_tokens;
    } else if (!thinking) {
        g.max_tokens = config_.get_int("defaults.max_tokens.chat");
    } else {
        g.max_tokens = config_.get_int(out.effort == 100 ? "defaults.max_tokens.max" : "defaults.max_tokens.thinking");
    }
    g.stop = std::move(stop);
    g.seed = r.seed;

    // The chat.
    chat::Chat c;
    c.mode = thinking ? chat::Mode::thinking : chat::Mode::chat;
    c.effort = thinking ? out.effort : 75;
    for (const Message& m : r.messages) {
        c.messages.push_back(chat_message(m));
    }
    for (const Tool& t : r.tools) {
        c.tools.push_back(chat_tool(t));
        if (t.custom) {
            out.custom_tools.insert(t.name);
        }
    }
    switch (choice.kind) {
        case ToolChoice::Kind::auto_: break;
        case ToolChoice::Kind::none:
            c.tool_choice.kind = chat::ToolChoice::Kind::none;
            out.allowed = std::set<std::string>{};
            break;
        case ToolChoice::Kind::required: c.tool_choice.kind = chat::ToolChoice::Kind::required; break;
        case ToolChoice::Kind::named:
            c.tool_choice = {chat::ToolChoice::Kind::named, choice.name};
            out.allowed = std::set<std::string>{choice.name};
            break;
        case ToolChoice::Kind::allowed:
            if (choice.allowed_required) {
                c.tool_choice.kind = chat::ToolChoice::Kind::required;
            }
            out.allowed = std::set<std::string>(choice.allowed.begin(), choice.allowed.end());
            break;
    }
    out.single_call = r.parallel_tool_calls == false;
    c.parallel_tool_calls = !out.single_call;
    switch (r.response_format.kind) {
        case ResponseFormat::Kind::text: break;
        case ResponseFormat::Kind::json_object: c.response_format.kind = chat::ResponseFormat::Kind::json_object; break;
        case ResponseFormat::Kind::json_schema:
            c.response_format = {chat::ResponseFormat::Kind::json_schema, r.response_format.schema};
            break;
    }
    out.json_output = r.response_format.kind != ResponseFormat::Kind::text;

    try {
        chat::Rendered rendered = chat::render(c);
        g.prompt = std::move(rendered.prompt);
        out.start = std::move(rendered.start);
    } catch (const chat::RenderError& e) {
        return invalid_value(e.param, e.what());
    }
    return out;
}

std::string Generation::new_call_id() {
    static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    std::string id = "call_";
    const std::lock_guard lock(rng_mutex_);
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    for (int i = 0; i < 24; ++i) {
        id += alphabet[pick(rng_)];
    }
    return id;
}

void Generation::log_error(const ApiError& e, const std::string& log_id) {
    if (e.status >= 500) {
        log_.warning(e.code, e.message, {{"id", log_id}, {"status", e.status}});
    } else {
        log_.write(
            Level::info,
            {{"type", "request_error"},
             {"code", e.code},
             {"status", e.status},
             {"message", e.message},
             {"id", log_id}});
    }
}

Outcome Generation::generate(const Request& r, Sink& sink, DisconnectSignal* disconnect, AccessRecord* access) {
    Outcome out;
    const auto end_error = [&](const ApiError& e, bool headers_sent) {
        log_error(e, r.log_id);
        sink.error(e, headers_sent);
        out.error_code = e.code;
        if (access != nullptr) {
            access->error_code = e.code;
        }
    };
    auto prepared = prepare(r);
    if (auto* e = std::get_if<ApiError>(&prepared)) {
        end_error(*e, false);
        return out;
    }
    const Prepared& pr = std::get<Prepared>(prepared);
    out.thinking = pr.thinking;
    Handle handle = scheduler_.submit(pr.generate, {r.stream, disconnect, access});

    chat::OutputParser parser({pr.start, pr.allowed, pr.single_call});
    std::optional<JsonFence> fence;
    if (pr.json_output) {
        fence.emplace();
    }
    struct Call {
        int index;
        bool custom;
    };
    std::map<int, Call> calls;  // the parser's index → the sink's
    int next_index = 0;
    bool headers_sent = false, output_started = false, any_done = false;
    std::vector<chat::OutputEvent> events;

    // A sink call's result; false: cancel once, and the caller returns at once.
    const auto alive = [&](bool ok) {
        if (!ok) {
            out.client_gone = true;
            handle.cancel();
        }
        return ok;
    };
    const auto start_output = [&] {
        if (!output_started) {
            output_started = true;
            handle.output_started();
        }
    };
    const auto content = [&](std::string_view text) {
        if (text.empty()) {
            return true;
        }
        start_output();
        return alive(sink.content(text));
    };
    const auto deliver = [&]() -> bool {
        for (chat::OutputEvent& ev : events) {
            bool ok = true;
            if (auto* d = std::get_if<chat::ReasoningDelta>(&ev)) {
                start_output();
                ok = alive(sink.reasoning(d->text));
            } else if (auto* d = std::get_if<chat::ContentDelta>(&ev)) {
                ok = content(fence ? fence->push(d->text) : d->text);
            } else if (auto* s = std::get_if<chat::CallStart>(&ev)) {
                std::string qualified = s->ns.empty() ? s->name : s->ns + "::" + s->name;
                const Call call{next_index++, pr.custom_tools.contains(qualified)};
                calls[s->index] = call;
                start_output();
                ok = alive(sink.tool_call_start({call.index, new_call_id(), std::move(qualified), call.custom}));
            } else if (auto* a = std::get_if<chat::ArgsDelta>(&ev)) {
                const Call& call = calls.at(a->index);
                ok = call.custom || alive(sink.tool_call_arguments(call.index, a->text));
            } else if (auto* d = std::get_if<chat::CallDone>(&ev)) {
                const Call& call = calls.at(d->index);
                if (d->complete) {
                    any_done = true;
                    ok = alive(sink.tool_call_done(call.index, call.custom ? custom_input(d->arguments) : ""));
                }
            } else if (auto* w = std::get_if<chat::Warning>(&ev)) {
                log_.warning(w->code, w->detail, {{"id", r.log_id}});
            }
            if (!ok) {
                return false;
            }
        }
        events.clear();
        return true;
    };
    const auto record = [&](const p::FinalEvent& f) {
        out.usage = {f.prompt_tokens, f.completion_tokens, parser.summary().reasoning_tokens, 0};
        out.queue_ms = f.timings.queue_ms;
        out.prefill_ms = f.timings.prefill_ms;
        out.decode_ms = f.timings.decode_ms;
        if (access != nullptr) {
            access->prompt_tokens = out.usage.prompt;
            access->completion_tokens = out.usage.completion;
            access->reasoning_tokens = out.usage.reasoning;
            access->prefill_ms = out.prefill_ms;
            access->decode_ms = out.decode_ms;
        }
    };

    for (;;) {
        RequestEvent event = handle.next();
        if (std::holds_alternative<HeadersDue>(event)) {
            headers_sent = true;
            if (!alive(sink.headers())) {
                return out;
            }
        } else if (std::holds_alternative<KeepaliveDue>(event)) {
            if (!alive(sink.keepalive(handle.prompt_tokens().value_or(0)))) {
                return out;
            }
        } else if (const auto* token = std::get_if<p::TokenEvent>(&event)) {
            parser.push(*token, events);
            if (!deliver()) {
                return out;
            }
        } else if (const auto* f = std::get_if<p::FinalEvent>(&event)) {
            record(*f);
            if (f->finish_reason != p::FinishReason::stop && f->finish_reason != p::FinishReason::length) {
                end_error(api_error(*f), headers_sent);
                return out;
            }
            const bool length = f->finish_reason == p::FinishReason::length;
            parser.finish(length, events);
            out.usage.reasoning = parser.summary().reasoning_tokens;
            if (access != nullptr) {
                access->reasoning_tokens = out.usage.reasoning;
            }
            if (!deliver()) {
                return out;
            }
            if (fence) {
                JsonFence::End end = fence->finish();
                if (!content(end.rest)) {
                    return out;
                }
                if (!end.valid) {
                    nlohmann::ordered_json fields = {{"id", r.log_id}};
                    if (log_text_) {  // output text is logged only with log.traffic http or all
                        fields["output"] = end.content;
                    }
                    log_.warning("response_format_invalid", "the output is not valid JSON", std::move(fields));
                }
            }
            out.finish = length ? Finish::length : any_done ? Finish::tool_calls : Finish::stop;
            if (access != nullptr) {
                access->finish_reason = name(*out.finish);
            }
            sink.finish(*out.finish, out.usage);
            return out;
        } else if (const auto* failure = std::get_if<Failure>(&event)) {
            end_error(api_error(*failure), headers_sent);
            return out;
        } else if (std::holds_alternative<Disconnected>(event)) {
            out.client_gone = true;
            return out;
        }
        // Counted and progress: nothing for the sink.
    }
}

std::variant<std::int64_t, ApiError> Generation::count(const Request& r, DisconnectSignal* disconnect) {
    auto prepared = prepare(r);
    if (auto* e = std::get_if<ApiError>(&prepared)) {
        log_error(*e, r.log_id);
        return *e;
    }
    auto result = scheduler_.count(std::get<Prepared>(prepared).generate.prompt, disconnect);
    if (const auto* c = std::get_if<Counted>(&result)) {
        return c->prompt_tokens;
    }
    if (std::holds_alternative<Disconnected>(result)) {
        return ApiError{499, "", "client_disconnected", std::nullopt, "The client disconnected.", std::nullopt};
    }
    ApiError e;
    if (const auto* f = std::get_if<Failure>(&result)) {
        if (f->kind == Failure::Kind::context_length_exceeded && f->prompt_tokens) {
            return *f->prompt_tokens;  // the input-token endpoint reports N above the context too
        }
        e = api_error(*f);
    } else {
        const auto& final = std::get<p::FinalEvent>(result);
        if (final.error && final.error->code == p::ErrorCode::context_length_exceeded) {
            return final.prompt_tokens;
        }
        e = api_error(final);
    }
    log_error(e, r.log_id);
    return e;
}

}  // namespace ttiom::server::generation
