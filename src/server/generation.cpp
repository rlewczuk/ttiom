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

// A custom tool's one string parameter; its description stays on the function only, as deepseek-recipe renders it.
ordered_json custom_parameters() {
    return {
        {"type", "object"},
        {"properties", {{"input", {{"type", "string"}}}}},
        {"required", ordered_json::array({"input"})}};
}

// Codex's apply_patch as deepseek-recipe defines it for DeepSeek-V4.1-Flash (the client's description is ignored):
// src/protocol/openai/responses/request/tools.rs:369-400 at commit 935817c, MIT, Copyright (c) 2026 DeepSeek
// (THIRD_PARTY_NOTICES.md § deepseek-recipe). Its non-ASCII characters (‑ “ ” ’) are part of the text.
constexpr std::string_view apply_patch_description =
    "Use the `apply_patch` tool to edit files.\n"
    "Your patch language is a stripped‑down, file‑oriented diff format designed to be easy to parse and safe to apply. "
    "You can think of it as a high‑level envelope:\n"
    "\n"
    "*** Begin Patch\n"
    "[ one or more file sections ]\n"
    "*** End Patch\n"
    "\n"
    "Within that envelope, you get a sequence of file operations.\n"
    "You MUST include a header to specify the action you are taking.\n"
    "Each operation starts with one of three headers:\n"
    "\n"
    "*** Add File: <path> - create a new file. Every following line is a + line (the initial contents).\n"
    "*** Delete File: <path> - remove an existing file. Nothing follows.\n"
    "*** Update File: <path> - patch an existing file in place (optionally with a rename).\n"
    "\n"
    "May be immediately followed by *** Move to: <new path> if you want to rename the file.\n"
    "Then one or more “hunks”, each introduced by @@ (optionally followed by a hunk header).\n"
    "Within a hunk each line starts with:\n"
    "\n"
    "For instructions on [context_before] and [context_after]:\n"
    "- By default, show 3 lines of code immediately above and 3 lines immediately below each change. If a change is "
    "within 3 lines of a previous change, do NOT duplicate the first change’s [context_after] lines in the second "
    "change’s [context_before] lines.\n"
    "- If 3 lines of context is insufficient to uniquely identify the snippet of code within the file, use the @@ "
    "operator to indicate the class or function to which the snippet belongs. For instance, we might have:\n"
    "@@ class BaseClass\n"
    "[3 lines of pre-context]\n"
    "- [old_code]\n"
    "+ [new_code]\n"
    "[3 lines of post-context]\n"
    "\n"
    "- If a code block is repeated so many times in a class or function such that even a single `@@` statement and 3 "
    "lines of context cannot uniquely identify the snippet of code, you can use multiple `@@` statements to jump to "
    "the right context. For instance:\n"
    "\n"
    "@@ class BaseClass\n"
    "@@ \t def method():\n"
    "[3 lines of pre-context]\n"
    "- [old_code]\n"
    "+ [new_code]\n"
    "[3 lines of post-context]\n"
    "\n"
    "The full grammar definition is below:\n"
    "Patch := Begin { FileOp } End\n"
    "Begin := \"*** Begin Patch\" NEWLINE\n"
    "End := \"*** End Patch\" NEWLINE\n"
    "FileOp := AddFile | DeleteFile | UpdateFile\n"
    "AddFile := \"*** Add File: \" path NEWLINE { \"+\" line NEWLINE }\n"
    "DeleteFile := \"*** Delete File: \" path NEWLINE\n"
    "UpdateFile := \"*** Update File: \" path NEWLINE [ MoveTo ] { Hunk }\n"
    "MoveTo := \"*** Move to: \" newPath NEWLINE\n"
    "Hunk := \"@@\" [ header ] NEWLINE { HunkLine } [ \"*** End of File\" NEWLINE ]\n"
    "HunkLine := (\" \" | \"-\" | \"+\") text NEWLINE\n"
    "\n"
    "A full patch can combine several operations:\n"
    "\n"
    "*** Begin Patch\n"
    "*** Add File: hello.txt\n"
    "+Hello world\n"
    "*** Update File: src/app.py\n"
    "*** Move to: src/main.py\n"
    "@@ def greet():\n"
    "-print(\"Hi\")\n"
    "+print(\"Hello, world!\")\n"
    "*** Delete File: obsolete.txt\n"
    "*** End Patch\n"
    "\n"
    "It is important to remember:\n"
    "\n"
    "- You must include a header with your intended action (Add/Delete/Update)\n"
    "- You must prefix new lines with `+` even when creating a new file\n"
    "- File references can only be relative, NEVER ABSOLUTE.\n";

ordered_json apply_patch_parameters() {
    return {
        {"type", "object"},
        {"additionalProperties", false},
        {"properties",
         {{"input",
           {{"type", "string"},
            {"description",
             "The entire contents of the apply_patch command (the *** Begin Patch ... *** End Patch envelope)."}}}}},
        {"required", ordered_json::array({"input"})}};
}

ordered_json chat_tool(const Tool& t) {
    if (t.custom && t.name == "apply_patch") {
        return {
            {"type", "function"},
            {"function",
             {{"name", t.name},
              {"description", std::string(apply_patch_description)},
              {"parameters", apply_patch_parameters()}}}};
    }
    ordered_json f{{"name", t.name}};
    if (!t.description.empty()) {
        f["description"] = t.description;
    }
    if (t.custom) {
        f["parameters"] = custom_parameters();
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
    out.prefix = m.role == Role::assistant && m.prefix;
    return out;
}

// A custom call's input from its buffered arguments: the string `input`, else the raw text.
std::string custom_input(const std::string& arguments) {
    // Model output, not client JSON: only a top-level member is read (no copy, no dump), destruction is iterative.
    const auto j = nlohmann::json::parse(arguments, nullptr, false);
    if (j.is_object()) {
        if (const auto it = j.find("input"); it != j.end() && it->is_string()) {
            return it->get<std::string>();
        }
    }
    return arguments;
}

// An incomplete custom call's input so far: its arguments fragment closed with `}` or `"}` (the parser's fragments
// never end mid-escape), then as custom_input.
std::string partial_custom_input(const std::string& arguments) {
    for (const char* tail : {"}", "\"}"}) {
        // Model output: as custom_input, no unbounded recursion over the value.
        const auto j = nlohmann::json::parse(arguments + tail, nullptr, false);
        if (j.is_object()) {
            if (const auto it = j.find("input"); it != j.end() && it->is_string()) {
                return it->get<std::string>();
            }
        }
    }
    return custom_input(arguments);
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

ordered_json final_cache_json(const p::FinalCache& c) {
    ordered_json j = ordered_json::object();  // docs/ENGINE-JSONL.md's final.cache: entry and expires_at optional
    if (c.entry) {
        j["entry"] = *c.entry;
    }
    j["dropped_tokens"] = c.dropped_tokens;
    j["stored_tokens"] = c.stored_tokens;
    if (c.expires_at) {
        j["expires_at"] = *c.expires_at;
    }
    return j;
}

std::size_t code_points(std::string_view s) {
    return static_cast<std::size_t>(std::count_if(s.begin(), s.end(), [](char c) { return (c & 0xC0) != 0x80; }));
}

// generate.cache: the identities, the end of history and the segment map, kinds by name; a tool name over the
// protocol's 256 code points is left out, as is a segment's message index of -1.
p::GenerateCache generate_cache(const CacheIdentity& id, const chat::Rendered& rendered) {
    constexpr std::size_t max_tool = 256;
    p::GenerateCache c;
    c.entry = id.entry;
    c.group = id.group;
    c.parent = id.parent;
    c.ttl_s = id.ttl_s;
    c.history_end = rendered.history_end;
    // The harness's marks at their messages' ends (-1: the Anchor). One left without a place (no Anchor, or a message
    // with only the header before it) is left out.
    const std::int64_t floor =
        !rendered.segments.empty() && rendered.segments.front().kind == chat::Segment::Kind::header
            ? rendered.segments.front().end
            : 0;
    for (const std::int64_t m : id.marks) {
        std::int64_t end = -1;
        if (m < 0) {
            end = rendered.anchor.value_or(-1);
        } else if (static_cast<std::size_t>(m) < rendered.message_ends.size()) {
            end = rendered.message_ends[static_cast<std::size_t>(m)];
        }
        if (end > floor) {
            c.marks.push_back(end);
        }
    }
    std::sort(c.marks.begin(), c.marks.end());
    c.marks.erase(std::unique(c.marks.begin(), c.marks.end()), c.marks.end());
    for (const chat::Segment& s : rendered.segments) {
        p::Segment w;
        w.end = s.end;
        w.kind = std::string(chat::name(s.kind));
        if (s.message >= 0) {
            w.message = s.message;
        }
        if (!s.tool.empty() && code_points(s.tool) <= max_tool) {
            w.tool = s.tool;
        }
        c.segments.push_back(std::move(w));
    }
    return c;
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
    log_cache_(log_cache(config)),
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

    // The Output Constraint's parts (spec § Selection): none after an open prefix; calls with tools declared (after
    // the allowed_tools filter); json when no unconstrained call can occur.
    const auto rendered_tool = [&](const Tool& t) {
        return choice.kind != ToolChoice::Kind::allowed ||
               std::find(choice.allowed.begin(), choice.allowed.end(), t.name) != choice.allowed.end();
    };
    const bool open_prefix = r.messages.back().role == Role::assistant && r.messages.back().prefix;
    const bool tools_declared = std::any_of(r.tools.begin(), r.tools.end(), rendered_tool);
    const bool calls_on = config_.get_bool("constraints.tool_calls") && !open_prefix && tools_declared;
    const bool json_on = config_.get_bool("constraints.response_format") && !open_prefix &&
                         r.response_format.kind != ResponseFormat::Kind::text &&
                         (!tools_declared || choice.kind == ToolChoice::Kind::none || calls_on);

    if (forced && thinking && !calls_on) {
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
        temperature = config_.get_number("sampling.thinking.temperature");
        top_p = std::max(top_p, config_.get_number("sampling.thinking.min_top_p"));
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
        g.max_tokens = r.max_tokens;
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
        // allowed_tools: the prompt lists only the allowed tools; a call outside the set is still caught on output.
        if (rendered_tool(t)) {
            c.tools.push_back(chat_tool(t));
        }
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
    switch (r.response_format.kind) {
        case ResponseFormat::Kind::text: break;
        case ResponseFormat::Kind::json_object: c.response_format.kind = chat::ResponseFormat::Kind::json_object; break;
        case ResponseFormat::Kind::json_schema:
            c.response_format = {chat::ResponseFormat::Kind::json_schema, r.response_format.schema};
            break;
    }
    out.json_output = r.response_format.kind != ResponseFormat::Kind::text;
    c.constrain_calls = calls_on;
    c.constrain_json = json_on;

    chat::Rendered rendered;
    try {
        rendered = chat::render(c);
    } catch (const chat::RenderError& e) {
        return invalid_value(e.param, e.what());
    }
    if (r.cache.entry && !open_prefix) {
        out.chat = std::make_shared<const chat::Chat>(std::move(c));
    }
    const chat::Chat& rendered_chat = out.chat ? *out.chat : c;
    g.cache = generate_cache(r.cache, rendered);
    if (log_cache_ != LogCache::off) {  // what classify_break reads of the render
        auto kept = std::make_shared<chat::Rendered>();
        kept->prompt = rendered.prompt;
        kept->segments = rendered.segments;
        out.render = std::move(kept);
    }
    g.prompt = std::move(rendered.prompt);
    out.start = std::move(rendered.start);
    if (!calls_on && !json_on) {
        return out;
    }

    chat::OutputConstraint k;
    k.reasoning = out.start.kind == chat::Start::Kind::reasoning;
    if (json_on) {
        k.json = r.response_format.kind == ResponseFormat::Kind::json_object ? ordered_json{{"type", "object"}}
                                                                             : rendered_chat.response_format.schema;
    }
    if (calls_on) {
        switch (choice.kind) {
            case ToolChoice::Kind::auto_: k.calls = chat::OutputConstraint::Calls::optional; break;
            case ToolChoice::Kind::none: k.calls = chat::OutputConstraint::Calls::none; break;
            case ToolChoice::Kind::required:
            case ToolChoice::Kind::named: k.calls = chat::OutputConstraint::Calls::required; break;
            case ToolChoice::Kind::allowed:
                k.calls = choice.allowed_required ? chat::OutputConstraint::Calls::required
                                                  : chat::OutputConstraint::Calls::optional;
                break;
        }
    }
    if (k.calls != chat::OutputConstraint::Calls::none) {
        // The parser's allowed set, so the grammar admits no call that would come back as text.
        for (chat::ConstraintTool& t : rendered.tools) {
            if (!out.allowed || out.allowed->contains(t.name)) {
                k.tools.push_back(std::move(t));
            }
        }
    }
    if (k.calls != chat::OutputConstraint::Calls::none && choice.kind == ToolChoice::Kind::named) {
        k.first_tool = choice.name;
    }
    k.single_invoke = out.single_call;
    try {
        g.grammar = chat::output_grammar(k);
    } catch (const std::invalid_argument& e) {
        return invalid_value(k.json ? "response_format" : "tools", e.what());
    }
    out.constraint = std::move(k);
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
    out.usage.thinking = pr.thinking;
    EngineObserver observer;
    if (log_cache_ != LogCache::off) {
        observer =
            [record = std::make_shared<CacheRecord>(
                 log_, log_cache_, log_text_, pr.render, pr.generate.cache ? pr.generate.cache->entry : std::nullopt)](
                const EngineEvent& event) { record->observe(event); };
    }
    Handle handle =
        scheduler_.submit(pr.generate, {r.stream, disconnect, access, std::move(observer), pr.chat != nullptr});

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
    // The produced turn as the sink got it, for the render check: reasoning, content and the complete calls.
    Message turn{Role::assistant};
    std::map<int, ToolCall> turn_calls;  // the sink's index → the call so far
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
    bool reasoning_open = pr.start.kind == chat::Start::Kind::reasoning;
    const auto end_reasoning = [&] {
        if (!reasoning_open) {
            return true;
        }
        reasoning_open = false;
        start_output();
        return alive(sink.reasoning_end());
    };
    const auto content = [&](std::string_view text) {
        if (text.empty()) {
            return true;
        }
        if (!end_reasoning()) {
            return false;
        }
        start_output();
        turn.content += text;
        return alive(sink.content(text));
    };
    const auto deliver = [&]() -> bool {
        for (chat::OutputEvent& ev : events) {
            bool ok = true;
            if (auto* d = std::get_if<chat::ReasoningDelta>(&ev)) {
                start_output();
                turn.reasoning += d->text;
                ok = alive(sink.reasoning(d->text));
            } else if (auto* d = std::get_if<chat::ContentDelta>(&ev)) {
                ok = content(fence ? fence->push(d->text) : d->text);
            } else if (auto* s = std::get_if<chat::CallStart>(&ev)) {
                std::string qualified = s->ns.empty() ? s->name : s->ns + "::" + s->name;
                const Call call{next_index++, pr.custom_tools.contains(qualified)};
                calls[s->index] = call;
                start_output();
                ToolCall& t = turn_calls[call.index];
                t = {new_call_id(), qualified, "", call.custom};
                ok = end_reasoning() &&
                     alive(sink.tool_call_start({call.index, t.id, std::move(qualified), call.custom}));
            } else if (auto* a = std::get_if<chat::ArgsDelta>(&ev)) {
                const Call& call = calls.at(a->index);
                if (!call.custom) {
                    turn_calls[call.index].arguments += a->text;
                }
                ok = call.custom || alive(sink.tool_call_arguments(call.index, a->text));
            } else if (auto* d = std::get_if<chat::CallDone>(&ev)) {
                const Call& call = calls.at(d->index);
                if (d->complete) {
                    any_done = true;
                    ToolCall& t = turn_calls[call.index];
                    if (call.custom) {
                        t.arguments = custom_input(d->arguments);
                    } else if (t.arguments.empty()) {
                        t.arguments = "{}";  // as Chat Completions sends it
                    }
                    turn.tool_calls.push_back(t);
                    ok = alive(sink.tool_call_done(call.index, call.custom ? t.arguments : ""));
                } else {
                    ok = alive(
                        sink.tool_call_incomplete(call.index, call.custom ? partial_custom_input(d->arguments) : ""));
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
        // Field by field: usage.cache's tier and restore_ms came with the admission progress.
        out.usage.prompt = f.prompt_tokens;
        out.usage.completion = f.completion_tokens;
        out.usage.reasoning = parser.summary().reasoning_tokens;
        out.usage.cached = f.cached_tokens;
        out.usage.cache.final = f.cache ? final_cache_json(*f.cache) : ordered_json(nullptr);
        out.queue_ms = f.timings.queue_ms;
        out.prefill_ms = f.timings.prefill_ms;
        out.decode_ms = f.timings.decode_ms;
        if (access != nullptr) {
            access->prompt_tokens = out.usage.prompt;
            access->cached_tokens = out.usage.cached;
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
            // Gone before the response's end: its next prompt will not hold this turn. A client that leaves once it
            // has the whole response (a held one's usual close) still gets its turn checked.
            const bool gone = disconnect != nullptr && disconnect->gone();
            if (!end_reasoning()) {
                return out;
            }
            sink.finish(*out.finish, out.usage);
            if (handle.check_due()) {
                if (gone) {
                    handle.decline_check();
                } else {
                    render_check(handle, pr, turn, *f);
                }
            }
            return out;
        } else if (const auto* failure = std::get_if<Failure>(&event)) {
            end_error(api_error(*failure), headers_sent);
            return out;
        } else if (std::holds_alternative<Disconnected>(event)) {
            out.client_gone = true;
            return out;
        } else if (const auto* progress = std::get_if<p::ProgressEvent>(&event); progress && progress->cache) {
            // The admission's lookup (a requeued generate's later admission wins).
            const p::ProgressCache& c = *progress->cache;
            out.usage.cache.tier =
                c.tier ? std::optional<std::string>(std::string(p::name(*c.tier))) : std::optional<std::string>();
            out.usage.cache.restore_ms = c.restore_ms;
            if (access != nullptr) {
                access->cache_tier = out.usage.cache.tier;
                access->restore_ms = c.restore_ms;
            }
        }
        // Counted and other progress: nothing for the sink.
    }
}

void Generation::render_check(Handle& handle, const Prepared& pr, const Message& turn, const p::FinalEvent& f) {
    // The next prompt's defaults: no turn instruction. Mode, effort, tools and drop_thinking stay the Request's.
    chat::Chat next = *pr.chat;
    const auto at = static_cast<std::size_t>(next.messages.size());
    chat::Message produced = chat_message(turn);
    next.messages.push_back(produced);
    next.messages.push_back(chat::Message{chat::Role::user, {chat::Block{chat::Block::Kind::text, ""}}});
    next.tool_choice = {};
    next.response_format = {};
    next.constrain_calls = false;
    next.constrain_json = false;
    chat::Rendered rendered;
    try {
        rendered = chat::render(next);
    } catch (const chat::RenderError& e) {
        handle.decline_check();
        log_render_check_failed(log_, f.id, "render_error", e.what());
        return;
    }
    const std::int64_t from = pr.generate.cache->history_end.value_or(0);  // generate_cache always sets it
    const std::int64_t to = rendered.message_ends.at(at);
    const auto& parts = std::get<p::Parts>(rendered.prompt).parts;
    if (from > to || std::cmp_greater(to, parts.size())) {
        handle.decline_check();
        log_render_check_failed(log_, f.id, "render_error", "the next render does not hold the sent history");
        return;
    }
    p::Parts slice;
    slice.parts.assign(parts.begin() + from, parts.begin() + to);
    const std::string entry = pr.generate.cache->entry.value_or("");
    const CheckAnswer answer = handle.check_render({"", entry, std::move(slice)});
    log_render_check(
        log_,
        log_cache_,
        log_text_,
        {f.id, entry, f.prompt_tokens, f.completion_tokens, rendered, from, produced},
        answer);
}

std::variant<Counted, ApiError> Generation::count(const Request& r, DisconnectSignal* disconnect) {
    auto prepared = prepare(r);
    if (auto* e = std::get_if<ApiError>(&prepared)) {
        log_error(*e, r.log_id);
        return *e;
    }
    auto result = scheduler_.count(std::get<Prepared>(prepared).generate.prompt, disconnect);
    if (const auto* c = std::get_if<Counted>(&result)) {
        return *c;
    }
    if (std::holds_alternative<Disconnected>(result)) {
        return ApiError{499, "", "client_disconnected", std::nullopt, "The client disconnected.", std::nullopt};
    }
    ApiError e;
    if (const auto* f = std::get_if<Failure>(&result)) {
        if (f->kind == Failure::Kind::context_length_exceeded && f->prompt_tokens) {
            return Counted{*f->prompt_tokens};  // the input-token endpoint reports N above the context too
        }
        e = api_error(*f);
    } else {
        const auto& final = std::get<p::FinalEvent>(result);
        if (final.error && final.error->code == p::ErrorCode::context_length_exceeded) {
            return Counted{final.prompt_tokens};
        }
        e = api_error(final);
    }
    log_error(e, r.log_id);
    return e;
}

}  // namespace ttiom::server::generation
