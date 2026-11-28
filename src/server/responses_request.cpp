// SPDX-License-Identifier: Apache-2.0

#include "server/responses_request.hpp"

#include <utility>

#include "server/responses_codec.hpp"
#include "server/wire_json.hpp"

namespace ttiom::server::responses {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;
using namespace ttiom::server::wire;  // the shared accessors (wire_json.hpp)

namespace {

// Text parts (input_text, output_text, refusal) joined with no separator; image, file and audio parts are
// unsupported.
std::string text_of(const ordered_json& c, const std::string& path) {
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
        if (type == "input_text" || type == "output_text") {
            out += required_string(part, "text", p);
        } else if (type == "refusal") {
            out += required_string(part, "refusal", p);
        } else if (type == "input_image" || type == "input_file" || type == "input_audio") {
            unsupported("unsupported_value", p, "Content parts of type " + type + " are not supported.");
        } else {
            invalid(at(p, "type"), "unknown content part type " + type);
        }
    }
    return out;
}

// The message list as items arrive: consecutive assistant-side items fold into one assistant turn.
class Builder {
public:
    explicit Builder(WireRequest& w) : w_(w) {}

    void item(const ordered_json& it, const std::string& p) {
        if (!it.is_object()) {
            invalid(p, "must be an object");
        }
        std::string type;
        if (auto t = string_of(it, "type", p)) {
            type = std::move(*t);
        } else if (field(it, "role") != nullptr) {
            type = "message";
        } else {
            invalid(at(p, "type"), "is required");
        }
        if (type == "message") {
            message(it, p);
        } else if (type == "function_call" || type == "custom_tool_call") {
            const bool custom = type == "custom_tool_call";
            gen::ToolCall call;
            call.id = required_string(it, "call_id", p);
            call.name = required_string(it, "name", p);
            call.arguments = required_string(it, custom ? "input" : "arguments", p);
            call.custom = custom;
            turn().tool_calls.push_back(std::move(call));
        } else if (type == "function_call_output" || type == "custom_tool_call_output") {
            gen::Message m;
            m.role = gen::Role::tool;
            m.tool_call_id = required_string(it, "call_id", p);
            const ordered_json* output = field(it, "output");
            if (output == nullptr) {
                invalid(at(p, "output"), "is required");
            }
            m.content = text_of(*output, at(p, "output"));
            push(std::move(m));
        } else if (type == "reasoning") {
            reasoning(it, p);
        } else if (type == "compaction") {
            const auto e = string_of(it, "encrypted_content", p);
            const auto text = e && !e->empty() ? decode_compaction(*e) : std::nullopt;
            if (!text) {  // absent or empty counts as undecodable
                w_.notes.push_back({"compaction_undecodable", p});
                return;
            }
            gen::Message m;
            m.content = *text;
            push(std::move(m));
        } else if (type == "item_reference") {
            unsupported(
                "unsupported_value", p, "item_reference needs stored responses, which this server does not keep.");
        } else {
            w_.notes.push_back({"item_ignored", p + ": " + type});
        }
    }

    void finish() { end_turn(); }

    // The message the last item() is part of: the open turn's index-to-be, else the last pushed one (-1: none).
    std::int64_t message() const {
        const auto n = static_cast<std::int64_t>(w_.request.messages.size());
        return turn_ ? n : n - 1;
    }

private:
    void message(const ordered_json& it, const std::string& p) {
        const std::string role = required_string(it, "role", p);
        const ordered_json* content = field(it, "content");
        if (content == nullptr) {
            invalid(at(p, "content"), "is required");
        }
        std::string text = text_of(*content, at(p, "content"));
        if (role == "assistant") {
            turn().content += text;
            return;
        }
        gen::Message m;
        if (role == "user") {
            m.role = gen::Role::user;
        } else if (role == "system") {
            m.role = gen::Role::system;
        } else if (role == "developer") {
            m.role = gen::Role::developer;
        } else {
            invalid(at(p, "role"), "unsupported role " + role);
        }
        m.content = std::move(text);
        push(std::move(m));
    }

    void reasoning(const ordered_json& it, const std::string& p) {
        std::string text;
        if (const ordered_json* parts = array_of(it, "content", p)) {
            for (std::size_t j = 0; j < parts->size(); ++j) {
                const std::string pp = at(at(p, "content"), j);
                const ordered_json& part = (*parts)[j];
                if (!part.is_object()) {
                    invalid(pp, "must be an object");
                }
                if (required_string(part, "type", pp) == "reasoning_text") {
                    text += required_string(part, "text", pp);
                }
            }
        }
        if (text.empty()) {
            if (auto e = string_of(it, "encrypted_content", p)) {
                if (auto decoded = decode_reasoning(*e)) {
                    text = std::move(*decoded);
                } else {
                    w_.notes.push_back({"reasoning_undecodable", p});
                }
            }
        }
        if (text.empty()) {
            return;  // no reasoning, and no assistant turn of its own
        }
        turn().reasoning += text;
    }

    gen::Message& turn() {
        if (!turn_) {
            turn_.emplace();
            turn_->role = gen::Role::assistant;
        }
        return *turn_;
    }
    void end_turn() {
        if (turn_) {
            w_.request.messages.push_back(std::move(*turn_));
            turn_.reset();
        }
    }
    void push(gen::Message m) {
        end_turn();
        w_.request.messages.push_back(std::move(m));
    }

    WireRequest& w_;
    std::optional<gen::Message> turn_;
};

void tools_of(const ordered_json& tools, WireRequest& w) {
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const std::string p = at("tools", i);
        const ordered_json& t = tools[i];
        if (!t.is_object()) {
            invalid(p, "must be an object");
        }
        const std::string type = required_string(t, "type", p);
        if (type != "function" && type != "custom") {
            w.notes.push_back({"tool_dropped", type});
            continue;
        }
        gen::Tool tool;
        tool.name = required_string(t, "name", p);
        const auto description = string_of(t, "description", p);
        if (type == "function") {
            const ordered_json* params = object_of(t, "parameters", p);
            if (params != nullptr) {
                tool.parameters = *params;
            }
            const auto strict = bool_of(t, "strict", p);
            w.tools.push_back(
                {{"type", "function"},
                 {"name", tool.name},
                 {"description", or_null(description)},
                 {"parameters", params != nullptr ? *params : ordered_json(nullptr)},
                 {"strict", strict ? ordered_json(*strict) : ordered_json(nullptr)}});
        } else {
            const ordered_json* format = field(t, "format");  // a grammar that cannot be enforced
            tool.custom = true;
            w.tools.push_back(
                {{"type", "custom"},
                 {"name", tool.name},
                 {"description", or_null(description)},
                 {"format", format != nullptr ? *format : ordered_json(nullptr)}});
        }
        tool.description = description.value_or("");
        w.request.tools.push_back(std::move(tool));
    }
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
    if (type == "function" || type == "custom") {
        out.kind = Kind::named;
        out.name = required_string(c, "name", "tool_choice");
        return out;
    }
    if (type != "allowed_tools") {
        unsupported("unsupported_tool", "tool_choice", "tool_choice of type " + type + " is not supported.");
    }
    const std::string mode = required_string(c, "mode", "tool_choice");
    if (mode != "auto" && mode != "required") {
        invalid("tool_choice.mode", "must be auto or required");
    }
    const ordered_json* tools = array_of(c, "tools", "tool_choice");
    if (tools == nullptr) {
        invalid("tool_choice.tools", "is required");
    }
    out.kind = Kind::allowed;
    out.allowed_required = mode == "required";
    for (std::size_t k = 0; k < tools->size(); ++k) {
        const std::string tp = at("tool_choice.tools", k);
        if (!(*tools)[k].is_object()) {
            invalid(tp, "must be an object");
        }
        const std::string t = required_string((*tools)[k], "type", tp);
        if (t == "function" || t == "custom") {
            out.allowed.push_back(required_string((*tools)[k], "name", tp));
        }  // hosted entries name dropped tools
    }
    return out;
}

gen::ResponseFormat format_of(const ordered_json& f) {
    gen::ResponseFormat out;
    using Kind = gen::ResponseFormat::Kind;
    const std::string p = "text.format";
    const std::string type = required_string(f, "type", p);
    if (type == "text") {
        out.kind = Kind::text;
    } else if (type == "json_object") {
        out.kind = Kind::json_object;
    } else if (type == "json_schema") {
        out.kind = Kind::json_schema;
        out.name = required_string(f, "name", p);
        out.description = string_of(f, "description", p).value_or("");
        if (const ordered_json* schema = object_of(f, "schema", p)) {
            out.schema = *schema;
        }
        out.strict = bool_of(f, "strict", p).value_or(false);
    } else {
        invalid("text.format.type", "must be text, json_object or json_schema");
    }
    return out;
}

WireRequest build(const ordered_json& b, const ordered_json& history) {
    WireRequest w;
    gen::Request& r = w.request;

    // The rejections of a stateless server.
    if (field(b, "previous_response_id") != nullptr) {
        unsupported(
            "previous_response_not_found",
            "previous_response_id",
            "previous_response_id is not supported: this server keeps no responses; send the full input.");
    }
    if (bool_of(b, "background", "").value_or(false)) {
        unsupported("unsupported_value", "background", "Background responses are not supported.");
    }
    if (field(b, "conversation") != nullptr) {
        unsupported("unsupported_parameter", "conversation", "Conversations are not supported.");
    }
    if (integer_of(b, "top_logprobs").value_or(0) > 0) {
        unsupported("unsupported_value", "top_logprobs", "top_logprobs are not supported.");
    }

    w.model = string_of(b, "model", "");
    r.model = w.model;
    w.instructions = string_of(b, "instructions", "");
    if (w.instructions && !w.instructions->empty()) {
        r.messages.push_back({gen::Role::system, *w.instructions, "", {}, ""});
    }

    Builder items(w);
    if (!history.is_array()) {
        invalid("history", "must be an array");
    }
    for (std::size_t i = 0; i < history.size(); ++i) {
        items.item(history[i], at("history", i));
    }
    if (const ordered_json* input = field(b, "input")) {
        if (input->is_string()) {
            items.finish();
            r.messages.push_back({gen::Role::user, input->get<std::string>(), "", {}, ""});
            w.item_messages.push_back(static_cast<std::int64_t>(r.messages.size()) - 1);
        } else if (input->is_array()) {
            for (std::size_t i = 0; i < input->size(); ++i) {
                items.item((*input)[i], at("input", i));
                w.item_messages.push_back(items.message());
            }
        } else {
            invalid("input", "must be a string or an array of items");
        }
    }
    items.finish();

    if (const ordered_json* tools = array_of(b, "tools", "")) {
        tools_of(*tools, w);
    }
    if (const ordered_json* c = field(b, "tool_choice")) {
        r.tool_choice = tool_choice_of(*c);
        w.tool_choice = *c;
    }
    r.parallel_tool_calls = bool_of(b, "parallel_tool_calls", "");
    w.parallel_tool_calls = r.parallel_tool_calls.value_or(true);

    if (const ordered_json* reasoning = object_of(b, "reasoning", "")) {
        if (auto e = string_of(*reasoning, "effort", "reasoning")) {
            r.effort = gen::parse_effort(*e);
            if (!r.effort) {
                invalid("reasoning.effort", "must be none, minimal, low, medium, high, xhigh, max or ultra");
            }
            w.effort = std::move(e);
        }
    }

    w.max_output_tokens = integer_of(b, "max_output_tokens");
    r.max_tokens = w.max_output_tokens;
    w.max_tool_calls = integer_of(b, "max_tool_calls");  // built-in tools only: not enforced
    w.temperature = number_of(b, "temperature");
    w.top_p = number_of(b, "top_p");
    r.temperature = w.temperature;
    r.top_p = w.top_p;
    w.presence_penalty = number_of(b, "presence_penalty");
    w.frequency_penalty = number_of(b, "frequency_penalty");
    r.penalties = w.presence_penalty.value_or(0) != 0 || w.frequency_penalty.value_or(0) != 0;

    if (const ordered_json* text = object_of(b, "text", "")) {
        if (const ordered_json* f = object_of(*text, "format", "text")) {
            r.response_format = format_of(*f);
            w.text_format = *f;
        }
    }
    if (const ordered_json* include = array_of(b, "include", "")) {
        for (std::size_t k = 0; k < include->size(); ++k) {
            if (!(*include)[k].is_string()) {
                invalid(at("include", k), "must be a string");
            }
            w.include_encrypted = w.include_encrypted || (*include)[k] == "reasoning.encrypted_content";
        }
    }
    r.stream = bool_of(b, "stream", "").value_or(false);

    if (auto t = string_of(b, "truncation", "")) {  // auto acts as disabled
        w.truncation = std::move(*t);
    }
    if (const ordered_json* m = object_of(b, "metadata", "")) {
        w.metadata = *m;
    }
    w.safety_identifier = string_of(b, "safety_identifier", "");
    w.prompt_cache_key = string_of(b, "prompt_cache_key", "");
    return w;
}

}  // namespace

std::variant<ordered_json, gen::ApiError> parse_body(std::string_view body) { return parse_body_object(body); }

std::variant<WireRequest, gen::ApiError> build_request(const ordered_json& body, const ordered_json& history) {
    try {
        return build(body, history);
    } catch (const Fail& f) {
        return f.error;
    }
}

gen::ApiError wire_error(gen::ApiError error) {
    if (!error.param) {
        return error;
    }
    const std::string& p = *error.param;
    if (p.starts_with("messages")) {
        error.param = "input";
    } else if (p == "max_tokens") {
        error.param = "max_output_tokens";
    } else if (p.starts_with("response_format")) {
        error.param = "text.format";
    } else if (p == "reasoning_effort") {
        error.param = "reasoning.effort";
    }
    return error;
}

}  // namespace ttiom::server::responses
