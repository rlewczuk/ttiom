// SPDX-License-Identifier: Apache-2.0

#include "server/responses_render.hpp"

#include <utility>

#include "server/cache_api.hpp"
#include "server/responses_codec.hpp"

namespace ttiom::server::responses {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;

ordered_json usage_json(const gen::Usage& u) {
    return {
        {"input_tokens", u.prompt},
        {"output_tokens", u.completion},
        {"total_tokens", u.prompt + u.completion},
        {"input_tokens_details", {{"cached_tokens", u.cached}}},
        {"output_tokens_details", {{"reasoning_tokens", u.reasoning}}}};
}

namespace {

ordered_json output_text(std::string_view text) {
    return {
        {"type", "output_text"},
        {"text", text},
        {"annotations", ordered_json::array()},
        {"logprobs", ordered_json::array()}};
}

}  // namespace

ordered_json message_item(std::string_view id, std::string_view text, std::string_view status) {
    return {
        {"id", id},
        {"type", "message"},
        {"status", status},
        {"role", "assistant"},
        {"content", ordered_json::array({output_text(text)})}};
}

Responder::Responder(
    const WireRequest& wire,
    std::string model,
    std::int64_t created_at,
    Dialect dialect,
    NewId new_id,
    bool compress_reasoning) :
    wire_(wire),
    model_(std::move(model)),
    created_at_(created_at),
    dialect_(dialect),
    new_id_(std::move(new_id)),
    compress_reasoning_(compress_reasoning),
    incomplete_details_(nullptr),
    error_(nullptr) {
    id_ = new_id_("resp_");
}

ordered_json Responder::response_json() const {
    ordered_json output = ordered_json::array();
    for (const ordered_json& item : output_) {
        output.push_back(item);
    }
    const auto number = [](const std::optional<double>& v, double d) { return v.value_or(d); };
    const auto integer = [](const std::optional<std::int64_t>& v) {
        return v ? ordered_json(*v) : ordered_json(nullptr);
    };
    const auto string = [](const std::optional<std::string>& v) {
        return v ? ordered_json(*v) : ordered_json(nullptr);
    };
    ordered_json j{
        {"id", id_},
        {"object", "response"},
        {"created_at", created_at_},
        {"completed_at", integer(completed_at_)},
        {"status", status_},
        {"incomplete_details", incomplete_details_},
        {"model", model_},
        {"previous_response_id", nullptr},
        {"instructions", string(wire_.instructions)},
        {"output", std::move(output)},
        {"error", error_},
        {"tools", wire_.tools},
        {"tool_choice", wire_.tool_choice},
        {"truncation", wire_.truncation},
        {"parallel_tool_calls", wire_.parallel_tool_calls},
        {"text", {{"format", wire_.text_format}}},
        {"top_p", number(wire_.top_p, 1.0)},
        {"presence_penalty", number(wire_.presence_penalty, 0.0)},
        {"frequency_penalty", number(wire_.frequency_penalty, 0.0)},
        {"top_logprobs", 0},
        {"temperature", number(wire_.temperature, 1.0)},
        {"reasoning", {{"effort", string(wire_.effort)}, {"summary", nullptr}}},
        {"usage", usage_ ? usage_json(*usage_) : ordered_json(nullptr)},
        {"max_output_tokens", integer(wire_.max_output_tokens)},
        {"max_tool_calls", integer(wire_.max_tool_calls)},
        {"store", false},
        {"background", false},
        {"service_tier", "default"},
        {"metadata", wire_.metadata},
        {"safety_identifier", string(wire_.safety_identifier)},
        {"prompt_cache_key", string(wire_.prompt_cache_key)}};
    if (usage_) {  // finished: never on response.failed or before the end
        if (ordered_json c = cache::response_object(wire_.request.cache, *usage_); !c.is_null()) {
            j["ttiom:cache"] = std::move(c);
        }
    }
    return j;
}

ordered_json Responder::lifecycle() const { return {{"response", response_json()}}; }

void Responder::start(std::vector<Event>& out) {
    if (!started_) {
        started_ = true;
        emit(out, "response.created", lifecycle());
        emit(out, "response.in_progress", lifecycle());
    }
}

void Responder::emit(std::vector<Event>& out, std::string type, ordered_json fields) {
    start(out);
    ordered_json data{{"type", type}, {"sequence_number", sequence_++}};
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        data[it.key()] = std::move(*it);
    }
    out.push_back({std::move(type), std::move(data)});
}

std::string_view Responder::item_id() const { return output_.back()["id"].get_ref<const std::string&>(); }

ordered_json Responder::part(Kind kind, std::string_view text) const {
    if (kind == Kind::reasoning) {
        return {{"type", "reasoning_text"}, {"text", text}};
    }
    return output_text(text);
}

void Responder::open(std::vector<Event>& out, Kind kind, ordered_json item, int call_index) {
    start(out);  // response.created goes out with an empty output
    output_.push_back(std::move(item));
    open_ = Open{kind, call_index, ""};
    emit(out, "response.output_item.added", {{"output_index", output_index()}, {"item", output_.back()}});
    if (kind == Kind::reasoning || kind == Kind::message) {
        emit(
            out,
            "response.content_part.added",
            {{"item_id", item_id()}, {"output_index", output_index()}, {"content_index", 0}, {"part", part(kind, "")}});
    }
}

void Responder::close(std::vector<Event>& out, std::string_view status, std::string_view input) {
    if (!open_) {
        return;
    }
    const Open o = std::move(*open_);
    open_.reset();
    ordered_json& item = output_.back();
    if (o.kind == Kind::message) {
        item = message_item(item["id"].get<std::string>(), o.text, status);  // the shape COMPACT renders too
    } else {
        item["status"] = status;
    }
    const ordered_json where{{"item_id", item_id()}, {"output_index", output_index()}};
    const auto with = [&where](ordered_json extra) {
        ordered_json j = where;
        for (auto it = extra.begin(); it != extra.end(); ++it) {
            j[it.key()] = std::move(*it);
        }
        return j;
    };
    switch (o.kind) {
        case Kind::reasoning:
        case Kind::message: {
            const bool reasoning = o.kind == Kind::reasoning;
            if (reasoning) {
                item["content"] = ordered_json::array({part(o.kind, o.text)});
                if (wire_.include_encrypted) {
                    item["encrypted_content"] = encode_reasoning(o.text, compress_reasoning_);
                }
            }
            const std::string done = !reasoning                    ? "response.output_text.done"
                                     : dialect_ == Dialect::openai ? "response.reasoning_text.done"
                                                                   : "response.reasoning.done";
            ordered_json fields = with({{"content_index", 0}, {"text", o.text}});
            if (!reasoning) {
                fields["logprobs"] = ordered_json::array();
            }
            emit(out, done, std::move(fields));
            emit(out, "response.content_part.done", with({{"content_index", 0}, {"part", part(o.kind, o.text)}}));
            break;
        }
        case Kind::function_call:
            item["arguments"] = o.text;
            emit(out, "response.function_call_arguments.done", with({{"name", item["name"]}, {"arguments", o.text}}));
            break;
        case Kind::custom_tool_call:
            item["input"] = input;
            if (!input.empty()) {
                emit(out, "response.custom_tool_call_input.delta", with({{"delta", input}}));
            }
            emit(out, "response.custom_tool_call_input.done", with({{"input", input}}));
            break;
    }
    emit(out, "response.output_item.done", {{"output_index", output_index()}, {"item", item}});
}

std::vector<Event> Responder::reasoning(std::string_view text) {
    std::vector<Event> out;
    if (text.empty()) {
        return out;
    }
    if (!open_ || open_->kind != Kind::reasoning) {
        close(out, "completed");
        reasoned_ = true;
        open(
            out,
            Kind::reasoning,
            {{"id", new_id_("rs_")},
             {"type", "reasoning"},
             {"status", "in_progress"},
             {"summary", ordered_json::array()},
             {"content", ordered_json::array()}});
    }
    open_->text += text;  // NOLINT(bugprone-unchecked-optional-access): open, or opened just above
    emit(
        out,
        dialect_ == Dialect::openai ? "response.reasoning_text.delta" : "response.reasoning.delta",
        {{"item_id", item_id()}, {"output_index", output_index()}, {"content_index", 0}, {"delta", text}});
    return out;
}

std::vector<Event> Responder::reasoning_end() {
    std::vector<Event> out;
    if (reasoned_) {
        return out;
    }
    reasoned_ = true;
    start(out);
    output_.push_back(
        {{"id", new_id_("rs_")},
         {"type", "reasoning"},
         {"status", "in_progress"},
         {"summary", ordered_json::array()},
         {"content", ordered_json::array()}});
    emit(out, "response.output_item.added", {{"output_index", output_index()}, {"item", output_.back()}});
    ordered_json& item = output_.back();
    item["status"] = "completed";
    if (wire_.include_encrypted) {
        item["encrypted_content"] = encode_reasoning("", compress_reasoning_);
    }
    emit(out, "response.output_item.done", {{"output_index", output_index()}, {"item", item}});
    return out;
}

std::vector<Event> Responder::content(std::string_view text) {
    std::vector<Event> out;
    if (text.empty()) {
        return out;
    }
    if (!open_ || open_->kind != Kind::message) {
        close(out, "completed");
        ordered_json item = message_item(new_id_("msg_"), "", "in_progress");
        item["content"] = ordered_json::array();  // output_item.added carries no part yet
        open(out, Kind::message, std::move(item));
    }
    open_->text += text;  // NOLINT(bugprone-unchecked-optional-access): open, or opened just above
    emit(
        out,
        "response.output_text.delta",
        {{"item_id", item_id()},
         {"output_index", output_index()},
         {"content_index", 0},
         {"delta", text},
         {"logprobs", ordered_json::array()}});
    return out;
}

std::vector<Event> Responder::tool_call_start(const gen::ToolCallStart& s) {
    std::vector<Event> out;
    close(out, "completed");
    if (s.custom) {
        open(
            out,
            Kind::custom_tool_call,
            {{"id", new_id_("ctc_")},
             {"type", "custom_tool_call"},
             {"status", "in_progress"},
             {"call_id", s.call_id},
             {"name", s.name},
             {"input", ""}},
            s.index);
    } else {
        open(
            out,
            Kind::function_call,
            {{"id", new_id_("fc_")},
             {"type", "function_call"},
             {"status", "in_progress"},
             {"call_id", s.call_id},
             {"name", s.name},
             {"arguments", ""}},
            s.index);
    }
    return out;
}

std::vector<Event> Responder::tool_call_arguments(int index, std::string_view delta) {
    std::vector<Event> out;
    if (delta.empty() || !open_ || open_->call_index != index || open_->kind != Kind::function_call) {
        return out;
    }
    open_->text += delta;
    emit(
        out,
        "response.function_call_arguments.delta",
        {{"item_id", item_id()}, {"output_index", output_index()}, {"delta", delta}});
    return out;
}

std::vector<Event> Responder::tool_call_done(int index, std::string_view input) {
    std::vector<Event> out;
    if (open_ && open_->call_index == index) {
        close(out, "completed", input);
    }
    return out;
}

std::vector<Event> Responder::tool_call_incomplete(int index, std::string_view input) {
    std::vector<Event> out;
    if (open_ && open_->call_index == index) {
        close(out, "incomplete", input);
    }
    return out;
}

std::vector<Event> Responder::finish(gen::Finish finish, const gen::Usage& usage, std::int64_t completed_at) {
    std::vector<Event> out;
    start(out);
    const bool length = finish == gen::Finish::length;
    close(out, length ? "incomplete" : "completed");
    usage_ = usage;
    if (length) {
        status_ = "incomplete";
        incomplete_details_ = {{"reason", "max_output_tokens"}};
    } else {
        status_ = "completed";
        completed_at_ = completed_at;
    }
    emit(out, length ? "response.incomplete" : "response.completed", lifecycle());
    return out;
}

std::vector<Event> Responder::error(const gen::ApiError& e) {
    std::vector<Event> out;
    start(out);
    if (open_) {  // the output so far
        ordered_json& item = output_.back();
        item["status"] = "incomplete";
        if (open_->kind == Kind::message) {
            item = message_item(item["id"].get<std::string>(), open_->text, "incomplete");
        } else if (open_->kind == Kind::reasoning) {
            item["content"] = ordered_json::array({part(open_->kind, open_->text)});
        } else if (open_->kind == Kind::function_call) {
            item["arguments"] = open_->text;
        }
        open_.reset();
    }
    const ordered_json param = e.param ? ordered_json(*e.param) : ordered_json(nullptr);
    emit(
        out,
        "error",
        {{"code", e.code},
         {"message", e.message},
         {"param", param},
         {"error", {{"type", e.type}, {"code", e.code}, {"message", e.message}, {"param", param}}}});
    status_ = "failed";
    error_ = {{"code", e.code}, {"message", e.message}};
    emit(out, "response.failed", lifecycle());
    return out;
}

}  // namespace ttiom::server::responses
