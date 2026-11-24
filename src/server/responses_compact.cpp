// SPDX-License-Identifier: Apache-2.0

#include "server/responses_compact.hpp"

#include <ctime>
#include <string>
#include <utility>

#include "server/held_response.hpp"
#include "server/http_error.hpp"
#include "server/responses_codec.hpp"
#include "server/responses_render.hpp"
#include "server/responses_request.hpp"

namespace ttiom::server::responses {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;
using namespace ttiom::server::wire;  // the shared accessors (wire_json.hpp)

namespace {

std::string_view trimmed(std::string_view s) {
    constexpr std::string_view space = " \t\n\r\f\v";
    const auto b = s.find_first_not_of(space);
    if (b == std::string_view::npos) {
        return {};
    }
    return s.substr(b, s.find_last_not_of(space) - b + 1);
}

// Keeps the content only: reasoning is not part of the summary, tool calls are dropped (and logged).
class CompactSink : public gen::Sink {
public:
    CompactSink(Response& r, Log& log, Ids& ids, std::string id) : held_(r), log_(log), ids_(ids), id_(std::move(id)) {}

    bool headers() override { return held_.on_headers_due(); }
    bool keepalive(std::int64_t) override { return held_.on_keepalive_due(); }
    bool reasoning(std::string_view) override { return true; }
    bool content(std::string_view t) override {
        content_ += t;
        return true;
    }
    bool tool_call_start(const gen::ToolCallStart&) override {
        ++dropped_calls_;
        return true;
    }
    bool tool_call_arguments(int, std::string_view) override { return true; }
    bool tool_call_done(int, std::string_view) override { return true; }
    void finish(gen::Finish f, const gen::Usage& u) override {
        const std::string_view summary = trimmed(content_);
        if (summary.empty()) {
            const gen::ApiError e{
                500, "server_error", "empty_summary", std::nullopt, "The model wrote no summary.", std::nullopt};
            log_.warning(e.code, e.message, {{"id", id_}, {"status", e.status}});
            held_.fail(reply_of(e));
            return;
        }
        if (dropped_calls_ > 0) {
            log_.warning(
                "compact_tool_calls_dropped",
                "The summary's tool calls were dropped.",
                {{"id", id_}, {"count", dropped_calls_}});
        }
        if (f == gen::Finish::length) {
            log_.warning("compact_summary_truncated", "The summary hit the token limit.", {{"id", id_}});
        }
        std::string text(summary_prefix);
        text += "\n\n";
        text += summary;
        const ordered_json body{
            {"id", id_},
            {"object", "response.compaction"},
            {"created_at", std::time(nullptr)},
            {"output",
             ordered_json::array(
                 {{{"id", ids_.next("cmp_")},
                   {"type", "compaction"},
                   {"encrypted_content", encode_compaction(text)}}})},
            {"usage", usage_json(u)}};
        held_.finish(dump(body));
    }
    void error(const gen::ApiError& e, bool) override { held_.fail(reply_of(wire_error(e))); }

private:
    HeldResponse held_;
    Log& log_;
    Ids& ids_;
    std::string id_;
    std::string content_;
    int dropped_calls_ = 0;
};

void request_error(Log& log, Response& r, const gen::ApiError& e, const std::string& id) {
    log.write(
        Level::info,
        {{"type", "request_error"}, {"code", e.code}, {"status", e.status}, {"message", e.message}, {"id", id}});
    send_error(r, reply_of(e));
}

}  // namespace

void add_compact_route(Router& router, gen::Generation& generation, Log& log, const std::shared_ptr<Ids>& ids) {
    router.add("POST", "/v1/responses/compact", [&generation, &log, ids](const Request& q, Response& r) {
        const std::string id = ids->next("resp_");
        auto parsed = parse_body(q.body);
        if (const auto* e = std::get_if<gen::ApiError>(&parsed)) {
            request_error(log, r, *e, id);
            return;
        }
        const ordered_json& body = std::get<ordered_json>(parsed);
        if (field(body, "model") == nullptr) {
            request_error(
                log,
                r,
                {400,
                 "invalid_request_error",
                 "missing_required_parameter",
                 "model",
                 "Missing required parameter: 'model'.",
                 std::nullopt},
                id);
            return;
        }
        // Every other field (stream, tools, reasoning, max_output_tokens, prompt_cache_*, …) is ignored.
        ordered_json kept = ordered_json::object();
        for (const char* key : {"model", "input", "instructions", "previous_response_id"}) {
            if (body.contains(key)) {
                kept[key] = body[key];
            }
        }
        auto built = build_request(kept);
        if (const auto* e = std::get_if<gen::ApiError>(&built)) {
            request_error(log, r, *e, id);
            return;
        }
        WireRequest& w = std::get<WireRequest>(built);
        for (const Note& n : w.notes) {
            log.write(Level::debug, {{"type", n.what}, {"detail", n.detail}, {"id", id}});
        }
        w.request.log_id = id;
        w.request.messages.push_back({gen::Role::user, std::string(summarization_prompt), "", {}, ""});
        CompactSink sink(r, log, *ids, id);
        generation.generate(w.request, sink, &r, &r.access());
    });
}

}  // namespace ttiom::server::responses
