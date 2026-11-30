// SPDX-License-Identifier: Apache-2.0

#include "server/responses_api.hpp"

#include <ctime>
#include <memory>
#include <utility>

#include "server/cache_api.hpp"
#include "server/cache_identity.hpp"
#include "server/held_response.hpp"
#include "server/http_error.hpp"
#include "server/responses_compact.hpp"
#include "server/responses_render.hpp"
#include "server/responses_request.hpp"
#include "server/scheduler.hpp"
#include "server/wire_json.hpp"

namespace ttiom::server::responses {

namespace gen = ttiom::server::generation;
using nlohmann::ordered_json;
using namespace ttiom::server::wire;  // the shared accessors (wire_json.hpp)

namespace {

class StreamSink : public gen::Sink {
public:
    StreamSink(Response& r, Responder& responder) : r_(r), responder_(responder) {}

    bool headers() override { return r_.headers_sent() || r_.start_sse(); }
    bool keepalive(std::int64_t) override { return r_.sse_comment("keep-alive"); }
    bool reasoning(std::string_view t) override { return send(responder_.reasoning(t)); }
    bool content(std::string_view t) override { return send(responder_.content(t)); }
    bool tool_call_start(const gen::ToolCallStart& s) override { return send(responder_.tool_call_start(s)); }
    bool tool_call_arguments(int i, std::string_view d) override { return send(responder_.tool_call_arguments(i, d)); }
    bool tool_call_done(int i, std::string_view input) override { return send(responder_.tool_call_done(i, input)); }
    bool tool_call_incomplete(int i, std::string_view input) override {
        return send(responder_.tool_call_incomplete(i, input));
    }
    bool reasoning_end() override { return send(responder_.reasoning_end()); }
    void finish(gen::Finish f, const gen::Usage& u) override {
        if (send(responder_.finish(f, u, std::time(nullptr)))) {
            r_.finish();
        }
    }
    void error(const gen::ApiError& e, bool) override {
        const gen::ApiError w = wire_error(e);
        if (!r_.headers_sent()) {
            send_error(r_, reply_of(w));
            return;
        }
        r_.access().error_code = w.code;
        if (send(responder_.error(w))) {
            r_.finish();
        }
        r_.abort();  // after finish: only the close
    }

private:
    bool send(const std::vector<Event>& events) {
        if (events.empty()) {
            return true;
        }
        if (!headers()) {
            return false;
        }
        for (const Event& e : events) {
            if (!r_.sse_event(dump(e.data), e.type)) {
                return false;
            }
        }
        return true;
    }

    Response& r_;
    Responder& responder_;
};

class HeldSink : public gen::Sink {
public:
    HeldSink(Response& r, Responder& responder) : held_(r), responder_(responder) {}

    bool headers() override { return held_.on_headers_due(); }
    bool keepalive(std::int64_t) override { return held_.on_keepalive_due(); }
    bool reasoning(std::string_view t) override { return keep(responder_.reasoning(t)); }
    bool content(std::string_view t) override { return keep(responder_.content(t)); }
    bool tool_call_start(const gen::ToolCallStart& s) override { return keep(responder_.tool_call_start(s)); }
    bool tool_call_arguments(int i, std::string_view d) override { return keep(responder_.tool_call_arguments(i, d)); }
    bool tool_call_done(int i, std::string_view input) override { return keep(responder_.tool_call_done(i, input)); }
    bool tool_call_incomplete(int i, std::string_view input) override {
        return keep(responder_.tool_call_incomplete(i, input));
    }
    bool reasoning_end() override { return keep(responder_.reasoning_end()); }
    void finish(gen::Finish f, const gen::Usage& u) override {
        responder_.finish(f, u, std::time(nullptr));
        held_.finish(dump(responder_.response_json()));
    }
    void error(const gen::ApiError& e, bool) override { held_.fail(reply_of(wire_error(e))); }

private:
    static bool keep(const std::vector<Event>&) { return true; }  // the body is rendered at the end

    HeldResponse held_;
    Responder& responder_;
};

void request_error(Log& log, Response& r, const gen::ApiError& e, const std::string& id) {
    log.write(
        Level::info,
        {{"type", "request_error"}, {"code", e.code}, {"status", e.status}, {"message", e.message}, {"id", id}});
    send_error(r, reply_of(e));
}

// The body built, its notes logged, and with `identity` its Prompt Cache identity resolved; none after a 400 was
// sent.
std::optional<WireRequest> wire_request(const Request& q, Response& r, Log& log, const std::string& id, bool identity) {
    auto body = parse_body(q.body);
    if (const auto* e = std::get_if<gen::ApiError>(&body)) {
        request_error(log, r, *e, id);
        return std::nullopt;
    }
    auto built = build_request(std::get<ordered_json>(body));
    if (const auto* e = std::get_if<gen::ApiError>(&built)) {
        request_error(log, r, *e, id);
        return std::nullopt;
    }
    WireRequest& w = std::get<WireRequest>(built);
    for (const Note& n : w.notes) {
        log.write(Level::debug, {{"type", n.what}, {"detail", n.detail}, {"id", id}});
    }
    if (identity) {
        std::vector<std::string> ignored;
        auto resolved = cache::resolve_identity(std::get<ordered_json>(body), q, &ignored);
        if (const auto* e = std::get_if<gen::ApiError>(&resolved)) {
            request_error(log, r, *e, id);
            return std::nullopt;
        }
        for (const std::string& source : ignored) {
            log.write(Level::debug, {{"type", "cache_identity_ignored"}, {"id", id}, {"source", source}});
        }
        w.request.cache = std::get<gen::CacheIdentity>(std::move(resolved));
        if (const auto e = cache::request_field(std::get<ordered_json>(body), q, w.item_messages, w.request.cache)) {
            request_error(log, r, *e, id);
            return std::nullopt;
        }
    }
    w.request.log_id = id;
    // cppcheck-suppress returnStdMoveLocal // w is a reference into built, which only the move does not copy
    return std::move(w);
}

void stateless(const Request&, Response& r) {
    error_response(
        r, 404, "invalid_request_error", "not_found", std::nullopt, "This server keeps no responses (stateless).");
}

}  // namespace

void add_routes(Router& router, gen::Generation& generation, const Config& config, Log& log) {
    auto ids = std::make_shared<Ids>();
    const std::string model_id = config.get_string("model.id");
    const Dialect dialect =
        config.get_string("responses.dialect") == "openresponses" ? Dialect::openresponses : Dialect::openai;
    const bool compress_reasoning = config.get_bool("responses.compress_reasoning");

    router.add(
        "POST",
        "/v1/responses",
        [&generation, &log, ids, model_id, dialect, compress_reasoning](const Request& q, Response& r) {
            const std::int64_t created = std::time(nullptr);
            const std::string id = ids->next("resp_");
            auto w = wire_request(q, r, log, id, true);
            if (!w) {
                return;
            }
            bool first = true;  // the response's own id is the log id
            const NewId new_id = [&](std::string_view prefix) {
                if (first) {
                    first = false;
                    // NOLINTNEXTLINE(performance-no-automatic-move): a copy of the captured id, which is used again
                    return id;
                }
                return ids->next(prefix);
            };
            Responder responder(*w, w->model.value_or(model_id), created, dialect, new_id, compress_reasoning);
            if (w->request.stream) {
                StreamSink sink(r, responder);
                generation.generate(w->request, sink, &r, &r.access());
                return;
            }
            HeldSink sink(r, responder);
            generation.generate(w->request, sink, &r, &r.access());
        });

    router.add("POST", "/v1/responses/input_tokens", [&generation, &log, ids](const Request& q, Response& r) {
        const std::string id = ids->next("resp_");
        auto w = wire_request(q, r, log, id, true);  // ttiom:cache validated like /v1/responses'
        if (!w) {
            return;
        }
        auto n = generation.count(w->request, &r);
        if (const auto* e = std::get_if<gen::ApiError>(&n)) {
            if (e->status != 499) {  // 499: the client is gone
                send_error(r, reply_of(wire_error(*e)));
            }
            return;
        }
        r.send(
            200,
            "application/json",
            dump(
                {{"object", "response.input_tokens"},
                 {"input_tokens", std::get<Counted>(n).prompt_tokens},
                 {"input_tokens_details", {{"cached_tokens", std::get<Counted>(n).cached_tokens}}}}));
    });

    add_compact_route(router, generation, log, ids);

    for (const char* method : {"GET", "DELETE"}) {
        router.add(method, "/v1/responses/{id}", stateless);
    }
    router.add("POST", "/v1/responses/{id}/cancel", stateless);
    router.add("GET", "/v1/responses/{id}/input_items", stateless);
}

}  // namespace ttiom::server::responses
