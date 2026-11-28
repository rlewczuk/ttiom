// SPDX-License-Identifier: Apache-2.0

#pragma once

// The test-only routes POST /test/generate and /test/command over a Scheduler (never in the binary). Body: {"prompt":
// text, "stream": bool}. Streaming: from HeadersDue on, one SSE data line per RequestEvent, {"event", "ms" (since the
// handler got the Request), …}, Counted's held until the headers; the first token calls output_started(). An ending
// event before the headers is a plain response: a final 200 {"final": finish_reason}, a Failure error_for's (400
// context_length_exceeded for that kind). Non-streaming: through HeldResponse, the final as {"final": …}.

#include <atomic>
#include <chrono>
#include <nlohmann/json.hpp>
#include <string>
#include <variant>
#include <vector>

#include "server/held_response.hpp"
#include "server/http_error.hpp"
#include "server/scheduler.hpp"
#include "ttiom/protocol/version.hpp"

namespace ttiom::test::server {

namespace srv = ttiom::server;

inline const char* event_name(const srv::RequestEvent& e) {
    static constexpr const char* names[] = {
        "headers", "keepalive", "counted", "progress", "token", "final", "failure", "disconnected"};
    return names[e.index()];
}

inline std::string failure_name(srv::Failure::Kind k) {
    switch (k) {
        case srv::Failure::Kind::queue_full: return "queue_full";
        case srv::Failure::Kind::queue_timeout: return "queue_timeout";
        case srv::Failure::Kind::engine_restarting: return "engine_restarting";
        case srv::Failure::Kind::context_length_exceeded: return "context_length_exceeded";
    }
    return "";
}

inline void send_failure(srv::Response& r, const srv::Failure& f) {
    if (f.kind == srv::Failure::Kind::context_length_exceeded) {
        srv::error_response(r, 400, "invalid_request_error", "context_length_exceeded", "messages", "too long");
    } else {
        srv::send_error(r, srv::error_for(f));
    }
}

inline std::string final_json(const ttiom::protocol::FinalEvent& f) {
    return nlohmann::json{
        {"final", std::string(ttiom::protocol::name(f.finish_reason))}, {"completion_tokens", f.completion_tokens}}
        .dump();
}

// command_result, when given, receives the index of the alternative each /test/command's Scheduler::command returned
// (0 FinalEvent, 1 Failure, 2 Disconnected); -1 before.
inline void add_scheduler_test_route(
    srv::Router& router, srv::Scheduler& scheduler, std::atomic<int>* command_result = nullptr) {
    // POST /test/command: {"entry": e} → cache.get e through Scheduler::command; its final as final_json, a Failure
    // as send_failure.
    router.add("POST", "/test/command", [&scheduler, command_result](const srv::Request& q, srv::Response& r) {
        const auto body = nlohmann::json::parse(q.body);
        auto x = scheduler.command(ttiom::protocol::CacheGet{"", body.at("entry").get<std::string>()}, &r);
        if (command_result != nullptr) {
            *command_result = static_cast<int>(x.index());
        }
        if (const auto* f = std::get_if<ttiom::protocol::FinalEvent>(&x)) {
            r.send(200, "application/json", final_json(*f));
        } else if (const auto* f = std::get_if<srv::Failure>(&x)) {
            send_failure(r, *f);
        }
    });
    router.add("POST", "/test/generate", [&scheduler](const srv::Request& q, srv::Response& r) {
        const auto start = std::chrono::steady_clock::now();
        const auto body = nlohmann::json::parse(q.body);
        ttiom::protocol::Generate g;
        g.prompt = ttiom::protocol::Text{body.at("prompt").get<std::string>()};
        const bool stream = body.value("stream", false);
        srv::Handle h = scheduler.submit(g, {stream, &r, &r.access()});
        if (!stream) {
            srv::HeldResponse held(r);
            for (;;) {
                const srv::RequestEvent e = h.next();
                bool ok = true;
                if (std::holds_alternative<srv::HeadersDue>(e)) {
                    ok = held.on_headers_due();
                } else if (std::holds_alternative<srv::KeepaliveDue>(e)) {
                    ok = held.on_keepalive_due();
                } else if (const auto* f = std::get_if<ttiom::protocol::FinalEvent>(&e)) {
                    held.finish(final_json(*f));
                    return;
                } else if (const auto* x = std::get_if<srv::Failure>(&e)) {
                    if (x->kind == srv::Failure::Kind::context_length_exceeded && !r.headers_sent()) {
                        send_failure(r, *x);
                    } else {
                        held.fail(srv::error_for(
                            x->kind == srv::Failure::Kind::context_length_exceeded
                                ? srv::Failure{srv::Failure::Kind::engine_restarting}
                                : *x));
                    }
                    return;
                } else if (std::holds_alternative<srv::Disconnected>(e)) {
                    return;
                }
                if (!ok) {
                    h.cancel();
                }
            }
        }
        std::vector<nlohmann::json> held_lines;  // before the headers
        for (;;) {
            const srv::RequestEvent e = h.next();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (!r.headers_sent()) {
                if (const auto* f = std::get_if<ttiom::protocol::FinalEvent>(&e)) {
                    r.send(200, "application/json", final_json(*f));
                    return;
                }
                if (const auto* x = std::get_if<srv::Failure>(&e)) {
                    send_failure(r, *x);
                    return;
                }
            }
            if (std::holds_alternative<srv::Disconnected>(e)) {
                return;
            }
            nlohmann::json line{{"event", event_name(e)}, {"ms", ms}};
            if (const auto* k = std::get_if<srv::KeepaliveDue>(&e)) {
                line["n"] = k->n;
            } else if (const auto* c = std::get_if<srv::Counted>(&e)) {
                line["prompt_tokens"] = c->prompt_tokens;
            } else if (const auto* x = std::get_if<srv::Failure>(&e)) {
                line["kind"] = failure_name(x->kind);
                if (x->prompt_tokens) {
                    line["prompt_tokens"] = *x->prompt_tokens;
                }
            } else if (std::holds_alternative<ttiom::protocol::TokenEvent>(e)) {
                h.output_started();
            }
            bool ok = true;
            if (std::holds_alternative<srv::HeadersDue>(e)) {
                ok = r.start_sse();
                for (const auto& l : held_lines) {
                    ok = ok && r.sse_event(l.dump());
                }
                held_lines.clear();
            } else if (!r.headers_sent()) {
                held_lines.push_back(line);
                continue;
            }
            ok = ok && r.sse_event(line.dump());
            if (std::holds_alternative<ttiom::protocol::FinalEvent>(e) || std::holds_alternative<srv::Failure>(e)) {
                r.finish();
                return;
            }
            if (!ok) {
                h.cancel();
            }
        }
    });
}

}  // namespace ttiom::test::server
