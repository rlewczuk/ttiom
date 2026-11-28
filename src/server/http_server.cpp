// SPDX-License-Identifier: Apache-2.0

#include "server/http_server.hpp"

#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cerrno>
#include <condition_variable>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>

namespace ttiom::server {

using nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double body_rate = 16 * 1024;                // bytes/s: the body deadline's rule (uWebSockets)
constexpr auto close_drain = std::chrono::seconds(1);  // the close procedure's discard of unread input
constexpr std::size_t read_size = std::size_t{16} * 1024;

Clock::duration ticks(std::chrono::duration<double> d) { return std::chrono::duration_cast<Clock::duration>(d); }

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

}  // namespace

std::optional<std::string_view> Request::header(std::string_view name) const {
    for (const auto& [n, v] : headers) {
        if (http::iequals(n, name)) {
            return v;
        }
    }
    return std::nullopt;
}

struct Server::Impl {
    struct Listener {
        ListenerSpec spec;
        int fd = -1;
        std::uint16_t port = 0;
        std::thread thread;
    };
    struct Slot {
        std::thread thread;
        Transport* transport = nullptr;
        bool idle = false;
    };

    Impl(Log& l, HttpSettings s, Router r) : log(l), settings(std::move(s)), router(std::move(r)) {}

    void accept_loop(Listener& listener);
    void overloaded(int fd, const Listener& listener, std::uint64_t conn);
    void run_connection(
        std::uint64_t id, int fd, const Listener& listener, std::string client, Clock::time_point accepted);
    void reap();
    void access_line(
        std::uint64_t conn,
        std::string_view method,
        std::string_view path,
        const Response& r,
        const AccessRecord& a,
        std::string_view client,
        std::string_view scheme,
        double ms) const;

    // The registry: an interrupt() and the owner's unregister both run under `mutex`, and the owner
    // unregisters before its Transport (and fd) is destroyed, so no interrupt() reaches a reused fd.
    bool register_transport(std::uint64_t id, Transport* t);
    void unregister_transport(std::uint64_t id);
    bool set_idle(std::uint64_t id, bool idle);  // false: stopping, close instead of waiting

    Log& log;
    HttpSettings settings;
    Router router;
    std::vector<Listener> listeners;
    int stop_fd = -1;
    std::atomic<bool> stopping{false};
    std::mutex control;  // start, stop_accepting, close_all
    bool started = false, accept_stopped = false;

    std::mutex mutex;
    std::condition_variable ended;
    std::map<std::uint64_t, Slot> conns;
    std::vector<std::thread> finished;
    bool closing = false;
    std::uint64_t next_conn = 0;
};

namespace {

// One accepted connection on its own thread.
class Connection {
public:
    Connection(
        Server::Impl& server,
        std::uint64_t id,
        std::unique_ptr<Transport> transport,
        std::string scheme,
        std::string client) :
        s_(server), id_(id), t_(std::move(transport)), scheme_(std::move(scheme)), client_(std::move(client)) {}

    void run(Clock::time_point accepted);

private:
    enum class Body : std::uint8_t { ok, too_large, bad, trailers_too_large, timeout, closed };
    struct Clocked {  // the body deadline (HttpContext.h:245): P after the headers, moved on at 16 KiB/s × P
        Deadline deadline;
        double since = 0;
    };

    Io fill(Deadline deadline, std::size_t* got = nullptr);
    Body read_body(const http::Framing& framing, std::string& body, Clock::time_point headers_done);
    // An answer of HTTP's own; false: the connection closes after it.
    bool reject(
        const http::Head* head,
        int status,
        std::string_view type,
        std::string_view code,
        std::string_view message,
        bool keep_alive,
        Clock::time_point since);
    void traffic_in(const http::Head* head, std::string_view body);
    // false: close the connection (then `drain`: the close procedure, else at once)
    bool serve_one(Clock::time_point header_deadline, bool& drain);
    void close_procedure();
    ResponseContext context(bool http10, bool keep_alive);

    Server::Impl& s_;
    std::uint64_t id_;
    std::unique_ptr<Transport> t_;
    std::string scheme_, client_;
    std::string buf_;
};

Io Connection::fill(Deadline deadline, std::size_t* got) {
    char tmp[read_size];
    std::size_t n = 0;
    const Io r = t_->read(tmp, n, deadline);
    if (r == Io::ok) {
        buf_.append(tmp, n);
    }
    if (got != nullptr) {
        *got = r == Io::ok ? n : 0;
    }
    return r;
}

ResponseContext Connection::context(bool http10, bool keep_alive) {
    ResponseContext c;
    c.transport = t_.get();
    c.log = &s_.log;
    c.send_timeout = s_.settings.send_timeout;
    c.conn = id_;
    c.http10 = http10;
    c.keep_alive = keep_alive && !http10;
    c.stopping = &s_.stopping;
    c.traffic = s_.settings.traffic;
    return c;
}

void Connection::traffic_in(const http::Head* head, std::string_view body) {
    if (!s_.settings.traffic) {
        return;
    }
    s_.log.always(
        {{"type", "traffic"},
         {"conn", id_},
         {"dir", "in"},
         {"method", head != nullptr ? head->method : ""},
         {"path", head != nullptr ? head->path : ""},
         {"headers", head != nullptr ? traffic_headers(head->headers) : ordered_json::array()},
         {"body", body}});
}

bool Connection::reject(
    const http::Head* head,
    int status,
    std::string_view type,
    std::string_view code,
    std::string_view message,
    bool keep_alive,
    Clock::time_point since) {
    traffic_in(head, "");
    Response r(context(head != nullptr && head->http10, keep_alive));
    error_response(r, status, type, code, std::nullopt, message);
    r.end();
    s_.access_line(
        id_,
        head != nullptr ? head->method : "",
        head != nullptr ? head->path : "",
        r,
        r.access(),
        client_,
        scheme_,
        ms_since(since));
    return !r.closes();
}

Connection::Body Connection::read_body(
    const http::Framing& framing, std::string& body, Clock::time_point headers_done) {
    const double p = s_.settings.header_timeout.count();
    const double step = std::max(1.0, body_rate * p);
    Clocked clock{headers_done + ticks(s_.settings.header_timeout)};
    const auto arrived = [&](std::size_t n) {
        clock.since += static_cast<double>(n);
        if (clock.since >= step) {
            clock.deadline = Clock::now() + ticks(s_.settings.header_timeout);
            clock.since = 0;
        }
    };
    const auto more = [&]() -> Body {
        std::size_t got = 0;
        const Io r = fill(clock.deadline, &got);
        if (r == Io::timeout) {
            return Body::timeout;
        }
        if (r != Io::ok) {
            return Body::closed;
        }
        arrived(got);
        return Body::ok;
    };
    arrived(buf_.size());  // what came with the headers
    switch (framing.kind) {
        case http::Framing::Kind::none: return Body::ok;
        case http::Framing::Kind::length: {
            if (framing.length > s_.settings.body_bytes) {
                return Body::too_large;
            }
            const auto n = static_cast<std::size_t>(framing.length);
            while (buf_.size() < n) {
                if (const Body b = more(); b != Body::ok) {
                    return b;
                }
            }
            body.assign(buf_, 0, n);
            buf_.erase(0, n);
            return Body::ok;
        }
        case http::Framing::Kind::chunked: {
            http::ChunkDecoder decoder;
            for (;;) {
                std::size_t pos = 0;
                const auto r = decoder.feed(buf_, pos, body, s_.settings.body_bytes);
                buf_.erase(0, pos);
                switch (r) {
                    case http::ChunkDecoder::Result::done: return Body::ok;
                    case http::ChunkDecoder::Result::bad: return Body::bad;
                    case http::ChunkDecoder::Result::too_large: return Body::too_large;
                    case http::ChunkDecoder::Result::trailers_too_large: return Body::trailers_too_large;
                    case http::ChunkDecoder::Result::need_more: break;
                }
                if (const Body b = more(); b != Body::ok) {
                    return b;
                }
            }
        }
    }
    return Body::ok;
}

void Connection::close_procedure() {
    t_->close_write();
    const Deadline until = Clock::now() + close_drain;
    for (;;) {
        buf_.clear();
        if (fill(until) != Io::ok) {
            return;
        }
    }
}

bool Connection::serve_one(Clock::time_point header_deadline, bool& drain) {
    drain = true;
    // The header block.
    http::HeadScan scan;
    for (;;) {
        scan = http::scan_head(buf_);
        if (scan.status == http::HeadScan::Status::complete) {
            break;
        }
        if (scan.status == http::HeadScan::Status::too_large) {
            reject(
                nullptr,
                431,
                "invalid_request_error",
                "headers_too_large",
                "Request header fields too large",
                false,
                Clock::now());
            return false;
        }
        const Io r = fill(header_deadline);
        if (r == Io::timeout) {
            reject(nullptr, 408, "invalid_request_error", "request_timeout", "Request timeout", false, Clock::now());
            return false;
        }
        if (r != Io::ok) {
            drain = false;
            return false;
        }
    }
    const Clock::time_point headers_done = Clock::now();
    http::Head head;
    const http::HeadError err =
        http::parse_head(std::string_view(buf_).substr(scan.begin, scan.end - scan.begin), head);
    buf_.erase(0, scan.end);
    if (err == http::HeadError::bad) {
        reject(nullptr, 400, "invalid_request_error", "invalid_request", "Malformed HTTP request", false, headers_done);
        return false;
    }
    if (err == http::HeadError::too_large) {
        reject(
            &head,
            431,
            "invalid_request_error",
            "headers_too_large",
            "Request header fields too large",
            false,
            headers_done);
        return false;
    }
    http::Framing framing;
    if (!http::framing_of(head, framing)) {
        reject(
            &head,
            400,
            "invalid_request_error",
            "invalid_request",
            "Malformed HTTP request framing",
            false,
            headers_done);
        return false;
    }
    if (const auto* upgrade = head.header("Upgrade"); upgrade != nullptr && http::has_token(*upgrade, "websocket")) {
        reject(
            &head,
            426,
            "invalid_request_error",
            "websocket_not_supported",
            "WebSocket is not supported",
            false,
            headers_done);
        return false;
    }
    const auto* connection = head.header("Connection");
    const bool keep_alive = !head.http10 && (connection == nullptr || !http::has_token(*connection, "close"));
    const auto* expect = head.header("Expect");
    const bool continue_wanted = expect != nullptr && http::iequals(*expect, "100-continue");

    Request request;
    request.method = head.method;
    request.target = head.target;
    request.path = head.path;
    request.query = head.query;
    request.scheme = scheme_;
    request.client = client_;

    // 401 and 404: the body is discarded within the limits, so the connection stays usable.
    const auto refuse = [&](int status, std::string_view type, std::string_view code, const std::string& message) {
        bool keep = keep_alive && !continue_wanted;
        if (keep) {
            std::string discarded;
            keep = read_body(framing, discarded, headers_done) == Body::ok;
        }
        return reject(&head, status, type, code, message, keep, headers_done);
    };
    if (!s_.settings.keys.empty() && head.path != "/health") {
        const auto* authorization = head.header("Authorization");
        if (!authorized(
                s_.settings.keys,
                authorization != nullptr ? std::optional<std::string_view>(*authorization) : std::nullopt)) {
            return refuse(401, "authentication_error", "invalid_api_key", "Incorrect API key provided");
        }
    }
    const Handler* handler = s_.router.match(head.method, head.path, request.params);
    if (handler == nullptr) {
        return refuse(404, "invalid_request_error", "not_found", "Invalid URL (" + head.method + " " + head.path + ")");
    }
    if (framing.kind == http::Framing::Kind::length && framing.length > s_.settings.body_bytes) {
        reject(&head, 413, "invalid_request_error", "request_too_large", "Request body too large", false, headers_done);
        return false;
    }
    if (continue_wanted && !head.http10) {
        constexpr std::string_view cont = "HTTP/1.1 100 Continue\r\n\r\n";
        if (t_->write_all(cont, Clock::now() + ticks(s_.settings.send_timeout)) != Io::ok) {
            drain = false;
            return false;
        }
    }
    switch (read_body(framing, request.body, headers_done)) {
        case Body::ok: break;
        case Body::too_large:
            reject(
                &head,
                413,
                "invalid_request_error",
                "request_too_large",
                "Request body too large",
                false,
                headers_done);
            return false;
        case Body::bad:
            reject(
                &head, 400, "invalid_request_error", "invalid_request", "Malformed chunked body", false, headers_done);
            return false;
        case Body::trailers_too_large:
            reject(
                &head,
                431,
                "invalid_request_error",
                "headers_too_large",
                "Request trailer fields too large",
                false,
                headers_done);
            return false;
        case Body::timeout:
            reject(&head, 408, "invalid_request_error", "request_timeout", "Request timeout", false, headers_done);
            return false;
        case Body::closed: drain = false; return false;
    }
    if (!http::valid_utf8(request.body)) {
        return reject(
            &head,
            400,
            "invalid_request_error",
            "invalid_value",
            "The request body is not valid UTF-8",
            keep_alive,
            headers_done);
    }
    traffic_in(&head, request.body);
    request.headers = std::move(head.headers);

    Response response(context(head.http10, keep_alive));
    std::string failure;
    try {
        (*handler)(request, response);
    } catch (const std::exception& e) {
        failure = e.what();
    } catch (...) {
        failure = "an unknown exception";
    }
    if (failure.empty() && response.state() == Response::State::none) {
        if (response.gone()) {
            response.abort();  // a disconnect before any response is normal operation, not a handler bug
        } else {
            failure = "the handler returned without a response";
        }
    }
    if (!failure.empty()) {
        s_.log.error("handler_failed", failure, {{"conn", id_}, {"method", request.method}, {"path", request.path}});
        if (!response.headers_sent()) {
            error_response(response, 500, "server_error", "internal_error", std::nullopt, "Internal server error");
        } else {
            response.abort();
        }
    } else if (response.state() == Response::State::streaming) {
        response.abort();  // returned with the stream unfinished
    }
    response.end();
    if (response.status() != 0) {
        s_.access_line(
            id_, request.method, request.path, response, response.access(), client_, scheme_, ms_since(headers_done));
    }
    return !response.closes() && !s_.stopping.load(std::memory_order_acquire);
}

void Connection::run(Clock::time_point accepted) {
    bool first = true;
    for (;;) {
        Deadline header_deadline;
        if (buf_.empty()) {
            if (!s_.set_idle(id_, true)) {
                return;
            }
            const Deadline wait_until =
                first ? accepted + ticks(s_.settings.header_timeout) : Clock::now() + ticks(s_.settings.idle_timeout);
            const Io r = fill(wait_until);
            s_.set_idle(id_, false);
            if (r != Io::ok) {
                return;  // nothing of a request read: closed silently
            }
            header_deadline = first ? wait_until : Clock::now() + ticks(s_.settings.header_timeout);
        } else {
            header_deadline =
                first ? accepted + ticks(s_.settings.header_timeout) : Clock::now() + ticks(s_.settings.header_timeout);
        }
        first = false;
        bool drain = true;
        if (!serve_one(header_deadline, drain)) {
            if (drain) {
                close_procedure();
            }
            return;
        }
    }
}

}  // namespace

bool Server::Impl::register_transport(std::uint64_t id, Transport* t) {
    const std::lock_guard<std::mutex> lock(mutex);
    conns[id].transport = t;
    if (closing) {
        t->interrupt();
        return false;
    }
    return true;
}

void Server::Impl::unregister_transport(std::uint64_t id) {
    const std::lock_guard<std::mutex> lock(mutex);
    conns[id].transport = nullptr;
}

bool Server::Impl::set_idle(std::uint64_t id, bool idle) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (idle && stopping.load(std::memory_order_acquire)) {
        return false;
    }
    conns[id].idle = idle;
    return true;
}

void Server::Impl::access_line(
    std::uint64_t conn,
    std::string_view method,
    std::string_view path,
    const Response& r,
    const AccessRecord& a,
    std::string_view client,
    std::string_view scheme,
    double ms) const {
    if (!settings.access) {
        return;
    }
    ordered_json line{{"type", "access"}, {"conn", conn}};
    if (!a.id.empty()) {
        line["id"] = a.id;
    }
    line["method"] = method;
    line["path"] = path;
    line["status"] = r.status();
    line["client"] = client;
    line["scheme"] = scheme;
    line["ms"] = std::round(ms * 1000) / 1000;
    if (r.state() == Response::State::aborted) {
        line["aborted"] = true;
    }
    if (a.queue_ms) {
        line["queue_ms"] = *a.queue_ms;
    }
    if (a.prefill_ms) {
        line["prefill_ms"] = *a.prefill_ms;
    }
    if (a.decode_ms) {
        line["decode_ms"] = *a.decode_ms;
    }
    if (a.prompt_tokens) {
        line["prompt_tokens"] = *a.prompt_tokens;
    }
    if (a.completion_tokens) {
        line["completion_tokens"] = *a.completion_tokens;
    }
    if (a.reasoning_tokens) {
        line["reasoning_tokens"] = *a.reasoning_tokens;
    }
    if (a.cached_tokens) {
        line["cached_tokens"] = *a.cached_tokens;
    }
    if (a.cache_tier) {
        line["cache_tier"] = *a.cache_tier;
    }
    if (a.restore_ms) {
        line["restore_ms"] = *a.restore_ms;
    }
    if (!a.finish_reason.empty()) {
        line["finish_reason"] = a.finish_reason;
    }
    if (!a.error_code.empty()) {
        line["error_code"] = a.error_code;
    }
    log.always(std::move(line));
}

void Server::Impl::run_connection(
    std::uint64_t id, int fd, const Listener& listener, std::string client, Clock::time_point accepted) {
    std::unique_ptr<Transport> t;
    try {
        t = listener.spec.wrap(fd, accepted + ticks(settings.header_timeout));
    } catch (const std::exception& e) {
        log.warning("transport_failed", e.what(), {{"conn", id}});
    }
    if (t && register_transport(id, t.get())) {
        Connection c(*this, id, std::move(t), listener.spec.scheme, std::move(client));
        try {
            c.run(accepted);
        } catch (const std::exception& e) {
            log.error("connection_failed", e.what(), {{"conn", id}});
        }
        unregister_transport(id);  // before c's Transport (and the fd) is destroyed, at the end of this scope
    } else if (t) {
        unregister_transport(id);
    }
    t.reset();
    const std::lock_guard<std::mutex> lock(mutex);
    auto it = conns.find(id);
    finished.push_back(std::move(it->second.thread));
    conns.erase(it);
    ended.notify_all();
}

void Server::Impl::reap() {
    std::vector<std::thread> done;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        done.swap(finished);
    }
    for (auto& th : done) {
        th.join();
    }
}

// Over limits.connections, on the accept thread: an `http` listener sends the plain 503; any other scheme (TLS) is
// closed with nothing sent, since the accept thread never handshakes and plain bytes would only break the client's
// handshake ("wrong version number"). Either way the access line records the 503.
void Server::Impl::overloaded(int fd, const Listener& listener, std::uint64_t conn) {
    if (listener.spec.scheme == "http") {
        const std::string body =
            error_object(
                "server_error", "server_is_overloaded", std::nullopt, "The server is overloaded: too many connections")
                .dump();
        const std::string bytes =
            "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\nConnection: close\r\nRetry-After: 1\r\n\r\n" + body;
        // Once, without blocking: the accept thread never waits on a client.
        (void)::send(fd, bytes.data(), bytes.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
    }
    ::shutdown(fd, SHUT_WR);
    char tmp[4096];
    // NOLINTNEXTLINE(clang-analyzer-unix.BlockInCriticalSection): the caller unlocks before the call, and MSG_DONTWAIT
    while (::recv(fd, tmp, sizeof tmp, MSG_DONTWAIT) > 0) {
    }
    const std::string client = peer_address(fd);
    ::close(fd);
    if (settings.access) {
        log.always(
            {{"type", "access"},
             {"conn", conn},
             {"method", ""},
             {"path", ""},
             {"status", 503},
             {"client", client},
             {"scheme", listener.spec.scheme},
             {"ms", 0},
             {"error_code", "server_is_overloaded"}});
    }
}

void Server::Impl::accept_loop(Listener& listener) {
    bool exhausted = false;  // warned for this episode of EMFILE and the like; cleared by the next accept
    for (;;) {
        reap();
        pollfd p[2] = {
            {.fd = listener.fd, .events = POLLIN, .revents = 0}, {.fd = stop_fd, .events = POLLIN, .revents = 0}};
        const int rc = ::poll(p, 2, 1000);
        if (rc < 0 && errno != EINTR) {
            log.error("accept_failed", "poll failed", {{"scheme", listener.spec.scheme}});
            return;
        }
        if ((p[1].revents & POLLIN) != 0) {
            return;
        }
        if (rc <= 0 || (p[0].revents & POLLIN) == 0) {
            continue;
        }
        for (;;) {
            const int fd = ::accept4(listener.fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                    if (!exhausted) {
                        log.warning("accept_failed", "out of file descriptors or memory");
                        exhausted = true;
                    }
                    ::poll(nullptr, 0, 100);
                }
                break;  // EAGAIN, or a connection that vanished
            }
            exhausted = false;
            const auto accepted = Clock::now();
            const int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            std::unique_lock<std::mutex> lock(mutex);
            const std::uint64_t id = ++next_conn;
            if (static_cast<std::int64_t>(conns.size()) >= settings.connections) {
                lock.unlock();
                overloaded(fd, listener, id);
                continue;
            }
            Slot& slot = conns[id];
            slot.thread = std::thread(
                [this, id, fd, &listener, accepted] { run_connection(id, fd, listener, peer_address(fd), accepted); });
        }
    }
}

Server::Server(Log& log, HttpSettings settings, Router router, std::vector<ListenerSpec> listeners) :
    impl_(std::make_unique<Impl>(log, std::move(settings), std::move(router))) {
    impl_->stop_fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (impl_->stop_fd < 0) {
        throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    impl_->listeners.reserve(listeners.size());
    try {
        for (auto& spec : listeners) {
            Impl::Listener l;
            l.fd = bind_listener(spec.address);
            l.port = local_port(l.fd);
            l.spec = std::move(spec);
            impl_->listeners.push_back(std::move(l));
        }
    } catch (...) {
        for (auto& l : impl_->listeners) {
            ::close(l.fd);
        }
        ::close(impl_->stop_fd);
        throw;
    }
}

Server::~Server() {
    close_all();
    ::close(impl_->stop_fd);
}

void Server::start() {
    const std::lock_guard<std::mutex> lock(impl_->control);
    if (impl_->started || impl_->accept_stopped) {
        return;
    }
    impl_->started = true;
    for (auto& l : impl_->listeners) {
        impl_->log.write(
            Level::info,
            {{"type", "listening"},
             {"scheme", l.spec.scheme},
             {"address", format_address(l.spec.address.host, l.port)}});
        l.thread = std::thread([this, &l] { impl_->accept_loop(l); });
    }
}

std::vector<std::pair<std::string, std::uint16_t>> Server::bound() const {
    std::vector<std::pair<std::string, std::uint16_t>> out;
    for (const auto& l : impl_->listeners) {
        out.emplace_back(l.spec.scheme, l.port);
    }
    return out;
}

void Server::stop_accepting() {
    const std::lock_guard<std::mutex> control(impl_->control);
    if (impl_->accept_stopped) {
        return;
    }
    impl_->accept_stopped = true;
    impl_->stopping.store(true, std::memory_order_release);
    const std::uint64_t one = 1;
    (void)!::write(impl_->stop_fd, &one, sizeof one);
    for (auto& l : impl_->listeners) {
        if (l.thread.joinable()) {
            l.thread.join();
        }
        ::close(l.fd);
        l.fd = -1;
    }
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    for (auto& [id, slot] : impl_->conns) {
        if (slot.idle && slot.transport != nullptr) {
            slot.transport->interrupt();
        }
    }
}

void Server::close_all() {
    stop_accepting();
    const std::lock_guard<std::mutex> control(impl_->control);
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->closing = true;
    for (;;) {
        for (auto& [id, slot] : impl_->conns) {
            if (slot.transport != nullptr) {
                slot.transport->interrupt();
            }
        }
        std::vector<std::thread> done;
        done.swap(impl_->finished);
        if (impl_->conns.empty() && done.empty()) {
            return;
        }
        lock.unlock();
        for (auto& th : done) {
            th.join();
        }
        lock.lock();
        if (!impl_->conns.empty()) {
            impl_->ended.wait_for(lock, std::chrono::milliseconds(10));
        }
    }
}

}  // namespace ttiom::server
