// SPDX-License-Identifier: Apache-2.0

#include "server/response.hpp"

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>

namespace ttiom::server {

using nlohmann::ordered_json;

ordered_json traffic_headers(const Headers& headers) {
    ordered_json h = ordered_json::array();
    for (const auto& [name, value] : headers) {
        if (!http::iequals(name, "Authorization") && !http::iequals(name, "Proxy-Authorization")) {
            h.push_back({name, value});
        }
    }
    return h;
}

std::string_view reason_phrase(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 413: return "Content Too Large";
        case 426: return "Upgrade Required";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default: return "";
    }
}

Waker::Waker() : fd_(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
    if (fd_ < 0) {
        throw std::system_error(errno, std::generic_category(), "eventfd");
    }
}

Waker::~Waker() { ::close(fd_); }

void Waker::wake() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!ended_) {
        const std::uint64_t one = 1;
        (void)!::write(fd_, &one, sizeof one);  // a full counter is still a pending wake
    }
}

void Waker::end() {
    const std::lock_guard<std::mutex> lock(mutex_);
    ended_ = true;
}

Response::Response(const ResponseContext& context) :
    ctx_(context), waker_(std::shared_ptr<Waker>(new Waker())) {}  // NOLINT(cppcoreguidelines-owning-memory)

Response::~Response() { end(); }

void Response::end() { waker_->end(); }

bool Response::put(std::string_view bytes) {
    if (gone_) {
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(ctx_.send_timeout);
    if (ctx_.transport->write_all(bytes, deadline) != Io::ok) {
        gone_ = true;
        return false;
    }
    return true;
}

bool Response::start(
    int status, std::string_view content_type, bool chunked, bool sse, const Headers& extra, std::string_view body) {
    if (state_ != State::none) {
        throw std::logic_error("Response: headers already sent");
    }
    closes_ =
        !ctx_.keep_alive || ctx_.http10 || (ctx_.stopping != nullptr && ctx_.stopping->load(std::memory_order_acquire));
    // A close-delimited stream on HTTP/1.0 (no chunked coding there); it closes anyway.
    Headers headers;
    if (!content_type.empty()) {
        headers.emplace_back("Content-Type", content_type);
    }
    if (!chunked) {
        headers.emplace_back("Content-Length", std::to_string(body.size()));
    } else if (!ctx_.http10) {
        headers.emplace_back("Transfer-Encoding", "chunked");
    }
    if (sse) {
        headers.emplace_back("Cache-Control", "no-cache");
    }
    if (closes_) {
        headers.emplace_back("Connection", "close");
    }
    headers.insert(headers.end(), extra.begin(), extra.end());

    std::string head = "HTTP/1.1 " + std::to_string(status) + " ";
    head += reason_phrase(status);
    head += "\r\n";
    for (const auto& [name, value] : headers) {
        head += name;
        head += ": ";
        head += value;
        head += "\r\n";
    }
    head += "\r\n";
    head += body;
    status_ = status;
    state_ = chunked ? State::streaming : State::sent;
    if (ctx_.traffic) {
        ordered_json line{
            {"type", "traffic"},
            {"conn", ctx_.conn},
            {"dir", "out"},
            {"status", status},
            {"headers", traffic_headers(headers)}};
        if (!chunked) {
            line["body"] = body;
        }
        ctx_.log->always(std::move(line));
    }
    return put(head);
}

bool Response::send(int status, std::string_view content_type, std::string_view body, const Headers& extra) {
    return start(status, content_type, false, false, extra, body);
}

bool Response::start_chunked(int status, std::string_view content_type, const Headers& extra) {
    return start(status, content_type, true, false, extra, {});
}

bool Response::start_sse(const Headers& extra) { return start(200, "text/event-stream", true, true, extra, {}); }

void Response::traffic_data(std::string_view data) {
    if (ctx_.traffic) {
        ctx_.log->always({{"type", "traffic"}, {"conn", ctx_.conn}, {"dir", "out"}, {"data", data}});
    }
}

void Response::traffic_end(const char* how) {
    if (ctx_.traffic) {
        ctx_.log->always({{"type", "traffic"}, {"conn", ctx_.conn}, {"dir", "out"}, {"end", how}});
    }
}

bool Response::write(std::string_view piece) {
    if (state_ != State::streaming) {
        if (state_ == State::none || state_ == State::sent) {
            throw std::logic_error("Response::write without start_chunked or start_sse");
        }
        return false;
    }
    if (gone_) {
        return false;
    }
    if (piece.empty()) {
        return true;  // an empty chunk would be the last-chunk
    }
    traffic_data(piece);
    if (ctx_.http10) {
        return put(piece);
    }
    char size[24];
    const int n = std::snprintf(size, sizeof size, "%zx\r\n", piece.size());
    std::string chunk(size, static_cast<std::size_t>(n));
    chunk += piece;
    chunk += "\r\n";
    return put(chunk);
}

bool Response::sse_event(std::string_view data, std::string_view event) {
    std::string text;
    if (!event.empty()) {
        text += "event: ";
        text += event;
        text += '\n';
    }
    for (;;) {
        const std::size_t nl = data.find('\n');
        text += "data: ";
        text += data.substr(0, nl);
        text += '\n';
        if (nl == std::string_view::npos) {
            break;
        }
        data.remove_prefix(nl + 1);
    }
    text += '\n';
    return write(text);
}

bool Response::sse_comment(std::string_view text) {
    std::string line = ": ";
    line += text;
    line += "\n\n";
    return write(line);
}

bool Response::finish() {
    if (state_ != State::streaming) {
        if (state_ == State::aborted) {
            return false;
        }
        throw std::logic_error("Response::finish without a running stream");
    }
    if (gone_) {
        state_ = State::aborted;  // the access line says aborted, as the traffic end does
        closes_ = true;
        traffic_end("aborted");
        return false;
    }
    state_ = State::finished;
    traffic_end("finished");
    if (ctx_.http10) {
        return true;  // close-delimited: the close ends it
    }
    return put("0\r\n\r\n");
}

void Response::abort() {
    if (state_ == State::streaming) {
        traffic_end("aborted");
    }
    if (state_ == State::none) {
        status_ = 499;  // client closed before any response: nothing is written, the access line says so
    }
    if (state_ != State::finished && state_ != State::sent) {
        state_ = State::aborted;
    }
    closes_ = true;
}

bool Response::gone() {
    if (gone_) {
        return true;
    }
    pollfd p{.fd = ctx_.transport->fd(), .events = POLLRDHUP, .revents = 0};
    if (::poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0) {
        gone_ = true;
    }
    return gone_;
}

Wake Response::wait(Deadline deadline) {
    for (;;) {
        if (gone_) {
            return Wake::gone;
        }
        // Not POLLIN on the socket: pipelined bytes are not a disconnect.
        pollfd p[2] = {
            {.fd = ctx_.transport->fd(), .events = POLLRDHUP, .revents = 0},
            {.fd = waker_->fd_, .events = POLLIN, .revents = 0}};
        const int ms = poll_timeout_ms(deadline);
        const int rc = ::poll(p, 2, ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc < 0) {
            gone_ = true;
            continue;
        }
        if ((p[0].revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0) {
            gone_ = true;
            continue;
        }
        if ((p[1].revents & POLLIN) != 0) {
            std::uint64_t count = 0;
            (void)!::read(waker_->fd_, &count, sizeof count);
            return Wake::woken;
        }
        if (rc == 0 || poll_timeout_ms(deadline) == 0) {
            return Wake::deadline;
        }
    }
}

}  // namespace ttiom::server
