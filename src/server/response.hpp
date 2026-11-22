// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "server/http_parser.hpp"
#include "server/log.hpp"
#include "server/request.hpp"
#include "server/transport.hpp"

namespace ttiom::server {

// The headers of a traffic line as [name, value] pairs, without Authorization and Proxy-Authorization: the one
// place that keeps secrets out of the in- and out-lines.
nlohmann::ordered_json traffic_headers(const Headers& headers);

enum class Wake : std::uint8_t { woken, deadline, gone };

// Wakes a Response's wait() from any thread; a no-op once that response has ended. One per Response, so a late
// wake for one request never reaches the next on the same connection.
class Waker {
public:
    ~Waker();
    Waker(const Waker&) = delete;
    Waker& operator=(const Waker&) = delete;
    void wake();

private:
    friend class Response;
    Waker();
    void end();

    std::mutex mutex_;
    bool ended_ = false;
    int fd_;  // eventfd
};

// The connection's side of a Response: what the writers need beyond the Transport.
struct ResponseContext {
    Transport* transport = nullptr;
    Log* log = nullptr;
    std::chrono::duration<double> send_timeout{30};
    std::uint64_t conn = 0;
    bool http10 = false;
    bool keep_alive = true;                       // false: the response carries Connection: close
    const std::atomic<bool>* stopping = nullptr;  // set: responses whose headers go out after it close
    bool traffic = false;
};

// One request's response. Every bool: false = disconnect; later writes are refused (false). Writing in the wrong
// order (a write before a start, send after headers, a second finish) is a std::logic_error.
class Response {
public:
    explicit Response(const ResponseContext& context);
    ~Response();
    Response(const Response&) = delete;
    Response& operator=(const Response&) = delete;

    bool send(int status, std::string_view content_type, std::string_view body, const Headers& extra = {});
    bool start_chunked(int status, std::string_view content_type, const Headers& extra = {});
    bool start_sse(const Headers& extra = {});  // 200, text/event-stream, Cache-Control: no-cache
    bool write(std::string_view piece);         // one chunk, on the wire before it returns
    bool sse_event(std::string_view data, std::string_view event = {});
    bool sse_comment(std::string_view text);
    bool finish();  // the last-chunk
    void abort();   // no last-chunk (before any response: status 499, nothing written); the connection closes
    bool headers_sent() const { return state_ != State::none; }
    bool gone();                   // peer closed or reset, a write failed, interrupted
    Wake wait(Deadline deadline);  // until wake(), the deadline or gone
    std::shared_ptr<Waker> waker() { return waker_; }
    AccessRecord& access() { return access_; }

    // For the connection loop.
    enum class State : std::uint8_t { none, sent, streaming, finished, aborted };
    State state() const { return state_; }
    int status() const { return status_; }
    bool closes() const { return closes_ || state_ == State::aborted || gone_; }  // close after this response
    void end();  // the request is over: the Waker goes quiet

private:
    bool start(
        int status, std::string_view content_type, bool chunked, bool sse, const Headers& extra, std::string_view body);
    bool put(std::string_view bytes);
    void traffic_data(std::string_view data);
    void traffic_end(const char* how);

    ResponseContext ctx_;
    State state_ = State::none;
    int status_ = 0;
    bool closes_ = false;
    bool gone_ = false;
    std::shared_ptr<Waker> waker_;
    AccessRecord access_;
};

// The reason phrase of a status in use (RFC 9110 § 15), "" for others.
std::string_view reason_phrase(int status);

}  // namespace ttiom::server
