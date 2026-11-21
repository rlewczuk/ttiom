// SPDX-License-Identifier: Apache-2.0

#pragma once

// The end-to-end HTTP client of the server's tests: raw bytes out, one response at a time in, with its own
// minimal reader (status line, headers, Content-Length / chunked / until EOF), never the server's parser.

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct ssl_st;
struct ssl_ctx_st;

namespace ttiom::test::server {

using Clock = std::chrono::steady_clock;

// Test slacks (never the server's deadlines) times TTIOM_TEST_TIMEOUT_FACTOR when set.
Clock::duration slack(std::chrono::duration<double> d);
// slack() of `s` seconds, in seconds.
inline double slack_s(double s) {
    return std::chrono::duration<double>(slack(std::chrono::duration<double>(s))).count();
}
// Seconds from `t` to now.
inline double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Chunk {
    std::string data;
    Clock::time_point at;  // when its last byte arrived
};

struct ClientResponse {
    int status = 0;  // 0: no complete status line and headers before the timeout or the close
    std::vector<std::pair<std::string, std::string>> headers;
    std::optional<std::string> header(std::string_view name) const;  // case-insensitive, first
    std::string body;                                                // de-chunked
    std::vector<Chunk> chunks;                                       // chunked: each as received
    bool complete = false;  // the whole message (by its length, last-chunk, or EOF when close-delimited)
    bool closed = false;    // EOF (or a reset) seen while reading it
    std::string raw;        // this response's bytes as received
};

enum class Closed : std::uint8_t { eof, reset, open };

// TLS mode: the server is verified against ca_path as the only trust anchor, with the IP 127.0.0.1 checked.
struct TlsClient {
    std::string ca_path;
    std::string alpn = "http/1.1";  // offered; empty: no ALPN
    int max_version = 0;            // e.g. TLS1_1_VERSION (then at security level 0); 0: OpenSSL's default
    bool strict_eof = false;        // a FIN without close_notify reads as a reset, as strict OpenSSL 3 clients see it
};

class TestClient {
public:
    // recv_buffer: SO_RCVBUF before connect (a small window makes the server's writes block).
    explicit TestClient(std::uint16_t port, std::optional<int> recv_buffer = {});
    // The TLS handshake under 5 s (× slack); on a failure connected() is false and tls_error() says why.
    TestClient(std::uint16_t port, const TlsClient& tls, std::optional<int> recv_buffer = {});
    ~TestClient();
    TestClient(const TestClient&) = delete;
    TestClient& operator=(const TestClient&) = delete;

    bool connected() const { return fd_ >= 0; }
    const std::string& tls_error() const { return tls_error_; }
    std::string alpn() const;   // the negotiated protocol; "" for none
    bool close_notify() const;  // the server's TLS close_notify has arrived (read up to it first)
    bool send(std::string_view bytes);
    ClientResponse read_response(std::chrono::duration<double> timeout = std::chrono::seconds(5));
    std::string read_raw(std::chrono::duration<double> timeout = std::chrono::seconds(5));  // until EOF
    Closed wait_closed(std::chrono::duration<double> timeout);
    void shutdown_write();
    void reset();  // SO_LINGER 0, then close: an RST (TLS: no close_notify, as a crashing client)
    void close();  // TLS: no close_notify either

private:
    enum class Got : std::uint8_t { data, eof, reset, timeout };
    // The two socket calls; TLS adds its mode here.
    Got recv_some(Clock::time_point deadline);
    bool send_all(std::string_view bytes);
    // Until buf_ holds n bytes, or a line ending in "\r\n" from pos: false at EOF/timeout.
    bool need(std::size_t n, Clock::time_point deadline, ClientResponse& r);

    // poll(fd_, events) until the deadline: false on a timeout.
    bool wait(short events, Clock::time_point deadline) const;

    int fd_ = -1;
    std::string buf_;
    ssl_ctx_st* ctx_ = nullptr;
    ssl_st* ssl_ = nullptr;
    std::string tls_error_;
};

}  // namespace ttiom::test::server
