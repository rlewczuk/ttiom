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

namespace ttiom::test::server {

using Clock = std::chrono::steady_clock;

// Test slacks (never the server's deadlines) times TTIOM_TEST_TIMEOUT_FACTOR when set.
Clock::duration slack(std::chrono::duration<double> d);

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

class TestClient {
public:
    // recv_buffer: SO_RCVBUF before connect (a small window makes the server's writes block).
    explicit TestClient(std::uint16_t port, std::optional<int> recv_buffer = {});
    ~TestClient();
    TestClient(const TestClient&) = delete;
    TestClient& operator=(const TestClient&) = delete;

    bool connected() const { return fd_ >= 0; }
    bool send(std::string_view bytes);
    ClientResponse read_response(std::chrono::duration<double> timeout = std::chrono::seconds(5));
    std::string read_raw(std::chrono::duration<double> timeout = std::chrono::seconds(5));  // until EOF
    Closed wait_closed(std::chrono::duration<double> timeout);
    void shutdown_write();
    void reset();  // SO_LINGER 0, then close: an RST
    void close();

private:
    enum class Got : std::uint8_t { data, eof, reset, timeout };
    // The two socket calls; TLS adds its mode here.
    Got recv_some(Clock::time_point deadline);
    bool send_all(std::string_view bytes);
    // Until buf_ holds n bytes, or a line ending in "\r\n" from pos: false at EOF/timeout.
    bool need(std::size_t n, Clock::time_point deadline, ClientResponse& r);

    int fd_ = -1;
    std::string buf_;
};

}  // namespace ttiom::test::server
