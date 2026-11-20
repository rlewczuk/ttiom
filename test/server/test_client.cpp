// SPDX-License-Identifier: Apache-2.0

#include "test_client.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>

namespace ttiom::test::server {

namespace {

bool iequals(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}

Clock::time_point after(std::chrono::duration<double> d) {
    return Clock::now() + std::chrono::duration_cast<Clock::duration>(d);
}

}  // namespace

Clock::duration slack(std::chrono::duration<double> d) {
    double factor = 1;
    if (const char* f = std::getenv("TTIOM_TEST_TIMEOUT_FACTOR")) {  // NOLINT(concurrency-mt-unsafe): read only
        factor = std::max(1.0, std::atof(f));  // NOLINT(cert-err34-c): a bad value is the factor 1
    }
    return std::chrono::duration_cast<Clock::duration>(d * factor);
}

std::optional<std::string> ClientResponse::header(std::string_view name) const {
    for (const auto& [n, v] : headers) {
        if (iequals(n, name)) {
            return v;
        }
    }
    return std::nullopt;
}

TestClient::TestClient(std::uint16_t port, std::optional<int> recv_buffer) {
    fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd_ < 0) {
        throw std::runtime_error("socket");
    }
    if (recv_buffer) {
        ::setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &*recv_buffer, sizeof *recv_buffer);
    }
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    if (::connect(fd_, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

TestClient::~TestClient() { close(); }

void TestClient::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool TestClient::send_all(std::string_view bytes) {
    while (!bytes.empty()) {
        const ssize_t n = ::send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        bytes.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

bool TestClient::send(std::string_view bytes) { return fd_ >= 0 && send_all(bytes); }

TestClient::Got TestClient::recv_some(Clock::time_point deadline) {
    for (;;) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            return Got::timeout;
        }
        pollfd p{.fd = fd_, .events = POLLIN, .revents = 0};
        const int rc = ::poll(&p, 1, static_cast<int>(left));
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc == 0) {
            return Got::timeout;
        }
        char tmp[65536];
        const ssize_t n = ::recv(fd_, tmp, sizeof tmp, 0);
        if (n > 0) {
            buf_.append(tmp, static_cast<std::size_t>(n));
            return Got::data;
        }
        if (n == 0) {
            return Got::eof;
        }
        if (errno == EINTR || errno == EAGAIN) {
            continue;
        }
        return Got::reset;
    }
}

bool TestClient::need(std::size_t n, Clock::time_point deadline, ClientResponse& r) {
    while (buf_.size() < n) {
        const Got g = recv_some(deadline);
        if (g == Got::eof || g == Got::reset) {
            r.closed = true;
            return false;
        }
        if (g == Got::timeout) {
            return false;
        }
    }
    return true;
}

ClientResponse TestClient::read_response(std::chrono::duration<double> timeout) {
    ClientResponse r;
    if (fd_ < 0) {
        return r;
    }
    const auto deadline = after(timeout);
    std::size_t end = 0;
    for (;;) {
        end = buf_.find("\r\n\r\n");
        if (end != std::string::npos) {
            break;
        }
        if (!need(buf_.size() + 1, deadline, r)) {
            r.raw = buf_;
            buf_.clear();
            return r;
        }
    }
    const std::string head = buf_.substr(0, end + 2);
    std::size_t used = end + 4;
    // Status line: HTTP/1.1 SP 3DIGIT SP reason
    const std::size_t line_end = head.find("\r\n");
    const std::string status_line = head.substr(0, line_end);
    if (status_line.size() < 12 || status_line.compare(0, 5, "HTTP/") != 0) {
        r.raw = buf_;
        buf_.clear();
        return r;
    }
    r.status = std::atoi(status_line.substr(9, 3).c_str());  // NOLINT(cert-err34-c): checked by the tests
    for (std::size_t pos = line_end + 2; pos < head.size();) {
        const std::size_t e = head.find("\r\n", pos);
        const std::string line = head.substr(pos, e - pos);
        pos = e + 2;
        const std::size_t colon = line.find(':');
        std::string value = line.substr(colon + 1);
        value.erase(0, value.find_first_not_of(' '));
        r.headers.emplace_back(line.substr(0, colon), value);
    }
    const auto te = r.header("Transfer-Encoding");
    const auto cl = r.header("Content-Length");
    if (r.status / 100 == 1 || r.status == 204) {
        r.complete = true;
    } else if (te && iequals(*te, "chunked")) {
        for (;;) {
            std::size_t le = 0;
            while ((le = buf_.find("\r\n", used)) == std::string::npos) {
                if (!need(buf_.size() + 1, deadline, r)) {
                    goto out;
                }
            }
            const std::size_t size = std::stoul(buf_.substr(used, le - used), nullptr, 16);
            const std::size_t data = le + 2;
            if (!need(data + size + 2, deadline, r)) {
                goto out;
            }
            used = data + size + 2;
            if (size == 0) {
                r.complete = buf_.compare(data, 2, "\r\n") == 0;
                break;
            }
            r.chunks.push_back({buf_.substr(data, size), Clock::now()});
            r.body += buf_.substr(data, size);
        }
    } else if (cl) {
        const std::size_t n = std::stoul(*cl);
        if (need(used + n, deadline, r)) {
            r.body = buf_.substr(used, n);
            used += n;
            r.complete = true;
        }
    } else {
        for (;;) {
            const Got g = recv_some(deadline);
            if (g == Got::eof || g == Got::reset) {
                r.closed = true;
                r.complete = g == Got::eof;
                break;
            }
            if (g == Got::timeout) {
                break;
            }
        }
        r.body = buf_.substr(used);
        used = buf_.size();
    }
out:
    used = std::min(used, buf_.size());
    r.raw = buf_.substr(0, used);
    buf_.erase(0, used);
    return r;
}

std::string TestClient::read_raw(std::chrono::duration<double> timeout) {
    const auto deadline = after(timeout);
    while (recv_some(deadline) == Got::data) {
    }
    std::string out;
    out.swap(buf_);
    return out;
}

Closed TestClient::wait_closed(std::chrono::duration<double> timeout) {
    const auto deadline = after(timeout);
    for (;;) {
        const Got g = recv_some(deadline);
        if (g == Got::eof) {
            return Closed::eof;
        }
        if (g == Got::reset) {
            return Closed::reset;
        }
        if (g == Got::timeout) {
            return Closed::open;
        }
        buf_.clear();  // unread bytes before the close
    }
}

void TestClient::shutdown_write() { ::shutdown(fd_, SHUT_WR); }

void TestClient::reset() {
    if (fd_ < 0) {
        return;
    }
    const linger l{.l_onoff = 1, .l_linger = 0};
    ::setsockopt(fd_, SOL_SOCKET, SO_LINGER, &l, sizeof l);
    close();
}

}  // namespace ttiom::test::server
