// SPDX-License-Identifier: Apache-2.0

#include "test_client.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509_vfy.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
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

TestClient::TestClient(std::uint16_t port, const TlsClient& tls, std::optional<int> recv_buffer) :
    TestClient(port, recv_buffer) {
    if (fd_ < 0) {
        tls_error_ = "connect failed";
        return;
    }
    const auto fail = [this](const std::string& what) {
        const unsigned long e = ERR_peek_last_error();
        char text[256] = "";
        if (e != 0) {
            ERR_error_string_n(e, text, sizeof text);
        }
        tls_error_ = what + ": " + text;
        if (ssl_ != nullptr && SSL_get_verify_result(ssl_) != X509_V_OK) {
            tls_error_ += std::string(" (") + X509_verify_cert_error_string(SSL_get_verify_result(ssl_)) + ")";
        }
        close();
    };
    ERR_clear_error();
    ctx_ = SSL_CTX_new(TLS_client_method());
    if (ctx_ == nullptr || SSL_CTX_load_verify_locations(ctx_, tls.ca_path.c_str(), nullptr) != 1) {
        fail("CA " + tls.ca_path);
        return;
    }
    SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER, nullptr);
    if (!tls.strict_eof) {
        SSL_CTX_set_options(ctx_, SSL_OP_IGNORE_UNEXPECTED_EOF);  // a FIN without close_notify reads as EOF
    }
    if (tls.max_version != 0) {  // an old-protocol client: OpenSSL 3 allows TLS < 1.2 only at security level 0
        SSL_CTX_set_security_level(ctx_, 0);
        SSL_CTX_set_max_proto_version(ctx_, tls.max_version);
        SSL_CTX_set_min_proto_version(ctx_, 0);
    }
    ssl_ = SSL_new(ctx_);
    if (ssl_ == nullptr || SSL_set_fd(ssl_, fd_) != 1 ||
        X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(ssl_), "127.0.0.1") != 1) {
        fail("SSL setup");
        return;
    }
    if (!tls.alpn.empty()) {
        std::string wire(1, static_cast<char>(tls.alpn.size()));
        wire += tls.alpn;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): OpenSSL's byte strings
        SSL_set_alpn_protos(ssl_, reinterpret_cast<const unsigned char*>(wire.data()), wire.size());
    }
    const auto limit = std::chrono::duration_cast<std::chrono::microseconds>(slack(std::chrono::seconds(5)));
    timeval tv{
        .tv_sec = static_cast<time_t>(limit.count() / 1000000),
        .tv_usec = static_cast<suseconds_t>(limit.count() % 1000000)};
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (SSL_connect(ssl_) != 1) {
        fail("handshake");
        return;
    }
    ::fcntl(fd_, F_SETFL, ::fcntl(fd_, F_GETFL) | O_NONBLOCK);  // then WANT_READ/WANT_WRITE behind poll
}

bool TestClient::close_notify() const {
    return ssl_ != nullptr && (SSL_get_shutdown(ssl_) & SSL_RECEIVED_SHUTDOWN) != 0;
}

std::string TestClient::alpn() const {
    if (ssl_ == nullptr) {
        return "";
    }
    const unsigned char* p = nullptr;
    unsigned int n = 0;
    SSL_get0_alpn_selected(ssl_, &p, &n);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): OpenSSL's byte strings
    return n == 0 ? "" : std::string(reinterpret_cast<const char*>(p), n);
}

TestClient::~TestClient() {
    close();
    SSL_CTX_free(ctx_);
}

bool TestClient::wait(short events, Clock::time_point deadline) const {
    for (;;) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (left <= 0) {
            return false;
        }
        pollfd p{.fd = fd_, .events = events, .revents = 0};
        const int rc = ::poll(&p, 1, static_cast<int>(left));
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        return rc != 0;
    }
}

void TestClient::close() {
    SSL_free(ssl_);  // without SSL_shutdown: no close_notify
    ssl_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool TestClient::send_all(std::string_view bytes) {
    if (ssl_ != nullptr) {
        const auto deadline = after(slack(std::chrono::seconds(5)));
        while (!bytes.empty()) {
            ERR_clear_error();
            std::size_t n = 0;
            if (SSL_write_ex(ssl_, bytes.data(), bytes.size(), &n) == 1) {
                bytes.remove_prefix(n);
                continue;
            }
            const int e = SSL_get_error(ssl_, 0);
            if ((e != SSL_ERROR_WANT_READ && e != SSL_ERROR_WANT_WRITE) ||
                !wait(e == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, deadline)) {
                return false;
            }
        }
        return true;
    }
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
    if (ssl_ != nullptr) {
        for (;;) {
            if (SSL_pending(ssl_) == 0 && !wait(POLLIN, deadline)) {
                return Got::timeout;
            }
            ERR_clear_error();
            char tmp[65536];
            std::size_t n = 0;
            if (SSL_read_ex(ssl_, tmp, sizeof tmp, &n) == 1) {
                buf_.append(tmp, n);
                return Got::data;
            }
            const int e = SSL_get_error(ssl_, 0);
            if (e == SSL_ERROR_ZERO_RETURN) {
                return Got::eof;
            }
            if (e == SSL_ERROR_WANT_READ) {
                continue;
            }
            if (e == SSL_ERROR_WANT_WRITE) {
                if (!wait(POLLOUT, deadline)) {
                    return Got::timeout;
                }
                continue;
            }
            return e == SSL_ERROR_SYSCALL && errno != ECONNRESET ? Got::eof : Got::reset;
        }
    }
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
