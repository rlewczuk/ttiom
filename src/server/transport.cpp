// SPDX-License-Identifier: Apache-2.0

#include "server/transport.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstring>
#include <utility>

namespace ttiom::server {

namespace {

class TcpTransport final : public Transport {
public:
    using Transport::Transport;

    Io read(std::span<char> into, std::size_t& got, Deadline deadline) override {
        got = 0;
        for (;;) {
            if (interrupted()) {
                return Io::failed;
            }
            const ssize_t n = ::recv(fd(), into.data(), into.size(), 0);
            if (n > 0) {
                got = static_cast<std::size_t>(n);
                return Io::ok;
            }
            if (n == 0) {
                return interrupted() ? Io::failed : Io::eof;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                return Io::failed;
            }
            if (const Io w = wait_ready(POLLIN, deadline); w != Io::ok) {
                return w;
            }
        }
    }

    Io write_all(std::span<const char> bytes, Deadline deadline) override {
        while (!bytes.empty()) {
            if (interrupted()) {
                return Io::failed;
            }
            const ssize_t n = ::send(fd(), bytes.data(), bytes.size(), MSG_NOSIGNAL);
            if (n >= 0) {
                bytes = bytes.subspan(static_cast<std::size_t>(n));
                continue;
            }
            if (errno == EINTR) {
                continue;
            }
            if (errno != EAGAIN && errno != EWOULDBLOCK) {
                return Io::failed;
            }
            if (const Io w = wait_ready(POLLOUT, deadline); w != Io::ok) {
                return w;
            }
        }
        return interrupted() ? Io::failed : Io::ok;
    }

    void close_write() override { ::shutdown(fd(), SHUT_WR); }
};

}  // namespace

Transport::Transport(int fd) : fd_(fd) {}

Transport::~Transport() { ::close(fd_); }

void Transport::interrupt() {
    interrupted_.store(true, std::memory_order_release);
    ::shutdown(fd_, SHUT_RDWR);
}

Io Transport::wait_ready(short events, Deadline deadline) const {
    for (;;) {
        const int ms = poll_timeout_ms(deadline);
        if (ms == 0) {
            return Io::timeout;
        }
        pollfd p{.fd = fd_, .events = events, .revents = 0};
        const int rc = ::poll(&p, 1, ms);
        if (rc < 0 && errno == EINTR) {
            continue;
        }
        if (rc < 0 || interrupted()) {
            return Io::failed;
        }
        if (rc > 0) {
            return Io::ok;  // ready, or POLLHUP/POLLERR: the next recv/send reports it
        }
    }
}

int poll_timeout_ms(Deadline deadline) {
    if (deadline == Deadline::max()) {
        return -1;
    }
    const auto left = deadline - std::chrono::steady_clock::now();
    if (left <= Deadline::duration::zero()) {
        return 0;
    }
    const auto ms = std::chrono::ceil<std::chrono::milliseconds>(left).count();
    return ms > INT_MAX ? INT_MAX : static_cast<int>(ms);
}

std::unique_ptr<Transport> tcp_transport(int fd) { return std::make_unique<TcpTransport>(fd); }

std::vector<ListenerSpec> http_listeners(const Config& config) {
    const std::string http = config.get_string("listen.http");
    if (http.empty()) {
        return {};
    }
    return {{"http", parse_listen_address(http), [](int fd, Deadline) { return tcp_transport(fd); }}};
}

BindError::BindError(std::string address, const std::string& reason) :
    std::runtime_error(address + ": " + reason), address_(std::move(address)) {}

std::string format_address(const std::string& host, std::uint16_t port) {
    const bool v6 = host.find(':') != std::string::npos;
    return (v6 ? "[" + host + "]" : host) + ":" + std::to_string(port);
}

int bind_listener(const ListenAddress& address) {
    const std::string name = format_address(address.host, address.port);
    const bool v6 = address.host.find(':') != std::string::npos;
    sockaddr_storage storage{};
    socklen_t length = 0;
    if (v6) {
        auto* a = reinterpret_cast<sockaddr_in6*>(&storage);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        a->sin6_family = AF_INET6;
        a->sin6_port = htons(address.port);
        if (inet_pton(AF_INET6, address.host.c_str(), &a->sin6_addr) != 1) {
            throw BindError(name, "not an IPv6 address");
        }
        length = sizeof(sockaddr_in6);
    } else {
        auto* a = reinterpret_cast<sockaddr_in*>(&storage);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        a->sin_family = AF_INET;
        a->sin_port = htons(address.port);
        if (inet_pton(AF_INET, address.host.c_str(), &a->sin_addr) != 1) {
            throw BindError(name, "not an IPv4 address");
        }
        length = sizeof(sockaddr_in);
    }
    const int fd = ::socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        throw BindError(name, std::string("socket: ") + std::strerror(errno));  // NOLINT(concurrency-mt-unsafe)
    }
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (v6) {
        ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &one, sizeof one);
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    if (::bind(fd, reinterpret_cast<const sockaddr*>(&storage), length) != 0 || ::listen(fd, SOMAXCONN) != 0) {
        const int e = errno;
        ::close(fd);
        throw BindError(name, std::strerror(e));  // NOLINT(concurrency-mt-unsafe): bind failures end startup
    }
    return fd;
}

std::uint16_t local_port(int fd) {
    sockaddr_storage storage{};
    socklen_t length = sizeof storage;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&storage), &length) != 0) {
        return 0;
    }
    if (storage.ss_family == AF_INET6) {
        return ntohs(reinterpret_cast<const sockaddr_in6*>(&storage)->sin6_port);  // NOLINT
    }
    return ntohs(reinterpret_cast<const sockaddr_in*>(&storage)->sin_port);  // NOLINT
}

std::string peer_address(int fd) {
    sockaddr_storage storage{};
    socklen_t length = sizeof storage;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&storage), &length) != 0) {
        return "";
    }
    char host[INET6_ADDRSTRLEN] = {};
    if (storage.ss_family == AF_INET6) {
        const auto* a = reinterpret_cast<const sockaddr_in6*>(&storage);  // NOLINT
        inet_ntop(AF_INET6, &a->sin6_addr, host, sizeof host);
        return format_address(host, ntohs(a->sin6_port));
    }
    const auto* a = reinterpret_cast<const sockaddr_in*>(&storage);  // NOLINT
    inet_ntop(AF_INET, &a->sin_addr, host, sizeof host);
    return format_address(host, ntohs(a->sin_port));
}

}  // namespace ttiom::server
