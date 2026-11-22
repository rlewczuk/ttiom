// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "server/config.hpp"

namespace ttiom::server {

using Deadline = std::chrono::steady_clock::time_point;

enum class Io : std::uint8_t { ok, eof, timeout, failed };  // failed: an error, a reset or interrupt()

// One connection's byte stream (HTTP spec § Interfaces): owns the fd; every call on the owner thread except
// interrupt(). Framing lives above it, so TLS is another Transport and the HTTP code stays unchanged.
class Transport {
public:
    explicit Transport(int fd);
    virtual ~Transport();  // closes the fd
    Transport(const Transport&) = delete;
    Transport& operator=(const Transport&) = delete;

    virtual Io read(std::span<char> into, std::size_t& got, Deadline deadline) = 0;  // ok: got >= 1
    // ok once every byte went out, even if interrupt() came meanwhile: only a later call sees it.
    virtual Io write_all(std::span<const char> bytes, Deadline deadline) = 0;
    virtual void close_write() = 0;

    int fd() const { return fd_; }
    // shutdown(fd, SHUT_RDWR); any thread. The flag goes first, so the owner's next call is failed, not eof.
    void interrupt();

protected:
    bool interrupted() const { return interrupted_.load(std::memory_order_acquire); }
    // poll(fd, events) until the deadline: ok when ready (or hung up: the next call tells), timeout, failed.
    Io wait_ready(short events, Deadline deadline) const;

private:
    int fd_;
    std::atomic<bool> interrupted_{false};
};

// Plain TCP on a non-blocking socket: recv/send behind poll with the time left to the deadline.
std::unique_ptr<Transport> tcp_transport(int fd);

using TransportFactory = std::function<std::unique_ptr<Transport>(int fd, Deadline handshake)>;  // nullptr: dropped

struct ListenerSpec {
    std::string scheme;  // "http", "https"; over the connection cap only "http" gets the plain 503, others a close
    ListenAddress address;
    TransportFactory wrap;
};

std::vector<ListenerSpec> http_listeners(const Config& config);  // listen.http with the TCP transport, or none

// A listener that could not be bound; what(): "<address>: <reason>".
class BindError : public std::runtime_error {
public:
    BindError(std::string address, const std::string& reason);
    const std::string& address() const { return address_; }

private:
    std::string address_;
};

std::string format_address(const std::string& host, std::uint16_t port);  // "1.2.3.4:5", "[::1]:5"

// A listening, non-blocking, CLOEXEC socket with SO_REUSEADDR (and IPV6_V6ONLY); BindError on failure.
int bind_listener(const ListenAddress& address);
std::uint16_t local_port(int fd);
std::string peer_address(int fd);  // "ip:port" of the accepted socket's peer

// Milliseconds for poll() until the deadline: -1 for none (Deadline::max()), 0 once passed, rounded up.
int poll_timeout_ms(Deadline deadline);

}  // namespace ttiom::server
