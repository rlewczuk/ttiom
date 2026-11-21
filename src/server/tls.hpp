// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "server/config.hpp"
#include "server/log.hpp"
#include "server/transport.hpp"

struct ssl_ctx_st;  // SSL_CTX

namespace ttiom::server {

// One SSL_CTX (TLS 1.2 minimum, ALPN http/1.1), shared by every connection of the HTTPS listener (TLS spec).
class TlsContext {
public:
    // ConfigError("tls.cert" or "tls.key", reason): unreadable, not PEM, an encrypted key, a key not matching.
    static TlsContext load(const std::filesystem::path& cert, const std::filesystem::path& key);

    // The TLS Transport: its handshake runs in the connection's first read or write, under the handshake
    // deadline, so the Server can interrupt it; a failure is Io::failed (a timeout Io::timeout) and a debug
    // line tls_handshake_failed on `log`, which outlives the Server.
    TransportFactory transport_factory(Log& log) const;

private:
    explicit TlsContext(std::shared_ptr<ssl_ctx_st> ctx) : ctx_(std::move(ctx)) {}
    std::shared_ptr<ssl_ctx_st> ctx_;  // kept alive by the factories too
};

// listen.https with the TLS transport (scheme "https"), or none.
std::vector<ListenerSpec> https_listeners(const Config& config, const TlsContext& tls, Log& log);

}  // namespace ttiom::server
