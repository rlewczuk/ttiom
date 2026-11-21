// SPDX-License-Identifier: Apache-2.0

#include "server/tls.hpp"

#include <openssl/bio.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <poll.h>
#include <sys/socket.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <utility>

namespace ttiom::server {

namespace {

// The last error on this thread's OpenSSL queue, or `fallback`.
std::string ssl_reason(const std::string& fallback) {
    const unsigned long e = ERR_peek_last_error();
    if (e == 0) {
        return fallback;
    }
    char text[256];
    ERR_error_string_n(e, text, sizeof text);
    return text;
}

// A socket BIO on the non-blocking fd that writes with send(MSG_NOSIGNAL): OpenSSL's own socket BIO uses
// write(), whose SIGPIPE on a closed peer would end a process that does not ignore it. Same contract as
// TcpTransport; the fd stays the Transport's (never closed here).
int fd_of(BIO* b) { return static_cast<int>(reinterpret_cast<std::intptr_t>(BIO_get_data(b))); }  // NOLINT

int bio_write(BIO* b, const char* data, int len) {
    BIO_clear_retry_flags(b);
    const ssize_t n = ::send(fd_of(b), data, static_cast<std::size_t>(len), MSG_NOSIGNAL);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
        BIO_set_retry_write(b);
    }
    return static_cast<int>(n);
}

int bio_read(BIO* b, char* data, int len) {
    BIO_clear_retry_flags(b);
    const ssize_t n = ::recv(fd_of(b), data, static_cast<std::size_t>(len), 0);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
        BIO_set_retry_read(b);
    } else if (n == 0) {
        BIO_set_flags(b, BIO_FLAGS_IN_EOF);  // BIO_eof(): an EOF, which SSL_OP_IGNORE_UNEXPECTED_EOF maps
    }
    return static_cast<int>(n);
}

long bio_ctrl(BIO* b, int cmd, long num, void* ptr) {
    switch (cmd) {
        case BIO_CTRL_FLUSH: return 1;
        case BIO_CTRL_EOF: return BIO_test_flags(b, BIO_FLAGS_IN_EOF) != 0 ? 1 : 0;
        case BIO_CTRL_GET_CLOSE: return BIO_get_shutdown(b);
        case BIO_CTRL_SET_CLOSE: BIO_set_shutdown(b, static_cast<int>(num)); return 1;
        case BIO_C_GET_FD:  // BIO_get_fd(b, &fd), as SSL_get_fd uses it: the fd through ptr too, as bss_sock.c
            if (ptr != nullptr) {
                *static_cast<int*>(ptr) = fd_of(b);
            }
            return fd_of(b);
        default: return 0;  // as OpenSSL's socket BIO for PUSH, POP and the rest
    }
}

int bio_create(BIO* b) {
    BIO_set_shutdown(b, BIO_NOCLOSE);
    return 1;
}

int bio_destroy(BIO* /*b*/) { return 1; }

BIO_METHOD* socket_method() {
    static BIO_METHOD* const method = [] {
        BIO_METHOD* m = BIO_meth_new(BIO_get_new_index() | BIO_TYPE_SOURCE_SINK | BIO_TYPE_DESCRIPTOR, "ttiom socket");
        if (m != nullptr) {
            BIO_meth_set_write(m, bio_write);
            BIO_meth_set_read(m, bio_read);
            BIO_meth_set_ctrl(m, bio_ctrl);
            BIO_meth_set_create(m, bio_create);
            BIO_meth_set_destroy(m, bio_destroy);
        }
        return m;
    }();
    return method;
}

int select_alpn(
    SSL* /*ssl*/,
    const unsigned char** out,
    unsigned char* outlen,
    const unsigned char* in,
    unsigned int inlen,
    void* /*arg*/) {
    static constexpr unsigned char protos[] = "\x08http/1.1";
    unsigned char* chosen = nullptr;
    if (SSL_select_next_proto(&chosen, outlen, protos, sizeof protos - 1, in, inlen) != OPENSSL_NPN_NEGOTIATED) {
        return SSL_TLSEXT_ERR_NOACK;
    }
    *out = chosen;
    return SSL_TLSEXT_ERR_OK;
}

int no_passphrase(char* /*buf*/, int /*size*/, int /*rwflag*/, void* /*u*/) { return 0; }

// The file's text, or ConfigError(key, "cannot read <path>: <reason>").
std::string read_file(const std::filesystem::path& path, const char* key) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        // NOLINTNEXTLINE(concurrency-mt-unsafe): startup, one thread
        throw ConfigError(key, "cannot read " + path.string() + ": " + std::strerror(errno));
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// One connection's SSL over the non-blocking fd. The handshake runs in the first read() or write_all(), after
// the Server has registered the Transport, so interrupt() can end a pending one.
class TlsTransport final : public Transport {
public:
    TlsTransport(int fd, SSL_CTX* ctx, Deadline handshake, Log& log) :
        Transport(fd), handshake_deadline_(handshake), log_(log), client_(peer_address(fd)) {
        ssl_ = SSL_new(ctx);
        BIO* bio = ssl_ != nullptr ? BIO_new(socket_method()) : nullptr;
        if (bio == nullptr) {
            return;
        }
        BIO_set_data(bio, reinterpret_cast<void*>(static_cast<std::intptr_t>(fd)));  // NOLINT
        BIO_set_init(bio, 1);
        SSL_set_bio(ssl_, bio, bio);  // one reference for both
        SSL_set_accept_state(ssl_);
        ready_ = true;
    }
    ~TlsTransport() override { SSL_free(ssl_); }
    TlsTransport(const TlsTransport&) = delete;
    TlsTransport& operator=(const TlsTransport&) = delete;

    bool ready() const { return ready_; }

    Io read(std::span<char> into, std::size_t& got, Deadline deadline) override {
        got = 0;
        if (const Io h = handshake(deadline); h != Io::ok) {
            return h;
        }
        for (;;) {
            if (interrupted()) {
                return Io::failed;
            }
            ERR_clear_error();
            if (SSL_read_ex(ssl_, into.data(), into.size(), &got) == 1) {
                return Io::ok;
            }
            got = 0;
            const int e = SSL_get_error(ssl_, 0);
            if (e == SSL_ERROR_ZERO_RETURN) {
                return interrupted() ? Io::failed : Io::eof;
            }
            if (const Io w = wait_for(e, deadline); w != Io::ok) {
                return w;
            }
        }
    }

    Io write_all(std::span<const char> bytes, Deadline deadline) override {
        if (const Io h = handshake(deadline); h != Io::ok) {
            return h;
        }
        while (!bytes.empty()) {
            if (interrupted()) {
                broken_ = true;
                return Io::failed;
            }
            ERR_clear_error();
            std::size_t n = 0;
            if (SSL_write_ex(ssl_, bytes.data(), bytes.size(), &n) == 1) {
                bytes = bytes.subspan(n);
                continue;
            }
            if (const Io w = wait_for(SSL_get_error(ssl_, 0), deadline); w != Io::ok) {
                broken_ = true;  // a record may be half sent: no close_notify after it
                return w;
            }
        }
        return interrupted() ? Io::failed : Io::ok;
    }

    void close_write() override {
        if (handshaken_ && !broken_ && !interrupted()) {
            ERR_clear_error();
            SSL_shutdown(ssl_);  // close_notify once, not waiting for the peer's
        }
        ::shutdown(fd(), SHUT_WR);
    }

private:
    // A WANT_READ/WANT_WRITE as a poll for that event; any other error is fatal for this SSL.
    Io wait_for(int ssl_error, Deadline deadline) {
        if (ssl_error == SSL_ERROR_WANT_READ || ssl_error == SSL_ERROR_WANT_WRITE) {
            const Io w = wait_ready(ssl_error == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, deadline);
            if (w == Io::failed) {
                broken_ = true;
            }
            return w;
        }
        broken_ = true;
        return Io::failed;
    }

    Io handshake(Deadline call_deadline) {
        if (handshaken_ || handshake_ != Io::ok) {
            return handshake_;
        }
        const Deadline deadline = std::min(handshake_deadline_, call_deadline);
        for (;;) {
            if (interrupted()) {
                return handshake_ = Io::failed;
            }
            ERR_clear_error();
            const int rc = SSL_accept(ssl_);
            if (rc == 1) {
                handshaken_ = true;
                return Io::ok;
            }
            const int e = SSL_get_error(ssl_, rc);
            if (e == SSL_ERROR_WANT_READ || e == SSL_ERROR_WANT_WRITE) {
                const Io w = wait_ready(e == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT, deadline);
                if (w == Io::ok) {
                    continue;
                }
                return failed_handshake(w, w == Io::timeout ? "timeout" : "poll failed");
            }
            const int saved = errno;
            std::string reason;
            if (e == SSL_ERROR_ZERO_RETURN) {
                reason = "closed by the client";
            } else if (e == SSL_ERROR_SYSCALL) {
                // NOLINTNEXTLINE(concurrency-mt-unsafe): strerror's text is copied at once
                reason = ssl_reason(saved != 0 ? std::strerror(saved) : "closed by the client");
            } else {
                reason = ssl_reason("ssl error " + std::to_string(e));
            }
            return failed_handshake(Io::failed, reason);
        }
    }

    Io failed_handshake(Io result, const std::string& reason) {
        broken_ = true;
        handshake_ = result;
        if (!interrupted()) {
            log_.write(Level::debug, {{"type", "tls_handshake_failed"}, {"reason", reason}, {"client", client_}});
        }
        return result;
    }

    SSL* ssl_ = nullptr;
    bool ready_ = false;
    Deadline handshake_deadline_;
    Log& log_;
    std::string client_;
    bool handshaken_ = false;
    Io handshake_ = Io::ok;  // ok until the handshake fails; then its result, for every later call
    bool broken_ = false;    // a fatal error, a failed write or a failed handshake: no SSL_shutdown
};

}  // namespace

TlsContext TlsContext::load(const std::filesystem::path& cert, const std::filesystem::path& key) {
    (void)read_file(cert, "tls.cert");
    std::shared_ptr<SSL_CTX> ctx(SSL_CTX_new(TLS_server_method()), SSL_CTX_free);
    if (!ctx) {
        throw ConfigError("tls.cert", "SSL_CTX_new: " + ssl_reason("failed"));
    }
    SSL_CTX* c = ctx.get();
    SSL_CTX_set_min_proto_version(c, TLS1_2_VERSION);
    SSL_CTX_set_options(c, SSL_OP_IGNORE_UNEXPECTED_EOF);  // a FIN without close_notify is an EOF, as on TCP
    SSL_CTX_set_default_passwd_cb(c, no_passphrase);       // never a terminal prompt
    ERR_clear_error();
    if (SSL_CTX_use_certificate_chain_file(c, cert.c_str()) != 1) {
        throw ConfigError("tls.cert", "not a PEM certificate: " + cert.string() + ": " + ssl_reason("no certificate"));
    }
    const std::string key_text = read_file(key, "tls.key");
    if (key_text.find("ENCRYPTED") != std::string::npos) {
        throw ConfigError("tls.key", "encrypted keys are not supported: " + key.string());
    }
    ERR_clear_error();
    const std::unique_ptr<BIO, decltype(&BIO_free)> bio(
        BIO_new_mem_buf(key_text.data(), static_cast<int>(key_text.size())), BIO_free);
    const std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> pkey(
        bio ? PEM_read_bio_PrivateKey(bio.get(), nullptr, no_passphrase, nullptr) : nullptr, EVP_PKEY_free);
    if (!pkey) {
        throw ConfigError("tls.key", "not a PEM private key: " + key.string() + ": " + ssl_reason("no key"));
    }
    ERR_clear_error();
    // SSL_CTX_use_PrivateKey checks the key against the certificate already loaded.
    if (SSL_CTX_use_PrivateKey(c, pkey.get()) != 1 || SSL_CTX_check_private_key(c) != 1) {
        throw ConfigError("tls.key", "does not match tls.cert: " + key.string() + ": " + ssl_reason("mismatch"));
    }
    SSL_CTX_set_alpn_select_cb(c, select_alpn, nullptr);
    ERR_clear_error();
    return TlsContext(std::move(ctx));
}

TransportFactory TlsContext::transport_factory(Log& log) const {
    return [ctx = ctx_, &log](int fd, Deadline handshake) -> std::unique_ptr<Transport> {
        auto t = std::make_unique<TlsTransport>(fd, ctx.get(), handshake, log);
        if (!t->ready()) {
            log.warning("tls_failed", "SSL_new: " + ssl_reason("failed"));
            return nullptr;  // t closes the fd
        }
        return t;
    };
}

std::vector<ListenerSpec> https_listeners(const Config& config, const TlsContext& tls, Log& log) {
    const std::string https = config.get_string("listen.https");
    if (https.empty()) {
        return {};
    }
    return {{"https", parse_listen_address(https), tls.transport_factory(log)}};
}

}  // namespace ttiom::server
