// SPDX-License-Identifier: Apache-2.0

#include "tls_cert.hpp"

#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include <memory>
#include <stdexcept>

namespace ttiom::test::server {

namespace {

template <auto Free>
struct Deleter {
    template <typename T>
    void operator()(T* p) const {
        Free(p);
    }
};
using Key = std::unique_ptr<EVP_PKEY, Deleter<EVP_PKEY_free>>;
using Cert = std::unique_ptr<X509, Deleter<X509_free>>;
using Bio = std::unique_ptr<BIO, Deleter<BIO_free>>;
using Ext = std::unique_ptr<X509_EXTENSION, Deleter<X509_EXTENSION_free>>;

void check(bool ok, const char* what) {
    if (!ok) {
        throw std::runtime_error(std::string("test cert: ") + what);
    }
}

std::string drain(BIO* b) {
    char* data = nullptr;
    const long n = BIO_get_mem_data(b, &data);
    return {data, static_cast<std::size_t>(n)};
}

void add_ext(X509* x, int nid, const char* value) {
    X509V3_CTX ctx;
    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, x, x, nullptr, nullptr, 0);
    const Ext e(X509V3_EXT_conf_nid(nullptr, &ctx, nid, value));
    check(e != nullptr && X509_add_ext(x, e.get(), -1) == 1, "extension");
}

}  // namespace

TestCert make_test_cert(const TempDir& dir, const std::string& name) {
    const Key key(EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", "P-256"));
    check(key != nullptr, "keygen");
    const Cert x(X509_new());
    check(x != nullptr, "X509_new");
    check(X509_set_version(x.get(), 2) == 1, "version");  // v3
    ASN1_INTEGER_set(X509_get_serialNumber(x.get()), 1);
    X509_gmtime_adj(X509_getm_notBefore(x.get()), -3600);
    X509_gmtime_adj(X509_getm_notAfter(x.get()), 24L * 3600);
    X509_NAME* subject = X509_get_subject_name(x.get());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): OpenSSL's byte strings
    X509_NAME_add_entry_by_txt(
        subject, "CN", MBSTRING_ASC, reinterpret_cast<const unsigned char*>(name.c_str()), -1, -1, 0);
    check(X509_set_issuer_name(x.get(), subject) == 1, "issuer");
    check(X509_set_pubkey(x.get(), key.get()) == 1, "pubkey");
    add_ext(x.get(), NID_basic_constraints, "critical,CA:TRUE");
    add_ext(x.get(), NID_subject_alt_name, "DNS:localhost,IP:127.0.0.1");
    check(X509_sign(x.get(), key.get(), EVP_sha256()) > 0, "sign");

    const Bio cert_bio(BIO_new(BIO_s_mem()));
    const Bio key_bio(BIO_new(BIO_s_mem()));
    check(PEM_write_bio_X509(cert_bio.get(), x.get()) == 1, "cert PEM");
    check(PEM_write_bio_PrivateKey(key_bio.get(), key.get(), nullptr, nullptr, 0, nullptr, nullptr) == 1, "key PEM");
    TestCert c;
    c.cert_pem = drain(cert_bio.get());
    c.key_pem = drain(key_bio.get());
    c.cert_path = dir.write(name + ".crt", c.cert_pem).string();
    c.key_path = dir.write(name + ".key", c.key_pem).string();
    return c;
}

std::string write_encrypted_key(const TempDir& dir, const TestCert& cert, const std::string& name) {
    const Bio in(BIO_new_mem_buf(cert.key_pem.data(), static_cast<int>(cert.key_pem.size())));
    const Key key(PEM_read_bio_PrivateKey(in.get(), nullptr, nullptr, nullptr));
    check(key != nullptr, "read key");
    const Bio out(BIO_new(BIO_s_mem()));
    static const char pass[] = "x";
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): OpenSSL's non-const passphrase parameter
    auto* kstr = reinterpret_cast<unsigned char*>(const_cast<char*>(pass));  // NOLINT
    check(
        PEM_write_bio_PrivateKey(out.get(), key.get(), EVP_aes_128_cbc(), kstr, 1, nullptr, nullptr) == 1,
        "encrypted key PEM");
    return dir.write(name + "-encrypted.key", drain(out.get())).string();
}

}  // namespace ttiom::test::server
