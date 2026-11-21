// SPDX-License-Identifier: Apache-2.0

#pragma once

// Test certificates made with the OpenSSL API (003-SERVER/TLS spec § Tests): an EC P-256 key and a self-signed
// X.509 v3 certificate for DNS:localhost and IP:127.0.0.1, valid from an hour ago for a day, as PEM files.

#include <string>

#include "temp_dir.hpp"

namespace ttiom::test::server {

struct TestCert {
    std::string cert_path, key_path;  // <dir>/<name>.crt, <dir>/<name>.key
    std::string cert_pem, key_pem;
};

TestCert make_test_cert(const TempDir& dir, const std::string& name = "server");

// The cert's key re-encrypted (AES-128-CBC, passphrase "x"): <dir>/<name>-encrypted.key.
std::string write_encrypted_key(const TempDir& dir, const TestCert& cert, const std::string& name = "server");

}  // namespace ttiom::test::server
