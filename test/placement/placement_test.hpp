// SPDX-License-Identifier: Apache-2.0

// What the test_placement sources share: a per-process scratch directory, a
// Usage Profile writer built field by field from docs/formats.md, and a capture
// of std::cerr.

#pragma once

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace ttiom::test::placement {

// <build>/test/placement/scratch/<pid>/, made on first use and removed at exit.
inline const std::filesystem::path& scratch_dir() {
    struct Dir {
        std::filesystem::path path = std::filesystem::path(TTIOM_PLACEMENT_SCRATCH) / std::to_string(::getpid());
        Dir() { std::filesystem::create_directories(path); }
        Dir(const Dir&) = delete;
        Dir& operator=(const Dir&) = delete;
        ~Dir() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    };
    static const Dir dir;
    return dir.path;
}

// Little-endian field writers.
template <typename T>
void put(std::vector<std::uint8_t>& out, T value) {
    std::uint8_t b[sizeof(T)];
    std::memcpy(b, &value, sizeof(T));
    out.insert(out.end(), b, b + sizeof(T));
}
inline void put_text(std::vector<std::uint8_t>& out, const std::string& s, std::size_t width) {
    std::vector<std::uint8_t> field(width, 0);
    std::memcpy(field.data(), s.data(), std::min(s.size(), width));
    out.insert(out.end(), field.begin(), field.end());
}

// A Usage Profile file (docs/formats.md § Usage Profile), field by field.
struct ProfileFile {
    std::uint32_t layers = 40;
    std::uint32_t experts = 384;
    std::uint32_t k = 6;
    std::uint64_t tokens = 0;
    std::string source = "test";
    std::string model = "DeepSeek-V4.1-Flash-1017";
    std::vector<std::uint64_t> counts;  // layers x experts, layer-major; empty = zeros

    std::vector<std::uint8_t> bytes() const {
        std::vector<std::uint8_t> b;
        for (char c : std::string("TTIOM-UP")) {
            b.push_back(static_cast<std::uint8_t>(c));
        }
        put<std::uint16_t>(b, 1);
        put<std::uint16_t>(b, 0);
        put<std::uint32_t>(b, 128);
        put<std::uint32_t>(b, layers);
        put<std::uint32_t>(b, experts);
        put<std::uint32_t>(b, 1);
        put<std::uint32_t>(b, k);
        put<std::uint64_t>(b, tokens);
        put_text(b, source, 56);
        put_text(b, model, 32);
        for (std::size_t i = 0; i < std::size_t{layers} * experts; ++i) {
            put<std::uint64_t>(b, counts.empty() ? 0 : counts[i]);
        }
        return b;
    }
};

inline void write_file(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

inline std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Captures std::cerr while it lives.
class CerrCapture {
public:
    CerrCapture() : old_(std::cerr.rdbuf(buffer_.rdbuf())) {}
    CerrCapture(const CerrCapture&) = delete;
    CerrCapture& operator=(const CerrCapture&) = delete;
    ~CerrCapture() { std::cerr.rdbuf(old_); }
    std::string text() const { return buffer_.str(); }

private:
    std::ostringstream buffer_;
    std::streambuf* old_;
};

}  // namespace ttiom::test::placement
