// SPDX-License-Identifier: Apache-2.0

// What the test_placement sources share: a per-process scratch directory, the
// model's dimensions and one-card budgets, a Usage Profile writer built field by
// field from docs/formats.md, and a capture of std::cerr.

#pragma once

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"

namespace ttiom::test::placement {

// DeepSeek-V4.1-Flash's: 40 Backbone layers, 384 Routed Experts, 6 picks per token.
inline constexpr ttiom::placement::TraceDims kDims{40, 384, 6};

// Budgets of one card at the model's dimensions, no Host Cache classes (every Host Variant resident).
inline ttiom::placement::Budgets one_card(std::uint64_t cache_bytes, std::vector<std::uint64_t> slot_bytes) {
    return {
        .layers = kDims.layers,
        .experts = kDims.experts,
        .picks = kDims.picks,
        .cards = {{cache_bytes, std::move(slot_bytes)}}};
}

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

// docs/formats.md § Records: pad(rec(L)) per layer of the IQ2_XS Host Pack.
inline constexpr std::uint64_t kA = 9'125'888, kB = 9'494'528, kC = 9'863'168, kD = 10'231'808, kE = 10'600'448,
                               kF = 10'969'088, kG = 11'337'728;
inline constexpr std::uint64_t kIq2xsLayer[40] = {
    kA, kA, kA, kA, kA, kA, kA, kA, kC, kD,  // 0-9
    kC, kB, kD, kA, kB, kA, kC, kF, kB, kA,  // 10-19
    kA, kC, kC, kG, kE, kG, kD, kD, kB, kB,  // 20-29
    kE, kC, kC, kA, kB, kA, kA, kA, kE, kC,  // 30-39
};

// The IQ2_XS Host Pack's slot bytes per (layer, expert), layer-major.
inline std::vector<std::uint64_t> iq2xs_slots() {
    std::vector<std::uint64_t> s;
    for (const std::uint64_t b : kIq2xsLayer) {
        s.insert(s.end(), 384, b);
    }
    return s;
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

// An anonymous in-memory file (memfd_create), opened by path as /proc/self/fd/N: a trace written and read back with
// nothing on disk or tmpfs.
class MemFile {
public:
    explicit MemFile(const char* name) : fd_(::memfd_create(name, MFD_CLOEXEC)) {
        if (fd_ < 0) {
            throw std::runtime_error(std::string("memfd_create: ") + std::strerror(errno));
        }
    }
    MemFile(const MemFile&) = delete;
    MemFile& operator=(const MemFile&) = delete;
    ~MemFile() { ::close(fd_); }
    std::filesystem::path path() const { return "/proc/self/fd/" + std::to_string(fd_); }

private:
    int fd_;
};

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
