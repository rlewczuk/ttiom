// SPDX-License-Identifier: Apache-2.0

#include "ttiom/placement/usage_profile.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <system_error>

namespace ttiom::placement {

namespace {

constexpr std::size_t kHeaderBytes = 128;
constexpr std::size_t kCells = std::size_t{kLayers} * kExperts;
constexpr const char* kModel = "DeepSeek-V4.1-Flash-1017";

template <typename T>
T get(const std::vector<std::uint8_t>& b, std::size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof(T));
    return v;
}

template <typename T>
void put(std::vector<std::uint8_t>& b, std::size_t off, T v) {
    std::memcpy(b.data() + off, &v, sizeof(T));
}

std::string text(const std::vector<std::uint8_t>& b, std::size_t off, std::size_t width) {
    std::string s(reinterpret_cast<const char*>(b.data() + off), width);
    return s.substr(0, s.find('\0'));
}

struct ProfileData {
    std::uint32_t k = 0;
    std::uint64_t tokens = 0;
    std::string model;
    std::vector<std::uint64_t> counts;  // rows 0-39, layer-major
};

// The file at `path`, or the reason it is not a Usage Profile for this model.
// nullopt with an empty reason: the file does not exist.
std::optional<ProfileData> read_profile(const std::filesystem::path& path, std::string& reason) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::error_code ec;
        reason = std::filesystem::exists(path, ec) ? "cannot open" : "";
        return std::nullopt;
    }
    const std::vector<std::uint8_t> b{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    if (f.bad()) {
        reason = "read error";
        return std::nullopt;
    }
    if (b.size() < kHeaderBytes) {
        reason = "shorter than the 128-byte header";
        return std::nullopt;
    }
    if (std::memcmp(b.data(), "TTIOM-UP", 8) != 0) {
        reason = "not a Usage Profile (magic)";
        return std::nullopt;
    }
    if (get<std::uint16_t>(b, 8) != 1) {
        reason = "unknown major version " + std::to_string(get<std::uint16_t>(b, 8));
        return std::nullopt;
    }
    const std::uint32_t header = get<std::uint32_t>(b, 12);
    const std::uint32_t layers = get<std::uint32_t>(b, 16);
    const std::uint32_t experts = get<std::uint32_t>(b, 20);
    if (header < kHeaderBytes || header % 8 != 0) {
        reason = "header_bytes " + std::to_string(header);
        return std::nullopt;
    }
    if (layers < kLayers || experts != kExperts) {
        reason = std::to_string(layers) + " x " + std::to_string(experts) + " counts, want >= 40 x 384";
        return std::nullopt;
    }
    if (get<std::uint32_t>(b, 24) != 1) {
        reason = "count type " + std::to_string(get<std::uint32_t>(b, 24)) + ", want 1 (u64)";
        return std::nullopt;
    }
    const std::uint64_t want = header + std::uint64_t{8} * layers * experts;
    if (b.size() != want) {
        reason = std::to_string(b.size()) + " bytes, want " + std::to_string(want);
        return std::nullopt;
    }
    ProfileData d;
    d.k = get<std::uint32_t>(b, 28);
    d.tokens = get<std::uint64_t>(b, 32);
    d.model = text(b, 96, 32);
    d.counts.resize(kCells);
    std::memcpy(d.counts.data(), b.data() + header, kCells * 8);
    return d;
}

void warn(const std::string& what, const std::filesystem::path& path, const std::string& reason) {
    std::cerr << "ttiom placement: warning: " << what << ": " << path.string() << ": " << reason << '\n';
}

// Writes all of `b` to `fd`.
bool write_all(int fd, const std::vector<std::uint8_t>& b) {
    std::size_t done = 0;
    while (done < b.size()) {
        const ssize_t n = ::write(fd, b.data() + done, b.size() - done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

}  // namespace

UsageProfile UsageProfile::load(const ProfileOptions& options) {
    UsageProfile p;
    p.options_ = options;
    std::string reason;
    std::optional<ProfileData> shipped = read_profile(options.shipped, reason);
    if (!shipped) {
        throw std::runtime_error(
            "usage profile: " + options.shipped.string() + ": " + (reason.empty() ? "no such file" : reason));
    }
    p.k_ = shipped->k;
    p.model_ = shipped->model;
    p.combined_ = std::move(shipped->counts);
    p.learned_.assign(kCells, 0);
    if (!options.shipped_only) {
        std::optional<ProfileData> learned = read_profile(options.learned, reason);
        if (learned) {
            p.learned_ = std::move(learned->counts);
            p.learned_tokens_ = learned->tokens;
            for (std::size_t i = 0; i < kCells; ++i) {
                p.combined_[i] += p.learned_[i];
            }
        } else if (!reason.empty()) {
            warn("learned usage profile ignored", options.learned, reason);
        }
    }
    return p;
}

std::span<const std::uint64_t> UsageProfile::counts(std::uint16_t layer) const {
    if (layer >= kLayers) {
        throw std::invalid_argument("usage profile: layer " + std::to_string(layer) + " out of range");
    }
    return std::span<const std::uint64_t>(combined_).subspan(std::size_t{layer} * kExperts, kExperts);
}

void UsageProfile::count(const LayerStep& step) {
    if (options_.shipped_only) {
        return;
    }
    if (step.layer >= kLayers) {
        throw std::invalid_argument("usage profile: layer " + std::to_string(step.layer) + " out of range");
    }
    const std::size_t row = std::size_t{step.layer} * kExperts;
    for (const Expert e : step.experts) {
        if (e < 0) {
            continue;
        }
        if (e >= kExperts) {
            throw std::invalid_argument("usage profile: expert " + std::to_string(e) + " out of range");
        }
        ++learned_[row + static_cast<std::size_t>(e)];
        ++combined_[row + static_cast<std::size_t>(e)];
    }
    if (step.layer == 0) {
        learned_tokens_ += step.tokens;
    }
}

bool UsageProfile::save() const {
    if (options_.read_only || options_.shipped_only) {
        return true;
    }
    std::vector<std::uint8_t> b(kHeaderBytes + kCells * 8, 0);
    std::memcpy(b.data(), "TTIOM-UP", 8);
    put<std::uint16_t>(b, 8, 1);
    put<std::uint16_t>(b, 10, 0);
    put<std::uint32_t>(b, 12, kHeaderBytes);
    put<std::uint32_t>(b, 16, kLayers);
    put<std::uint32_t>(b, 20, kExperts);
    put<std::uint32_t>(b, 24, 1);
    put<std::uint32_t>(b, 28, k_);
    put<std::uint64_t>(b, 32, learned_tokens_);
    std::memcpy(b.data() + 40, "learned", 7);
    const std::string model = model_.empty() ? kModel : model_;
    std::memcpy(b.data() + 96, model.data(), std::min<std::size_t>(model.size(), 32));
    std::memcpy(b.data() + kHeaderBytes, learned_.data(), kCells * 8);

    const std::filesystem::path& path = options_.learned;
    const std::string tmp = path.string() + ".tmp";
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        warn("cannot save the learned usage profile", path, std::strerror(errno));
        return false;
    }
    const bool written = write_all(fd, b) && ::fsync(fd) == 0;
    const int write_errno = errno;
    const bool closed = ::close(fd) == 0;
    if (!written || !closed || std::rename(tmp.c_str(), path.c_str()) != 0) {
        warn("cannot save the learned usage profile", path, std::strerror(written ? errno : write_errno));
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        return false;
    }
    return true;
}

}  // namespace ttiom::placement
