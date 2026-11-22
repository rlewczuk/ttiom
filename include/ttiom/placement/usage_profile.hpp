// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "ttiom/placement/policy.hpp"

namespace ttiom::placement {

struct ProfileOptions {
    std::filesystem::path shipped;  // never written
    std::filesystem::path learned;  // the engine's counts; replaced atomically by save()
    bool read_only = false;         // count in memory, never write
    bool shipped_only = false;      // learned counts are neither read nor written
    // The model's dimensions (the Coded Pack's), 0: the shipped file's. The profile uses rows 0…layers−1 and
    // refuses a file with fewer rows or other experts (docs/formats.md § Usage Profile).
    std::uint16_t layers = 0, experts = 0;
};

// The Usage Profile (docs/formats.md § Usage Profile): shipped counts plus the
// engine-learned ones, per (Backbone layer, expert). Warnings go to std::cerr.
class UsageProfile {
public:
    // A missing or invalid shipped file (fewer rows or other experts than the options' dimensions) throws
    // std::runtime_error naming the path and the reason. A missing learned file gives zeros; an unreadable or
    // wrong-shaped one gives a warning and zeros, and the next save replaces it.
    static UsageProfile load(const ProfileOptions&);

    std::uint16_t layers() const { return layers_; }
    std::uint16_t experts() const { return experts_; }
    std::uint32_t k() const { return k_; }

    // shipped + learned, or shipped alone with shipped_only; experts() values.
    std::span<const std::uint64_t> counts(std::uint16_t layer) const;

    // Adds 1 per pick to the learned counts (nothing with shipped_only).
    void count(const LayerStep&);

    // Writes <learned>.tmp, fsyncs it and renames it over <learned>. Does nothing
    // and returns true with read_only or shipped_only. On failure: a warning,
    // false, and the old file left intact.
    bool save() const;

private:
    UsageProfile() = default;
    ProfileOptions options_;
    std::uint16_t layers_ = 0, experts_ = 0;
    std::uint32_t k_ = 0;
    std::string model_;
    std::vector<std::uint64_t> learned_;   // layer-major
    std::vector<std::uint64_t> combined_;  // what counts() returns
    std::uint64_t learned_tokens_ = 0;
};

}  // namespace ttiom::placement
