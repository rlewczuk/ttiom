// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace ttiom::placement {

// placement.strata.*: Strata's constants (ds4_model.cu L1108-1114, L4536, L7080), except max_inflight:
// Strata's 8 bound decode's swaps; 32 was tuned on Gen4 x4 and this SSD (docs/PERF.md § Placement sweep).
struct StrataConfig {
    double heat_scale = 512.0;
    float decay = 0.9f;
    std::uint32_t decay_tokens = 256;
    float margin = 1.25f;
    float bonus = 1.0f;
    std::uint32_t max_inflight = 32;
    bool operator==(const StrataConfig&) const = default;
};

// placement.tiered.*: the tiered policy's Host tier and gates (docs/architecture.md § 10.2, tiered); the Hot tier keeps
// placement.strata.*.
struct TieredConfig {
    float host_margin = 1.0f;  // admission case 3: heat_t > host_margin · heat_u + host_bonus
    float host_bonus = 1.0f;
    std::uint32_t tail_keep = 1;  // tail duplicates per layer: its coldest Hot Experts
    double reserve_gain = 1.5;    // reserve target = clamp(⌈gain · ema⌉, floor, max(floor, ⌊reserve_max · slots⌋))
    double reserve_max = 0.02;
    std::uint64_t swap_io_budget = 4'194'304;  // G2: SSD bytes per token added to the swap credit
    std::uint32_t swap_backlog_records = 2;    // G2: no swap while Tick.io.queued[1] > this × max slot_bytes
    bool operator==(const TieredConfig&) const = default;
};

struct ProfileConfig {              // placement.profile.*
    std::filesystem::path shipped;  // empty: the Model Directory manifest's (ENGINE resolves it)
    std::filesystem::path learned;  // empty: <model-dir>/usage-profile.learned (learned_profile_path)
    bool read_only = false;
    bool shipped_only = false;
    bool operator==(const ProfileConfig&) const = default;
};

struct Config {                     // ENGINE's `placement` object
    std::string policy = "strata";  // strata, static or tiered
    StrataConfig strata{};
    TieredConfig tiered{};
    ProfileConfig profile{};
    std::filesystem::path trace{};  // empty: off
    bool operator==(const Config&) const = default;
};

// Reads the content of the `placement` object. An unknown key, a wrong JSON type
// or a value out of range throws std::invalid_argument naming the dotted key
// (e.g. placement.strata.margin).
Config parse_config(const nlohmann::json& placement);

// The same shape parse_config reads; parse_config(to_json(c)) == c.
nlohmann::json to_json(const Config&);

// placement.profile.learned, or <model_dir>/usage-profile.learned when it is empty.
std::filesystem::path learned_profile_path(const Config&, const std::filesystem::path& model_dir);

}  // namespace ttiom::placement
