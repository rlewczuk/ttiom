// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/placement/config.hpp"

namespace ttiom::engine {

// A bad config key or value (PROCESS turns it into the fatal bad_config, exit 2).
class ConfigError : public std::runtime_error {  // what(): "<key>: <reason>"
public:
    ConfigError(std::string key, const std::string& reason);
    const std::string& key() const { return key_; }  // the dotted key; "" only for a file that is not one JSON object

private:
    std::string key_;
};

// Event names: default, hardware, file, set, reproducible. hardware: the hardware-defaults table's row
// (src/engine/hardware_defaults.hpp), which replaces only a built-in default.
enum class Source : std::uint8_t { default_value, hardware, file, set, reproducible };

struct MemoryLimits {
    std::uint64_t rlimit_memlock_soft;  // RLIM_INFINITY as UINT64_MAX
    std::uint64_t mem_available;        // /proc/meminfo, in B
};
MemoryLimits read_memory_limits();  // getrlimit, /proc/meminfo; std::runtime_error on failure

struct HardwareRow;  // src/engine/hardware_defaults.hpp

struct CpuTopology {
    std::vector<std::vector<int>> cores;  // each core's logical CPUs ascending; cores by first CPU
};

// /sys/devices/system/cpu/cpu*/topology/thread_siblings_list of the online CPUs, limited to the process's
// affinity mask (sched_getaffinity; unfiltered when that call fails).
CpuTopology read_cpu_topology();

// The CPUs of `topology` that are in `allowed`; cores left without a CPU are dropped, the order is kept.
CpuTopology mask_cpu_topology(const CpuTopology& topology, const std::vector<int>& allowed);

struct SsdDirKey {  // one prompt_cache.ssd.dirs entry, as given
    std::filesystem::path path;
    double max_gib = 0;
};

struct ConfigOptions {
    bool fake = false;                          // --fake-backend: the fake.* keys exist, model_dir may be empty
    std::optional<CpuTopology> topology;        // unset: read_cpu_topology()
    std::optional<std::string> model_dir_env;   // unset: getenv("TTIOM_MODEL_DIR")
    std::optional<MemoryLimits> memory_limits;  // memory.cap_mib "auto"'s inputs; unset: read_memory_limits()
    const std::vector<HardwareRow>* hardware_rows = nullptr;  // unset: hardware_rows(), the measured table
};

// The registry of every engine config key: type, default, range, value and where the value came from.
// Calls in this order: the constructor, load_file at most once, apply_model_dir / apply_set in command-line
// order, finish() once; then only the const members, from any thread. A mutator that throws ConfigError
// leaves the object unusable. Another order, a getter before finish(), an unknown key or the wrong getter
// for a key's type throws std::logic_error.
class Config {
public:
    explicit Config(const ConfigOptions& = {});
    void load_file(const std::filesystem::path&);        // source file
    void apply_set(std::string_view key_equals_value);   // "KEY=VALUE" split at the first '='; source set
    void apply_model_dir(const std::filesystem::path&);  // model_dir, source set
    void finish();  // the hardware row's values, Reproducible Mode's forced values, then the cross-key checks

    bool fake() const { return fake_; }
    bool get_bool(std::string_view key) const;
    std::int64_t get_int(std::string_view key) const;
    double get_number(std::string_view key) const;          // a number key (moe.skip.threshold, mass_budget)
    std::string get_string(std::string_view key) const;     // strings, paths, enums, cpulists as written
    std::vector<int> get_cpus(std::string_view key) const;  // a cpulist key, parsed
    std::vector<std::filesystem::path> get_paths(std::string_view key) const;  // a path_list key, as given
    std::optional<std::uint64_t> cache_budget_mib() const;                     // nullopt: "auto"
    std::optional<std::uint64_t> memory_cap_mib() const;                       // nullopt: "auto"
    std::optional<std::uint64_t> prompt_cache_host_mib() const;                // nullopt: "auto"
    std::vector<SsdDirKey> prompt_cache_ssd_dirs() const;
    const nlohmann::json& value(std::string_view key) const;
    Source source(std::string_view key) const;
    const placement::Config& placement() const;              // parse_config of the placement.* keys, nested
    void write_config_event(std::ostream&, double t) const;  // one line, flushed

    struct KeyDef;

private:
    struct Entry {
        const KeyDef* def;
        nlohmann::json value;
        Source source;
    };
    enum class State : std::uint8_t { open, setting, finished, broken };

    void assign(const std::string& key, nlohmann::json raw, Source source);
    void reparse_placement(const std::string& key);
    void check_mutable(const char* what);
    const Entry& entry(std::string_view key, const char* getter) const;
    std::optional<std::uint64_t> budget(std::string_view key, const char* getter) const;  // a Kind::budget key
    void apply_file_object(const nlohmann::json& object, const std::string& prefix);
    bool is_prefix(const std::string& path) const;

    void apply_hardware_row();

    bool fake_;
    int cores_;  // the topology's cores: the hardware key's
    std::optional<MemoryLimits> memory_limits_;
    const std::vector<HardwareRow>* hardware_rows_;
    nlohmann::json hardware_;  // the config event's hardware {cores, cap (MiB), row}
    State state_ = State::open;
    std::map<std::string, Entry, std::less<>> entries_;
    placement::Config placement_;
};

// The Prompt Cache's host Tier is asked for (prompt_cache.host.mib not 0) and Reproducible Mode allows it (off there
// unless prompt_cache.reproducible). Without an SSD directory this is the Prompt Cache's on state.
bool prompt_cache_wanted(const Config&);

// The engine's KV sets: sessions, plus prompt_cache.device.sessions while prompt_cache_wanted. At most sessions of them
// run at once; the rest keep idle chains (the Prompt Cache's device Tier).
std::int32_t kv_sets(const Config&);

inline constexpr int kSkipLayers = 40;  // moe.skip.layer_thresholds' layers: the model's Backbone layers

// moe.skip.layer_thresholds: "" or "L:v,L:v" (L 0..39, each once; v in [0, 1]), in the written order. ConfigError
// naming the key otherwise.
std::vector<std::pair<int, double>> parse_layer_thresholds(std::string_view);

// The moe.skip.* keys other than candidates that are not at their default while candidates is off: the
// skip_inactive warning's (docs/engine.md). Empty when candidates is on.
std::vector<std::string> inactive_skip_keys(const Config&);

}  // namespace ttiom::engine
