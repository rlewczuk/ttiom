// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/config.hpp"

#include <sched.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

#include "engine/build_info.hpp"
#include "engine/hardware_defaults.hpp"
#include "engine/memory_ledger.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/version.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::engine {

using nlohmann::json;

namespace {

// depth_list: reader.depth, checked by reader::parse_depth. path_list: a JSON array of non-empty strings.
// number: a JSON number in [num_min, num_max]. layer_values: moe.skip.layer_thresholds, parse_layer_thresholds.
// ssd_dirs: prompt_cache.ssd.dirs, a JSON array of {"path": non-empty string, "max_gib": number in (0, 1048576]}.
enum class Kind : std::uint8_t {
    boolean,
    integer,
    number,
    string,
    path,
    path_list,
    enumeration,
    cpulist,
    budget,
    depth_list,
    layer_values,
    ssd_dirs,
    placement
};

constexpr std::int64_t int32_max = std::numeric_limits<std::int32_t>::max();

}  // namespace

struct Config::KeyDef {
    std::string_view key;
    Kind kind;
    json def;  // null: computed by the constructor (CPU rule, model_dir), or off (fake.markup_logit)
    std::int64_t min = 0;
    std::int64_t max = int32_max;
    std::vector<std::string_view> choices = {};    // enumeration
    bool non_empty = false;                        // cpulist
    const char* (*check)(std::int64_t) = nullptr;  // an integer's extra rule: the reason it fails, or nullptr
    double num_min = 0.0, num_max = 1.0;           // number
};

namespace {

using KeyDef = Config::KeyDef;

const char* chunk_rule(std::int64_t v) {
    if (v % 32 != 0) {
        return "must be a multiple of 32";
    }
    if (v > 256 && v % 256 != 0) {
        return "must be a multiple of 256 above 256";
    }
    return nullptr;
}

// A MiB key whose bytes (N << 20) must fit 64 bits.
const char* mib_bytes_rule(std::int64_t mib) {
    return mib >= (std::int64_t{1} << 44) ? "must be below 2^44 (its bytes fit 64 bits)" : nullptr;
}

// Every key but placement.* (POLICY's, from to_json) and fake.*; ../spec.md § Configuration keys, CONFIG spec § Keys.
const std::vector<KeyDef>& engine_keys() {
    static const std::vector<KeyDef> keys = {
        {"model_dir", Kind::path, nullptr},
        {"context_length", Kind::integer, 131072, 1, 131072},
        {"sessions", Kind::integer, 1, 1, 32},
        {"reproducible", Kind::boolean, false},
        {"step_timeout_ms", Kind::integer, 120000, 1000},
        {"input.max_line_bytes",
         Kind::integer,
         static_cast<std::int64_t>(protocol::default_max_line_bytes),
         4096},  // the doc's bound (docs/ENGINE-JSONL.md § Requests)
        {"device.id", Kind::integer, 0},
        {"device.trace_region_mib", Kind::integer, 160, 16},
        {"prefill.chunk_tokens", Kind::integer, 2048, 32, 131072, {}, false, chunk_rule},
        {"prefill.shared_chunk_tokens", Kind::integer, 2048, 32, 131072, {}, false, chunk_rule},
        {"prefill.stream_slots", Kind::budget, "auto", 2},
        {"prefill.sweep_tokens", Kind::budget, "auto", 32},
        {"prefill.layer_skip", Kind::boolean, false},  // 005-SSD-STREAMING/LAYER-SKIP; docs/engine.md
        {"threads.step_cpu", Kind::integer, nullptr, 0, 1023},
        {"threads.aux_cpus", Kind::cpulist, nullptr, 0, 0, {}, true},
        {"host.cpus", Kind::cpulist, nullptr, 0, 0, {}, true},
        {"host.spin_us", Kind::integer, 2000},
        {"host.decode_spin_us", Kind::integer, 10000},
        {"host.form", Kind::enumeration, "iq2_xs", 0, 0, {"iq2_xs", "mxfp4"}},  // rule: the hardware table
        {"engram.decode_readers", Kind::integer, 4, 1},
        {"engram.batch_readers", Kind::integer, 16, 1},
        {"engram.cpus", Kind::cpulist, nullptr, 0, 0, {}, true},
        {"memory.lock_host_variants", Kind::boolean, true},
        {"memory.cap_mib", Kind::budget, "auto", 1, int32_max, {}, false, mib_bytes_rule},
        {"moe.host_fill", Kind::boolean, true},
        // The opt-in skip rule (005-SSD-STREAMING/OFFLINE-SKIP); min_keep's bound is k = 6, substitute_top's the
        // 384 experts.
        {"moe.skip.candidates", Kind::enumeration, "off", 0, 0, {"off", "offline", "cold"}},
        {"moe.skip.threshold", Kind::number, 0.0},
        {"moe.skip.layer_thresholds", Kind::layer_values, ""},
        {"moe.skip.mass_budget", Kind::number, 0.0},
        {"moe.skip.min_keep", Kind::integer, 2, 1, 6},
        {"moe.skip.renormalize", Kind::boolean, false},
        {"moe.skip.substitute", Kind::boolean, false},
        {"moe.skip.substitute_top", Kind::integer, 12, 7, 384},
        {"cache.budget_mib", Kind::budget, "auto"},
        {"cache.reserve_mib", Kind::integer, 600},
        {"cache.verify_checksums", Kind::boolean, false},
        {"cache.write_kib", Kind::integer, 256, 1},
        {"reader.cpus", Kind::cpulist, nullptr},
        {"reader.depth", Kind::depth_list, "auto"},
        {"reader.part_kib", Kind::integer, 4096, 68, 4096},
        {"reader.engram_drive_depth", Kind::budget, "auto", 1},
        {"reader.replica_dirs", Kind::path_list, json::array()},
        {"reader.replica_choice", Kind::enumeration, "expected", 0, 0, {"expected", "round_robin"}},
        {"log.level", Kind::enumeration, "info", 0, 0, {"warning", "info", "debug"}},
        {"perf.breakdown", Kind::boolean, true},
        {"perf.sync_segments", Kind::boolean, false},
        {"perf.layer_events", Kind::boolean, false},
        // The Prompt Cache (006-CACHE/ENGINE-SAVE; docs/engine.md § Prompt Cache): durations in whole seconds.
        {"prompt_cache.device.sessions", Kind::integer, 0, 0, 31},  // KV sets beyond sessions (DEVICE-SETS)
        {"prompt_cache.host.mib", Kind::budget, "auto", 0, int32_max, {}, false, mib_bytes_rule},
        {"prompt_cache.ttl", Kind::integer, 259200, 1},
        {"prompt_cache.orphan_ttl", Kind::integer, 600, 0},
        {"prompt_cache.min_tokens", Kind::integer, 1024, 0},
        {"prompt_cache.log.break_tokens", Kind::integer, 100, 0},
        {"prompt_cache.log.dir", Kind::path, ""},
        {"prompt_cache.salt", Kind::string, ""},
        {"prompt_cache.reproducible", Kind::boolean, false},
        {"prompt_cache.ssd.dirs", Kind::ssd_dirs, json::array()},  // SSD-READS; docs/engine.md
        {"prompt_cache.ssd.fsync", Kind::boolean, false},
        {"prompt_cache.ssd.write_mib_s", Kind::integer, 256, 1},
        {"prompt_cache.ssd.persist", Kind::boolean, true},
    };
    return keys;
}

// Only with ConfigOptions::fake; what they do: 002-ENGINE/ENGINE/SEAM.
const std::vector<KeyDef>& fake_keys() {
    static const std::vector<KeyDef> keys = {
        {"fake.salt", Kind::integer, 0},
        {"fake.eos_after", Kind::integer, 16, -1},
        {"fake.step_ms", Kind::integer, 0},
        {"fake.hang_at_step", Kind::integer, -1, -1},
        {"fake.join_at_step", Kind::integer, -1, -1},
        {"fake.join_marks", Kind::integer, 15, 0},
        {"fake.join_every_ms", Kind::integer, 200, 1},
        {"fake.join_stall", Kind::boolean, false},
        {"fake.throw_at_step", Kind::integer, -1, -1},
        {"fake.warn_at_step", Kind::integer, -1, -1},
        {"fake.tie_logits", Kind::boolean, false},
        {"fake.kv_logits", Kind::boolean, false},
        {"fake.special_logit", Kind::number, -30.0, 0, int32_max, {}, false, nullptr, -30.0, 30.0},
        {"fake.markup_logit", Kind::number, nullptr, 0, int32_max, {}, false, nullptr, -30.0, 30.0},
        {"fake.cache_read_ms", Kind::integer, 0},
    };
    return keys;
}

// placement.* keys: parse_config checks them.
const KeyDef placement_key{"placement.*", Kind::placement, nullptr};

const char* source_name(Source s) {
    switch (s) {
        case Source::default_value: return "default";
        case Source::hardware: return "hardware";
        case Source::file: return "file";
        case Source::set: return "set";
        case Source::reproducible: return "reproducible";
    }
    return "?";
}

void flatten(const json& j, const std::string& prefix, std::vector<std::pair<std::string, json>>& out) {
    for (const auto& item : j.items()) {
        const std::string key = prefix + "." + item.key();
        if (item.value().is_object()) {
            flatten(item.value(), key, out);
        } else {
            out.emplace_back(key, item.value());
        }
    }
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open");
    }
    std::ostringstream s;
    s << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error("cannot read");
    }
    return s.str();
}

std::string format_cpu_list(std::vector<int> cpus) {
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    std::string out;
    for (std::size_t i = 0; i < cpus.size();) {
        std::size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) {
            ++j;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpus[i]);
        if (j > i) {
            out += "-" + std::to_string(cpus[j]);
        }
        i = j + 1;
    }
    return out;
}

struct CpuDefaults {
    int step_cpu;
    std::string host_cpus, aux_cpus, engram_cpus, service_cpus;
};

// docs/architecture.md § 2, the rule over the topology.
CpuDefaults cpu_defaults(const CpuTopology& topology) {
    std::vector<std::vector<int>> cores;
    for (const auto& core : topology.cores) {
        if (!core.empty()) {
            cores.push_back(core);
        }
    }
    if (cores.empty()) {
        cores.push_back({0});
    }
    const bool smt = std::any_of(cores.begin(), cores.end(), [](const auto& c) { return c.size() > 1; });
    const int step = cores[0][0];
    // From 3 cores on, core 1 is the service core (below).
    const std::size_t pool_from = cores.size() >= 3 ? 2 : 1;
    std::vector<int> host, aux, engram;
    for (std::size_t i = pool_from; i < cores.size(); ++i) {
        host.push_back(cores[i][0]);
        engram.insert(engram.end(), cores[i].begin() + 1, cores[i].end());
    }
    // Over 8 cores the pool also takes the second CPU of the step and service cores (prefill's Cold FFN is
    // compute-bound); they leave threads.aux_cpus, so CQ0's spinning reader never shares a logical CPU with a worker.
    const std::size_t sibling_cores = smt && cores.size() > 8 ? pool_from : 0;
    for (std::size_t i = 0; i < sibling_cores; ++i) {
        if (cores[i].size() > 1) {
            host.push_back(cores[i][1]);
        }
    }
    for (std::size_t i = 0; i < cores.size(); ++i) {
        for (std::size_t k = 0; k < cores[i].size(); ++k) {
            if (smt ? k > (i < sibling_cores ? 1U : 0U) : cores[i][k] != step) {
                aux.push_back(cores[i][k]);
            }
        }
    }
    if (!smt) {
        engram = host;
    }
    // The service CPUs (§ 2 decision 17): core 1's CPUs that the pool does not take. They carry the reader's pools
    // and Engram's readers; with SMT they leave threads.aux_cpus.
    std::vector<int> service;
    if (pool_from == 2) {
        for (const int cpu : cores[1]) {
            if (std::find(host.begin(), host.end(), cpu) == host.end()) {
                service.push_back(cpu);
            }
        }
    }
    if (!service.empty()) {
        engram = service;
        if (smt) {
            std::erase_if(
                aux, [&](int cpu) { return std::find(service.begin(), service.end(), cpu) != service.end(); });
        }
    }
    return {step, format_cpu_list(host), format_cpu_list(aux), format_cpu_list(engram), format_cpu_list(service)};
}

std::string format_number(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

// The reason a raw value does not fit the key's kind, or "" with `raw` coerced to its stored form.
std::string check_value(const KeyDef& def, json& raw) {
    switch (def.kind) {
        case Kind::boolean: return raw.is_boolean() ? "" : "must be true or false";
        case Kind::integer: {
            if (!raw.is_number_integer()) {
                return "must be an integer";
            }
            const bool too_big =
                raw.is_number_unsigned() && raw.get<std::uint64_t>() > static_cast<std::uint64_t>(def.max);
            const std::int64_t v = too_big ? def.max : raw.get<std::int64_t>();
            if (too_big || v < def.min || v > def.max) {
                return "out of range " + std::to_string(def.min) + ".." + std::to_string(def.max);
            }
            if (def.check != nullptr) {
                if (const char* why = def.check(v)) {
                    return why;
                }
            }
            return "";
        }
        case Kind::number: {
            const std::string range = "a number in " + format_number(def.num_min) + ".." + format_number(def.num_max);
            if (!raw.is_number()) {
                return "must be " + range;
            }
            const double v = raw.get<double>();
            return v >= def.num_min && v <= def.num_max ? "" : "out of range: must be " + range;
        }
        case Kind::layer_values:
            if (!raw.is_string()) {
                return "must be a string \"L:v,L:v\"";
            }
            try {
                (void)parse_layer_thresholds(raw.get<std::string>());
            } catch (const ConfigError& e) {
                return std::string(e.what()).substr(e.key().size() + 2);
            }
            return "";
        case Kind::string:
        case Kind::path: return raw.is_string() ? "" : "must be a string";
        case Kind::path_list: {
            const char* why = "must be a JSON array of non-empty path strings, such as [\"/a\", \"/b\"]";
            if (!raw.is_array()) {
                return why;
            }
            for (const auto& item : raw) {
                if (!item.is_string() || item.get<std::string>().empty()) {
                    return why;
                }
            }
            return "";
        }
        case Kind::enumeration: {
            if (raw.is_string()) {
                const auto s = raw.get<std::string>();
                if (std::find(def.choices.begin(), def.choices.end(), s) != def.choices.end()) {
                    return "";
                }
            }
            std::string list;
            for (const auto c : def.choices) {
                list += (list.empty() ? "" : ", ") + std::string(c);
            }
            return "must be one of " + list;
        }
        case Kind::cpulist: {
            if (raw.is_number_integer() && !(raw.is_number_unsigned() || raw.get<std::int64_t>() >= 0)) {
                return "must be a CPU list";
            }
            if (raw.is_number_integer()) {
                raw = std::to_string(raw.get<std::uint64_t>());
            }
            if (!raw.is_string()) {
                return "must be a CPU list (a string such as \"2-15\")";
            }
            try {
                if (host::parse_cpu_list(raw.get<std::string>()).empty() && def.non_empty) {
                    return "must not be empty";
                }
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return "";
        }
        case Kind::budget:
            if (raw.is_string() && raw.get<std::string>() == "auto") {
                return "";
            }
            if (raw.is_number_unsigned() ? raw.get<std::uint64_t>() >= static_cast<std::uint64_t>(def.min)
                                         : raw.is_number_integer() && raw.get<std::int64_t>() >= def.min) {
                if (def.check != nullptr) {
                    constexpr std::int64_t top = std::numeric_limits<std::int64_t>::max();
                    const bool huge = raw.get<std::uint64_t>() > static_cast<std::uint64_t>(top);
                    if (const char* why = def.check(huge ? top : raw.get<std::int64_t>())) {
                        return why;
                    }
                }
                return "";
            }
            return "must be \"auto\" or an integer >= " + std::to_string(def.min);
        case Kind::depth_list:
            if (!raw.is_string()) {
                return "must be \"auto\" or a string \"<disk>=<n>,...\"";
            }
            try {
                (void)reader::parse_depth(raw.get<std::string>());
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return "";
        case Kind::ssd_dirs: {
            const char* why =
                R"(must be a JSON array of {"path": non-empty string, "max_gib": number in (0, 1048576]})";
            if (!raw.is_array()) {
                return why;
            }
            for (const auto& item : raw) {
                const bool ok = item.is_object() && item.size() == 2 && item.contains("path") &&
                                item["path"].is_string() && !item["path"].get<std::string>().empty() &&
                                item.contains("max_gib") && item["max_gib"].is_number() &&
                                item["max_gib"].get<double>() > 0 && item["max_gib"].get<double>() <= 1048576;
                if (!ok) {
                    return why;
                }
            }
            for (std::size_t i = 0; i < raw.size(); ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    if (raw[i]["path"] == raw[j]["path"]) {
                        return "path " + raw[i]["path"].get<std::string>() + " twice";
                    }
                }
            }
            return "";
        }
        case Kind::placement: return "";  // parse_config checks it
    }
    return "unknown kind";
}

}  // namespace

ConfigError::ConfigError(std::string key, const std::string& reason) :
    std::runtime_error(key + ": " + reason), key_(std::move(key)) {}

std::vector<std::pair<int, double>> parse_layer_thresholds(std::string_view text) {
    static constexpr const char* key = "moe.skip.layer_thresholds";
    std::vector<std::pair<int, double>> out;
    if (text.empty()) {
        return out;
    }
    std::set<int> seen;
    std::size_t at = 0;
    while (true) {
        const std::size_t comma = text.find(',', at);
        const std::string item(text.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at));
        const std::size_t colon = item.find(':');
        const auto bad = [&](const std::string& why) {
            return ConfigError(
                key, std::format("item \"{}\": {} (\"L:v,L:v\", L 0..{}, v 0..1)", item, why, kSkipLayers - 1));
        };
        if (colon == std::string::npos) {
            throw bad("no ':'");
        }
        const std::string layer = item.substr(0, colon), value = item.substr(colon + 1);
        std::size_t used = 0;
        int l = -1;
        double v = -1.0;
        try {
            l = std::stoi(layer, &used);
            if (used != layer.size() || layer.empty() || !std::isdigit(static_cast<unsigned char>(layer[0]))) {
                throw std::invalid_argument("layer");
            }
        } catch (const std::exception&) {
            throw bad("the layer is not an integer");
        }
        try {
            v = std::stod(value, &used);
            if (used != value.size() || value.empty() || std::isspace(static_cast<unsigned char>(value[0]))) {
                throw std::invalid_argument("value");
            }
        } catch (const std::exception&) {
            throw bad("the value is not a number");
        }
        if (l < 0 || l >= kSkipLayers) {
            throw bad("the layer is out of range");
        }
        if (!(v >= 0.0 && v <= 1.0)) {
            throw bad("the value is out of range");
        }
        if (!seen.insert(l).second) {
            throw bad("layer " + std::to_string(l) + " given twice");
        }
        out.emplace_back(l, v);
        if (comma == std::string_view::npos) {
            return out;
        }
        at = comma + 1;
    }
}

std::vector<std::string> inactive_skip_keys(const Config& c) {
    std::vector<std::string> keys;
    if (c.get_string("moe.skip.candidates") != "off") {
        return keys;
    }
    for (const auto& def : engine_keys()) {
        if (def.key.rfind("moe.skip.", 0) == 0 && def.key != "moe.skip.candidates" && c.value(def.key) != def.def) {
            keys.emplace_back(def.key);
        }
    }
    return keys;
}

CpuTopology read_cpu_topology() {
    const std::filesystem::path sys = "/sys/devices/system/cpu";
    std::vector<int> online;
    try {
        online = host::parse_cpu_list(read_text(sys / "online"));
    } catch (const std::exception&) {
        online.clear();  // no sysfs: the CPU rule falls back to CPU 0 alone
    }
    const std::set<int> is_online(online.begin(), online.end());
    std::set<std::vector<int>> cores;
    for (const int cpu : online) {
        std::vector<int> core;
        try {
            for (const int sibling : host::parse_cpu_list(
                     read_text(sys / ("cpu" + std::to_string(cpu)) / "topology/thread_siblings_list"))) {
                if (is_online.count(sibling) != 0) {
                    core.push_back(sibling);
                }
            }
        } catch (const std::exception&) {
            core.clear();  // unreadable: the CPU is a core of its own
        }
        if (core.empty()) {
            core.push_back(cpu);
        }
        std::sort(core.begin(), core.end());
        core.erase(std::unique(core.begin(), core.end()), core.end());
        cores.insert(core);
    }
    CpuTopology t;
    t.cores.assign(cores.begin(), cores.end());  // std::set orders the vectors by their first CPU
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        return t;
    }
    std::vector<int> allowed;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) {
            allowed.push_back(cpu);
        }
    }
    return mask_cpu_topology(t, allowed);
}

CpuTopology mask_cpu_topology(const CpuTopology& topology, const std::vector<int>& allowed) {
    const std::set<int> is_allowed(allowed.begin(), allowed.end());
    CpuTopology masked;
    for (const auto& core : topology.cores) {
        std::vector<int> kept;
        std::copy_if(
            core.begin(), core.end(), std::back_inserter(kept), [&](int cpu) { return is_allowed.count(cpu) != 0; });
        if (!kept.empty()) {
            masked.cores.push_back(std::move(kept));
        }
    }
    return masked;
}

Config::Config(const ConfigOptions& options) :
    fake_(options.fake),
    memory_limits_(options.memory_limits),
    hardware_rows_(options.hardware_rows ? options.hardware_rows : &hardware_rows()) {
    const auto add = [&](const KeyDef& def) {
        entries_[std::string(def.key)] = {&def, def.def, Source::default_value};
    };
    for (const auto& def : engine_keys()) {
        add(def);
    }
    if (fake_) {
        for (const auto& def : fake_keys()) {
            add(def);
        }
    }
    std::vector<std::pair<std::string, json>> placement_keys;
    // The engine's policy is tiered (005-SSD-STREAMING/FINAL-BENCH: POLICY-STUDY's choice in every row); the
    // placement library's own default stays strata, whose goldens replay it.
    placement_.policy = "tiered";
    flatten(placement::to_json(placement_), "placement", placement_keys);
    for (auto& [key, value] : placement_keys) {
        entries_[key] = {&placement_key, std::move(value), Source::default_value};
    }

    const CpuTopology topology = options.topology ? *options.topology : read_cpu_topology();
    cores_ = static_cast<int>(
        std::count_if(topology.cores.begin(), topology.cores.end(), [](const auto& c) { return !c.empty(); }));
    const CpuDefaults cpus = cpu_defaults(topology);
    entries_.at("threads.step_cpu").value = cpus.step_cpu;
    entries_.at("host.cpus").value = cpus.host_cpus;
    entries_.at("threads.aux_cpus").value = cpus.aux_cpus;
    entries_.at("engram.cpus").value = cpus.engram_cpus;
    entries_.at("reader.cpus").value = cpus.service_cpus;

    std::string model_dir;
    if (options.model_dir_env) {
        model_dir = *options.model_dir_env;
    } else if (const char* env = std::getenv("TTIOM_MODEL_DIR")) {  // NOLINT(concurrency-mt-unsafe): at startup
        model_dir = env;
    }
    entries_.at("model_dir").value = model_dir;
}

void Config::check_mutable(const char* what) {
    if (state_ == State::finished || state_ == State::broken) {
        throw std::logic_error(std::string("Config::") + what + " after finish() or a ConfigError");
    }
}

void Config::assign(const std::string& key, json raw, Source source) {
    if (key.rfind("fake.", 0) == 0 && !fake_) {
        throw ConfigError(key, "only with --fake-backend");
    }
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        throw ConfigError(key, "unknown key");
    }
    if (const std::string why = check_value(*it->second.def, raw); !why.empty()) {
        throw ConfigError(key, why);
    }
    it->second.value = std::move(raw);
    it->second.source = source;
    if (it->second.def->kind == Kind::placement) {
        reparse_placement(key);
    }
}

void Config::reparse_placement(const std::string& key) {
    json nested = json::object();
    const std::string prefix = "placement.";
    for (auto it = entries_.lower_bound(prefix); it != entries_.end() && it->first.rfind(prefix, 0) == 0; ++it) {
        json* at = &nested;
        std::string_view rest = std::string_view(it->first).substr(prefix.size());
        for (std::size_t dot; (dot = rest.find('.')) != std::string_view::npos; rest.remove_prefix(dot + 1)) {
            at = &(*at)[std::string(rest.substr(0, dot))];
        }
        (*at)[std::string(rest)] = it->second.value;
    }
    try {
        placement_ = placement::parse_config(nested);
    } catch (const std::invalid_argument& e) {
        // "placement config: <key>: <reason>" -> "<reason>"
        std::string why = e.what();
        if (const std::string head = "placement config: "; why.rfind(head, 0) == 0) {
            why.erase(0, head.size());
        }
        if (why.rfind(key + ": ", 0) == 0) {
            why.erase(0, key.size() + 2);
        }
        throw ConfigError(key, why);
    }
}

bool Config::is_prefix(const std::string& path) const {
    const std::string dotted = path + ".";
    const auto it = entries_.lower_bound(dotted);
    return (it != entries_.end() && it->first.rfind(dotted, 0) == 0) || (!fake_ && path == "fake");
}

void Config::apply_file_object(const json& object, const std::string& prefix) {
    for (const auto& item : object.items()) {
        const std::string key = prefix.empty() ? item.key() : prefix + "." + item.key();
        if (item.value().is_object() && entries_.find(key) == entries_.end()) {
            if (!is_prefix(key)) {
                throw ConfigError(key, "unknown key");
            }
            apply_file_object(item.value(), key);
        } else {
            assign(key, item.value(), Source::file);
        }
    }
}

void Config::load_file(const std::filesystem::path& file) {
    check_mutable("load_file");
    if (state_ != State::open) {
        throw std::logic_error("Config::load_file: at most once, before any --set or --model-dir");
    }
    state_ = State::broken;  // until it succeeds
    json j;
    try {
        j = json::parse(read_text(file));
    } catch (const json::exception& e) {
        throw ConfigError("", file.string() + ": not JSON: " + e.what());
    } catch (const std::runtime_error& e) {
        throw ConfigError("", file.string() + ": " + e.what());
    }
    if (!j.is_object()) {
        throw ConfigError("", file.string() + ": not a JSON object");
    }
    apply_file_object(j, "");
    state_ = State::setting;
}

void Config::apply_set(std::string_view key_equals_value) {
    check_mutable("apply_set");
    state_ = State::broken;
    const std::size_t eq = key_equals_value.find('=');
    if (eq == std::string_view::npos) {
        throw ConfigError(std::string(key_equals_value), "--set takes KEY=VALUE");
    }
    const std::string_view text = key_equals_value.substr(eq + 1);
    json value = json::parse(text, nullptr, false);
    if (value.is_discarded()) {
        value = std::string(text);
    }
    assign(std::string(key_equals_value.substr(0, eq)), std::move(value), Source::set);
    state_ = State::setting;
}

void Config::apply_model_dir(const std::filesystem::path& dir) {
    check_mutable("apply_model_dir");
    state_ = State::broken;
    assign("model_dir", dir.string(), Source::set);
    state_ = State::setting;
}

namespace {

// Why an int prefill.sweep_tokens n is a config error at these values, or nothing (docs/engine.md
// prefill.sweep_tokens). Both the check of Config::finish and the hardware row's fallback use it.
std::optional<std::string> sweep_error(
    std::int64_t n, std::int64_t chunk, std::int64_t context, bool reproducible, std::int64_t sessions) {
    if (n < chunk || n % chunk != 0) {
        return std::format("{} is not a multiple of prefill.chunk_tokens {}", n, chunk);
    }
    if (n > chunk && chunk <= 32) {
        return std::format("{} needs prefill.chunk_tokens over 32", n);
    }
    if (n > context) {
        return std::format("{} is above context_length {}", n, context);
    }
    // Every chunk there has the shared size (docs/architecture.md § 8.2.5), so a sweep's store would serve no call.
    if (n > chunk && reproducible && sessions > 1) {
        return std::format("{}: no Prefill Sweep runs in Reproducible Mode at sessions > 1", n);
    }
    return std::nullopt;
}

}  // namespace

// The row of (cores, the resolved cap) gives host.form and the effective form's values to keys still at their
// built-in default (docs/engine.md § Hardware defaults).
void Config::apply_hardware_row() {
    const json& cap_key = entries_.at("memory.cap_mib").value;
    const std::optional<std::uint64_t> set_cap =
        cap_key.is_string() ? std::nullopt : std::optional<std::uint64_t>(cap_key.get<std::uint64_t>());
    // A set cap is the MiB value itself; only "auto" reads the limits.
    std::uint64_t cap_mib = set_cap.value_or(0);
    if (!set_cap) {
        try {
            cap_mib = resolve_cap(std::nullopt, memory_limits_ ? *memory_limits_ : read_memory_limits()).first >> 20;
        } catch (const std::runtime_error& e) {
            throw ConfigError("memory.cap_mib", std::string("\"auto\": ") + e.what());
        }
    }
    const HardwareRow* row = hardware_row(*hardware_rows_, cores_, cap_mib);
    hardware_ = {{"cores", cores_}, {"cap", cap_mib}, {"row", row ? json(row->name) : json(nullptr)}};
    if (row == nullptr) {
        return;
    }
    if (entries_.at("host.form").source == Source::default_value) {
        assign("host.form", row->form, Source::hardware);
    }
    if (const HardwareForm* form = hardware_form(*row, entries_.at("host.form").value.get<std::string>())) {
        for (const auto& [key, value] : form->values) {
            if (entries_.at(key).source == Source::default_value) {
                assign(key, value, Source::hardware);
            }
        }
    }
}

void Config::finish() {
    check_mutable("finish");
    state_ = State::broken;
    apply_hardware_row();
    if (entries_.at("reproducible").value.get<bool>()) {
        Entry& e = entries_.at("placement.profile.shipped_only");
        e.value = true;
        e.source = Source::reproducible;
        reparse_placement("placement.profile.shipped_only");
    }
    // The effective sizes, so the engine, the config event and --print-config agree: the shared chunk at most the
    // chunk; the device reserve's default covers the step's transient peak at R, 131,072 B × R = R / 8 MiB
    // (005-SSD-STREAMING/PREFILL-MEASURE findings § A), with the 88 MiB of headroom it keeps at 4,096.
    const std::int64_t chunk = entries_.at("prefill.chunk_tokens").value.get<std::int64_t>();
    Entry& shared = entries_.at("prefill.shared_chunk_tokens");
    shared.value = std::min(shared.value.get<std::int64_t>(), chunk);
    if (Entry& reserve = entries_.at("cache.reserve_mib"); reserve.source == Source::default_value) {
        reserve.value = std::max<std::int64_t>(600, chunk / 8 + 88);
    }
    // A set sweep is W whole chunks (docs/architecture.md decision 25); "auto" is resolved at step memory. The
    // hardware row's sweep is the chunk where sweep_error refuses it, and the built-in "auto" where it refuses even
    // the chunk, so a default never becomes a config error.
    Entry& sweep_entry = entries_.at("prefill.sweep_tokens");
    const std::int64_t context = entries_.at("context_length").value.get<std::int64_t>();
    const bool reproducible = entries_.at("reproducible").value.get<bool>();
    const std::int64_t sessions = entries_.at("sessions").value.get<std::int64_t>();
    // The KV sets fit dense::kMaxSessions whether or not the Prompt Cache is on, so the check is the config's alone.
    if (const std::int64_t extra = entries_.at("prompt_cache.device.sessions").value.get<std::int64_t>();
        sessions + extra > 32) {
        throw ConfigError(
            "prompt_cache.device.sessions",
            std::to_string(extra) + " with sessions " + std::to_string(sessions) +
                ": sessions + prompt_cache.device.sessions must be at most 32");
    }
    const auto error_of = [&](std::int64_t n) { return sweep_error(n, chunk, context, reproducible, sessions); };
    if (sweep_entry.source == Source::hardware && !sweep_entry.value.is_string() &&
        error_of(sweep_entry.value.get<std::int64_t>())) {
        sweep_entry.value = chunk;
        if (error_of(chunk)) {
            sweep_entry.value = sweep_entry.def->def;
            sweep_entry.source = Source::default_value;
        }
    }
    if (const json& sweep = sweep_entry.value; !sweep.is_string()) {
        if (const std::optional<std::string> error = error_of(sweep.get<std::int64_t>())) {
            throw ConfigError("prefill.sweep_tokens", *error);
        }
    }
    if (const json& host = entries_.at("prompt_cache.host.mib").value;
        !entries_.at("prompt_cache.ssd.dirs").value.empty() && host.is_number() && host.get<std::uint64_t>() == 0) {
        throw ConfigError(
            "prompt_cache.ssd.dirs", "set with prompt_cache.host.mib 0: the SSD Tier loads through the host Tier");
    }
    if (!fake_ && entries_.at("model_dir").value.get<std::string>().empty()) {
        throw ConfigError("model_dir", "empty: give --model-dir, --set model_dir=DIR or TTIOM_MODEL_DIR");
    }
    state_ = State::finished;
}

const Config::Entry& Config::entry(std::string_view key, const char* getter) const {
    if (state_ != State::finished) {
        throw std::logic_error(std::string("Config::") + getter + " before finish()");
    }
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        throw std::logic_error(std::string("Config::") + getter + ": unknown key " + std::string(key));
    }
    return it->second;
}

namespace {

[[noreturn]] void wrong_getter(const char* getter, std::string_view key) {
    throw std::logic_error(std::string("Config::") + getter + ": wrong type for " + std::string(key));
}

}  // namespace

bool Config::get_bool(std::string_view key) const {
    const Entry& e = entry(key, "get_bool");
    if (!e.value.is_boolean()) {
        wrong_getter("get_bool", key);
    }
    return e.value.get<bool>();
}

std::int64_t Config::get_int(std::string_view key) const {
    const Entry& e = entry(key, "get_int");
    if (e.def->kind != Kind::integer && !(e.def->kind == Kind::placement && e.value.is_number_integer())) {
        wrong_getter("get_int", key);
    }
    return e.value.get<std::int64_t>();
}

double Config::get_number(std::string_view key) const {
    const Entry& e = entry(key, "get_number");
    if (e.def->kind != Kind::number) {
        wrong_getter("get_number", key);
    }
    return e.value.get<double>();
}

std::string Config::get_string(std::string_view key) const {
    const Entry& e = entry(key, "get_string");
    if (!e.value.is_string() || e.def->kind == Kind::budget) {
        wrong_getter("get_string", key);
    }
    return e.value.get<std::string>();
}

std::vector<int> Config::get_cpus(std::string_view key) const {
    const Entry& e = entry(key, "get_cpus");
    if (e.def->kind != Kind::cpulist) {
        wrong_getter("get_cpus", key);
    }
    return host::parse_cpu_list(e.value.get<std::string>());
}

std::vector<std::filesystem::path> Config::get_paths(std::string_view key) const {
    const Entry& e = entry(key, "get_paths");
    if (e.def->kind != Kind::path_list) {
        wrong_getter("get_paths", key);
    }
    std::vector<std::filesystem::path> out;
    for (const auto& item : e.value) {
        out.emplace_back(item.get<std::string>());
    }
    return out;
}

std::optional<std::uint64_t> Config::budget(std::string_view key, const char* getter) const {
    const Entry& e = entry(key, getter);
    if (e.value.is_string()) {
        return std::nullopt;
    }
    return e.value.get<std::uint64_t>();
}

std::optional<std::uint64_t> Config::cache_budget_mib() const { return budget("cache.budget_mib", "cache_budget_mib"); }

std::optional<std::uint64_t> Config::memory_cap_mib() const { return budget("memory.cap_mib", "memory_cap_mib"); }

std::optional<std::uint64_t> Config::prompt_cache_host_mib() const {
    return budget("prompt_cache.host.mib", "prompt_cache_host_mib");
}

std::vector<SsdDirKey> Config::prompt_cache_ssd_dirs() const {
    std::vector<SsdDirKey> out;
    for (const auto& item : entry("prompt_cache.ssd.dirs", "prompt_cache_ssd_dirs").value) {
        out.push_back({.path = item["path"].get<std::string>(), .max_gib = item["max_gib"].get<double>()});
    }
    return out;
}

bool prompt_cache_wanted(const Config& c) {
    return c.prompt_cache_host_mib() != 0u && (!c.get_bool("reproducible") || c.get_bool("prompt_cache.reproducible"));
}

std::int32_t kv_sets(const Config& c) {
    const auto sessions = static_cast<std::int32_t>(c.get_int("sessions"));
    return prompt_cache_wanted(c) ? sessions + static_cast<std::int32_t>(c.get_int("prompt_cache.device.sessions"))
                                  : sessions;
}

const json& Config::value(std::string_view key) const { return entry(key, "value").value; }

Source Config::source(std::string_view key) const { return entry(key, "source").source; }

const placement::Config& Config::placement() const {
    if (state_ != State::finished) {
        throw std::logic_error("Config::placement before finish()");
    }
    return placement_;
}

void Config::write_config_event(std::ostream& os, double t) const {
    if (state_ != State::finished) {
        throw std::logic_error("Config::write_config_event before finish()");
    }
    const detail::BuildInfo build = detail::build_info();
    json config = json::object();
    json source = json::object();
    for (const auto& [key, e] : entries_) {
        config[key] = e.value;
        source[key] = source_name(e.source);
    }
    // A path from the command line need not be UTF-8: serialize() replaces it, rather than throw.
    os << protocol::serialize(protocol::ConfigEvent{
              .t = t,
              .protocol = protocol::version,
              .version = std::string(build.version),
              .build =
                  {{"ttiom_commit", build.ttiom_commit},
                   {"ttiom_dirty", build.ttiom_dirty},
                   {"tt_metal_commit", build.tt_metal_commit}},
              .config = std::move(config),
              .source = std::move(source),
              .hardware = hardware_})
       << std::flush;
}

}  // namespace ttiom::engine
