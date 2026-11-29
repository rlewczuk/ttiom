// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/moe/moe_step.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"
#include "ttiom/reader/replicas.hpp"

namespace ttiom {
class ModelDir;
}
namespace ttiom::dense {
class LayerTable;  // src/dense/layer_table.hpp
}

// The device backend's parameters (002-ENGINE/ENGINE/DEVICE spec § Key mapping): every component's, from the
// config. make_device_backend (backend.hpp) reads the config only through device_params.
namespace ttiom::engine {

class Config;
struct LedgerInputs;                  // src/engine/memory_ledger.hpp
struct MemoryLedger;                  // src/engine/memory_ledger.hpp
enum class CapSource : std::uint8_t;  // src/engine/memory_ledger.hpp

struct DeviceParams {
    std::filesystem::path model_dir;
    int sessions = 1;              // the sessions key: Requests run at once
    dense::Config dense;           // sessions: the KV sets (kv_sets); context_length (per set), prefill.chunk_tokens
    dense::DeviceConfig device;    // device.*, threads.aux_cpus; command_queues 2
    int step_cpu = 0;              // threads.step_cpu (PROCESS pins the Step Thread)
    host::ThreadPoolOptions pool;  // host.*
    engram::Config engram;         // engram.*
    HostCacheConfig host_cache;    // lock: memory.lock_host_variants; fill_cpus: reader.cpus; the rest set at open
    std::optional<std::uint64_t> cap_mib;  // memory.cap_mib; nullopt: "auto"
    std::optional<int> stream_slots;       // prefill.stream_slots; nullopt: "auto" (moe.stream_slots set at open)
    std::optional<int> sweep_tokens;       // prefill.sweep_tokens; nullopt: "auto" (dense.sweep_tokens set at open)
    ExpertCacheConfig cache;               // cache.*; warn left empty
    reader::ReaderConfig reader;           // reader.*; warn left empty
    placement::Config placement;           // profile paths resolved
    placement::ProfileOptions profile;
    MoeOptions moe;              // reproducible; overlap
    bool debug = false;          // log.level debug: the close and DRAM diag events
    bool breakdown = true;       // perf.breakdown
    bool sync_segments = false;  // perf.sync_segments
    bool layer_events = false;   // perf.layer_events
    // host.form: the form of step host_form (open_host_form)
    host::FormKind host_form = host::FormKind::iq2_xs;
    bool prompt_cache = false;                      // prompt_cache_wanted: step memory adds the host Tier's entry
    std::optional<std::uint64_t> prompt_cache_mib;  // prompt_cache.host.mib; nullopt: "auto"
    std::vector<SsdDirKey> prompt_cache_ssd_dirs;   // prompt_cache.ssd.dirs while prompt_cache; prepared at step reader
    // dense.breakdown, engram.breakdown and moe.breakdown stay null here: the backend points them at its own.
};

// Pure: touches no file. A finished, non-fake Config.
DeviceParams device_params(const Config&);

// Whether a Prefill Sweep may run: not in Reproducible Mode at more than one running session (the KV sets beyond
// sessions do not count). Pure.
bool sweeps_run(const DeviceParams&);

// prefill.stream_slots (docs/architecture.md § 10.7): the explicit value, or "auto" (nullopt) = reader lanes (of the
// Host Form's pack) + Cold Expert workers (host.cpus), at least 2. Pure.
int resolve_stream_slots(std::optional<int> explicit_slots, int lanes, int workers);

// The host memory ledger's inputs (docs/architecture.md § 10.8) from the params, the Coded Pack, the Host Form (slot
// bytes, scratch at prefill.chunk_tokens, the per-row sweep scratch of its kind) and the reader: reserve floor =
// max(the lanes of the form's pack + host.cpus, the resolved prefill.stream_slots). No sweep: resolve_sweep sets it.
LedgerInputs ledger_inputs(
    const DeviceParams&, std::uint64_t cap, CapSource, const ModelDir&, const host::HostForm&, const reader::Reader&);

// Step host_form: host.form's form (host::make_host_form), with the MXFP4 CPU check; DeviceError "host_form…" when it
// fails.
std::unique_ptr<host::HostForm> open_host_form(const ModelDir&, host::FormKind);

inline constexpr std::uint32_t kSlotFloorPerLayer = 2;  // docs/architecture.md § 8.2.1

// The slot floor's verdict on a Placement's slots per layer: std::nullopt when it may start, else the startup_failed
// message. Only the "auto" budget (nullopt) is checked: an explicit one, 0 included, is the user's choice. The KV is
// that of `sessions` + `extra_sets` sets (prompt_cache.device.sessions).
std::optional<std::string> slot_floor_failure(
    const std::optional<std::uint64_t>& budget_mib,
    int sessions,
    int extra_sets,
    std::int64_t context_length,
    double kv_mib,
    std::span<const std::uint32_t> slots_per_layer);

// The Cold Expert pool, built on the Step Thread: ThreadPool takes only CPUs in its caller's mask, and PROCESS has
// pinned that thread to threads.step_cpu, so the caller holds the pool's CPUs while it builds it, then its own.
std::unique_ptr<host::ThreadPool> make_cold_pool(const host::ThreadPoolOptions&);

// Step reader's diag (docs/engine.md § Startup): {"reader": {"choice", "drives": [{disk, model, depth, rate_bps,
// card_links, packs, engram, copies, cache}]}} over every drive, the cache-only ones last; a drive's copies are the
// Replicas' copies on its disk, its cache the cache_dirs (the reader's) read on it.
nlohmann::json reader_diag(
    const reader::Reader&,
    const reader::Replicas&,
    bool round_robin,
    std::span<const std::filesystem::path> cache_dirs = {});

// What the KV depends on (006-CACHE/ENGINE-SAVE spec § Namespace): `name:checksum` of each manifest file of role
// device-pack, coded-pack, engram, and host-pack under iq2_xs, in manifest order, then `host.form=<form>`, joined by
// '\n'. Pure.
std::string kv_identity(const nlohmann::json& manifest, host::FormKind);

// The device's KvLayout (006-CACHE/KV-IO spec § Byte layout): format 1, the table's KV sources (kv_io::sources) with
// kv_io's row, ring and state sizes, so rows_bytes / point_bytes of it equal kv_io's. Pure.
KvLayout device_kv_layout(const dense::LayerTable&);

}  // namespace ttiom::engine
