// SPDX-License-Identifier: Apache-2.0

// The host memory ledger (docs/architecture.md § 10.8): the one cap, split once at startup into fixed entries and
// the Host Cache, whose classes placement::host_classes gives. Pure but for read_memory_limits.

#pragma once

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/engine/config.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::engine {

enum class CapSource : std::uint8_t { rlimit_memlock, mem_available, set };

// MemoryLimits and read_memory_limits: ttiom/engine/config.hpp (the config's hardware row reads them too).

// memory.cap_mib: set (nullopt = "auto") gives cap_mib · 2^20; "auto" min(RLIMIT_MEMLOCK soft, MemAvailable − 8 GiB,
// floored at 0), rlimit_memlock when that limit is the smaller or equal.
std::pair<std::uint64_t, CapSource> resolve_cap(std::optional<std::uint64_t> cap_mib, const MemoryLimits&);

struct LedgerInputs {  // all plain numbers; the last three keep their defaults until HOST-CUTOVER
    std::uint64_t cap;
    CapSource cap_source;
    int sessions;                 // S
    std::int64_t context_length;  // C
    int chunk_tokens;             // R
    std::uint64_t promotion_staging_bytes;
    std::uint16_t layers, experts;            // the Coded Pack's expert.layers, .count
    std::vector<std::uint64_t> slot_bytes{};  // per (layer, expert), layer-major; empty: no classes
    std::uint64_t host_form_scratch = 0;      // HostForm::scratch_bytes(max(R, sweep_tokens))
    int sweep_tokens = 0;                     // prefill.sweep_tokens resolved; <= R: no sweep
    // The Host Form's kernel scratch a row that the prefill-window slope holds at R (IQ2_XS 21,912 B; MXFP4 0, whose
    // scratch is in host_form_scratch): the prefill-sweep entry counts it for the sweep's rows past R.
    std::uint64_t sweep_row_scratch = 0;
    std::uint32_t reserve_floor = 0;       // reader lanes + CPU workers
    bool copies_feed_promotions = false;   // HostForm::slots_hold_coded_form(); into MemoryLedger::host
    std::uint64_t prompt_cache_bytes = 0;  // the Prompt Cache's host Tier; 0: no entry
};

struct LedgerEntry {
    std::string name;
    std::uint64_t bytes;
    std::string kind;  // anonymous, page_cache, hugetlb or kernel
};

struct MemoryLedger {
    std::uint64_t cap = 0;
    CapSource cap_source = CapSource::set;
    std::vector<LedgerEntry> entries;  // every § 10.8 row but the Host Cache, in the table's order
    placement::HostBudget host;        // host.bytes = the Host Cache entry
    std::uint64_t region = 0;          // Σ slots · slot_bytes; 0 without classes
    int sweep_tokens = 0;              // max(R, the inputs' sweep_tokens): prefill.sweep_tokens as split
    std::uint64_t anonymous() const;   // Σ anonymous entries + region: the figure to compare with VmHWM
    nlohmann::json event() const;      // the memory_ledger event's fields, without type and t
};

// The ledger that failed (no classes) and the startup message, which starts "memory: cap <cap> B (<source>): ".
struct LedgerFailure : std::runtime_error {
    LedgerFailure(const std::string& message, MemoryLedger l) : std::runtime_error(message), ledger(std::move(l)) {}
    MemoryLedger ledger;
};

// Throws LedgerFailure when the other entries exceed the cap, or the Host Cache is below Σ reserve_floor ·
// slot_bytes over the classes.
MemoryLedger split_memory(const LedgerInputs&, const placement::UsageProfile&);

// prefill.sweep_tokens at step memory (docs/architecture.md decision 25). A set value (`set`) is split as it is, its
// failure LedgerFailure. "auto" (nullopt): split at sweep_tokens = R; if a record of the Host Form stays outside the
// Host Cache and sweeps can run (`sweeps_run`: not Reproducible Mode at sessions > 1; R over 32), split again at 32,768
// rounded down to a multiple of R and at most context_length; that split failing, or every record resident, keeps R and
// the first split. `scratch_bytes(rows)` is HostForm::scratch_bytes; `in`'s host_form_scratch and sweep_tokens are
// overwritten.
MemoryLedger resolve_sweep(
    std::optional<int> set,
    LedgerInputs in,
    const std::function<std::uint64_t(int)>& scratch_bytes,
    const placement::UsageProfile&,
    bool sweeps_run);

// The Prompt Cache's host Tier (docs/architecture.md § 10.8): its bytes and where they came from.
enum class PromptCacheSource : std::uint8_t { set, slack, host_cache };
const char* prompt_cache_source_name(PromptCacheSource);
struct PromptCacheHost {
    std::uint64_t bytes = 0;
    PromptCacheSource source = PromptCacheSource::set;
};
struct PromptCacheLedger {
    MemoryLedger ledger;
    PromptCacheHost host;
};

// prompt_cache.host.mib at step memory, after resolve_sweep (`in` with its sweep and scratch, `without` its split): a
// set N (`mib`) is N MiB, `set`, its failed split LedgerFailure; "auto" (nullopt) takes the slack, `without`'s Host
// Cache less its region: ⌊(slack − 1 GiB) / MiB⌋ MiB, `slack`, when the slack is at least the fallback + 1 GiB; else
// the fallback, `host_cache` (4 GiB, 2 GiB with SSD directories), taken from the Host Cache. Then split with it; under
// "auto" a split that fails keeps `without` with bytes 0 (the Prompt Cache off for the run).
PromptCacheLedger resolve_prompt_cache(
    std::optional<std::uint64_t> mib,
    bool ssd,
    LedgerInputs in,
    const placement::UsageProfile&,
    const MemoryLedger& without);

const char* cap_source_name(CapSource);

}  // namespace ttiom::engine
