// SPDX-License-Identifier: Apache-2.0
//
// The host memory ledger (docs/architecture.md § 10.8). The constants' sources are
// .cswd/issues/005-SSD-STREAMING/RSS-BASELINE/findings.md § Ledger table (not committed).

#include "memory_ledger.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::engine {

namespace {

// § Ledger table, "Engram allowance": the proposed constant (run E), no key.
constexpr std::uint64_t kEngramAllowance = 1'000'000'000;
// "Dense and scratch buffers, fixed": K = 1,764.5 MB (heaptrack, fit intercept), less v1's 4 MiB of Promotion
// staging, which is its own entry.
constexpr std::uint64_t kFixedBuffers = 1'764'500'000 - 4'194'304;
// "Prefill window buffers": the least-squares slope per chunk row of the locked runs D512L, D1024L, A.
constexpr std::uint64_t kPrefillPerRow = 170'514;
// "Prefill sweep buffers": the host bytes a row of a sweep past R that span its chunks, from the code
// (docs/architecture.md § 10.8): MOE's x and y 2 × 20,480, its per-pick and per-row vectors 413, the LayerStep copies
// 1,920, ENGRAM's Lookup buffers 24,960, DENSE's step tables 8,232.
constexpr std::uint64_t kSweepPerRow = 76'485;
// "auto"'s sweep (decision 25): the Acceptance cell's prompt.
constexpr int kAutoSweep = 32'768;
// "Per-Session host state": ≈ 470 kB per Session, 239 B per Session and context token.
constexpr std::uint64_t kSessionBytes = 470'000;
constexpr std::uint64_t kSessionTokenBytes = 239;
// "tt-metal": one 1 GiB hugetlb page (status HugetlbPages) and ≈ 81 MB of file-mapped libraries (smaps).
constexpr std::uint64_t kTtmetalSysmem = 1ULL << 30;
constexpr std::uint64_t kTtmetalLibraries = 81'000'000;
// "Kernel: slab for page cache": 0.16 GB at a 1 GB Engram allowance (A2's cgroup kernel memory).
constexpr std::uint64_t kPageCacheSlab = 160'000'000;
// "glibc malloc arena slack": the margin (an estimate; 0.08 GB measured locked, up to 0.62 GB).
constexpr std::uint64_t kMallocSlack = 550'000'000;
// "Host Cache metadata": ≤ 64 B per (layer, expert) (design estimate).
constexpr std::uint64_t kMetadataPerExpert = 64;
constexpr std::uint64_t kGiB = 1ULL << 30;

std::string bytes_text(std::uint64_t b) { return std::to_string(b) + " B"; }

}  // namespace

const char* prompt_cache_source_name(PromptCacheSource s) {
    switch (s) {
        case PromptCacheSource::set: return "set";
        case PromptCacheSource::slack: return "slack";
        case PromptCacheSource::host_cache: return "host_cache";
    }
    return "?";
}

const char* cap_source_name(CapSource s) {
    switch (s) {
        case CapSource::rlimit_memlock: return "rlimit_memlock";
        case CapSource::mem_available: return "mem_available";
        case CapSource::set: return "set";
    }
    return "?";
}

MemoryLimits read_memory_limits() {
    rlimit rl{};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        throw std::runtime_error("getrlimit(RLIMIT_MEMLOCK) failed");
    }
    MemoryLimits out{};
    out.rlimit_memlock_soft =
        rl.rlim_cur == RLIM_INFINITY ? std::numeric_limits<std::uint64_t>::max() : std::uint64_t{rl.rlim_cur};
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::istringstream in(line.substr(13));
            std::uint64_t kb = 0;
            if (in >> kb) {
                out.mem_available = kb * 1024;
                return out;
            }
        }
    }
    throw std::runtime_error("cannot read MemAvailable from /proc/meminfo");
}

std::pair<std::uint64_t, CapSource> resolve_cap(std::optional<std::uint64_t> cap_mib, const MemoryLimits& limits) {
    if (cap_mib) {
        return {*cap_mib << 20, CapSource::set};
    }
    const std::uint64_t available = limits.mem_available > 8 * kGiB ? limits.mem_available - 8 * kGiB : 0;
    if (limits.rlimit_memlock_soft <= available) {
        return {limits.rlimit_memlock_soft, CapSource::rlimit_memlock};
    }
    return {available, CapSource::mem_available};
}

std::uint64_t MemoryLedger::anonymous() const {
    std::uint64_t sum = region;
    for (const LedgerEntry& e : entries) {
        sum += e.kind == "anonymous" ? e.bytes : 0;
    }
    return sum;
}

nlohmann::json MemoryLedger::event() const {
    nlohmann::json entries_json = nlohmann::json::array();
    for (const LedgerEntry& e : entries) {
        entries_json.push_back({{"name", e.name}, {"bytes", e.bytes}, {"kind", e.kind}});
    }
    nlohmann::json classes = nlohmann::json::array();
    for (const placement::HostClass& c : host.classes) {
        classes.push_back({{"slot_bytes", c.slot_bytes}, {"slots", c.slots}, {"reserve_floor", c.reserve_floor}});
    }
    return {
        {"cap", cap},
        {"cap_source", cap_source_name(cap_source)},
        {"entries", std::move(entries_json)},
        {"host_cache", {{"bytes", host.bytes}, {"region", region}, {"classes", std::move(classes)}}},
        {"anonymous", anonymous()},
        {"sweep_tokens", sweep_tokens}};
}

MemoryLedger split_memory(const LedgerInputs& in, const placement::UsageProfile& profile) {
    MemoryLedger l;
    l.cap = in.cap;
    l.cap_source = in.cap_source;
    const auto S = static_cast<std::uint64_t>(in.sessions);
    const auto C = static_cast<std::uint64_t>(in.context_length);
    const auto R = static_cast<std::uint64_t>(in.chunk_tokens);
    const auto sweep = static_cast<std::uint64_t>(std::max(in.sweep_tokens, 0));
    l.sweep_tokens = std::max(in.sweep_tokens, in.chunk_tokens);
    l.entries = {
        {"engram_allowance", kEngramAllowance, "page_cache"},
        {"fixed_buffers", kFixedBuffers, "anonymous"},
        {"prefill_window", kPrefillPerRow * R, "anonymous"},
        {"prefill_sweep", sweep > R ? (sweep - R) * (kSweepPerRow + in.sweep_row_scratch) : 0, "anonymous"},
        {"promotion_staging", in.promotion_staging_bytes, "anonymous"},
        {"startup_transient", 0, "anonymous"},  // freed before the Host Cache region is mapped (§ 10.3 decision 7)
        {"session_state", kSessionBytes * S + kSessionTokenBytes * S * C, "anonymous"},
        {"prompt_cache_host", in.prompt_cache_bytes, "anonymous"},
        {"ttmetal_sysmem", kTtmetalSysmem, "hugetlb"},
        {"ttmetal_libraries", kTtmetalLibraries, "page_cache"},
        {"page_tables", 0, "kernel"},
        {"page_cache_slab", kPageCacheSlab, "kernel"},
        {"malloc_slack", kMallocSlack, "anonymous"},
        {"host_cache_metadata", std::uint64_t{in.layers} * in.experts * kMetadataPerExpert, "anonymous"},
        {"host_form_scratch", in.host_form_scratch, "anonymous"},
    };
    if (in.prompt_cache_bytes == 0) {
        std::erase_if(l.entries, [](const LedgerEntry& e) { return e.name == "prompt_cache_host"; });
    }
    std::uint64_t others = 0;
    for (const LedgerEntry& e : l.entries) {
        others += e.bytes;
    }
    const std::string head = "memory: cap " + bytes_text(in.cap) + " (" + cap_source_name(in.cap_source) + "): ";
    const std::string remedy = "; raise memory.cap_mib or RLIMIT_MEMLOCK";
    if (others > in.cap) {
        throw LedgerFailure(
            head + "the entries but the Host Cache need " + bytes_text(others) + ", more than the cap" + remedy, l);
    }
    // The page tables take 8 B per 4 KiB page of the Host Cache: it gets 512/513 of the rest, in whole pages.
    const std::uint64_t rest = in.cap - others;
    const auto host = static_cast<std::uint64_t>((static_cast<unsigned __int128>(rest) * 512 / 513) / 4096 * 4096);
    auto page_tables =
        std::find_if(l.entries.begin(), l.entries.end(), [](const LedgerEntry& e) { return e.name == "page_tables"; });
    page_tables->bytes = rest - host;
    l.host.bytes = host;
    if (in.slot_bytes.empty()) {
        return l;
    }
    std::vector<std::uint64_t> sizes(in.slot_bytes.begin(), in.slot_bytes.end());
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    std::uint64_t floors = 0;
    for (const std::uint64_t b : sizes) {
        floors += std::uint64_t{in.reserve_floor} * b;
    }
    if (host < floors) {
        throw LedgerFailure(
            head + "the Host Cache of " + bytes_text(host) + " is below the reserve floors' " + bytes_text(floors) +
                " (" + std::to_string(in.reserve_floor) + " slots of each of " + std::to_string(sizes.size()) +
                " classes); the other entries take " + bytes_text(others + page_tables->bytes) + ", so the cap needs " +
                bytes_text(others + floors + (floors + 511) / 512) + remedy,
            l);
    }
    l.host = placement::host_classes(host, in.slot_bytes, in.reserve_floor, profile);
    l.host.copies_feed_promotions = in.copies_feed_promotions;
    for (const placement::HostClass& c : l.host.classes) {
        l.region += std::uint64_t{c.slots} * c.slot_bytes;
    }
    return l;
}

namespace {

bool every_record_resident(const MemoryLedger& l, const LedgerInputs& in) {
    std::uint64_t resident = 0;
    for (const placement::HostClass& c : l.host.classes) {
        resident += c.slots - c.reserve_floor;
    }
    return l.host.classes.empty() || resident >= std::uint64_t{in.layers} * in.experts;
}

}  // namespace

MemoryLedger resolve_sweep(
    std::optional<int> set,
    LedgerInputs in,
    const std::function<std::uint64_t(int)>& scratch_bytes,
    const placement::UsageProfile& profile,
    bool sweeps_run) {
    const int R = in.chunk_tokens;
    const auto split_at = [&](int sweep) {
        in.sweep_tokens = sweep;
        in.host_form_scratch = scratch_bytes(std::max(R, sweep));
        return split_memory(in, profile);
    };
    if (set) {
        return split_at(*set);
    }
    MemoryLedger without = split_at(R);
    const auto context = static_cast<int>(std::min<std::int64_t>(in.context_length, kAutoSweep));
    const int sweep = context / R * R;
    // A sweep runs at the chunk shape, which a 32-row chunk does not have (LayerStack::open).
    if (!sweeps_run || R <= 32 || sweep <= R || every_record_resident(without, in)) {
        return without;
    }
    try {
        return split_at(sweep);
    } catch (const LedgerFailure&) {
        return without;  // a cap that starts without sweeps still starts
    }
}

PromptCacheLedger resolve_prompt_cache(
    std::optional<std::uint64_t> mib,
    LedgerInputs in,
    const placement::UsageProfile& profile,
    const MemoryLedger& without) {
    constexpr std::uint64_t kMiB = 1ULL << 20;
    PromptCacheHost host;
    if (mib) {
        host = {.bytes = *mib * kMiB, .source = PromptCacheSource::set};
    } else {
        // At a cap without slack each GiB costs ≈ 57 MXFP4 Host Cache records (docs/adr/006-cache.md).
        constexpr std::uint64_t kPromptCacheFallback = kGiB;
        const std::uint64_t slack = without.host.bytes - std::min(without.region, without.host.bytes);
        host = slack >= kPromptCacheFallback + kGiB
                   ? PromptCacheHost{.bytes = (slack - kGiB) / kMiB * kMiB, .source = PromptCacheSource::slack}
                   : PromptCacheHost{.bytes = kPromptCacheFallback, .source = PromptCacheSource::host_cache};
    }
    in.prompt_cache_bytes = host.bytes;
    if (mib) {
        return {.ledger = split_memory(in, profile), .host = host};
    }
    try {
        return {.ledger = split_memory(in, profile), .host = host};
    } catch (const LedgerFailure&) {
        // As resolve_sweep's: a cap that starts without the entry still starts, with the Prompt Cache off.
        return {.ledger = without, .host = {.bytes = 0, .source = host.source}};
    }
}

}  // namespace ttiom::engine
