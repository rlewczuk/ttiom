// SPDX-License-Identifier: Apache-2.0

// The host memory ledger (docs/architecture.md § 10.8): columns A and B to the byte, the flags, the region, the
// event's JSON, the failures and the cap's resolution.

#include <doctest/doctest.h>

#include <sys/resource.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "engine/memory_ledger.hpp"
#include "ttiom/placement/usage_profile.hpp"

using namespace ttiom::engine;
using ttiom::placement::UsageProfile;

namespace {

constexpr std::uint64_t kCap = 171'798'691'840;  // § 10.8: this machine's RLIMIT_MEMLOCK
constexpr std::uint64_t kGiB = 1ULL << 30;

// docs/formats.md § Records: pad(rec(L)) per layer of the IQ2_XS Host Pack.
constexpr std::uint64_t kA = 9'125'888, kB = 9'494'528, kC = 9'863'168, kD = 10'231'808, kE = 10'600'448,
                        kF = 10'969'088, kG = 11'337'728;
constexpr std::uint64_t kIq2xsLayer[40] = {
    kA, kA, kA, kA, kA, kA, kA, kA, kC, kD, kC, kB, kD, kA, kB, kA, kC, kF, kB, kA,
    kA, kC, kC, kG, kE, kG, kD, kD, kB, kB, kE, kC, kC, kA, kB, kA, kA, kA, kE, kC,
};
constexpr std::uint64_t kIq2xsFloors = 17 * (kA + kB + kC + kD + kE + kF + kG);

std::vector<std::uint64_t> iq2xs_slots() {
    std::vector<std::uint64_t> s;
    for (const std::uint64_t b : kIq2xsLayer) {
        s.insert(s.end(), 384, b);
    }
    return s;
}

const UsageProfile& shipped() {
    static const UsageProfile p = [] {
        const std::filesystem::path path =
            std::filesystem::path(TTIOM_SOURCE_DIR) / "data/usage-profile/usage-profile.shipped";
        return UsageProfile::load(
            {.shipped = path,
             .learned = "/nonexistent/usage-profile.learned",
             .read_only = true,
             .shipped_only = true});
    }();
    return p;
}

LedgerInputs column_a() {
    return LedgerInputs{
        .cap = kCap,
        .cap_source = CapSource::rlimit_memlock,
        .sessions = 1,
        .context_length = 131'072,
        .chunk_tokens = 2'048,
        .promotion_staging_bytes = 16'711'680,
        .layers = 40,
        .experts = 384};
}

std::map<std::string, std::uint64_t> by_name(const MemoryLedger& l) {
    std::map<std::string, std::uint64_t> m;
    for (const LedgerEntry& e : l.entries) {
        m[e.name] = e.bytes;
    }
    return m;
}

std::uint64_t total(const MemoryLedger& l) {
    std::uint64_t sum = l.host.bytes;
    for (const LedgerEntry& e : l.entries) {
        sum += e.bytes;
    }
    return sum;
}

constexpr std::uint64_t kMxfp4Slot = 18'800'640;    // docs/formats.md § Expert regions: 3 × 6,266,880 B
constexpr std::uint64_t kMxfp4RowScratch = 37'968;  // docs/architecture.md § 10.8 (src/host/mxfp4_form.cpp)

// Column A under MXFP4 at `cap`: one class, every record Offline below ≈ 289 GB.
LedgerInputs mxfp4_at(std::uint64_t cap) {
    LedgerInputs in = column_a();
    in.cap = cap;
    in.cap_source = CapSource::set;
    in.slot_bytes.assign(std::size_t{40} * 384, kMxfp4Slot);
    in.reserve_floor = 17;
    in.copies_feed_promotions = true;
    return in;
}

std::uint64_t mxfp4_scratch(int rows) { return static_cast<std::uint64_t>(rows) * kMxfp4RowScratch; }

std::uint64_t others_but_page_tables(const LedgerInputs& in) {
    const MemoryLedger l = split_memory(in, shipped());
    return total(l) - l.host.bytes - by_name(l).at("page_tables");
}

}  // namespace

TEST_SUITE("memory") {
    TEST_CASE("column A to the byte") {
        const MemoryLedger l = split_memory(column_a(), shipped());
        const std::vector<std::pair<std::string, std::uint64_t>> want = {
            {"engram_allowance", 1'000'000'000},
            {"fixed_buffers", 1'760'305'696},
            {"prefill_window", 349'212'672},
            {"prefill_sweep", 0},
            {"promotion_staging", 16'711'680},
            {"startup_transient", 0},
            {"session_state", 31'796'208},
            {"ttmetal_sysmem", 1'073'741'824},
            {"ttmetal_libraries", 81'000'000},
            {"page_tables", 325'100'592},
            {"page_cache_slab", 160'000'000},
            {"malloc_slack", 550'000'000},
            {"host_cache_metadata", 983'040},
            {"host_form_scratch", 0},
        };
        REQUIRE(l.entries.size() == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            CHECK(l.entries[i].name == want[i].first);
            CHECK(l.entries[i].bytes == want[i].second);
        }
        CHECK(l.host.bytes == 166'449'840'128);
        CHECK(total(l) == kCap);
        CHECK(l.host.classes.empty());
        CHECK(l.region == 0);
        CHECK(l.cap == kCap);
        CHECK(l.cap_source == CapSource::rlimit_memlock);
    }

    TEST_CASE("column B to the byte") {
        LedgerInputs in = column_a();
        in.sessions = 32;
        in.context_length = 4'096;
        const MemoryLedger b = split_memory(in, shipped());
        const MemoryLedger a = split_memory(column_a(), shipped());
        auto m = by_name(b);
        CHECK(m.at("session_state") == 46'366'208);
        CHECK(m.at("page_tables") == 325'071'392);
        CHECK(b.host.bytes == 166'435'299'328);
        CHECK(total(b) == kCap);
        auto ma = by_name(a);
        for (const char* same :
             {"engram_allowance",
              "fixed_buffers",
              "prefill_window",
              "prefill_sweep",
              "promotion_staging",
              "ttmetal_sysmem",
              "ttmetal_libraries",
              "page_cache_slab",
              "malloc_slack",
              "host_cache_metadata",
              "host_form_scratch"}) {
            CHECK(m.at(same) == ma.at(same));
        }
    }

    // DEVICE-SETS: sessions 1 + prompt_cache.device.sessions 2 at 16K is S = 3 KV sets, each with § 10.8's 470,000 B
    // and 239 B a position.
    TEST_CASE("session_state at 3 KV sets × 16,384: 3 × 470,000 + 3 × 239 × 16,384") {
        LedgerInputs in = column_a();
        in.sessions = 3;
        in.context_length = 16'384;
        CHECK(by_name(split_memory(in, shipped())).at("session_state") == 13'157'328);
    }

    TEST_CASE("Host Form scratch") {
        LedgerInputs in = column_a();
        in.host_form_scratch = 123'456'789;
        const MemoryLedger l = split_memory(in, shipped());
        CHECK(by_name(l).at("host_form_scratch") == 123'456'789);
        CHECK(l.host.bytes % 4096 == 0);
        CHECK(l.host.bytes == 166'326'624'256);
        CHECK(total(l) == kCap);
    }

    TEST_CASE("a grown chunk: prefill_window at the resolved R") {
        LedgerInputs in = column_a();
        in.chunk_tokens = 8'192;
        const MemoryLedger l = split_memory(in, shipped());
        CHECK(by_name(l).at("prefill_window") == 1'396'850'688);  // 170,514 B × 8,192
        CHECK(total(l) == kCap);
    }

    TEST_CASE("IQ2_XS classes: the region and anonymous()") {
        LedgerInputs in = column_a();
        in.slot_bytes = iq2xs_slots();
        in.reserve_floor = 17;
        const MemoryLedger l = split_memory(in, shipped());
        CHECK(l.host.bytes == 166'449'840'128);
        CHECK(l.host.classes.size() == 7);
        CHECK(l.region == 150'309'363'712);
        CHECK(l.anonymous() == 153'018'373'008);
    }

    TEST_CASE("MXFP4 classes: one class of 18,800,640 B slots, the scratch entry, copies_feed_promotions carried") {
        LedgerInputs in = column_a();
        constexpr std::uint64_t kMxfp4Slot = 18'800'640;  // docs/formats.md § Expert regions: 3 × 6,266,880 B
        in.slot_bytes.assign(std::size_t{40} * 384, kMxfp4Slot);
        in.host_form_scratch = 77'846'016;
        in.reserve_floor = 17;
        in.copies_feed_promotions = true;
        const MemoryLedger l = split_memory(in, shipped());
        CHECK(by_name(l).at("host_form_scratch") == 77'846'016);
        REQUIRE(l.host.classes.size() == 1);
        CHECK(l.host.classes[0].slot_bytes == kMxfp4Slot);
        CHECK(l.host.classes[0].slots == l.host.bytes / kMxfp4Slot);
        CHECK(l.region == std::uint64_t{l.host.classes[0].slots} * kMxfp4Slot);
        CHECK(l.host.copies_feed_promotions);
        CHECK(total(l) == kCap);

        in.copies_feed_promotions = false;
        CHECK_FALSE(split_memory(in, shipped()).host.copies_feed_promotions);
    }

    TEST_CASE("the event's JSON") {
        SUBCASE("without slot bytes") {
            const MemoryLedger l = split_memory(column_a(), shipped());
            const nlohmann::json j = l.event();
            CHECK(j.at("cap") == kCap);
            CHECK(j.at("cap_source") == "rlimit_memlock");
            REQUIRE(j.at("entries").size() == 14);
            CHECK(
                j.at("entries")[0] ==
                nlohmann::json{{"name", "engram_allowance"}, {"bytes", 1'000'000'000}, {"kind", "page_cache"}});
            const std::vector<std::string> kinds = {
                "page_cache",
                "anonymous",
                "anonymous",
                "anonymous",
                "anonymous",
                "anonymous",
                "anonymous",
                "hugetlb",
                "page_cache",
                "kernel",
                "kernel",
                "anonymous",
                "anonymous",
                "anonymous"};
            for (std::size_t i = 0; i < kinds.size(); ++i) {
                CAPTURE(i);
                CHECK(j.at("entries")[i].at("name") == l.entries[i].name);
                CHECK(j.at("entries")[i].at("bytes") == l.entries[i].bytes);
                CHECK(j.at("entries")[i].at("kind") == kinds[i]);
            }
            CHECK(
                j.at("host_cache") ==
                nlohmann::json{{"bytes", 166'449'840'128}, {"region", 0}, {"classes", nlohmann::json::array()}});
            CHECK(j.at("anonymous") == 2'709'009'296);
            CHECK(j.at("sweep_tokens") == 2'048);
            CHECK(j.size() == 6);
        }
        SUBCASE("with the IQ2_XS classes") {
            LedgerInputs in = column_a();
            in.slot_bytes = iq2xs_slots();
            in.reserve_floor = 17;
            const nlohmann::json j = split_memory(in, shipped()).event();
            const nlohmann::json& classes = j.at("host_cache").at("classes");
            const std::vector<std::uint64_t> bytes = {kA, kB, kC, kD, kE, kF, kG};
            const std::vector<std::uint32_t> slots = {6'161, 2'321, 3'089, 1'553, 1'169, 401, 785};
            REQUIRE(classes.size() == 7);
            for (std::size_t c = 0; c < 7; ++c) {
                CHECK(
                    classes[c] == nlohmann::json{{"slot_bytes", bytes[c]}, {"slots", slots[c]}, {"reserve_floor", 17}});
            }
            CHECK(j.at("host_cache").at("region") == 150'309'363'712);
            CHECK(j.at("anonymous") == 153'018'373'008);
        }
    }

    TEST_CASE("failures") {
        SUBCASE("a cap below the other entries") {
            LedgerInputs in = column_a();
            in.cap = 1ULL << 30;
            in.cap_source = CapSource::set;
            try {
                (void)split_memory(in, shipped());
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string m = f.what();
                CHECK(m.starts_with("memory: cap 1073741824 B (set): "));
                CHECK(m.find(std::to_string(others_but_page_tables(column_a())) + " B") != std::string::npos);
                CHECK(m.find("memory.cap_mib") != std::string::npos);
                CHECK(m.find("RLIMIT_MEMLOCK") != std::string::npos);
                CHECK(f.ledger.host.bytes == 0);
                CHECK(f.ledger.entries.size() == 14);
            }
        }
        // Decision 6: the Host Cache and the floors are multiples of 4096, so the smallest passing cap gives a Host
        // Cache exactly at the floors, and 1 B less a Host Cache 4096 B below them.
        LedgerInputs in = column_a();
        in.slot_bytes = iq2xs_slots();
        in.reserve_floor = 17;
        const std::uint64_t at_floors = others_but_page_tables(in) + (kIq2xsFloors * 513 + 511) / 512;
        SUBCASE("a Host Cache exactly at the floors passes") {
            in.cap = at_floors;
            const MemoryLedger l = split_memory(in, shipped());
            CHECK(l.host.bytes == kIq2xsFloors);
            REQUIRE(l.host.classes.size() == 7);
            for (const auto& c : l.host.classes) {
                CHECK(c.slots == 17);
            }
            CHECK(total(l) == at_floors);
        }
        SUBCASE("a Host Cache below the floors fails") {
            in.cap = at_floors - 1;
            in.cap_source = CapSource::mem_available;
            try {
                (void)split_memory(in, shipped());
                FAIL("no LedgerFailure");
            } catch (const LedgerFailure& f) {
                const std::string m = f.what();
                CHECK(m.starts_with("memory: cap " + std::to_string(at_floors - 1) + " B (mem_available): "));
                CHECK(m.find(std::to_string(kIq2xsFloors) + " B") != std::string::npos);
                CHECK(m.find(std::to_string(at_floors) + " B") != std::string::npos);
                CHECK(m.find("memory.cap_mib") != std::string::npos);
                CHECK(f.ledger.host.classes.empty());
                CHECK(f.ledger.event().at("host_cache").at("classes").empty());
            }
        }
    }

    TEST_CASE("resolve_cap") {
        const std::uint64_t inf = std::numeric_limits<std::uint64_t>::max();
        using R = std::pair<std::uint64_t, CapSource>;
        CHECK(resolve_cap(std::nullopt, {kCap, 189'791'305'728}) == R{kCap, CapSource::rlimit_memlock});
        CHECK(resolve_cap(std::nullopt, {kCap, kCap + 8 * kGiB}) == R{kCap, CapSource::rlimit_memlock});
        CHECK(resolve_cap(std::nullopt, {kCap, kCap + 8 * kGiB - 1}) == R{kCap - 1, CapSource::mem_available});
        CHECK(resolve_cap(std::nullopt, {inf, 64 * kGiB}) == R{56 * kGiB, CapSource::mem_available});
        CHECK(resolve_cap(std::nullopt, {inf, 7 * kGiB}) == R{0, CapSource::mem_available});
        CHECK(resolve_cap(1'024, {8ULL << 20, 64 * kGiB}) == R{1ULL << 30, CapSource::set});
        CHECK(resolve_cap(200'000, {kCap, 64 * kGiB}) == R{200'000ULL << 20, CapSource::set});
        // The config key bounds a set cap below 2^44 MiB, so the shift to bytes cannot wrap.
        CHECK(resolve_cap((1ULL << 44) - 1, {kCap, 64 * kGiB}) == R{((1ULL << 44) - 1) << 20, CapSource::set});
        LedgerInputs in = column_a();
        in.cap = 0;
        in.cap_source = CapSource::mem_available;
        CHECK_THROWS_AS(split_memory(in, shipped()), LedgerFailure);
    }

    TEST_CASE("read_memory_limits") {
        rlimit rl{};
        REQUIRE(getrlimit(RLIMIT_MEMLOCK, &rl) == 0);
        const MemoryLimits m = read_memory_limits();
        CHECK(
            m.rlimit_memlock_soft ==
            (rl.rlim_cur == RLIM_INFINITY ? std::numeric_limits<std::uint64_t>::max() : rl.rlim_cur));
        CHECK(m.mem_available > 0);
    }

    TEST_CASE("prefill_sweep: (sweep_tokens - R) × (76,485 B + the per-row scratch) at A's inputs, both forms") {
        LedgerInputs in = column_a();
        in.sweep_tokens = 32'768;
        in.sweep_row_scratch = 21'912;  // IQ2_XS
        MemoryLedger l = split_memory(in, shipped());
        CHECK(by_name(l).at("prefill_sweep") == 3'022'755'840);  // 30,720 × 98,397: § 10.8's 3.02 GB
        CHECK(l.sweep_tokens == 32'768);
        CHECK(total(l) == kCap);
        in.sweep_row_scratch = 0;  // MXFP4: its scratch is the Host Form scratch entry's, at sweep_tokens rows
        in.host_form_scratch = mxfp4_scratch(32'768);
        l = split_memory(in, shipped());
        CHECK(by_name(l).at("prefill_sweep") == 2'349'619'200);  // § 10.8's 2.35 GB
        CHECK(by_name(l).at("host_form_scratch") == 1'244'135'424);
        CHECK(total(l) == kCap);
        in.sweep_tokens = 2'048;  // the chunk: no sweep
        CHECK(by_name(split_memory(in, shipped())).at("prefill_sweep") == 0);
    }

    TEST_CASE("resolve_sweep: \"auto\" is the chunk while every record fits, 32,768 while some is Offline") {
        const auto iq2xs_scratch = [](int) { return std::uint64_t{0}; };
        SUBCASE("IQ2_XS at this machine's cap: every record fits") {
            LedgerInputs in = column_a();
            in.slot_bytes = iq2xs_slots();
            in.reserve_floor = 17;
            in.sweep_row_scratch = 21'912;
            const MemoryLedger l = resolve_sweep(std::nullopt, in, iq2xs_scratch, shipped(), true);
            CHECK(l.sweep_tokens == 2'048);
            CHECK(by_name(l).at("prefill_sweep") == 0);
            CHECK(l.host.bytes == split_memory(in, shipped()).host.bytes);
            // A set value is split as it is, wanted or not.
            CHECK(resolve_sweep(8'192, in, iq2xs_scratch, shipped(), true).sweep_tokens == 8'192);
        }
        SUBCASE("MXFP4 at 64 GiB: 32,768, the Host Cache smaller by exactly the two entries' growth") {
            const LedgerInputs in = mxfp4_at(64 * kGiB);
            const MemoryLedger with = resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true);
            CHECK(with.sweep_tokens == 32'768);
            CHECK(with.event().at("sweep_tokens") == 32'768);
            const MemoryLedger without = resolve_sweep(2'048, in, mxfp4_scratch, shipped(), true);
            CHECK(without.sweep_tokens == 2'048);
            const auto w = by_name(with), wo = by_name(without);
            const std::uint64_t growth = w.at("prefill_sweep") + w.at("host_form_scratch") - wo.at("host_form_scratch");
            CHECK(growth == 2'349'619'200 + mxfp4_scratch(32'768) - mxfp4_scratch(2'048));
            CHECK((without.host.bytes + wo.at("page_tables")) - (with.host.bytes + w.at("page_tables")) == growth);
            CHECK(with.host.classes.at(0).slots < without.host.classes.at(0).slots);
            CHECK(total(with) == 64 * kGiB);
        }
        SUBCASE("Reproducible Mode at sessions > 1: the chunk") {
            CHECK(
                resolve_sweep(std::nullopt, mxfp4_at(64 * kGiB), mxfp4_scratch, shipped(), false).sweep_tokens ==
                2'048);
        }
        SUBCASE("context_length below 32,768 caps it, rounded down to R") {
            LedgerInputs in = mxfp4_at(64 * kGiB);
            in.context_length = 8'192;
            CHECK(resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true).sweep_tokens == 8'192);
            in.context_length = 20'000;
            CHECK(resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true).sweep_tokens == 18'432);
            in.context_length = 2'048;
            CHECK(resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true).sweep_tokens == 2'048);
            in.context_length = 131'072;  // a 32-row chunk has no chunk shape to sweep at
            in.chunk_tokens = 32;
            CHECK(resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true).sweep_tokens == 32);
        }
        SUBCASE("a cap that fits without the sweep but not with it: the chunk; a set value fails") {
            LedgerInputs in = mxfp4_at(64 * kGiB);
            in.host_form_scratch = mxfp4_scratch(2'048);
            const std::uint64_t floors = 17 * kMxfp4Slot;
            in.cap = others_but_page_tables(in) + (floors * 513 + 511) / 512;
            const MemoryLedger l = resolve_sweep(std::nullopt, in, mxfp4_scratch, shipped(), true);
            CHECK(l.sweep_tokens == 2'048);
            CHECK(l.host.bytes == floors);
            CHECK_THROWS_AS(resolve_sweep(32'768, in, mxfp4_scratch, shipped(), true), LedgerFailure);
        }
    }

    TEST_CASE("resolve_prompt_cache: \"auto\" takes the slack less 1 GiB, else the fallback from the Host Cache") {
        constexpr std::uint64_t kMiB = 1ULL << 20;
        const auto entry_of = [](const MemoryLedger& l) { return by_name(l).at("prompt_cache_host"); };
        SUBCASE("case A, IQ2_XS: 14,368 MiB of slack, the region unchanged") {
            LedgerInputs in = column_a();
            in.slot_bytes = iq2xs_slots();
            in.reserve_floor = 17;
            const MemoryLedger without = split_memory(in, shipped());
            CHECK(without.host.bytes - without.region == 16'140'476'416);
            const auto [l, host] = resolve_prompt_cache(std::nullopt, in, shipped(), without);
            CHECK(host.bytes == 14'368 * kMiB);
            CHECK(host.source == PromptCacheSource::slack);
            CHECK(entry_of(l) == 14'368 * kMiB);
            CHECK(l.region == without.region);
            CHECK(total(l) == kCap);
            // Right after the per-Session host state (§ 10.8's table).
            const auto at = std::find_if(
                l.entries.begin(), l.entries.end(), [](const LedgerEntry& e) { return e.name == "session_state"; });
            REQUIRE(at + 1 != l.entries.end());
            CHECK((at + 1)->name == "prompt_cache_host");
            CHECK((at + 1)->kind == "anonymous");
            const nlohmann::json event = l.event();
            CHECK(std::any_of(event["entries"].begin(), event["entries"].end(), [](const nlohmann::json& e) {
                return e["name"] == "prompt_cache_host" && e["bytes"] == 14'368 * kMiB;
            }));
        }
        SUBCASE("a region that fills the Host Cache: the 1,024 MiB fallback from it") {
            const LedgerInputs in = mxfp4_at(64 * kGiB);
            const MemoryLedger without = split_memory(in, shipped());
            const auto [l, host] = resolve_prompt_cache(std::nullopt, in, shipped(), without);
            CHECK(host.bytes == 1'024 * kMiB);
            CHECK(host.source == PromptCacheSource::host_cache);
            CHECK(entry_of(l) == 1'024 * kMiB);
            CHECK(without.host.bytes - l.host.bytes >= kGiB * 512 / 513);
            CHECK(l.region < without.region);
            CHECK(total(l) == 64 * kGiB);
        }
        SUBCASE("a Host Cache with 1.5 GiB of slack: still the 1 GiB fallback, not the slack less 1 GiB") {
            LedgerInputs in = column_a();
            in.slot_bytes = iq2xs_slots();
            in.reserve_floor = 17;
            const MemoryLedger at_cap = split_memory(in, shipped());
            in.cap = others_but_page_tables(in) + ((at_cap.region + 3 * kGiB / 2) * 513 + 511) / 512;
            const MemoryLedger without = split_memory(in, shipped());
            REQUIRE(without.region == at_cap.region);
            REQUIRE(without.host.bytes - without.region > kGiB + kGiB / 4);
            REQUIRE(without.host.bytes - without.region < 2 * kGiB);
            const auto [l, host] = resolve_prompt_cache(std::nullopt, in, shipped(), without);
            CHECK(host.bytes == 1'024 * kMiB);
            CHECK(host.source == PromptCacheSource::host_cache);
            CHECK(entry_of(l) == 1'024 * kMiB);
        }
        SUBCASE("a set value: that many MiB, source set; one the cap cannot hold fails") {
            const LedgerInputs in = mxfp4_at(64 * kGiB);
            const MemoryLedger without = split_memory(in, shipped());
            const auto [l, host] = resolve_prompt_cache(1'024, in, shipped(), without);
            CHECK(host.bytes == 1'024 * kMiB);
            CHECK(host.source == PromptCacheSource::set);
            CHECK(entry_of(l) == 1'024 * kMiB);
            CHECK_THROWS_AS(resolve_prompt_cache(64 * 1'024, in, shipped(), without), LedgerFailure);
        }
        SUBCASE("a Host Cache 512 MiB above its floors: \"auto\" keeps the split without the entry; a set N fails") {
            LedgerInputs in = mxfp4_at(64 * kGiB);
            const std::uint64_t floors = 17 * kMxfp4Slot;
            in.cap = others_but_page_tables(in) + ((floors + kGiB / 2) * 513 + 511) / 512;
            const MemoryLedger without = split_memory(in, shipped());
            REQUIRE(without.host.bytes >= floors);
            REQUIRE(without.host.bytes < floors + kGiB);
            const auto [l, host] = resolve_prompt_cache(std::nullopt, in, shipped(), without);
            CHECK(host.bytes == 0);
            CHECK(host.source == PromptCacheSource::host_cache);
            CHECK_FALSE(by_name(l).contains("prompt_cache_host"));
            CHECK(l.event() == without.event());
            CHECK_THROWS_AS(resolve_prompt_cache(1'024, in, shipped(), without), LedgerFailure);
        }
        SUBCASE("no entry without prompt_cache_bytes") {
            const MemoryLedger l = split_memory(column_a(), shipped());
            CHECK_FALSE(by_name(l).contains("prompt_cache_host"));
        }
        CHECK(std::string(prompt_cache_source_name(PromptCacheSource::host_cache)) == "host_cache");
        CHECK(std::string(prompt_cache_source_name(PromptCacheSource::slack)) == "slack");
        CHECK(std::string(prompt_cache_source_name(PromptCacheSource::set)) == "set");
    }
}
