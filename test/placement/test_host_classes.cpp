// SPDX-License-Identifier: Apache-2.0

// The Host Cache's class capacities (docs/architecture.md § 10.2, § 10.3): profile_heat, host_rank and host_classes
// at § 10.3's default cap for both Host Forms, on a partial prefix, at the floor and on bad inputs.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

constexpr std::uint64_t kDefaultHostCache = 166'449'840'128;  // § 10.8, column A
constexpr std::uint32_t kFloor = 17;                          // § 10.3
constexpr std::uint64_t kMxfp4Slot = 18'800'640;              // § 10.3's MXFP4 class

// docs/formats.md § Records: pad(rec(L)) per layer of the IQ2_XS Host Pack.
constexpr std::uint64_t kA = 9'125'888, kB = 9'494'528, kC = 9'863'168, kD = 10'231'808, kE = 10'600'448,
                        kF = 10'969'088, kG = 11'337'728;
constexpr std::uint64_t kIq2xsLayer[40] = {
    kA, kA, kA, kA, kA, kA, kA, kA, kC, kD,  // 0-9
    kC, kB, kD, kA, kB, kA, kC, kF, kB, kA,  // 10-19
    kA, kC, kC, kG, kE, kG, kD, kD, kB, kB,  // 20-29
    kE, kC, kC, kA, kB, kA, kA, kA, kE, kC,  // 30-39
};

std::vector<std::uint64_t> iq2xs_slots() {
    std::vector<std::uint64_t> s;
    for (const std::uint64_t b : kIq2xsLayer) {
        s.insert(s.end(), 384, b);
    }
    return s;
}

UsageProfile shipped() {
    const std::filesystem::path path = TTIOM_SHIPPED_PROFILE;
    return UsageProfile::load(
        {.shipped = path, .learned = scratch_dir() / "shipped.unused", .read_only = true, .shipped_only = true});
}

UsageProfile profile(const std::string& name, const std::vector<std::uint64_t>& counts) {
    ProfileFile p;
    p.counts = counts;
    const std::filesystem::path path = scratch_dir() / (name + ".profile");
    write_file(path, p.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

}  // namespace

TEST_SUITE("host_classes") {
    TEST_CASE("MXFP4 at the default cap: one class of 8,853 slots") {
        const std::vector<std::uint64_t> slots(std::size_t{40} * 384, kMxfp4Slot);
        const HostBudget b = host_classes(kDefaultHostCache, slots, kFloor, shipped());
        CHECK(b.bytes == kDefaultHostCache);
        CHECK_FALSE(b.copies_feed_promotions);
        REQUIRE(b.classes.size() == 1);
        CHECK(b.classes[0].slot_bytes == kMxfp4Slot);
        CHECK(b.classes[0].slots == 8'853);
        CHECK(b.classes[0].reserve_floor == kFloor);
        CHECK(b.record_class == std::vector<std::uint8_t>(std::size_t{40} * 384, 0));
    }

    TEST_CASE("IQ2_XS at the default cap: § 10.3's seven classes") {
        const HostBudget b = host_classes(kDefaultHostCache, iq2xs_slots(), kFloor, shipped());
        const std::vector<std::uint64_t> bytes = {kA, kB, kC, kD, kE, kF, kG};
        const std::vector<std::uint32_t> counts = {6'161, 2'321, 3'089, 1'553, 1'169, 401, 785};
        REQUIRE(b.classes.size() == 7);
        for (std::size_t c = 0; c < 7; ++c) {
            CAPTURE(c);
            CHECK(b.classes[c].slot_bytes == bytes[c]);
            CHECK(b.classes[c].slots == counts[c]);
            CHECK(b.classes[c].reserve_floor == kFloor);
        }
        REQUIRE(b.record_class.size() == 40 * 384);
        for (std::size_t l = 0; l < 40; ++l) {
            const auto want =
                static_cast<std::uint8_t>(std::find(bytes.begin(), bytes.end(), kIq2xsLayer[l]) - bytes.begin());
            for (std::size_t e = 0; e < 384; ++e) {
                CHECK(b.record_class[l * 384 + e] == want);
            }
        }
    }

    TEST_CASE("host_rank: hottest first, ties to the lower layer-major index") {
        // Ties within layer 0 (indices 1, 3), across layers (2, 5) and at zero (0, 4).
        const std::vector<float> heat = {0.0f, 7.0f, 3.0f, 7.0f, 0.0f, 3.0f, 9.0f};
        CHECK(host_rank(heat) == std::vector<std::uint32_t>{6, 1, 3, 2, 5, 0, 4});
        CHECK(host_rank({}).empty());
    }

    TEST_CASE("a host_bytes that holds part of the rank takes the longest fitting prefix") {
        // Distinct counts with ties across layers, so the rank mixes the classes.
        std::vector<std::uint64_t> counts(std::size_t{40} * 384);
        for (std::size_t i = 0; i < counts.size(); ++i) {
            counts[i] = (i * 7919) % 1000;
        }
        const UsageProfile prof = profile("prefix", counts);
        const std::vector<std::uint64_t> slots = iq2xs_slots();
        const std::vector<std::uint64_t> bytes = {kA, kB, kC, kD, kE, kF, kG};
        std::uint64_t floors = 0;
        for (const std::uint64_t b : bytes) {
            floors += kFloor * b;
        }
        const std::uint64_t free = 1'000 * kD + 12'345;  // ~1,000 records
        const HostBudget b = host_classes(floors + free, slots, kFloor, prof);

        // The expected counts, independently: the scaled counts per layer, sorted by (heat desc, index asc).
        std::vector<std::pair<double, std::uint32_t>> order;
        for (std::uint32_t l = 0; l < 40; ++l) {
            double sum = 0;
            for (std::uint32_t e = 0; e < 384; ++e) {
                sum += static_cast<double>(counts[l * 384 + e]);
            }
            for (std::uint32_t e = 0; e < 384; ++e) {
                order.emplace_back(
                    static_cast<float>(static_cast<double>(counts[l * 384 + e]) * (512.0 / sum)), l * 384 + e);
            }
        }
        std::sort(order.begin(), order.end(), [](const auto& x, const auto& y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
        std::vector<std::uint32_t> want(7, kFloor);
        std::uint64_t used = 0;
        std::size_t taken = 0;
        for (const auto& [heat, i] : order) {
            if (used + slots[i] > free) {
                break;
            }
            used += slots[i];
            ++taken;
            ++want[static_cast<std::size_t>(std::find(bytes.begin(), bytes.end(), slots[i]) - bytes.begin())];
        }
        CHECK(taken > 900);
        CHECK(taken < 1'100);
        REQUIRE(b.classes.size() == 7);
        for (std::size_t c = 0; c < 7; ++c) {
            CAPTURE(c);
            CHECK(b.classes[c].slots == want[c]);
        }
    }

    TEST_CASE("profile_heat equals StrataPolicy's initial heat on the shipped profile, bit for bit") {
        const UsageProfile prof = shipped();
        StrataPolicy strata(StrataConfig{.heat_scale = 512});
        (void)strata.initial(
            Budgets{.cache_bytes = 1ULL << 34, .slot_bytes = std::vector<std::uint64_t>(40, kMxfp4Slot)}, prof);
        const std::vector<float> heat = profile_heat(prof);
        const std::span<const float> want = strata.heat();
        REQUIRE(heat.size() == want.size());
        REQUIRE(heat.size() == 40 * 384);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < heat.size(); ++i) {
            differ += std::bit_cast<std::uint32_t>(heat[i]) != std::bit_cast<std::uint32_t>(want[i]) ? 1 : 0;
        }
        CHECK(differ == 0);
        CHECK(std::any_of(heat.begin(), heat.end(), [](float h) { return h > 0; }));
    }

    TEST_CASE("profile_heat: a layer with no counts gives zeros") {
        std::vector<std::uint64_t> counts(std::size_t{40} * 384, 5);
        std::fill_n(counts.begin() + std::ptrdiff_t{3} * 384, 384, 0);
        const std::vector<float> heat = profile_heat(profile("zero-layer", counts));
        CHECK(std::all_of(heat.begin() + std::ptrdiff_t{3} * 384, heat.begin() + std::ptrdiff_t{4} * 384, [](float h) {
            return h == 0.0f;
        }));
        CHECK(heat[0] == static_cast<float>(5.0 * (512.0 / (5.0 * 384))));
    }

    TEST_CASE("host_classes: std::invalid_argument on bad inputs") {
        const UsageProfile prof = shipped();
        const std::vector<std::uint64_t> slots = iq2xs_slots();
        std::uint64_t floors = 0;
        for (const std::uint64_t b : {kA, kB, kC, kD, kE, kF, kG}) {
            floors += kFloor * b;
        }
        SUBCASE("at the floors: every class at its floor") {
            const HostBudget b = host_classes(floors, slots, kFloor, prof);
            REQUIRE(b.classes.size() == 7);
            for (const HostClass& c : b.classes) {
                CHECK(c.slots == kFloor);
            }
        }
        SUBCASE("1 B below the floors") {
            CHECK_THROWS_AS(host_classes(floors - 1, slots, kFloor, prof), std::invalid_argument);
        }
        SUBCASE("a span of the wrong length") {
            const std::vector<std::uint64_t> short_slots(slots.begin(), slots.end() - 1);
            CHECK_THROWS_AS(host_classes(kDefaultHostCache, short_slots, kFloor, prof), std::invalid_argument);
        }
        SUBCASE("a slot size of 0") {
            std::vector<std::uint64_t> bad = slots;
            bad[100] = 0;
            CHECK_THROWS_AS(host_classes(kDefaultHostCache, bad, kFloor, prof), std::invalid_argument);
        }
        SUBCASE("a slot size not a multiple of 4,096") {
            std::vector<std::uint64_t> bad = slots;
            bad[100] = kA + 2'048;
            CHECK_THROWS_AS(host_classes(kDefaultHostCache, bad, kFloor, prof), std::invalid_argument);
        }
    }
}
