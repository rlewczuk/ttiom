// SPDX-License-Identifier: Apache-2.0

// StrataPolicy's cost per decode step: 40 observe() calls and one tick(). The
// 50 µs bound holds for a release build without sanitizers or a slow wrapper;
// elsewhere the median is only printed.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <vector>

#include "placement_test.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TTIOM_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TTIOM_SANITIZED 1
#endif

namespace fs = std::filesystem;
using namespace ttiom::placement;
using namespace ttiom::test::placement;

namespace {

std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

// A skewed pick: low ids are popular, as in a Usage Profile.
Expert pick(std::uint64_t seed) {
    const std::uint64_t h = mix(seed);
    return static_cast<Expert>((h % 384) * ((h >> 32) % 384) / 384);
}

}  // namespace

TEST_SUITE("perf") {
    // Three tiers (POLICY-IFACE): a capped seven-class Host budget, each pick's tier set, 12 transients per tick.
    TEST_CASE("40 observe() calls and one tick() per decode step take at most 50 us (median)") {
        ProfileFile file;
        for (std::uint64_t l = 0; l < 40; ++l) {
            for (std::uint64_t e = 0; e < 384; ++e) {
                file.counts.push_back(100'000 / (e + 1) + mix(l * 384 + e) % 50);
            }
        }
        const fs::path path = scratch_dir() / "perf.profile";
        write_file(path, file.bytes());
        const UsageProfile profile =
            UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
        // docs/architecture.md § 5.1's example budget (strata_oracle.py's CACHE_5_1).
        const std::uint64_t slot = 18'800'640;
        Budgets budgets = one_card(15'163'661'312, std::vector<std::uint64_t>(40, slot));
        const std::vector<std::uint64_t> host_slots = iq2xs_slots();
        budgets.host = host_classes(
            std::accumulate(host_slots.begin(), host_slots.end(), std::uint64_t{0}) / 2, host_slots, 17, profile);
        REQUIRE(budgets.host.classes.size() == 7);
        StrataPolicy policy;
        const CardPlacement placement = policy.initial(budgets, profile).cards.at(0);
        std::vector<ExpertRef> transients(12);
        std::vector<Tier> tiers(6);

        // The Expert Cache, emulated: every Promotion is done at the next tick.
        std::vector<std::uint8_t> resident(std::size_t{40} * 384, 0);
        std::vector<Result> results;
        std::vector<Promotion> queued = placement.loads;
        std::vector<Expert> experts(6);
        std::vector<float> weights(6, 1.0f / 6);
        std::vector<std::uint8_t> on_device(6);
        std::vector<double> us;
        std::size_t promotions = 0;
        for (std::uint32_t step = 0; step < 10'000; ++step) {
            results.clear();
            for (const Promotion& p : queued) {
                resident[p.layer * 384 + p.expert] = 1;
                if (p.replaces >= 0) {
                    resident[p.layer * 384 + p.replaces] = 0;
                }
                results.push_back({p.id, Result::Status::done, slot, 1.0f, 10.0f, 2.0f});
            }
            const auto start = std::chrono::steady_clock::now();
            for (std::uint16_t l = 0; l < 40; ++l) {
                for (std::size_t i = 0; i < 6; ++i) {
                    experts[i] = pick(std::uint64_t{step} * 240 + std::uint64_t{l} * 6 + i);
                    on_device[i] = resident[l * 384 + experts[i]];
                    tiers[i] = on_device[i] != 0 ? Tier::device : (experts[i] % 4 == 0 ? Tier::offline : Tier::host);
                }
                LayerStep s{1, Phase::decode, step, 1, l, experts, weights, on_device};
                s.tiers = tiers;
                policy.observe(s);
            }
            for (std::size_t j = 0; j < transients.size(); ++j) {
                transients[j] = {static_cast<std::uint16_t>((step + j) % 40), pick(std::uint64_t{step} * 12 + j)};
            }
            const Decisions decided = policy.tick({Phase::decode, 1, results, {}, transients, {}});
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            REQUIRE(decided.release.size() == transients.size());
            queued = decided.promote;
            promotions += queued.size();
        }
        std::nth_element(us.begin(), us.begin() + static_cast<std::ptrdiff_t>(us.size() / 2), us.end());
        const double median = us[us.size() / 2];
        MESSAGE("median " << median << " us per decode step, " << promotions << " Promotions");
        CHECK(promotions > 0);
#if defined(NDEBUG) && !defined(TTIOM_SANITIZED)
        if (TTIOM_TEST_TIMEOUT_FACTOR == 1) {
            CHECK(median <= 50.0);
        }
#endif
    }
}
