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
#include "ttiom/placement/tiered_policy.hpp"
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

UsageProfile perf_profile() {
    ProfileFile file;
    for (std::uint64_t l = 0; l < 40; ++l) {
        for (std::uint64_t e = 0; e < 384; ++e) {
            file.counts.push_back(100'000 / (e + 1) + mix(l * 384 + e) % 50);
        }
    }
    const fs::path path = scratch_dir() / "perf.profile";
    write_file(path, file.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

// docs/architecture.md § 5.1's example budget (strata_oracle.py's CACHE_5_1), with the IQ2_XS Host Pack's seven
// classes at half its records' bytes.
Budgets perf_budgets(const UsageProfile& profile) {
    Budgets budgets = one_card(15'163'661'312, std::vector<std::uint64_t>(40, 18'800'640));
    const std::vector<std::uint64_t> host_slots = iq2xs_slots();
    budgets.host = host_classes(
        std::accumulate(host_slots.begin(), host_slots.end(), std::uint64_t{0}) / 2, host_slots, 17, profile);
    REQUIRE(budgets.host.classes.size() == 7);
    return budgets;
}

double median_of(std::vector<double>& us) {
    std::nth_element(us.begin(), us.begin() + static_cast<std::ptrdiff_t>(us.size() / 2), us.end());
    return us[us.size() / 2];
}

}  // namespace

TEST_SUITE("perf") {
    // Three tiers (POLICY-IFACE): a capped seven-class Host budget, each pick's tier set, 12 transients per tick.
    TEST_CASE("40 observe() calls and one tick() per decode step take at most 50 us (median)") {
        const UsageProfile profile = perf_profile();
        const Budgets budgets = perf_budgets(profile);
        const std::uint64_t slot = 18'800'640;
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
        const double median = median_of(us);
        MESSAGE("median " << median << " us per decode step, " << promotions << " Promotions");
        CHECK(promotions > 0);
#if defined(NDEBUG) && !defined(TTIOM_SANITIZED)
        if (TTIOM_TEST_TIMEOUT_FACTOR == 1) {
            CHECK(median <= 50.0);
        }
#endif
    }

    // tiered with its gates on, over a minimal Host Cache: the fill lands at tick 1, a step's CPU picks without a Host
    // copy are its transients, admissions, Host evictions and prefetches apply before the next tick, and every
    // Promotion and prefetch is done at the next tick.
    TEST_CASE("tiered, gates on: 40 observe() calls and one tick() per decode step take at most 50 us (median)") {
        const UsageProfile profile = perf_profile();
        const Budgets budgets = perf_budgets(profile);
        TieredPolicy policy;
        const Placement placement = policy.initial(budgets, profile);
        REQUIRE(policy.gates());
        constexpr std::size_t kRecords = std::size_t{40} * 384;
        std::vector<std::uint8_t> resident(kRecords, 0), copy(kRecords, 0);  // the Expert Cache; a Host copy
        std::vector<Result> results;
        std::vector<Promotion> queued = placement.cards.at(0).loads;
        std::vector<Prefetch> loads = placement.host_loads;
        std::vector<ExpertRef> transients;
        std::vector<std::uint8_t> transient(kRecords, 0);
        std::vector<Expert> experts(6);
        std::vector<float> weights(6, 1.0f / 6);
        std::vector<std::uint8_t> on_device(6);
        std::vector<double> us;
        std::size_t promotions = 0, admits = 0, evicts = 0, prefetches = 0;
        for (std::uint32_t step = 0; step < 10'000; ++step) {
            results.clear();
            for (const Promotion& p : queued) {
                resident[p.layer * 384 + p.expert] = 1;
                if (p.replaces >= 0) {
                    resident[p.layer * 384 + p.replaces] = 0;
                }
                results.push_back({p.id, Result::Status::done, 18'800'640, 1.0f, 10.0f, 2.0f});
            }
            for (const Prefetch& p : loads) {
                copy[p.layer * 384 + p.expert] = 1;
                results.push_back({p.id, Result::Status::done, 9'125'888, 1.0f, 10.0f, 0.0f});
            }
            transients.clear();
            const auto start = std::chrono::steady_clock::now();
            for (std::uint16_t l = 0; l < 40; ++l) {
                for (std::size_t i = 0; i < 6; ++i) {
                    experts[i] = pick(std::uint64_t{step} * 240 + std::uint64_t{l} * 6 + i);
                    const std::size_t r = std::size_t{l} * 384 + static_cast<std::size_t>(experts[i]);
                    on_device[i] = resident[r];
                    if (resident[r] == 0 && copy[r] == 0 && transient[r] == 0) {
                        transient[r] = 1;
                        transients.push_back({l, experts[i]});
                    }
                }
                policy.observe({1, Phase::decode, step, 1, l, experts, weights, on_device});
            }
            const Decisions decided = policy.tick({Phase::decode, 1, results, {}, transients, {}});
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            REQUIRE(decided.admit.size() + decided.release.size() == transients.size());
            for (const ExpertRef& t : transients) {
                transient[std::size_t{t.layer} * 384 + static_cast<std::size_t>(t.expert)] = 0;
            }
            for (const ExpertRef& a : decided.admit) {
                copy[std::size_t{a.layer} * 384 + static_cast<std::size_t>(a.expert)] = 1;
            }
            for (const ExpertRef& e : decided.host_evict) {
                copy[std::size_t{e.layer} * 384 + static_cast<std::size_t>(e.expert)] = 0;
            }
            queued = decided.promote;
            loads = decided.prefetch;
            promotions += queued.size();
            admits += decided.admit.size();
            evicts += decided.host_evict.size();
            prefetches += loads.size();
        }
        const double median = median_of(us);
        MESSAGE(
            "tiered: median " << median << " us per decode step, " << promotions << " Promotions, " << admits
                              << " admissions, " << evicts << " Host evictions, " << prefetches << " tail prefetches");
        CHECK(promotions > 0);
        CHECK(admits > 0);
        CHECK(evicts > 0);
#if defined(NDEBUG) && !defined(TTIOM_SANITIZED)
        if (TTIOM_TEST_TIMEOUT_FACTOR == 1) {
            CHECK(median <= 50.0);
        }
#endif
    }
}
