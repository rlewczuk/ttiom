// SPDX-License-Identifier: Apache-2.0

// Encode speed on one thread, and the stack the corpus needs (suite speed).
// The limits hold only where timing_enforced() says so; elsewhere the times are
// only printed.

#include <doctest/doctest.h>
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

#include "cases.hpp"
#include "ttiom/tokenizer.hpp"

namespace {

using ttiom::test::tokenizer::cases;
using ttiom::test::tokenizer::ista_tokenizer;
using ttiom::test::tokenizer::timing_enforced;

template <class F>
double seconds(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The best of up to `tries` timings of f, stopping at the first within `limit`
// (only once when timing is not enforced); sets `timings` to the count. A quiet
// machine times each case ~4x under its limit, but one timing on a loaded one
// (parallel jobs sharing SMT cores, L3 and clocks) can be ~4x slower; a real
// regression is over the limit in every timing.
template <class F>
double best_seconds(F&& f, double limit, int& timings, int tries = 5) {
    double best = seconds(f);
    timings = 1;
    while (timing_enforced() && best > limit && timings < tries) {
        best = std::min(best, seconds(f));
        ++timings;
    }
    return best;
}

bool is_run(const std::string& name) { return name.starts_with("run/"); }

}  // namespace

TEST_SUITE("speed") {
    TEST_CASE("speed: the corpus repeated to 131,072 tokens encodes in 1 s") {
        const auto& t = ista_tokenizer().tokenizer;
        std::string text;
        std::size_t tokens = 0;
        while (tokens < 140'000) {  // HF's count per case; joining cases changes it slightly
            for (const auto& c : cases().encode) {
                if (!is_run(c.name)) {
                    text += c.text;
                    tokens += c.ids.size();
                }
            }
        }
        std::vector<ttiom::TokenId> ids;
        int timings = 0;
        const double s = best_seconds([&] { ids = t.encode(text); }, 1.0, timings);
        MESSAGE(ids.size() << " tokens from " << text.size() << " bytes in " << s << " s (best of " << timings << ")");
        CHECK(ids.size() >= 131'072);
        if (timing_enforced()) {
            CHECK(s <= 1.0);
        }
    }

    TEST_CASE("speed: each 64 KiB single-character run encodes in 0.1 s") {
        const auto& t = ista_tokenizer().tokenizer;
        int runs = 0;
        for (const auto& c : cases().encode) {
            if (!is_run(c.name)) {
                continue;
            }
            ++runs;
            std::vector<ttiom::TokenId> ids;
            int timings = 0;
            const double s = best_seconds([&] { ids = t.encode(c.text); }, 0.1, timings);
            MESSAGE(c.name << ": " << ids.size() << " tokens in " << s << " s (best of " << timings << ")");
            CHECK(ids == c.ids);
            if (timing_enforced()) {
                CHECK(s <= 0.1);
            }
        }
        CHECK(runs == 4);
    }

    TEST_CASE("speed: every case encodes on a 256 KiB stack") {
        const auto& t = ista_tokenizer().tokenizer;
        struct Job {
            const ttiom::Tokenizer* t;
            std::size_t mismatches = 0;
        } job{&t};
        pthread_attr_t attr;
        REQUIRE(pthread_attr_init(&attr) == 0);
        REQUIRE(pthread_attr_setstacksize(&attr, std::size_t{256} * 1024) == 0);
        pthread_t thread;
        const auto run = [](void* arg) -> void* {
            auto* j = static_cast<Job*>(arg);
            for (const auto& c : cases().encode) {
                j->mismatches += j->t->encode(c.text) == c.ids ? 0 : 1;
            }
            return nullptr;
        };
        REQUIRE(pthread_create(&thread, &attr, run, &job) == 0);
        REQUIRE(pthread_join(thread, nullptr) == 0);
        pthread_attr_destroy(&attr);
        CHECK(job.mismatches == 0);
    }
}
