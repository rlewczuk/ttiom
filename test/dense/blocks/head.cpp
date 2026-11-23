// SPDX-License-Identifier: Apache-2.0

// HEAD's default cases in dense_blocks (HEAD spec § Default cases): golden s2, ttnn::argmax's ties, logits() and
// sample() on the traced path, replay = eager and no allocation, on the fixture's stack. dense_head_full runs the
// golden check (head_checks.hpp) on more sets and the seed repeat.

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <algorithm>
#include <span>
#include <vector>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "dense/sampling.hpp"
#include "dense/testing.hpp"
#include "drivers.hpp"
#include "fixture.hpp"
#include "head_checks.hpp"
#include "metrics.hpp"

using namespace ttiom::test::dense;
using ttiom::dense::EagerMode;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::RowSample;
using ttiom::dense::Sampling;
using ttiom::dense::Step;
namespace testing = ttiom::dense::testing;

namespace {

// After a traced step: logits() has the size Step::logits asks for; sample() at temperature 0 is argmax_out's one
// value, which is the host argmax of the last valid row's logits; sample() with settings is sample_logits over that row
// at position(), with logits() called before (read_first) or not.
void check_logits_and_sample(Blocks& b, const Step& step, bool read_first) {
    const auto rows = static_cast<std::size_t>(step.tokens.size());
    CAPTURE(step.start_pos);
    b.stack.run(step);
    std::vector<float> last;
    if (read_first) {
        const auto logits = b.stack.logits();
        const std::size_t want = step.logits == Logits::All ? rows * kVocab : step.logits == Logits::Last ? kVocab : 0;
        REQUIRE(logits.size() == want);
        last.assign(logits.end() - kVocab, logits.end());
    } else {
        REQUIRE(b.stack.logits().empty());
    }
    const Sampling settings{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1};
    const std::int32_t drawn = b.stack.sample(settings);  // before any further read in this step
    const std::int32_t greedy = b.stack.sample(Sampling{.temperature = 0.0f});
    ttiom::dense::Buffers& buffers = testing::buffers(b.stack, 32);
    const std::vector<std::uint32_t> ids = buffers.get("argmax_out").to_vector<std::uint32_t>();
    if (!read_first) {
        const std::vector<float> all = buffers.get("logits_rm").to_vector<float>();
        last.assign(
            all.begin() + static_cast<std::ptrdiff_t>((rows - 1) * kVocab),
            all.begin() + static_cast<std::ptrdiff_t>(rows * kVocab));
    }
    REQUIRE(ids.size() == 1);
    CHECK(greedy == static_cast<std::int32_t>(ids[0]));
    CHECK(greedy == argmax(last));
    CHECK(drawn == ttiom::dense::sample_logits(last, settings, b.stack.position()));
    CHECK(b.stack.position() == step.start_pos + static_cast<std::int64_t>(rows));
}

// The non-greedy settings of the row-list cases, cycled over the rows.
Sampling drawn_settings(int row) {
    const auto seed = std::uint64_t{1} + static_cast<std::uint64_t>(row);
    switch (row % 3) {
        case 0: return Sampling{.temperature = 1.0f, .seed = seed};
        case 1: return Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = seed};
        default: return Sampling{.temperature = 0.8f, .top_p = 0.95f, .seed = seed};
    }
}

// The 1-minute load and /proc/pressure/io's full avg60.
std::string machine_load() {
    std::string load = "?", line, io = "?";
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    while (std::getline(pressure, line)) {
        if (line.starts_with("full ")) {
            const auto at = line.find("avg60=");
            if (at != std::string::npos) {
                io = line.substr(at + 6, line.find(' ', at) - at - 6);
            }
        }
    }
    return "load " + load + ", io full avg60 " + io;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

TEST_SUITE("head") {
    // ≈ 2.0 s quiet: 28 eager steps, 16.5 MB of logits read back at each 32-row step. The host compare (KL over 409
    // rows in double) overlaps the next schedule's steps (head_checks.cpp).
    TEST_CASE("HEAD: golden s2") {
        BlocksCase c;
        Timed t("HEAD: golden s2");
        check_head_golden(*c, c->s2, schedules_of("s2"));
    }

    // HEAD's crucial path: the argmax runs on the step's last valid row only, and ttnn::argmax gives ties to the lower
    // id (spec § Head). Two eager 2-row Prefills at R = 32 (plan.md Decision 6): row 0 holds a larger decoy maximum at
    // id 500, which catches a wrong row; row 1 is tied at ids 3 and 129,279, then at 70,000 and 70,001.
    TEST_CASE("HEAD: greedy ties") {
        BlocksCase c;
        Timed t("HEAD: greedy ties");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        struct Tie {
            std::size_t a, b;
            std::int32_t want;
        };
        for (const Tie tie : {Tie{3, kVocab - 1, 3}, Tie{70'000, 70'001, 70'000}}) {
            CAPTURE(tie.want);
            std::vector<float> logits(std::size_t{2} * kVocab, -1.0f);
            logits[500] = 2.0f;
            logits[kVocab + tie.a] = 1.0f;
            logits[kVocab + tie.b] = 1.0f;
            EagerMode mode;
            mode.only_layer(39);
            mode.override("logits", kTop, logits);
            mode.probe("argmax", kTop);
            {
                Eager eager(c->stack, mode);
                c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 2));
            }
            const std::span<const std::int32_t> got = mode.probed_indices("argmax", kTop);
            REQUIRE(got.size() == 1);
            CHECK(got[0] == tie.want);
        }
    }

    // The rows argmax over 32 rows (spec § Device argmax): an eager 32-row Prefill at R = 32 whose logits are
    // overridden, row i's maximum at id 1,000 · i + 7 (1.0), row 0's at the decoy id 500 (2.0, larger than every other
    // row's, which catches a wrong row), rows 5 and 31 tied at (3, 129,279) and (70,000, 70,001). The rows argmax runs
    // in sample, after the run, on logits_rm as the override left it.
    TEST_CASE("HEAD: greedy ties over 32 rows") {
        BlocksCase c;
        Timed t("HEAD: greedy ties over 32 rows");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        std::vector<float> logits(std::size_t{32} * kVocab, -1.0f);
        std::vector<std::int32_t> want(32);
        for (std::size_t row = 0; row < 32; ++row) {
            want[row] = static_cast<std::int32_t>(1'000 * row + 7);
            logits[row * kVocab + static_cast<std::size_t>(want[row])] = 1.0f;
        }
        logits[static_cast<std::size_t>(want[0])] = -1.0f;
        logits[500] = 2.0f;
        want[0] = 500;
        for (const auto [row, a, b] : {std::array<std::size_t, 3>{5, 3, kVocab - 1}, {31, 70'000, 70'001}}) {
            logits[row * kVocab + static_cast<std::size_t>(want[row])] = -1.0f;
            logits[row * kVocab + a] = 1.0f;
            logits[row * kVocab + b] = 1.0f;
            want[row] = static_cast<std::int32_t>(a);
        }
        EagerMode mode;
        mode.only_layer(39);
        mode.override("logits", kTop, logits);
        {
            Eager eager(c->stack, mode);
            c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 32));
        }
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            list.push_back(RowSample{.row = row, .sampling = Sampling{.temperature = 0.0f}, .position = row});
        }
        CHECK(c->stack.sample(list) == want);
    }

    // Each entry of a 32-entry list is answered on its own (spec § Interfaces), after a traced 32-row Prefill on s2:
    // even rows greedy, odd rows drawn (drawn_settings), against the one-entry lists, host references over logits_rm
    // read through the test buffers, the reversed list, and v1's sample(s).
    TEST_CASE("HEAD: each row's token equals that row sampled alone") {
        BlocksCase c;
        Timed t("HEAD: each row's token equals that row sampled alone");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 32));
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            list.push_back(RowSample{
                .row = row,
                .sampling = row % 2 == 0 ? Sampling{.temperature = 0.0f} : drawn_settings(row),
                .position = 1'000 + row});
        }
        const std::vector<std::int32_t> got = c->stack.sample(list);
        REQUIRE(got.size() == 32);
        const std::vector<float> all = testing::buffers(c->stack, 32).get("logits_rm").to_vector<float>();
        for (const RowSample& e : list) {
            const auto i = static_cast<std::size_t>(e.row);
            CAPTURE(e.row);
            const std::span<const float> row = std::span<const float>(all).subspan(i * kVocab, kVocab);
            if (e.sampling.temperature == 0) {
                CHECK(got[i] == argmax(row));
            } else {
                CHECK(got[i] == ttiom::dense::sample_logits(row, e.sampling, e.position));
            }
            CHECK(c->stack.sample(std::span(&e, 1)) == std::vector<std::int32_t>{got[i]});
        }
        const std::vector<RowSample> reversed(list.rbegin(), list.rend());
        const std::vector<std::int32_t> back(got.rbegin(), got.rend());
        CHECK(c->stack.sample(reversed) == back);
        for (const Sampling& s : {Sampling{.temperature = 0.0f}, drawn_settings(1)}) {
            CAPTURE(s.temperature);
            const RowSample last{.row = 31, .sampling = s, .position = c->stack.position()};
            CHECK(c->stack.sample(s) == c->stack.sample(std::span(&last, 1))[0]);
        }
    }

    // Constrained rows (spec DEVICE-MASK), after a traced 32-row Prefill on s2: by row % 4 unconstrained greedy,
    // unconstrained drawn, constrained greedy (all ids but the row's argmax in logits_rm), constrained drawn (a fixed
    // random 1,000-id mask); against host references over logits_rm, the one-entry lists, all-ones masks against the
    // device argmax, sample(s, allowed), and wrong mask sizes refused before any readback.
    TEST_CASE("HEAD: masked rows equal that row masked on the host") {
        BlocksCase c;
        Timed t("HEAD: masked rows equal that row masked on the host");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 32));
        constexpr std::size_t kWords = (kVocab + 63) / 64;
        const std::vector<float> all = testing::buffers(c->stack, 32).get("logits_rm").to_vector<float>();
        const auto row_of = [&all](int row) {
            return std::span<const float>(all).subspan(static_cast<std::size_t>(row) * kVocab, kVocab);
        };
        const std::vector<std::uint64_t> ones(kWords, ~std::uint64_t{0});
        std::vector<std::uint64_t> random(kWords, 0);
        {
            std::mt19937 gen(11);
            std::uniform_int_distribution<std::size_t> id(0, kVocab - 1);
            for (std::size_t n = 0; n < 1'000;) {
                const std::size_t i = id(gen);
                const std::uint64_t b = std::uint64_t{1} << (i % 64);
                n += (random[i / 64] & b) == 0 ? 1 : 0;
                random[i / 64] |= b;
            }
        }
        std::vector<std::vector<std::uint64_t>> but_argmax(32);
        std::vector<RowSample> list;
        list.reserve(32);
        for (int row = 0; row < 32; ++row) {
            RowSample e{
                .row = row,
                .sampling = row % 2 == 0 ? Sampling{.temperature = 0.0f} : drawn_settings(row),
                .position = 1'000 + row};
            if (row % 4 == 2) {
                std::vector<std::uint64_t>& m = but_argmax[static_cast<std::size_t>(row)];
                m = ones;
                const auto a = static_cast<std::size_t>(argmax(row_of(row)));
                m[a / 64] &= ~(std::uint64_t{1} << (a % 64));
                e.allowed = m;
            } else if (row % 4 == 3) {
                e.allowed = random;
            }
            list.push_back(e);
        }
        const std::vector<std::int32_t> got = c->stack.sample(list);
        REQUIRE(got.size() == 32);
        for (const RowSample& e : list) {
            const auto i = static_cast<std::size_t>(e.row);
            CAPTURE(e.row);
            if (e.sampling.temperature == 0 && e.allowed.empty()) {
                CHECK(got[i] == argmax(row_of(e.row)));
            } else {
                CHECK(got[i] == ttiom::dense::sample_logits(row_of(e.row), e.sampling, e.position, e.allowed));
            }
            if (e.row % 4 == 2) {
                CHECK(got[i] != argmax(row_of(e.row)));
            }
            CHECK(c->stack.sample(std::span(&e, 1)) == std::vector<std::int32_t>{got[i]});
        }

        // All-ones masks: the host's masked argmax equals the device's argmax, rows argmax and argmax_out.
        std::vector<RowSample> greedy, greedy_ones;
        for (int row = 0; row < 32; ++row) {
            greedy.push_back(RowSample{.row = row, .sampling = Sampling{.temperature = 0.0f}, .position = row});
            greedy_ones.push_back(greedy.back());
            greedy_ones.back().allowed = ones;
        }
        const std::vector<std::int32_t> device = c->stack.sample(greedy);
        CHECK(c->stack.sample(greedy_ones) == device);
        const std::vector<std::uint32_t> out =
            testing::buffers(c->stack, 32).get("argmax_out").to_vector<std::uint32_t>();
        REQUIRE(out.size() == 1);
        CHECK(device[31] == static_cast<std::int32_t>(out[0]));

        // sample(s, allowed) is the one-entry list on row 31.
        for (const Sampling& s : {Sampling{.temperature = 0.0f}, drawn_settings(1)}) {
            CAPTURE(s.temperature);
            const RowSample last{.row = 31, .sampling = s, .position = c->stack.position(), .allowed = random};
            const std::int32_t one = c->stack.sample(s, random);
            CHECK(one == c->stack.sample(std::span(&last, 1))[0]);
            CHECK(one == ttiom::dense::sample_logits(row_of(31), s, last.position, random));
        }

        // A mask of the wrong size throws before any readback (the unconstrained entry would read argmax_out).
        ttiom::perf::Breakdown bd;
        testing::set_breakdown(c->stack, &bd);
        for (const std::size_t words : {kWords - 1, kWords + 1}) {
            CAPTURE(words);
            const std::vector<std::uint64_t> bad(words, ~std::uint64_t{0});
            const std::uint64_t before = bd.totals().readbacks;
            const std::vector<RowSample> pair{
                {.row = 31, .sampling = Sampling{.temperature = 0.0f}, .position = 0},
                {.row = 30, .sampling = Sampling{.temperature = 0.0f}, .position = 0, .allowed = bad}};
            CHECK_THROWS_AS((void)c->stack.sample(pair), std::invalid_argument);
            CHECK_THROWS_AS((void)c->stack.sample(Sampling{.temperature = 0.0f}, bad), std::invalid_argument);
            CHECK(bd.totals().readbacks == before);
        }
        const std::uint64_t before = bd.totals().readbacks;
        (void)c->stack.sample(Sampling{.temperature = 0.0f});
        CHECK(bd.totals().readbacks > before);  // the counter sees the id read
        testing::set_breakdown(c->stack, nullptr);
    }

    // docs/architecture.md § 3.6's row-sampling times: after a fresh traced 32-row Prefill each time (so the logits are
    // read back, not cached), sample of the last n rows non-greedy, n = 1, 8, 32: wall, readback (sync) and host
    // (sampling) ms, median of 5; then a 32-entry greedy list (the rows argmax) against a one-entry greedy list on the
    // H row. Printed only: ≈ 1.5 s quiet.
    TEST_CASE("HEAD: row sampling times, printed") {
        BlocksCase c;
        Timed t("HEAD: row sampling times, printed");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        ttiom::perf::Breakdown bd;
        testing::set_breakdown(c->stack, &bd);
        struct Times {
            std::vector<double> wall, sync, host;
        };
        // One fresh step, the device finished, then `list` sampled and timed.
        const auto timed = [&](std::span<const RowSample> list, Times& times) {
            c->stack.reset();
            c->stack.run(golden_step(c->s2, Mode::Prefill, 0, 32));
            (void)c->stack.logits();  // Logits::None: the wait for segment H, no readback
            const ttiom::perf::Totals before = bd.totals();
            const auto t0 = std::chrono::steady_clock::now();
            (void)c->stack.sample(list);
            const std::chrono::duration<double, std::milli> wall = std::chrono::steady_clock::now() - t0;
            const ttiom::perf::Totals d = bd.totals() - before;
            times.wall.push_back(wall.count());
            times.sync.push_back(d[ttiom::perf::Part::sync]);
            times.host.push_back(d[ttiom::perf::Part::sampling]);
        };
        constexpr int kRepeats = 5;
        std::clog << "row sampling times (" << machine_load() << "), median of " << kRepeats << ":\n";
        for (const auto& [what, s] :
             {std::pair{
                  "T 0.7, top_p 0.9, top_k 40", Sampling{.temperature = 0.7f, .top_p = 0.9f, .top_k = 40, .seed = 1}},
              std::pair{"T 1", Sampling{.temperature = 1.0f, .seed = 1}}}) {
            for (const int n : {1, 8, 32}) {
                std::vector<RowSample> list;
                for (int row = 32 - n; row < 32; ++row) {
                    list.push_back(RowSample{.row = row, .sampling = s, .position = 1'000 + row});
                }
                Times times;
                for (int i = 0; i < kRepeats; ++i) {
                    timed(list, times);
                }
                std::clog << "  " << what << ", " << n << " rows: wall " << median(times.wall) << " ms, sync "
                          << median(times.sync) << " ms, sampling " << median(times.host) << " ms\n";
            }
        }
        std::vector<RowSample> greedy;
        greedy.reserve(32);
        for (int row = 0; row < 32; ++row) {
            greedy.push_back(RowSample{.row = row, .sampling = Sampling{.temperature = 0.0f}, .position = row});
        }
        Times all, one;
        for (int i = 0; i < kRepeats; ++i) {
            timed(greedy, all);
            timed(std::span(greedy).last(1), one);
        }
        std::clog << "  greedy, 32 rows (rows argmax): wall " << median(all.wall) << " ms, sync " << median(all.sync)
                  << " ms; greedy, the H row only: wall " << median(one.wall) << " ms, sync " << median(one.sync)
                  << " ms\n";
        testing::set_breakdown(c->stack, nullptr);
        c->stack.reset();
    }

    // The only default device check of sample()'s two paths and of logits()'s sizes on the traced stack (spec § Default
    // cases): a Decode step with Last, a Score Window with All, one with None (sample() reads the row itself).
    TEST_CASE("HEAD: logits and sample") {
        BlocksCase c;
        Timed t("HEAD: logits and sample");
        c->ref_moe.use(c->s2);
        c->ref_engram.use(c->s2);
        const Golden& g = c->s2;
        c->stack.run(golden_step(g, Mode::Prefill, 0, 20));
        Step decode = golden_step(g, Mode::Decode, 20, 1);
        decode.logits = Logits::Last;
        check_logits_and_sample(*c, decode, true);
        Step all = golden_step(g, Mode::Score, 21, 16);
        all.logits = Logits::All;
        check_logits_and_sample(*c, all, true);
        check_logits_and_sample(*c, golden_step(g, Mode::Score, 37, 16), false);
    }

    // Replay and allocation: one run each, shared with the other parts' cases of the same name (block_checks.hpp).
    TEST_CASE("HEAD: replay equals eager") {
        BlocksCase c;
        check_replay(*c, "head");
    }

    TEST_CASE("HEAD: no allocation") {
        BlocksCase c;
        check_no_allocation(*c);
    }
}
