// SPDX-License-Identifier: Apache-2.0

#include "head_checks.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "block_checks.hpp"
#include "dense/eager_mode.hpp"
#include "drivers.hpp"
#include "metrics.hpp"
#include "ref_hooks.hpp"
#include "ref_report.hpp"

namespace ttiom::test::dense {

using ttiom::dense::EagerMode;
using ttiom::dense::Logits;
using ttiom::dense::Step;

namespace {

constexpr int kLast = kLayers - 1;
constexpr double kBound = 5e-3;
constexpr double kKlBound = 1e-3;
constexpr std::array<const char*, 3> kFloatPoints{"final.x", "final.norm", "logits"};
static_assert(std::string_view(kFloatPoints.back()) == "logits");

// Appends the `n` rows of `values` to a probe, at positions [first, first + n).
void append(Probe& p, std::span<const float> values, std::size_t width, std::int64_t first, std::int64_t n) {
    for (std::int64_t r = 0; r < n; ++r) {
        p.positions.push_back(first + r);
    }
    if (p.values.shape.empty()) {
        p.values.shape = {0, static_cast<std::int64_t>(width)};
    }
    p.values.shape[0] += n;
    p.values.data.insert(
        p.values.data.end(),
        values.begin(),
        values.begin() + static_cast<std::ptrdiff_t>(n * static_cast<std::int64_t>(width)));
}

// Golden rows of a top point at `positions`, one read each.
HostTensor<float> golden_rows(const Golden& g, const char* point, std::span<const std::int64_t> positions) {
    HostTensor<float> out{{0, 0}, {}};
    for (const std::int64_t p : positions) {
        const HostTensor<float> row = g.rows(kTop, point, p, 1);
        out.shape = {out.shape[0] + 1, row.row_size()};
        out.data.insert(out.data.end(), row.data.begin(), row.data.end());
    }
    return out;
}

// One schedule's probes: by probe row, the float points and whether logits() equals the probe bitwise; the argmax
// probe (one id a step) by the step's last position.
struct RunProbes {
    std::map<std::string, Probe> probes;
    std::map<std::int64_t, std::int32_t> greedy;
    std::vector<bool> logits_equal;
};

// The numbers one bucket's checks need: rel. L2 by kFloatPoints, KL, top-1, the logits() rows, and at the steps' last
// rows the greedy ids that differ from the host argmax of the device logits or of the golden ones.
struct BucketStats {
    std::string what;
    bool decode = false;
    std::array<Metrics, kFloatPoints.size()> points{};
    std::int64_t rows = 0, disagree = 0, greedy_rows = 0, greedy_wrong = 0, golden_wrong = 0, logits_wrong = 0;
    double mean_kl = 0, max_kl = 0, top1 = 0;
};

// Per row of a bucket's logits: KL(golden || device) and both argmaxes.
struct RowStats {
    std::vector<double> kl;
    std::vector<std::int64_t> top, want_top;
};

// RowStats on row slices on several threads: ≈ 1.5 ms a row in double, ≈ 400 rows in dense_blocks.
RowStats row_stats(std::span<const float> want, std::span<const float> got) {
    const std::size_t rows = want.size() / kVocab;
    const std::size_t threads = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 8);
    const std::size_t per = std::max<std::size_t>(1, (rows + threads - 1) / threads);
    std::vector<std::future<RowStats>> parts;
    for (std::size_t first = 0; first < rows; first += per) {
        const std::size_t n = std::min(per, rows - first);
        parts.push_back(std::async(std::launch::async, [=] {
            const std::span<const float> w = want.subspan(first * kVocab, n * kVocab);
            const std::span<const float> d = got.subspan(first * kVocab, n * kVocab);
            RowStats part{.kl = kl_full_vocab(w, d, kVocab), .top = {}, .want_top = {}};
            for (std::size_t r = 0; r < n; ++r) {
                part.top.push_back(argmax(d.subspan(r * kVocab, kVocab)));
                part.want_top.push_back(argmax(w.subspan(r * kVocab, kVocab)));
            }
            return part;
        }));
    }
    RowStats out;
    for (auto& f : parts) {
        const RowStats part = f.get();
        out.kl.insert(out.kl.end(), part.kl.begin(), part.kl.end());
        out.top.insert(out.top.end(), part.top.begin(), part.top.end());
        out.want_top.insert(out.want_top.end(), part.want_top.begin(), part.want_top.end());
    }
    return out;
}

// Pure host work on its own thread: neither Golden nor doctest is touched here.
BucketStats bucket_stats(
    std::string what,
    bool decode,
    const std::shared_ptr<const RunProbes>& run,
    const Bucket& bucket,
    const std::array<HostTensor<float>, kFloatPoints.size()>& wants) {
    BucketStats s{.what = std::move(what), .decode = decode};
    const HostTensor<float> got = probe_rows(run->probes.at("logits"), bucket.idx);
    auto per_row = std::async(
        std::launch::async, row_stats, std::span<const float>(wants.back().data), std::span<const float>(got.data));
    s.points.back() = compare(got.data, wants.back().data);
    for (std::size_t i = 0; i + 1 < kFloatPoints.size(); ++i) {
        s.points[i] = compare(probe_rows(run->probes.at(kFloatPoints[i]), bucket.idx).data, wants[i].data);
    }
    const RowStats rows = per_row.get();
    s.mean_kl = std::accumulate(rows.kl.begin(), rows.kl.end(), 0.0) / static_cast<double>(rows.kl.size());
    s.max_kl = *std::max_element(rows.kl.begin(), rows.kl.end());
    s.rows = static_cast<std::int64_t>(bucket.positions.size());
    for (std::size_t r = 0; r < rows.top.size(); ++r) {
        s.disagree += rows.top[r] != rows.want_top[r];
        const std::size_t i = bucket.idx[r];
        s.logits_wrong += !run->logits_equal[i];
        if (const auto g = run->greedy.find(bucket.positions[r]); g != run->greedy.end()) {
            ++s.greedy_rows;
            s.greedy_wrong += g->second != rows.top[r];
            s.golden_wrong += g->second != rows.want_top[r];
        }
    }
    s.top1 = 1.0 - (static_cast<double>(s.disagree) / static_cast<double>(s.rows));
    return s;
}

}  // namespace

void check_head_golden(Blocks& b, const Golden& g, std::span<const Schedule> schedules, bool ref_logits) {
    b.ref_moe.use(g);
    b.ref_engram.use(g);
    const InjectOnly inject(b.ref_moe, {});  // layer 39's `out` is overridden: nothing reads the routed output
    const std::optional<RefReport> ref = ref_logits ? RefReport::open(g.set(), "per-layer") : std::nullopt;
    // A schedule's buckets are analysed on other threads while the next schedule's steps run, and checked after the
    // last one, in schedule order. The schedules run in reverse: the first, the prefill chunk, has one compared row.
    std::vector<std::vector<std::future<BucketStats>>> stats(schedules.size());
    for (std::size_t si = schedules.size(); si-- > 0;) {
        const Schedule& schedule = schedules[si];
        CAPTURE(si);
        std::vector<Step> steps = to_steps(g, schedule, b.ref_moe.chunk_tokens());
        auto run = std::make_shared<RunProbes>();
        EagerMode m;
        for (const char* p : kFloatPoints) {
            m.probe(p, kTop);
        }
        m.probe("argmax", kTop);
        m.only_layer(kLast);
        {
            Eager eager(b.stack, m);
            for (Step& step : steps) {
                const auto rows = static_cast<std::int64_t>(step.tokens.size());
                const bool rows32 = rows <= 32;
                step.logits = rows32 ? Logits::All : Logits::Last;
                m.override("out", kLast, g.rows(kLast, "out", step.start_pos, rows).data);
                m.override("ffn.mix.pre", kLast, g.rows(kLast, "ffn.mix.pre", step.start_pos, rows).data);
                b.stack.run(step);
                const std::int64_t first = rows32 ? step.start_pos : step.start_pos + rows - 1;
                const std::int64_t n = rows32 ? rows : 1;
                for (const char* p : kFloatPoints) {
                    const auto v = m.probed(p, kTop);
                    REQUIRE(v.size() % static_cast<std::size_t>(n) == 0);
                    append(run->probes[p], v, v.size() / static_cast<std::size_t>(n), first, n);
                }
                const auto ids = m.probed_indices("argmax", kTop);
                REQUIRE(ids.size() == 1);
                run->greedy[step.start_pos + rows - 1] = ids[0];
                const auto got = b.stack.logits();
                const auto probed = m.probed("logits", kTop);
                REQUIRE(got.size() == probed.size());
                for (std::int64_t r = 0; r < n; ++r) {
                    const auto row = static_cast<std::ptrdiff_t>(r) * kVocab;
                    run->logits_equal.push_back(std::equal(
                        got.begin() + row, got.begin() + row + kVocab, probed.begin() + row, [](float a, float b) {
                            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
                        }));
                }
            }
        }

        for (const auto& [shape, all] : shape_buckets(schedule, run->probes.at("logits"))) {
            Bucket bucket;
            for (std::size_t k = 0; k < all.positions.size(); ++k) {
                if (g.holds(kTop, "logits", all.positions[k], 1)) {
                    bucket.positions.push_back(all.positions[k]);
                    bucket.idx.push_back(all.idx[k]);
                }
            }
            if (bucket.positions.empty()) {
                continue;
            }
            std::array<HostTensor<float>, kFloatPoints.size()> wants;  // Golden is read on this thread only
            for (std::size_t i = 0; i < kFloatPoints.size(); ++i) {
                wants[i] = golden_rows(g, kFloatPoints[i], bucket.positions);
            }
            stats[si].push_back(std::async(
                std::launch::async,
                bucket_stats,
                g.set() + " schedule " + std::to_string(si) + " " + shape_name(shape),
                shape == Shape::Decode,
                run,
                std::move(bucket),
                std::move(wants)));
        }
    }

    for (std::future<BucketStats>& f : stats | std::views::join) {
        const BucketStats s = f.get();
        const std::string& what = s.what;
        CAPTURE(what);
        for (std::size_t i = 0; i < kFloatPoints.size(); ++i) {
            const char* p = kFloatPoints[i];
            std::clog << report_line(what + " " + p, s.points[i], std::nullopt) << "\n";
            CHECK_MESSAGE(s.points[i].rel_l2 <= kBound, what, " ", p, " rel_l2 ", s.points[i].rel_l2);
        }
        std::clog << what << " logits: rows " << s.rows << ", mean KL " << s.mean_kl << ", max KL " << s.max_kl
                  << ", top-1 " << s.top1 << ", greedy on " << s.greedy_rows << " last rows";
        if (ref) {
            if (const auto r = ref->logits(s.decode)) {
                std::clog << " | REF per-layer " << (s.decode ? "decode" : "prefill") << " mean KL " << r->mean_kl
                          << ", top-1 " << r->top1;
            }
        }
        std::clog << "\n";
        CHECK_MESSAGE(s.mean_kl <= kKlBound, what, " mean KL ", s.mean_kl);
        CHECK_MESSAGE(
            s.disagree <= std::max<std::int64_t>(1, s.rows / 100),
            what,
            " top-1 disagrees on ",
            s.disagree,
            " of ",
            s.rows);
        CHECK_MESSAGE(
            s.greedy_wrong == 0,
            what,
            " argmax_out differs from the host argmax on ",
            s.greedy_wrong,
            " of ",
            s.greedy_rows,
            " last rows");
        CHECK_MESSAGE(
            s.golden_wrong == 0,
            what,
            " argmax_out differs from the golden argmax on ",
            s.golden_wrong,
            " of ",
            s.greedy_rows,
            " last rows");
        CHECK_MESSAGE(s.logits_wrong == 0, what, " logits() differs from the probe on ", s.logits_wrong, " rows");
    }
}

}  // namespace ttiom::test::dense
