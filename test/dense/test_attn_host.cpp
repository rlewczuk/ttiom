// SPDX-License-Identifier: Apache-2.0

// ATTN on the host: the RoPE tables, the index lists the step tables' perms compact, and the attn.topk point map.
// Expected values come from model.py (precompute_freqs_cis 368-389, get_window_topk_idxs 409-426) evaluated here in
// long double, and from the config literal; never opens the device.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <set>
#include <span>
#include <vector>

#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/stages/attention/index_list.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/step_tables.hpp"
#include "dense_model_config.hpp"

using ttiom::dense::compute_step_tables;
using ttiom::dense::HostStepTables;
using ttiom::dense::kSentinel;
using ttiom::dense::LayerTable;
using ttiom::dense::ModelArgs;
using ttiom::dense::PointMap;
using ttiom::dense::attn::host_index_list;
using ttiom::dense::attn::rope_freqs;
using ttiom::dense::attn::rope_table;
using ttiom::dense::attn::RopeKind;
using ttiom::dense::attn::topk_point_map;
using ttiom::test::dense::kModelConfigJson;

namespace {

ModelArgs model_args() { return ModelArgs::parse(kModelConfigJson); }

// precompute_freqs_cis(64, ..., original_seq_len, base, 16, 32, 1) with every torch fp32 operation rounded to fp32
// and the transcendental functions in long double.
std::vector<float> reference_freqs(bool yarn) {
    const long double base = yarn ? 160000.0L : 10000.0L;
    constexpr int dim = 64;
    std::vector<float> freqs(dim / 2);
    for (int i = 0; i < dim / 2; ++i) {
        const auto e = static_cast<float>(2 * i) / 64.0f;
        const auto p = static_cast<float>(std::pow(base, static_cast<long double>(e)));
        freqs[i] = 1.0f / p;
    }
    if (!yarn) {
        return freqs;
    }
    const auto corrected = [&](long double rotations) {
        return dim * std::log(65536.0L / (rotations * 2 * std::numbers::pi_v<long double>)) / (2 * std::log(base));
    };
    const long double low = std::max(std::floor(corrected(32)), 0.0L);
    const long double high = std::min(std::ceil(corrected(1)), static_cast<long double>(dim - 1));
    REQUIRE(low == 15);
    REQUIRE(high == 25);
    for (int i = 0; i < dim / 2; ++i) {
        float ramp = (static_cast<float>(i) - 15.0f) / 10.0f;
        ramp = std::min(std::max(ramp, 0.0f), 1.0f);
        const float smooth = 1.0f - ramp;
        const float scaled = freqs[i] / 16.0f;
        freqs[i] = (scaled * (1.0f - smooth)) + (freqs[i] * smooth);
    }
    return freqs;
}

// The bf16 neighbours of v: |bits(a) - bits(b)| for two values of one sign, in ulps.
int ulps(float a, float b) {
    const auto bits = [](float f) {
        const auto u = static_cast<std::int32_t>(std::bit_cast<std::uint32_t>(f) >> 16);
        return f < 0 ? -(u & 0x7FFF) : u;
    };
    return std::abs(bits(a) - bits(b));
}

float to_bf16(long double v) {  // round to nearest even from long double, as a float
    return static_cast<float>(bfloat16(static_cast<float>(v)));
}

}  // namespace

TEST_CASE("rope_freqs: Window has no YaRN; Compressed's ramp runs from dim 15 to 25") {
    const ModelArgs args = model_args();
    const auto window = rope_freqs(args, RopeKind::Window);
    const auto compressed = rope_freqs(args, RopeKind::Compressed);
    const std::vector<float> plain = reference_freqs(false), yarn = reference_freqs(true);
    for (int i = 0; i < 32; ++i) {
        CAPTURE(i);
        CHECK(window[i] == plain[i]);
        CHECK(compressed[i] == yarn[i]);
    }
    // Compressed against θ 160000 without YaRN: unchanged up to dim 15, divided by 16 from dim 25.
    const auto unscaled = [](int i) { return 1.0L / std::pow(160000.0L, (2.0L * i) / 64); };
    for (int i = 0; i < 32; ++i) {
        CAPTURE(i);
        const long double ratio = unscaled(i) / compressed[i];
        if (i <= 15) {
            CHECK(std::abs(ratio - 1) < 1e-6L);
        } else if (i >= 25) {
            CHECK(std::abs(ratio - 16) < 16e-6L);
        } else {
            CHECK(ratio > 1.0L + 1e-3L);
            CHECK(ratio < 16.0L - 1e-3L);
        }
    }
}

TEST_CASE("rope_table matches precompute_freqs_cis within 1 bf16 ulp") {
    const ModelArgs args = model_args();
    for (const bool yarn : {false, true}) {
        const RopeKind kind = yarn ? RopeKind::Compressed : RopeKind::Window;
        const std::vector<float> freqs = reference_freqs(yarn);
        for (const std::int64_t pos : {0, 1, 127, 65'535, 131'071}) {
            for (const bool sine : {false, true}) {
                CAPTURE(yarn);
                CAPTURE(pos);
                CAPTURE(sine);
                const std::vector<bfloat16> row = rope_table(args, kind, sine, pos, 1);
                REQUIRE(row.size() == 64);
                int worst = 0;
                for (std::size_t i = 0; i < 32; ++i) {
                    const float angle = static_cast<float>(pos) * freqs[i];
                    const long double a = angle;
                    const float expected = to_bf16(sine ? std::sin(a) : std::cos(a));
                    CHECK(row[2 * i] == row[(2 * i) + 1]);
                    worst = std::max(worst, ulps(static_cast<float>(row[2 * i]), expected));
                }
                CHECK(worst <= 1);
            }
        }
    }
    // A run of positions is the rows of single positions.
    const std::vector<bfloat16> run = rope_table(args, RopeKind::Compressed, false, 126, 3);
    const std::vector<bfloat16> one = rope_table(args, RopeKind::Compressed, false, 127, 1);
    CHECK(std::vector<bfloat16>(run.begin() + 64, run.begin() + 128) == one);
}

namespace {

constexpr int kList = 640;

struct ListCase {
    std::int64_t start_pos;
    int rows;
};

// AC 1's cases: start_pos 0 with 1, 16, 32 and 2,048 rows; 5, 127, 128, 1,000 and 131,040 with 1, 16 and 32;
// and 2,200, whose windows wrap the ring of 2,176 slots.
std::vector<ListCase> list_cases() {
    std::vector<ListCase> cases{{0, 1}, {0, 16}, {0, 32}, {0, 2'048}};
    for (const std::int64_t start : {5, 127, 128, 1'000, 131'040, 2'200}) {
        for (const int rows : {1, 16, 32}) {
            cases.push_back({start, rows});
        }
    }
    return cases;
}

// Rows 0 .. c-1 in the first c entries of each row (c = min(512, visible)), in ascending order or shuffled;
// junk after them.
std::vector<std::uint32_t> synthetic_compressed(const HostStepTables& t, int ratio, bool shuffled) {
    std::vector<std::uint32_t> v(static_cast<std::size_t>(t.R) * 512, 0xABCD);
    std::mt19937 rng(7);
    for (int i = 0; i < t.rows; ++i) {
        const std::int64_t p = t.start_pos + i;
        const auto c = static_cast<std::uint32_t>(std::min<std::int64_t>(512, (p + 1) / ratio));
        auto* row = &v[static_cast<std::size_t>(i) * 512];
        for (std::uint32_t k = 0; k < c; ++k) {
            row[k] = k;
        }
        if (shuffled) {
            std::shuffle(row, row + c, rng);
        }
    }
    return v;
}

// A list row's window entries as positions and its compressed entries as rows, its valid count, and whether no
// sentinel comes before a valid entry.
struct Decoded {
    std::vector<std::int64_t> positions, rows;
    int valid = 0;
    bool compact = true;
};

Decoded decode(std::span<const std::uint32_t> row, const LayerTable& table, int layer, std::int64_t p) {
    const std::int64_t S = table.ring_slots();
    const auto& info = table[layer];
    const auto& group = table.groups()[info.kv_group];
    Decoded d;
    bool tail = false;
    for (const std::uint32_t e : row) {
        if (e == kSentinel) {
            tail = true;
            continue;
        }
        d.compact = d.compact && !tail;
        ++d.valid;
        const auto entry = static_cast<std::int64_t>(e);
        if (group.compressed_base < 0 || entry < group.compressed_base) {
            const std::int64_t slot = entry - info.ring_base;
            REQUIRE(slot >= 0);
            REQUIRE(slot < S);
            d.positions.push_back(p - ((p - slot) % S + S) % S);  // the newest position the slot holds
        } else {
            d.rows.push_back(entry - group.compressed_base);
        }
    }
    return d;
}

std::vector<std::int64_t> iota(std::int64_t first, std::int64_t last) {  // first .. last
    std::vector<std::int64_t> v;
    for (std::int64_t q = first; q <= last; ++q) {
        v.push_back(q);
    }
    return v;
}

std::vector<std::int64_t> sorted(std::vector<std::int64_t> v) {
    std::sort(v.begin(), v.end());
    return v;
}

}  // namespace

TEST_CASE("index lists: the perms give each row's window positions and visible compressed rows, compacted") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    for (const ListCase& lc : list_cases()) {
        const int R = lc.rows <= 32 ? 32 : 2'048;
        const HostStepTables t = compute_step_tables(table, lc.start_pos, lc.rows, R);
        for (const int layer : {1, 3, 21}) {  // ratio 0, 2, 1; ring bases S, S, S
            const int ratio = table[layer].compress_ratio;
            for (const bool shuffled : {false, true}) {
                CAPTURE(lc.start_pos);
                CAPTURE(lc.rows);
                CAPTURE(layer);
                CAPTURE(shuffled);
                const std::vector<std::uint32_t> compressed =
                    ratio == 0 ? std::vector<std::uint32_t>{} : synthetic_compressed(t, ratio, shuffled);
                const std::vector<std::uint32_t> list = host_index_list(t, table, layer, compressed);
                REQUIRE(list.size() == static_cast<std::size_t>(R) * kList);
                for (int i = 0; i < R; ++i) {
                    const auto row = std::span(list).subspan(static_cast<std::size_t>(i) * kList, kList);
                    if (i >= lc.rows) {  // one real row, then sentinels
                        CHECK(row[0] == static_cast<std::uint32_t>(table[layer].ring_base));
                        CHECK(std::all_of(row.begin() + 1, row.end(), [](std::uint32_t e) { return e == kSentinel; }));
                        continue;
                    }
                    const std::int64_t p = lc.start_pos + i;
                    const Decoded d = decode(row, table, layer, p);
                    CHECK(d.compact);
                    CHECK(d.positions == iota(std::max<std::int64_t>(0, p - 127), p));
                    const std::int64_t c = ratio == 0 ? 0 : std::min<std::int64_t>(512, (p + 1) / ratio);
                    CHECK(sorted(d.rows) == iota(0, c - 1));
                }
            }
        }
    }
}

TEST_CASE("index lists: a compressed layer without its compressed part lists the window only") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    const HostStepTables t = compute_step_tables(table, 1'000, 16, 32);
    const std::vector<std::uint32_t> list = host_index_list(t, table, 2, {});
    for (int i = 0; i < 16; ++i) {
        const Decoded d =
            decode(std::span(list).subspan(static_cast<std::size_t>(i) * kList, kList), table, 2, 1'000 + i);
        CHECK(d.compact);
        CHECK(d.positions == iota(1'000 + i - 127, 1'000 + i));
        CHECK(d.rows.empty());
    }
}

TEST_CASE("topk_point_map: to_golden(from_golden(rows)) returns the window positions and the forced rows") {
    const LayerTable table = LayerTable::build(model_args(), 131'072, 2'048);
    std::mt19937 rng(11);
    for (const ListCase& lc : list_cases()) {
        const int R = lc.rows <= 32 ? 32 : 2'048;
        const HostStepTables t = compute_step_tables(table, lc.start_pos, lc.rows, R);
        for (const int layer : {1, 3, 21}) {
            CAPTURE(lc.start_pos);
            CAPTURE(lc.rows);
            CAPTURE(layer);
            const int ratio = table[layer].compress_ratio;
            const PointMap map = topk_point_map(table, layer, [&] { return lc.start_pos; });
            REQUIRE(map.golden_width == kList);
            // The device's own list, window only, as the stage builds it before COMPRESS.
            const std::vector<std::uint32_t> own = host_index_list(t, table, layer, {});
            for (int i = 0; i < lc.rows; ++i) {
                const std::int64_t p = lc.start_pos + i;
                const std::vector<std::int64_t> window = iota(std::max<std::int64_t>(0, p - 127), p);
                // The golden form: the window positions, then forced rows in golden order (none at ratio 0).
                std::vector<std::int32_t> golden(kList, -1);
                std::copy(window.begin(), window.end(), golden.begin());
                std::vector<std::int32_t> forced;
                if (ratio > 0) {
                    const auto c = std::min<std::int64_t>(512, (p + 1) / ratio);
                    for (std::int64_t k = 0; k < c; ++k) {
                        forced.push_back(static_cast<std::int32_t>(k));
                    }
                    std::shuffle(forced.begin(), forced.end(), rng);
                    std::copy(forced.begin(), forced.end(), golden.begin() + 128);
                }
                std::vector<std::int32_t> device(kList);
                std::transform(
                    own.begin() + static_cast<std::ptrdiff_t>(i) * kList,
                    own.begin() + static_cast<std::ptrdiff_t>(i + 1) * kList,
                    device.begin(),
                    [](std::uint32_t e) { return std::bit_cast<std::int32_t>(e); });
                map.from_golden(golden, device);
                std::vector<std::int32_t> back(kList);
                map.to_golden(device, back);
                CHECK(back == golden);
            }
        }
    }
}
