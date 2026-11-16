// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::candidate_block_maxima and mask_candidate_blocks on the device: the block maxima bitwise against a host
// port, the top-2,048 on them and the masked scores bitwise against the composite chain they replace
// (candidates_reference), on scores as indexer_score_dsa writes them: finite below each row's visible count, -inf from
// it to P = ceil32(valid_len), poison (+inf, NaN) past P, which neither op may read.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "candidates_reference.hpp"
#include "device_fixture.hpp"
#include "ttiom/ops/index_candidates.hpp"
#include "ttnn_compat/indexer_ops.hpp"

using ttiom::test::dense::device;
namespace ref = ttiom::test::dense::candidates_reference;

namespace {

using Bits = std::vector<std::uint16_t>;
using Ids = std::vector<std::uint32_t>;
using ttnn::DataType;
using ttnn::Layout;

constexpr std::uint32_t kSentinel = 0xFFFF'FFFF;
constexpr std::uint16_t kNegInf = 0xFF80, kPosInf = 0x7F80, kNan = 0x7FC1;
constexpr std::uint32_t kTopBlocks = 2048;
constexpr std::uint32_t kFull = 131'104;  // layer 20's key capacity
constexpr std::uint32_t kSmall = 8'480;   // nb 1,060 < 2,048: the maxima padded with -inf

std::uint32_t ceil32(std::uint32_t n) { return (n + 31) / 32 * 32; }
std::uint32_t padded_blocks(std::uint32_t T) { return std::max(kTopBlocks, ceil32(T / 8)); }

tt::tt_metal::TensorSpec spec(
    DataType dtype, const std::vector<std::uint32_t>& shape, Layout layout = Layout::ROW_MAJOR) {
    return {
        ttnn::Shape(shape),
        tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{})};
}

ttnn::Tensor host_bf16(const Bits& bits, std::uint32_t B, std::uint32_t T, Layout layout = Layout::ROW_MAJOR) {
    std::vector<bfloat16> v(bits.size());
    std::memcpy(v.data(), bits.data(), bits.size() * 2);
    return ttnn::Tensor::from_vector(std::move(v), spec(DataType::BFLOAT16, {1, 1, B, T}, layout));
}
ttnn::Tensor bf16_tensor(const Bits& bits, std::uint32_t B, std::uint32_t T, Layout layout = Layout::ROW_MAJOR) {
    return host_bf16(bits, B, T, layout).to_device(&device());
}
Bits bits_of(const ttnn::Tensor& t) {
    const auto v = ttnn::to_layout(t, Layout::ROW_MAJOR).to_vector<bfloat16>();
    Bits b(v.size());
    std::memcpy(b.data(), v.data(), v.size() * 2);
    return b;
}
ttnn::Tensor u32_tensor(const Ids& v, const std::vector<std::uint32_t>& shape) {
    return ttnn::Tensor::from_vector(v, spec(DataType::UINT32, shape), &device());
}
void write_u32(const Ids& v, ttnn::Tensor& t) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
}

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::uint32_t below(std::uint64_t n) { return static_cast<std::uint32_t>(next() % n); }
};

// A value as the FPU reads it: -0 and denormals are +0.
std::uint16_t flushed(std::uint16_t x) { return (x & 0x7F80) == 0 ? 0 : x; }
// bf16 bits in the order of their values (no NaN among the compared values).
std::uint32_t order_key(std::uint16_t x) { return (x & 0x8000) != 0 ? (~x & 0xFFFFU) : (x | 0x8000U); }

// One step's scores: B rows of T columns, row r finite below visible[r] (from a pool of 48 values, so blocks and
// columns tie; -0, +0 and denormals among them), -inf from there to P, poison past P.
struct Scores {
    std::uint32_t B, T, valid_len, prefix;
    Ids visible{}, pin{};
    Bits bits{};
};

Scores make_scores(std::uint32_t B, std::uint32_t T, std::uint32_t valid_len, std::uint64_t seed) {
    Scores s{.B = B, .T = T, .valid_len = valid_len, .prefix = std::min(ceil32(valid_len), T)};
    Random rng{seed};
    Bits pool = {0x8000, 0x0000, 0x0001, 0x8001, 0x007F, 0xBF80, 0x3F80, 0x4000, 0xC000};
    while (pool.size() < 48) {
        pool.push_back(static_cast<std::uint16_t>(0x3000 + rng.below(0x2000)) | (rng.below(2) != 0 ? 0x8000 : 0));
    }
    const std::uint32_t v = std::min(valid_len, T);
    s.bits.resize(static_cast<std::size_t>(B) * T);
    for (std::uint32_t r = 0; r < B; ++r) {
        // Row 0 sees every valid column, row 1 none (an all -inf row, a kSentinel pin); rows 2 and 3 end at the
        // first chunk edge (pins 255 and 256); the rest end at random counts.
        std::uint32_t vis = r == 0   ? v
                            : r == 1 ? 0
                            : r == 2 ? std::min(v, 2048U)
                            : r == 3 ? std::min(v, 2049U)
                                     : v - rng.below(v / 2 + 1);
        s.visible.push_back(vis);
        s.pin.push_back(vis == 0 ? kSentinel : (vis - 1) / 8);
        for (std::uint32_t t = 0; t < T; ++t) {
            std::uint16_t& b = s.bits[(static_cast<std::size_t>(r) * T) + t];
            b = t < vis ? pool[rng.below(pool.size())] : t < s.prefix ? kNegInf : (t % 2 == 0 ? kPosInf : kNan);
        }
    }
    return s;
}

// The scores the composite chain gets: -inf at every column from the row's visible count on (its ge/where).
Bits reference_bits(const Scores& s) {
    Bits b = s.bits;
    for (std::uint32_t r = 0; r < s.B; ++r) {
        std::fill(
            b.begin() + (static_cast<std::ptrdiff_t>(r) * s.T) + s.visible[r], b.begin() + ((r + 1LL) * s.T), kNegInf);
    }
    return b;
}

// The host port of a row of the op's maxima.
Bits host_maxima(const Scores& s, std::uint32_t r) {
    Bits m(padded_blocks(s.T), kNegInf);
    for (std::uint32_t j = 0; j < s.prefix / 8; ++j) {
        std::uint16_t best = flushed(s.bits[(static_cast<std::size_t>(r) * s.T) + (std::size_t{8} * j)]);
        for (std::uint32_t i = 1; i < 8; ++i) {
            const std::uint16_t x = flushed(s.bits[(static_cast<std::size_t>(r) * s.T) + (std::size_t{8} * j) + i]);
            best = order_key(x) > order_key(best) ? x : best;
        }
        m[j] = best;
    }
    if (s.pin[r] < m.size()) {
        m[s.pin[r]] = kPosInf;
    }
    return m;
}

struct Device {
    ttnn::Tensor scores, valid_len, pin;
};
Device upload(const Scores& s) {
    return {
        .scores = bf16_tensor(s.bits, s.B, s.T),
        .valid_len = u32_tensor({s.valid_len}, {1, 1}),
        .pin = u32_tensor(s.pin, {s.B})};
}

Ids top_blocks(const ttnn::Tensor& maxima) {
    return ttnn::experimental::topk_large_indices(maxima, kTopBlocks).to_vector<std::uint32_t>();
}

// The composite chain's candidate blocks of the step.
Ids reference_blocks(const Scores& s, const ref::Consts& c, ttnn::Tensor* blocks = nullptr) {
    const ttnn::Tensor scores = bf16_tensor(reference_bits(s), s.B, s.T, Layout::TILE);
    ttnn::Tensor b = ref::candidate_blocks(c, scores, ref::table_column(u32_tensor(s.pin, {s.B})));
    if (blocks != nullptr) {
        *blocks = b;
    }
    return b.to_vector<std::uint32_t>();
}

// Checks one step of candidate_block_maxima: the maxima bitwise, their top-2,048 in order.
void check_maxima(const Scores& s, const ref::Consts& c) {
    CAPTURE(s.B);
    CAPTURE(s.T);
    CAPTURE(s.valid_len);
    const Device d = upload(s);
    const ttnn::Tensor maxima = ttiom::ops::candidate_block_maxima(d.scores, d.valid_len, d.pin, 0);
    CHECK(maxima.logical_shape() == ttnn::Shape({1, 1, s.B, padded_blocks(s.T)}));
    const Bits got = bits_of(maxima);
    std::uint32_t unequal = 0;
    for (std::uint32_t r = 0; r < s.B; ++r) {
        const Bits want = host_maxima(s, r);
        const auto row = got.begin() + (static_cast<std::ptrdiff_t>(r) * padded_blocks(s.T));
        const auto miss = std::mismatch(want.begin(), want.end(), row);
        if (miss.first != want.end() && unequal < 4) {
            MESSAGE("row ", r, " block ", miss.first - want.begin(), " got ", *miss.second, " want ", *miss.first);
        }
        unequal += miss.first == want.end() ? 0 : 1;
    }
    CHECK_MESSAGE(unequal == 0, unequal, " rows of maxima differ from the host port");
    const Ids got_ids = top_blocks(maxima), want_ids = reference_blocks(s, c);
    int shown = 0;
    for (std::size_t i = 0; i < got_ids.size() && shown < 6; ++i) {
        if (got_ids[i] != want_ids[i]) {
            const std::size_t r = i / kTopBlocks;
            const auto val = [&](std::uint32_t id) {
                return id == kSentinel ? -1 : static_cast<int>(got[(r * padded_blocks(s.T)) + id]);
            };
            MESSAGE(
                "row ",
                r,
                " rank ",
                i % kTopBlocks,
                " got ",
                got_ids[i],
                " (",
                val(got_ids[i]),
                ") want ",
                want_ids[i],
                " (",
                val(want_ids[i]),
                ") vis ",
                s.visible[r]);
            ++shown;
        }
    }
    CHECK(got_ids == want_ids);
}

// The rows [first, first + B) of a [R, 2048] candidates table.
Ids rows(const Ids& table, std::uint32_t first, std::uint32_t B) {
    return {
        table.begin() + (static_cast<std::ptrdiff_t>(first) * kTopBlocks),
        table.begin() + (static_cast<std::ptrdiff_t>(first + B) * kTopBlocks)};
}

// Checks one mask_candidate_blocks call against the composite mask on the same candidates: columns < P bitwise,
// the rest unchanged.
void check_mask(const Scores& s, const ref::Consts& c, const Ids& table, std::uint32_t row_offset) {
    CAPTURE(s.B);
    CAPTURE(s.T);
    CAPTURE(s.valid_len);
    CAPTURE(row_offset);
    const Device d = upload(s);
    const auto R = static_cast<std::uint32_t>(table.size() / kTopBlocks);
    ttiom::ops::mask_candidate_blocks(d.scores, d.valid_len, u32_tensor(table, {1, 1, R, kTopBlocks}), row_offset);
    const Bits got = bits_of(d.scores);
    const Bits want = bits_of(ref::mask_candidates(
        c,
        bf16_tensor(reference_bits(s), s.B, s.T, Layout::TILE),
        u32_tensor(rows(table, row_offset, s.B), {1, 1, s.B, kTopBlocks})));
    std::uint32_t unequal = 0, changed = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const bool in_prefix = i % s.T < s.prefix;
        if (in_prefix && got[i] != want[i] && unequal < 8) {
            MESSAGE("col ", i % s.T, " row ", i / s.T, ": in ", s.bits[i], " got ", got[i], " want ", want[i]);
        }
        unequal += in_prefix && got[i] != want[i] ? 1 : 0;
        changed += !in_prefix && got[i] != s.bits[i] ? 1 : 0;
    }
    CHECK_MESSAGE(unequal == 0, unequal, " masked values differ from the composite mask");
    CHECK_MESSAGE(changed == 0, changed, " values past P changed");
}

// Candidates by hand: per row duplicates, ids >= T / 8, kSentinel, and random blocks below and past P / 8.
Ids hand_candidates(std::uint32_t R, std::uint32_t T, std::uint64_t seed) {
    Random rng{seed};
    Ids t(static_cast<std::size_t>(R) * kTopBlocks);
    for (std::size_t i = 0; i < t.size(); ++i) {
        const std::uint32_t k = rng.below(8);
        t[i] = k == 0 ? kSentinel : k == 1 ? T / 8 + rng.below(1000) : k == 2 ? 3 : rng.below(T / 8);
    }
    return t;
}

// ---- the range forms: each row against the valid_len form on its region alone

// One table row: the region's start and the length in columns, the pin and the candidates in absolute blocks.
struct RangeRow {
    std::uint32_t start, length, pin;
    Ids ids;
};

// A range call's inputs: the table rows (R of them; scores row r uses row_offset + r) and B rows of T columns, row r
// finite (the pool of make_scores) in [s, s + min(length, Wq)), -inf from there to s + P, poison everywhere else.
struct RangeCase {
    std::uint32_t B, T, W, row_offset;
    std::vector<RangeRow> rows;
    Bits bits;

    const RangeRow& row(std::uint32_t r) const { return rows[row_offset + r]; }
    std::uint32_t clipped(const RangeRow& q) const { return q.start < T ? std::min(W, T - q.start) : 0; }
    std::uint32_t prefix(const RangeRow& q) const { return q.length >= clipped(q) ? clipped(q) : ceil32(q.length); }
};

// R table rows over the regions of W columns at T = 8W + 32: rows over regions 0-7, not in region order, and one
// row at start 8W, whose region clips to 32 columns. Lengths 0, 1, 31, 32, 33, W - 1, W and random ones; pins at the
// region's first and last block, in another region, kSentinel and at the last valid block; candidates of the region,
// kSentinel and other regions' blocks.
std::vector<RangeRow> range_rows(std::uint32_t W, std::uint32_t R, std::uint64_t seed) {
    Random rng{seed};
    const std::uint32_t T = (8 * W) + 32;
    const std::uint32_t lengths[] = {0, 1, 31, 32, 33, W - 1, W};
    std::vector<RangeRow> rows;
    for (std::uint32_t q = 0; q < R; ++q) {
        const std::uint32_t region = q % 32 == 31 ? 8 : ((q * 3) + 1 + rng.below(2)) % 8;
        const std::uint32_t s = region * W;
        const std::uint32_t wq = std::min(W, T - s);
        const std::uint32_t l = q % 3 == 2 ? rng.below(W + 1) : lengths[(q / 3 + q) % 7];
        const std::uint32_t first = s / 8, last = first + (wq / 8) - 1;
        const std::uint32_t valid = std::min(l, wq);
        const std::uint32_t pins[] = {
            first, last, ((region + 1) % 8) * W / 8 + 3, kSentinel, valid == 0 ? kSentinel : first + (valid - 1) / 8};
        RangeRow row{.start = s, .length = l, .pin = pins[q % 5], .ids = Ids(kTopBlocks)};
        for (std::uint32_t& id : row.ids) {
            const std::uint32_t k = rng.below(8);
            id = k == 0 ? kSentinel : k == 1 ? rng.below(T / 8) : k == 2 ? first : first + rng.below(wq / 8);
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

RangeCase make_range_case(
    std::uint32_t W, std::uint32_t B, std::uint32_t row_offset, std::vector<RangeRow> rows, std::uint64_t seed) {
    RangeCase c{.B = B, .T = (8 * W) + 32, .W = W, .row_offset = row_offset, .rows = std::move(rows), .bits = {}};
    Random rng{seed};
    Bits pool = {0x8000, 0x0000, 0x0001, 0x8001, 0x007F, 0xBF80, 0x3F80, 0x4000, 0xC000};
    while (pool.size() < 48) {
        pool.push_back(static_cast<std::uint16_t>(0x3000 + rng.below(0x2000)) | (rng.below(2) != 0 ? 0x8000 : 0));
    }
    c.bits.resize(static_cast<std::size_t>(B) * c.T);
    for (std::uint32_t r = 0; r < B; ++r) {
        const RangeRow& q = c.row(r);
        const std::uint32_t vis = q.start + std::min(q.length, c.clipped(q)), end = q.start + c.prefix(q);
        for (std::uint32_t t = 0; t < c.T; ++t) {
            std::uint16_t& b = c.bits[(static_cast<std::size_t>(r) * c.T) + t];
            b = t >= q.start && t < vis   ? pool[rng.below(pool.size())]
                : t >= q.start && t < end ? kNegInf
                                          : (t % 2 == 0 ? kPosInf : kNan);
        }
    }
    return c;
}

struct RangeTensors {
    ttnn::Tensor scores, table, pin, candidates;
};
Ids table_of(const RangeCase& c) {
    Ids t;
    for (const RangeRow& q : c.rows) {
        t.push_back(q.start);
        t.push_back(q.length);
    }
    return t;
}
Ids pins_of(const RangeCase& c) {
    Ids p;
    for (const RangeRow& q : c.rows) {
        p.push_back(q.pin);
    }
    return p;
}
Ids candidates_of(const RangeCase& c) {
    Ids ids;
    for (const RangeRow& q : c.rows) {
        ids.insert(ids.end(), q.ids.begin(), q.ids.end());
    }
    return ids;
}
RangeTensors upload(const RangeCase& c) {
    const auto R = static_cast<std::uint32_t>(c.rows.size());
    return {
        .scores = bf16_tensor(c.bits, c.B, c.T),
        .table = u32_tensor(table_of(c), {R, 2}),
        .pin = u32_tensor(pins_of(c), {R}),
        .candidates = u32_tensor(candidates_of(c), {1, 1, R, kTopBlocks})};
}

// Row r's region columns [s, s + Wq) as a one-row scores tensor.
ttnn::Tensor region_scores(const RangeCase& c, std::uint32_t r) {
    const RangeRow& q = c.row(r);
    const auto at = c.bits.begin() + (static_cast<std::ptrdiff_t>(r) * c.T) + q.start;
    return bf16_tensor(Bits(at, at + c.clipped(q)), 1, c.clipped(q));
}

// The valid_len form's maxima of row r's region alone: its first Wq / 8 blocks.
Bits alone_maxima(const RangeCase& c, std::uint32_t r) {
    const RangeRow& q = c.row(r);
    const Bits m = bits_of(ttiom::ops::candidate_block_maxima(
        region_scores(c, r), u32_tensor({q.length}, {1, 1}), u32_tensor({q.pin - (q.start / 8)}, {1}), 0));
    return {m.begin(), m.begin() + (c.clipped(q) / 8)};
}

// The valid_len form's mask of row r's region alone, ids outside the region as kSentinel, put back into the row.
Bits alone_masked_row(const RangeCase& c, std::uint32_t r) {
    const RangeRow& q = c.row(r);
    const std::uint32_t first = q.start / 8, wq = c.clipped(q);
    Ids ids = q.ids;
    for (std::uint32_t& id : ids) {
        id = id >= first && id - first < wq / 8 ? id - first : kSentinel;
    }
    const ttnn::Tensor scores = region_scores(c, r);
    ttiom::ops::mask_candidate_blocks(
        scores, u32_tensor({q.length}, {1, 1}), u32_tensor(ids, {1, 1, 1, kTopBlocks}), 0);
    const Bits alone = bits_of(scores);
    Bits row(c.bits.begin() + (static_cast<std::ptrdiff_t>(r) * c.T), c.bits.begin() + ((r + 1LL) * c.T));
    std::copy(alone.begin(), alone.end(), row.begin() + q.start);
    return row;
}

// The range maxima's region blocks of every row against alone_maxima.
void check_range_maxima(const RangeCase& c, const ttnn::Tensor& maxima) {
    CHECK(maxima.logical_shape() == ttnn::Shape({1, 1, c.B, padded_blocks(c.T)}));
    const Bits got = bits_of(maxima);
    std::uint32_t unequal = 0;
    for (std::uint32_t r = 0; r < c.B; ++r) {
        const RangeRow& q = c.row(r);
        const Bits want = alone_maxima(c, r);
        const auto at = got.begin() + (static_cast<std::ptrdiff_t>(r) * padded_blocks(c.T)) + (q.start / 8);
        const auto miss = std::mismatch(want.begin(), want.end(), at);
        if (miss.first != want.end() && unequal < 4) {
            MESSAGE(
                "row ",
                r,
                " start ",
                q.start,
                " length ",
                q.length,
                " pin ",
                q.pin,
                " block ",
                miss.first - want.begin(),
                " got ",
                *miss.second,
                " want ",
                *miss.first);
        }
        unequal += miss.first == want.end() ? 0 : 1;
    }
    CHECK_MESSAGE(unequal == 0, unequal, " rows of maxima differ from their region alone");
}

// The range mask's rows, whole, against alone_masked_row.
void check_range_mask(const RangeCase& c, const ttnn::Tensor& masked) {
    const Bits got = bits_of(masked);
    std::uint32_t unequal = 0;
    for (std::uint32_t r = 0; r < c.B; ++r) {
        const Bits want = alone_masked_row(c, r);
        const auto at = got.begin() + (static_cast<std::ptrdiff_t>(r) * c.T);
        const auto miss = std::mismatch(want.begin(), want.end(), at);
        if (miss.first != want.end() && unequal < 4) {
            MESSAGE(
                "row ",
                r,
                " start ",
                c.row(r).start,
                " length ",
                c.row(r).length,
                " col ",
                miss.first - want.begin(),
                " got ",
                *miss.second,
                " want ",
                *miss.first);
        }
        unequal += miss.first == want.end() ? 0 : 1;
    }
    CHECK_MESSAGE(unequal == 0, unequal, " masked rows differ from their region alone");
}

}  // namespace

TEST_CASE("maxima: maxima and top-2,048 at valid_len 0, 1 and tile edges to T") {
    const auto t0 = std::chrono::steady_clock::now();
    const ref::Consts c = ref::consts(device(), 32, kFull);
    for (const std::uint32_t v : {0U, 1U, 31U, 32U, 33U, 2049U, 8'447U, kFull - 32, kFull}) {
        check_maxima(make_scores(32, kFull, v, v + 1), c);
    }
    MESSAGE(
        "maxima at T 131,104: ", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), " s");
}

TEST_CASE("maxima: 256 rows of a small T, padded to 2,048 blocks") {
    const ref::Consts c = ref::consts(device(), 256, kSmall);
    for (const std::uint32_t v : {33U, 4'100U, kSmall}) {
        check_maxima(make_scores(256, kSmall, v, v + 7), c);
    }
}

// The first call at row_offset 0 builds the program; the call at 32 on the same specs reuses it, so only the cached
// program's runtime arguments carry the offset (the prefill path: 256-row blocks of a 2,048-row step).
TEST_CASE("maxima: row_offset selects the pins, on the cached program too") {
    const ref::Consts c = ref::consts(device(), 32, kSmall);
    const Scores at0 = make_scores(32, kSmall, 5'000, 12), at32 = make_scores(32, kSmall, 5'000, 11);
    Ids pins = at0.pin;
    pins.insert(pins.end(), at32.pin.begin(), at32.pin.end());
    const ttnn::Tensor pin = u32_tensor(pins, {64});
    const Device d0 = upload(at0);
    CHECK(top_blocks(ttiom::ops::candidate_block_maxima(d0.scores, d0.valid_len, pin, 0)) == reference_blocks(at0, c));
    const std::size_t entries = device().get_program_cache().num_entries();
    const Device d32 = upload(at32);
    CHECK(
        top_blocks(ttiom::ops::candidate_block_maxima(d32.scores, d32.valid_len, pin, 32)) ==
        reference_blocks(at32, c));
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("mask: the composite mask's values on its own candidates and on hand-made ones") {
    for (const auto& [B, T] : {std::pair{32U, kFull}, std::pair{256U, kSmall}}) {
        const ref::Consts c = ref::consts(device(), B, T);
        for (const std::uint32_t v : {1U, 33U, 2049U, T - 32, T}) {
            const Scores s = make_scores(B, T, v, v + 3);
            ttnn::Tensor blocks;
            reference_blocks(s, c, &blocks);
            check_mask(s, c, blocks.to_vector<std::uint32_t>(), 0);
            check_mask(s, c, hand_candidates(B, T, v), 0);
        }
    }
}

// As for the maxima: the call at row_offset 32 runs the program the call at 0 built.
TEST_CASE("mask: row_offset selects the candidates rows, on the cached program too; valid_len 0 masks nothing") {
    const ref::Consts c = ref::consts(device(), 32, kSmall);
    const Ids table = hand_candidates(64, kSmall, 9);
    check_mask(make_scores(32, kSmall, 6'000, 4), c, table, 0);
    const std::size_t entries = device().get_program_cache().num_entries();
    check_mask(make_scores(32, kSmall, 6'000, 5), c, table, 32);
    CHECK(device().get_program_cache().num_entries() == entries);
    const Scores s = make_scores(32, kSmall, 0, 6);
    const Device d = upload(s);
    ttiom::ops::mask_candidate_blocks(
        d.scores, d.valid_len, u32_tensor(hand_candidates(32, kSmall, 2), {1, 1, 32, kTopBlocks}), 0);
    CHECK(bits_of(d.scores) == s.bits);
}

TEST_CASE("replay: one trace follows new valid_len, pins and candidates; the program cache does not grow") {
    constexpr std::uint32_t B = 32, T = kFull;
    const ref::Consts c = ref::consts(device(), B, T);
    const Scores first = make_scores(B, T, 40, 1);
    Device d = upload(first);
    const Ids first_ids = hand_candidates(B, T, 1);
    ttnn::Tensor table = u32_tensor(first_ids, {1, 1, B, kTopBlocks});
    ttnn::Tensor masked = bf16_tensor(first.bits, B, T);
    ttnn::Tensor maxima = ttiom::ops::candidate_block_maxima(d.scores, d.valid_len, d.pin, 0);
    ttiom::ops::mask_candidate_blocks(masked, d.valid_len, table, 0);
    // One step's outputs against the composite chain: the top-k and the reference also put their programs in the
    // cache here, so the count below is the two ops' alone, whichever cases ran before.
    const auto check_step = [&](const Scores& s, const Ids& ids) {
        CHECK(top_blocks(maxima) == reference_blocks(s, c));
        const Bits got = bits_of(masked);
        const Bits want = bits_of(ref::mask_candidates(
            c, bf16_tensor(reference_bits(s), B, T, Layout::TILE), u32_tensor(ids, {1, 1, B, kTopBlocks})));
        std::uint32_t unequal = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            unequal += i % T < s.prefix && got[i] != want[i] ? 1 : 0;
        }
        CHECK(unequal == 0);
    };
    check_step(first, first_ids);
    const std::size_t entries = device().get_program_cache().num_entries();

    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    maxima = ttiom::ops::candidate_block_maxima(d.scores, d.valid_len, d.pin, 0);
    ttiom::ops::mask_candidate_blocks(masked, d.valid_len, table, 0);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (const std::uint32_t v : {2049U, 9'000U, 1U}) {
        CAPTURE(v);
        const Scores s = make_scores(B, T, v, v);
        const Ids ids = hand_candidates(B, T, v);
        ttnn::copy_to_device(host_bf16(s.bits, B, T), d.scores, ttnn::QueueId(0));
        ttnn::copy_to_device(host_bf16(s.bits, B, T), masked, ttnn::QueueId(0));
        write_u32({v}, d.valid_len);
        write_u32(s.pin, d.pin);
        write_u32(ids, table);
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
        check_step(s, ids);
    }
    ttnn::operations::trace::release_trace(mesh, trace);
    for (const std::uint32_t v : {7U, 70'000U}) {
        const Scores s = make_scores(B, T, v, v);
        const Device e = upload(s);
        (void)ttiom::ops::candidate_block_maxima(e.scores, e.valid_len, e.pin, 0);
        ttiom::ops::mask_candidate_blocks(e.scores, e.valid_len, table, 0);
    }
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("ranges: maxima and mask of 32 rows over 8 regions equal each region alone") {
    for (const std::uint32_t W : {4'096U, 4'160U, 17'408U}) {
        CAPTURE(W);
        const RangeCase c = make_range_case(W, 32, 0, range_rows(W, 32, W), W + 1);
        const RangeTensors d = upload(c);
        check_range_maxima(c, ttiom::ops::candidate_block_maxima(d.scores, {d.table, W}, d.pin, 0));
        ttiom::ops::mask_candidate_blocks(d.scores, {d.table, W}, d.candidates, 0);
        check_range_mask(c, d.scores);
    }
}

// B = 1 at row_offset 0, then B = 32 at row_offset 0 and 32 of a 64-row table: the call at 32 runs the program the
// call at 0 built.
TEST_CASE("ranges: row_offset selects the table, pin and candidates rows, on the cached program too") {
    constexpr std::uint32_t W = 4'160;
    const std::vector<RangeRow> rows = range_rows(W, 64, 64);
    const auto run = [&](std::uint32_t B, std::uint32_t row_offset) {
        CAPTURE(B);
        CAPTURE(row_offset);
        const RangeCase c = make_range_case(W, B, row_offset, rows, B + row_offset);
        const RangeTensors d = upload(c);
        check_range_maxima(c, ttiom::ops::candidate_block_maxima(d.scores, {d.table, W}, d.pin, row_offset));
        ttiom::ops::mask_candidate_blocks(d.scores, {d.table, W}, d.candidates, row_offset);
        check_range_mask(c, d.scores);
    };
    run(1, 0);
    run(32, 0);
    const std::size_t entries = device().get_program_cache().num_entries();
    run(32, 32);
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("ranges: one trace follows new scores, table, pins and candidates; the program cache does not grow") {
    constexpr std::uint32_t W = 4'160, B = 32;
    RangeCase c = make_range_case(W, B, 0, range_rows(W, B, 1), 1);
    RangeTensors d = upload(c);
    ttnn::Tensor masked = bf16_tensor(c.bits, B, c.T);
    ttnn::Tensor maxima = ttiom::ops::candidate_block_maxima(d.scores, {d.table, W}, d.pin, 0);
    ttiom::ops::mask_candidate_blocks(masked, {d.table, W}, d.candidates, 0);
    // The eager calls above and the references' valid_len calls below put their programs in the cache first.
    check_range_maxima(c, maxima);
    check_range_mask(c, masked);
    const std::size_t entries = device().get_program_cache().num_entries();

    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    maxima = ttiom::ops::candidate_block_maxima(d.scores, {d.table, W}, d.pin, 0);
    ttiom::ops::mask_candidate_blocks(masked, {d.table, W}, d.candidates, 0);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (const std::uint64_t seed : {2U, 3U, 4U}) {
        CAPTURE(seed);
        c = make_range_case(W, B, 0, range_rows(W, B, seed), seed);
        ttnn::copy_to_device(host_bf16(c.bits, B, c.T), d.scores, ttnn::QueueId(0));
        ttnn::copy_to_device(host_bf16(c.bits, B, c.T), masked, ttnn::QueueId(0));
        write_u32(table_of(c), d.table);
        write_u32(pins_of(c), d.pin);
        write_u32(candidates_of(c), d.candidates);
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
        // The replay against the eager calls on copies, region blocks and whole rows.
        const RangeTensors e = upload(c);
        const Bits want_max = bits_of(ttiom::ops::candidate_block_maxima(e.scores, {e.table, W}, e.pin, 0));
        const Bits got_max = bits_of(maxima);
        std::uint32_t unequal = 0;
        for (std::uint32_t r = 0; r < B; ++r) {
            const std::size_t at = (static_cast<std::size_t>(r) * padded_blocks(c.T)) + (c.row(r).start / 8);
            for (std::size_t j = at; j < at + (c.clipped(c.row(r)) / 8); ++j) {
                unequal += got_max[j] != want_max[j] ? 1 : 0;
            }
        }
        CHECK(unequal == 0);
        ttiom::ops::mask_candidate_blocks(e.scores, {e.table, W}, e.candidates, 0);
        CHECK(bits_of(masked) == bits_of(e.scores));
        check_range_maxima(c, maxima);
    }
    ttnn::operations::trace::release_trace(mesh, trace);
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("ranges: a wrong table or region is rejected") {
    constexpr std::uint32_t W = 4'096, B = 32;
    const RangeCase c = make_range_case(W, B, 0, range_rows(W, 2 * B, 5), 5);  // 64 pins and candidates rows
    const RangeTensors d = upload(c);
    const Ids table = table_of(c);
    const auto both = [&](const ttnn::Tensor& table, std::uint32_t region, std::uint32_t row_offset) {
        CHECK_THROWS_AS(
            (void)ttiom::ops::candidate_block_maxima(d.scores, {table, region}, d.pin, row_offset), std::exception);
        CHECK_THROWS_AS(
            ttiom::ops::mask_candidate_blocks(d.scores, {table, region}, d.candidates, row_offset), std::exception);
    };
    const ttnn::Tensor bf16_table = ttnn::Tensor::from_vector(
        std::vector<bfloat16>(std::size_t{4} * B), spec(DataType::BFLOAT16, {2 * B, 2}), &device());
    const ttnn::Tensor tile_table =
        ttnn::Tensor::from_vector(table, spec(DataType::UINT32, {2 * B, 2}, Layout::TILE), &device());
    both(bf16_table, W, 0);
    both(tile_table, W, 0);
    both(u32_tensor({table.begin(), table.begin() + (std::ptrdiff_t{2} * B)}, {B, 2}), W, 1);  // rows 1 .. 33 of 32
    both(d.table, 0, 0);
    both(d.table, 48, 0);
    both(d.table, c.T + 32, 0);
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): both programs are built and their kernels JIT-compiled.
// Excluded from dense_op_index_candidates_device; a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    const ttnn::Tensor scores = ttnn::create_device_tensor(spec(DataType::BFLOAT16, {1, 1, 32, kSmall}), &device());
    const ttnn::Tensor one = ttnn::create_device_tensor(spec(DataType::UINT32, {1, 1}), &device());
    const ttnn::Tensor pin = ttnn::create_device_tensor(spec(DataType::UINT32, {32}), &device());
    const ttnn::Tensor table = ttnn::create_device_tensor(spec(DataType::UINT32, {1, 1, 32, kTopBlocks}), &device());
    (void)ttiom::ops::candidate_block_maxima(scores, one, pin, 0);
    ttiom::ops::mask_candidate_blocks(scores, one, table, 0);
    const ttnn::Tensor ranges = ttnn::create_device_tensor(spec(DataType::UINT32, {32, 2}), &device());
    (void)ttiom::ops::candidate_block_maxima(scores, {ranges, 4'160}, pin, 0);
    ttiom::ops::mask_candidate_blocks(scores, {ranges, 4'160}, table, 0);
}
