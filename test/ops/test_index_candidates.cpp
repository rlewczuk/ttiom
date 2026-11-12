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
    Ids visible, pin;
    Bits bits;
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
        std::uint16_t best = flushed(s.bits[(static_cast<std::size_t>(r) * s.T) + (8 * j)]);
        for (std::uint32_t i = 1; i < 8; ++i) {
            const std::uint16_t x = flushed(s.bits[(static_cast<std::size_t>(r) * s.T) + (8 * j) + i]);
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

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): both programs are built and their kernels JIT-compiled.
// Excluded from dense_op_index_candidates_device; a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    const ttnn::Tensor scores = ttnn::create_device_tensor(spec(DataType::BFLOAT16, {1, 1, 32, kSmall}), &device());
    const ttnn::Tensor one = ttnn::create_device_tensor(spec(DataType::UINT32, {1, 1}), &device());
    const ttnn::Tensor pin = ttnn::create_device_tensor(spec(DataType::UINT32, {32}), &device());
    const ttnn::Tensor table = ttnn::create_device_tensor(spec(DataType::UINT32, {1, 1, 32, kTopBlocks}), &device());
    (void)ttiom::ops::candidate_block_maxima(scores, one, pin, 0);
    ttiom::ops::mask_candidate_blocks(scores, one, table, 0);
}
