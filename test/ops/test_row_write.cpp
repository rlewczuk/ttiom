// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::write_rows on the device, against a host scatter over byte copies of src and dst. Every byte of
// dst is compared after each call.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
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
#include <ttnn/types.hpp>

#include "device_fixture.hpp"
#include "ttiom/ops/row_write.hpp"

using ttiom::ops::skip_row;
using ttiom::ops::write_rows;
using ttiom::test::dense::device;

namespace {

using Bytes = std::vector<std::uint8_t>;
using Ids = std::vector<std::uint32_t>;
using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;

// The row kinds of spec § Tests.
struct Kind {
    const char* name;
    DataType dtype;
    std::uint32_t width;
    std::size_t element_size;
};

const Kind kv{"KV Group bf16", DataType::BFLOAT16, 512, 2};
const Kind index_keys{"index keys bf16", DataType::BFLOAT16, 128, 2};
const Kind state{"compressor state fp32", DataType::FLOAT32, 512, 4};
const Kind one_byte{"one-byte KV uint8", DataType::UINT8, 512, 1};
// Over the op's per-row L1 slot, so it is copied in pieces: H's one selected row of fp32 logits.
const Kind logits{"logits fp32", DataType::FLOAT32, 129'280, 4};

constexpr std::uint32_t kv_group_20_39 = 133'632;  // 20 rings x 128 + 131,072
constexpr std::uint32_t kv_group_2_7 = 66'304;

std::size_t row_bytes(const Kind& k) { return k.width * k.element_size; }

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    DataType dtype,
    const std::vector<std::uint32_t>& shape,
    const MemoryConfig& memory = dram,
    ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
    return TensorSpec(ttnn::Shape(shape), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

TensorSpec rows_spec(const Kind& k, std::uint32_t n, const MemoryConfig& memory = dram) {
    return spec(k.dtype, {1, 1, n, k.width}, memory);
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

// Random bits: every bf16, fp32 or byte pattern, NaN payloads and -0 among them.
Bytes random_bytes(std::size_t n, std::uint64_t seed) {
    Random rng{seed};
    Bytes b(n);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const std::uint64_t w = rng.next();
        std::memcpy(&b[i], &w, 8);
    }
    for (; i < n; ++i) {
        b[i] = static_cast<std::uint8_t>(rng.next());
    }
    return b;
}

// Random src rows, each starting with -0 and NaNs with payloads in the kind's dtype.
Bytes src_bytes(const Kind& k, std::uint32_t num_rows, std::uint64_t seed) {
    Bytes b = random_bytes(num_rows * row_bytes(k), seed);
    const std::uint16_t bf16[] = {0x8000, 0x7FC1, 0xFF81, 0x7F80};
    const std::uint32_t fp32[] = {0x8000'0000, 0x7F80'0001, 0xFFC0'0001, 0x7FFF'FFFF};
    for (std::size_t r = 0; r < num_rows; ++r) {
        std::uint8_t* row = &b[r * row_bytes(k)];
        if (k.dtype == DataType::BFLOAT16) {
            std::memcpy(row, bf16, sizeof bf16);
        } else if (k.dtype == DataType::FLOAT32) {
            std::memcpy(row, fp32, sizeof fp32);
        }
    }
    return b;
}

template <typename E>
ttnn::Tensor typed_tensor(const Bytes& b, const TensorSpec& s, ttnn::MeshDevice* dev) {
    std::vector<E> v(b.size() / sizeof(E));
    std::memcpy(v.data(), b.data(), b.size());
    return ttnn::Tensor::from_vector(std::move(v), s, dev);
}

// A tensor of the given spec over raw bytes, on the device or (dev == nullptr) on the host.
ttnn::Tensor tensor_of(const Bytes& b, const TensorSpec& s, ttnn::MeshDevice* dev = &device()) {
    switch (s.data_type()) {
        case DataType::BFLOAT16: return typed_tensor<bfloat16>(b, s, dev);
        case DataType::FLOAT32: return typed_tensor<float>(b, s, dev);
        case DataType::UINT8: return typed_tensor<std::uint8_t>(b, s, dev);
        default: throw std::invalid_argument("no test tensor of this dtype");
    }
}

template <typename E>
Bytes typed_bytes(const ttnn::Tensor& t) {
    const auto v = t.to_vector<E>();
    Bytes b(v.size() * sizeof(E));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

Bytes bytes_of(const ttnn::Tensor& t) {
    switch (t.dtype()) {
        case DataType::BFLOAT16: return typed_bytes<bfloat16>(t);
        case DataType::FLOAT32: return typed_bytes<float>(t);
        case DataType::UINT8: return typed_bytes<std::uint8_t>(t);
        default: throw std::invalid_argument("no test tensor of this dtype");
    }
}

ttnn::Tensor ids_tensor(const Ids& ids, ttnn::MeshDevice* dev = &device(), const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(
        ids, spec(DataType::UINT32, {static_cast<std::uint32_t>(ids.size())}, memory), dev);
}

// R row ids for a dst of T rows: `fixed` first, then `written` distinct targets < T not among them (0, T - 1
// and adjacent pairs first, then random), then skips (skip_row or a random target >= T), all shuffled.
Ids row_ids(
    std::uint32_t num_rows,
    std::uint32_t num_dst_rows,
    std::uint32_t written,
    std::uint64_t seed,
    const Ids& fixed = {}) {
    REQUIRE(fixed.size() + written <= num_rows);
    REQUIRE(written <= num_dst_rows);
    Random rng{seed};
    Ids ids = fixed;
    std::unordered_set<std::uint32_t> used(fixed.begin(), fixed.end());
    std::uint32_t added = 0;
    const auto add = [&](std::uint32_t t) {
        if (added < written && t < num_dst_rows && used.insert(t).second) {
            ids.push_back(t);
            ++added;
        }
    };
    add(0);
    add(num_dst_rows - 1);
    for (int pair = 0; pair < 3 && num_dst_rows > 1; ++pair) {
        const std::uint32_t a = rng.below(num_dst_rows - 1);
        add(a);
        add(a + 1);
    }
    while (added < written) {
        add(rng.below(num_dst_rows));
    }
    while (ids.size() < num_rows) {
        ids.push_back(ids.size() % 2 == 0 ? skip_row : num_dst_rows + rng.below(skip_row - num_dst_rows));
    }
    for (std::size_t i = ids.size() - 1; i > 0; --i) {
        std::swap(ids[i], ids[rng.below(i + 1)]);
    }
    return ids;
}

// The 64-bit target of an entry, or nothing when it writes nothing.
std::optional<std::uint64_t> target(std::uint32_t id, std::uint32_t offset, std::uint32_t num_dst_rows) {
    const std::uint64_t t = std::uint64_t{id} + offset;
    return id == skip_row || t >= num_dst_rows ? std::nullopt : std::optional{t};
}

// A dst on the device and its host copy, to which every call is applied.
struct Dst {
    const Kind& kind;
    std::uint32_t num_rows;
    Bytes host;
    ttnn::Tensor tensor;

    Dst(const Kind& k, std::uint32_t t, std::uint64_t seed) :
        kind(k), num_rows(t), host(random_bytes(t * row_bytes(k), seed)), tensor(tensor_of(host, rows_spec(k, t))) {}

    // The host scatter of one call.
    void apply(const Bytes& src, const Ids& ids, std::uint32_t offset) {
        const std::size_t rb = row_bytes(kind);
        for (std::size_t r = 0; r < ids.size(); ++r) {
            if (const auto t = target(ids[r], offset, num_rows)) {
                std::memcpy(&host[*t * rb], &src[r * rb], rb);
            }
        }
    }

    // Compares every byte of the device dst with the host copy. On a difference, lists the first rows that
    // differ, labelled by what the last call (ids, offset) did to them.
    void check(const std::string& what, const Ids& ids, std::uint32_t offset) const {
        const Bytes got = bytes_of(tensor);
        REQUIRE(got.size() == host.size());
        if (std::memcmp(got.data(), host.data(), got.size()) == 0) {
            CHECK(true);
            return;
        }
        std::unordered_set<std::uint64_t> written;
        std::unordered_set<std::uint64_t> skipped;  // ids and their 32-bit sums with offset that write nothing
        for (const std::uint32_t id : ids) {
            if (const auto t = target(id, offset, num_rows)) {
                written.insert(*t);
            } else {
                skipped.insert(id);
                skipped.insert(static_cast<std::uint32_t>(id + offset));
            }
        }
        const std::size_t rb = row_bytes(kind);
        std::size_t wrong = 0;
        std::string first;
        for (std::size_t row = 0; row < num_rows; ++row) {
            if (std::memcmp(&got[row * rb], &host[row * rb], rb) != 0) {
                if (++wrong <= 8) {
                    const char* label = written.contains(row)   ? "written"
                                        : skipped.contains(row) ? "skipped"
                                                                : "untouched";
                    first += " " + std::to_string(row) + " (" + label + ")";
                }
            }
        }
        FAIL_CHECK(what, ": ", wrong, " dst rows differ, the first:", first);
    }
};

std::string label(const Kind& k, std::uint32_t num_dst_rows, std::size_t num_rows, std::uint32_t offset) {
    return std::string(k.name) + " T = " + std::to_string(num_dst_rows) + " R = " + std::to_string(num_rows) +
           " row_offset = " + std::to_string(offset);
}

// One call with new src and row tensors, applied to dst and checked.
void call_and_check(
    Dst& d,
    const Bytes& src,
    const Ids& ids,
    std::uint32_t offset,
    const MemoryConfig& src_memory = dram,
    const MemoryConfig& rows_memory = dram) {
    const auto num_rows = static_cast<std::uint32_t>(ids.size());
    write_rows(
        tensor_of(src, rows_spec(d.kind, num_rows, src_memory)),
        ids_tensor(ids, &device(), rows_memory),
        d.tensor,
        offset);
    d.apply(src, ids, offset);
    d.check(label(d.kind, d.num_rows, num_rows, offset), ids, offset);
}

}  // namespace

TEST_CASE("invalid calls throw") {
    const auto bf16 = [](const std::vector<std::uint32_t>& shape,
                         const MemoryConfig& memory = dram,
                         ttnn::Layout layout = ttnn::Layout::ROW_MAJOR) {
        return ttnn::create_device_tensor(spec(DataType::BFLOAT16, shape, memory, layout), &device());
    };
    const ttnn::Tensor src = bf16({1, 1, 32, 512});
    const ttnn::Tensor dst = bf16({1, 1, 64, 512});
    const ttnn::Tensor rows = ids_tensor(Ids(32, skip_row));
    CHECK_NOTHROW(write_rows(src, rows, dst, 0));

    CHECK_THROWS(write_rows(bf16({1, 1, 32, 512}, dram, ttnn::Layout::TILE), rows, dst, 0));
    CHECK_THROWS(write_rows(src, rows, bf16({1, 1, 64, 512}, dram, ttnn::Layout::TILE), 0));
    const ttnn::Tensor fp32 = ttnn::create_device_tensor(spec(DataType::FLOAT32, {1, 1, 32, 512}), &device());
    CHECK_THROWS(write_rows(fp32, rows, dst, 0));
    const ttnn::Tensor int32_rows = ttnn::create_device_tensor(spec(DataType::INT32, {32}), &device());
    CHECK_THROWS(write_rows(src, int32_rows, dst, 0));
    CHECK_THROWS(write_rows(bf16({1, 1, 32, 16}), rows, bf16({1, 1, 64, 16}), 0));  // 32-byte rows
    CHECK_THROWS(write_rows(src, ids_tensor(Ids(16, skip_row)), dst, 0));
    CHECK_THROWS(write_rows(dst, ids_tensor(Ids(64, skip_row)), dst, 0));
    CHECK_THROWS(write_rows(tensor_of(Bytes(32 * row_bytes(kv)), rows_spec(kv, 32), nullptr), rows, dst, 0));
    CHECK_THROWS(write_rows(src, ids_tensor(Ids(32, skip_row), nullptr), dst, 0));
    CHECK_THROWS(write_rows(src, rows, bf16({1, 1, 64, 512}, l1), 0));
    CHECK_THROWS(write_rows(src, rows, bf16({1, 1, 64, 256}), 0));
    CHECK_THROWS(write_rows(bf16({32, 512}), rows, dst, 0));
    CHECK_THROWS(write_rows(src, rows, bf16({1, 64, 512}), 0));
    // Built outside the checks, so that each throw comes from write_rows's own validation.
    const ttnn::Tensor no_rows = bf16({1, 1, 0, 512});
    const ttnn::Tensor no_ids = ids_tensor(Ids{});
    CHECK_THROWS_WITH(write_rows(src, rows, no_rows, 0), doctest::Contains("write_rows: dst has shape"));
    CHECK_THROWS_WITH(write_rows(no_rows, no_ids, dst, 0), doctest::Contains("write_rows: src has shape"));
    // A 256 KB row is over the L1 slots but is copied in pieces.
    const auto wide = spec(DataType::FLOAT32, {1, 1, 1, 65'536});
    const ttnn::Tensor wide_src = ttnn::create_device_tensor(wide, &device());
    const ttnn::Tensor wide_dst = ttnn::create_device_tensor(wide, &device());
    const ttnn::Tensor one_id = ids_tensor(Ids{0});
    CHECK_NOTHROW(write_rows(wide_src, one_id, wide_dst, 0));
    const MemoryConfig sharded{
        TensorMemoryLayout::HEIGHT_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::CoreRangeSet(tt::tt_metal::CoreRange({0, 0}, {0, 0})),
            {32, 512},
            tt::tt_metal::ShardOrientation::ROW_MAJOR)};
    CHECK_THROWS(write_rows(bf16({1, 1, 32, 512}, sharded), rows, dst, 0));
}

TEST_CASE("every row kind at R = 1, 16, 32 and 2048") {
    struct Case {
        const Kind* kind;
        std::uint32_t num_dst_rows;
    };
    const Case cases[] = {
        {&kv, kv_group_20_39},
        {&kv, kv_group_2_7},
        {&index_keys, 65'536},
        {&index_keys, 131'072},
        {&state, 12},  // layers 2/8/14 x kv_state/score_state x 2 slots
        {&one_byte, 4'096},
    };
    std::uint64_t seed = 1;
    for (const Case& c : cases) {
        Dst d(*c.kind, c.num_dst_rows, seed++);
        for (const std::uint32_t num_rows : {1U, 16U, 32U, 2048U}) {
            const std::uint32_t written = std::min(num_rows, c.num_dst_rows);
            const Bytes src = src_bytes(*c.kind, num_rows, seed++);
            const Ids ids = row_ids(num_rows, c.num_dst_rows, written, seed++);
            call_and_check(d, src, ids, 0);
        }
    }
}

TEST_CASE("one row tensor at row_offset 0, a ring base and the compressed base") {
    constexpr std::uint32_t t = kv_group_20_39;
    constexpr std::uint32_t ring_base = 128 * 7;
    constexpr std::uint32_t compressed_base = 20 * 128;
    // Entries that reach T with an offset, skip_row, and ids whose 32-bit sum with an offset wraps below T.
    const Ids edges{
        t - 1,
        t - ring_base,
        t - ring_base - 1,
        t - compressed_base,
        t - compressed_base - 1,
        skip_row,
        skip_row - ring_base + 1,
        skip_row - compressed_base + 1};
    Dst d(kv, t, 101);
    std::uint64_t seed = 102;
    for (const std::uint32_t num_rows : {32U, 2048U}) {
        const auto written = static_cast<std::uint32_t>(num_rows - edges.size());
        const Ids ids = row_ids(num_rows, t, written, seed++, edges);
        const ttnn::Tensor rows = ids_tensor(ids);
        for (const std::uint32_t offset : {0U, ring_base, compressed_base}) {
            const Bytes src = src_bytes(kv, num_rows, seed++);
            write_rows(tensor_of(src, rows_spec(kv, num_rows)), rows, d.tensor, offset);
            d.apply(src, ids, offset);
            d.check(label(kv, t, num_rows, offset), ids, offset);
        }
    }
}

TEST_CASE("skips: Decode, Score Window, and skip_row with targets >= T in 2048 rows") {
    constexpr std::uint32_t t = kv_group_2_7;
    Dst d(kv, t, 201);
    SUBCASE("Decode: 1 written row of 32") { call_and_check(d, src_bytes(kv, 32, 202), row_ids(32, t, 1, 203), 0); }
    SUBCASE("Score Window: 16 written rows wrapping a ring") {
        Ids ids;
        for (std::uint32_t i = 0; i < 16; ++i) {
            ids.push_back((120 + i) % 128);  // ..., 126, 127, 0, ...
        }
        ids.resize(32, skip_row);
        call_and_check(d, src_bytes(kv, 32, 204), ids, 128 * 3);
    }
    SUBCASE("1024 written rows of 2048") {
        call_and_check(d, src_bytes(kv, 2048, 205), row_ids(2048, t, 1024, 206), 0);
    }
}

TEST_CASE("src in L1, and rows in L1") {
    Dst d(kv, kv_group_2_7, 301);
    call_and_check(d, src_bytes(kv, 32, 302), row_ids(32, kv_group_2_7, 32, 303), 0, l1);
    for (const std::uint32_t num_rows : {32U, 2048U}) {
        call_and_check(d, src_bytes(kv, num_rows, 304), row_ids(num_rows, kv_group_2_7, num_rows, 305), 0, dram, l1);
    }
}

TEST_CASE("calls on other tensors and at another row_offset reuse the cached program") {
    constexpr std::uint32_t t = kv_group_2_7;
    Dst first(kv, t, 401);
    call_and_check(first, src_bytes(kv, 32, 402), row_ids(32, t, 32, 403), 0);
    const std::size_t entries = device().get_program_cache().num_entries();
    Dst other(kv, t, 404);
    call_and_check(other, src_bytes(kv, 32, 405), row_ids(32, t, 32, 406), 0);
    CHECK(device().get_program_cache().num_entries() == entries);
    call_and_check(other, src_bytes(kv, 32, 407), row_ids(32, t, 32, 408), 128 * 5);
    CHECK(device().get_program_cache().num_entries() == entries);
}

TEST_CASE("one trace holds two call sites and replays with new src and rows") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t t = kv_group_2_7;
    constexpr std::uint32_t num_rows = 32;
    constexpr std::uint32_t offsets[] = {0, 128 * 3};
    Dst d(kv, t, 501);
    std::uint64_t seed = 502;
    Ids ids = row_ids(num_rows, t, num_rows, seed++);
    Bytes srcs[] = {src_bytes(kv, num_rows, seed++), src_bytes(kv, num_rows, seed++)};
    ttnn::Tensor rows = ids_tensor(ids);
    ttnn::Tensor src_tensors[] = {
        tensor_of(srcs[0], rows_spec(kv, num_rows)), tensor_of(srcs[1], rows_spec(kv, num_rows))};
    // Running the calls again with the same inputs writes the same bytes, whether or not the capture runs them.
    const auto both = [&] {
        for (std::size_t i = 0; i < 2; ++i) {
            write_rows(src_tensors[i], rows, d.tensor, offsets[i]);
        }
    };
    const auto apply_both = [&] {
        for (std::size_t i = 0; i < 2; ++i) {
            d.apply(srcs[i], ids, offsets[i]);
        }
    };
    both();  // compiled before the capture
    apply_both();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    both();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (int replay = 1; replay <= 3; ++replay) {
        CAPTURE(replay);
        ids = row_ids(num_rows, t, num_rows, seed++);
        ttnn::copy_to_device(ids_tensor(ids, nullptr), rows, ttnn::QueueId(0));
        for (std::size_t i = 0; i < 2; ++i) {
            srcs[i] = src_bytes(kv, num_rows, seed++);
            ttnn::copy_to_device(
                tensor_of(srcs[i], rows_spec(kv, num_rows), nullptr), src_tensors[i], ttnn::QueueId(0));
        }
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        apply_both();
        // Labelled by the second call site; the first's rows are listed as untouched or skipped.
        d.check("trace replay", ids, offsets[1]);
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("calls allocate no device memory") {
    constexpr std::uint32_t t = kv_group_2_7;
    const ttnn::Tensor dst = ttnn::create_device_tensor(rows_spec(kv, t), &device());
    const ttnn::Tensor src = tensor_of(src_bytes(kv, 2048, 601), rows_spec(kv, 2048));
    const ttnn::Tensor rows = ids_tensor(row_ids(2048, t, 2048, 602));
    for (int i = 0; i < 3; ++i) {
        write_rows(src, rows, dst, 0);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 100; ++i) {
        write_rows(src, rows, dst, 0);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

// Segment H's row selection: R = 32 rows of 517,120 B into T = 1, one row selected, eager, then in a trace replayed
// with another selected row and new src bytes.
TEST_CASE("a logits row over the L1 slots, eager and in a trace") {
    ttnn::MeshDevice* mesh = &device();
    constexpr std::uint32_t num_rows = 32;
    // The one target 0 at entry `selected`, skip_row elsewhere.
    const auto select = [](std::uint32_t selected) {
        Ids ids(num_rows, skip_row);
        ids.at(selected) = 0;
        return ids;
    };
    std::uint64_t seed = 801;
    Dst d(logits, 1, seed++);
    call_and_check(d, src_bytes(logits, num_rows, seed++), select(num_rows - 1), 0);

    Ids ids = select(0);
    Bytes src = src_bytes(logits, num_rows, seed++);
    ttnn::Tensor rows = ids_tensor(ids);
    ttnn::Tensor src_tensor = tensor_of(src, rows_spec(logits, num_rows));
    write_rows(src_tensor, rows, d.tensor, 0);  // compiled before the capture
    d.apply(src, ids, 0);
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    write_rows(src_tensor, rows, d.tensor, 0);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (const std::uint32_t selected : {7U, 30U}) {
        CAPTURE(selected);
        ids = select(selected);
        src = src_bytes(logits, num_rows, seed++);
        ttnn::copy_to_device(ids_tensor(ids, nullptr), rows, ttnn::QueueId(0));
        ttnn::copy_to_device(tensor_of(src, rows_spec(logits, num_rows), nullptr), src_tensor, ttnn::QueueId(0));
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        d.apply(src, ids, 0);
        d.check("logits row, trace replay", ids, 0);
    }
    ttnn::operations::trace::release_trace(mesh, trace);

    // No allocation, and the time of H's copy.
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) {
        write_rows(src_tensor, rows, d.tensor, 0);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
    MESSAGE(std::string(logits.name), " T = 1 R = 32 (one row written): ", took.count() / 100, " us per call");
}

TEST_CASE("time per call") {
    constexpr std::uint32_t t = kv_group_20_39;
    const ttnn::Tensor dst = ttnn::create_device_tensor(rows_spec(kv, t), &device());
    for (const std::uint32_t num_rows : {32U, 2048U}) {
        const ttnn::Tensor src = ttnn::create_device_tensor(rows_spec(kv, num_rows), &device());
        const ttnn::Tensor rows = ids_tensor(row_ids(num_rows, t, num_rows, 700 + num_rows));
        for (int i = 0; i < 10; ++i) {
            write_rows(src, rows, dst, 0);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) {
            write_rows(src, rows, dst, 0);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
        MESSAGE(
            std::string(kv.name),
            " T = ",
            t,
            " R = ",
            num_rows,
            " (every row written): ",
            took.count() / 100,
            " us per call");
    }
}
