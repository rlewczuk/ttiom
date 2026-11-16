// SPDX-License-Identifier: Apache-2.0

#include "dense/ring_copy.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/hc.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::dense {

namespace {

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }

void write_table(const std::vector<std::uint32_t>& host, ttnn::Tensor& table) {
    if (host.size() != table.logical_shape().volume()) {
        throw std::invalid_argument("write_ring_copy_tables: a host table of another size");
    }
    ttnn::copy_to_device(table.device()->mesh_command_queue(0), reinterpret_cast<const std::byte*>(host.data()), table);
}

// Layer j's rows [first, first + n) of its KV Group tensor, ROW_MAJOR.
ttnn::Tensor ring_view(const LayerTable& table, KvState& kv, int j, std::int64_t first, std::int64_t n) {
    const ttnn::Tensor& group = kv.kv_group.at(table[j].kv_group);
    const auto& shape = group.logical_shape();
    return hc::page_view(
        group,
        ttnn::Shape({1, 1, u32(n), shape[-1]}),
        static_cast<std::uint64_t>(table[j].ring_base + first),
        ttnn::Layout::ROW_MAJOR);
}

}  // namespace

RingCopyTables ring_copy_tables(std::int64_t p, std::int64_t rows, int S) {
    if (p < 0 || rows < 0 || S < kSessionRing) {
        throw std::invalid_argument(
            "ring_copy_tables: p " + std::to_string(p) + ", rows " + std::to_string(rows) + ", S " + std::to_string(S));
    }
    RingCopyTables t{
        .in160 = std::vector<std::uint32_t>(kSessionRing, ops::skip_row),
        .out_rows = std::vector<std::uint32_t>(static_cast<std::size_t>(S), ops::skip_row),
        .back160 = std::vector<std::uint32_t>(kSessionRing, ops::skip_row)};
    for (std::int64_t q = p - std::min<std::int64_t>(kWindow - 1, p); q < p; ++q) {
        t.in160[q % kSessionRing] = u32(q % S);
    }
    const std::int64_t e = p + rows;
    for (std::int64_t q = std::max<std::int64_t>(0, e - kWindow); q < e; ++q) {
        t.out_rows[q % S] = u32(q % kSessionRing);
        t.back160[q % kSessionRing] = u32(q % kSessionRing);
    }
    return t;
}

// NOLINTBEGIN(bugprone-unchecked-optional-access): value() checks, throwing std::bad_optional_access when unset
void write_ring_copy_tables(KvState& kv, const RingCopyTables& t) {
    write_table(t.in160, kv.in160.value());
    write_table(t.out_rows, kv.out_rows.value());
    write_table(t.back160, kv.back160.value());
}

void copy_into_chunk_ring(const LayerTable& table, KvState& kv, int s) {
    const std::int64_t small = table.session_ring_offset(s);
    const std::int64_t chunk = table.chunk_ring_offset();
    for (int j = 0; j < table.num_layers(); ++j) {
        ops::write_rows(ring_view(table, kv, j, small, kSessionRing), kv.all160.value(), kv.ring_scratch.value(), 0);
        ops::write_rows(
            kv.ring_scratch.value(),
            kv.in160.value(),
            kv.kv_group.at(table[j].kv_group),
            u32(table[j].ring_base + chunk));
    }
}

void copy_out_of_chunk_ring(const LayerTable& table, KvState& kv, int s) {
    const std::int64_t small = table.session_ring_offset(s);
    const std::int64_t chunk = table.chunk_ring_offset();
    for (int j = 0; j < table.num_layers(); ++j) {
        ops::write_rows(
            ring_view(table, kv, j, chunk, table.ring_slots()), kv.out_rows.value(), kv.ring_scratch.value(), 0);
        ops::write_rows(
            kv.ring_scratch.value(),
            kv.back160.value(),
            kv.kv_group.at(table[j].kv_group),
            u32(table[j].ring_base + small));
    }
}
// NOLINTEND(bugprone-unchecked-optional-access)

}  // namespace ttiom::dense
