// SPDX-License-Identifier: Apache-2.0

#include "dense/kv_io.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/hc.hpp"

namespace ttiom::dense::kv_io {

namespace {

using tt::tt_metal::BufferRegion;

tt::tt_metal::distributed::MeshCommandQueue& queue(KvState& kv) {
    return kv.kv_group.front().device()->mesh_command_queue(0);
}

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }

BufferRegion region(std::int64_t row, std::int64_t rows, std::size_t row_bytes) {
    return {static_cast<std::size_t>(row) * row_bytes, static_cast<std::size_t>(rows) * row_bytes};
}

void check_session(const LayerTable& table, int s, const char* what) {
    if (s < 0 || s >= table.sessions()) {
        throw std::invalid_argument(std::string(what) + ": Session " + std::to_string(s) + " outside [0, sessions)");
    }
}

void check_size(std::size_t got, std::size_t want, const char* what) {
    if (got != want) {
        throw std::invalid_argument(
            std::string(what) + ": a buffer of " + std::to_string(got) + " B, not " + std::to_string(want) + " B");
    }
}

void check_range(const LayerTable& table, int s, std::int64_t first, std::int64_t end, const char* what) {
    check_session(table, s, what);
    if (first < 0 || end < first || end > table.context_length()) {
        throw std::invalid_argument(
            std::string(what) + ": rows [" + std::to_string(first) + ", " + std::to_string(end) +
            ") outside [0, context_length)");
    }
}

void check_ring_position(const LayerTable& table, int s, std::int64_t R, const char* what) {
    check_session(table, s, what);
    if (R < 0 || R > table.context_length()) {
        throw std::invalid_argument(std::string(what) + ": R " + std::to_string(R) + " outside [0, context_length]");
    }
}

// kv_io copies raw bytes in the layout of bf16 KV.
void check_row_bytes(KvState& kv) {
    const ttnn::Tensor& t = kv.kv_group.front();
    if (std::size_t{t.logical_shape()[-1]} * t.element_size() != kKvRowBytes) {
        throw std::invalid_argument("kv_io: a KV dtype of other than 2 B a value");
    }
}

// One run of consecutive rows of one tensor and where its bytes go in the host buffer.
struct Run {
    const ttnn::Tensor* tensor;
    std::int64_t row, rows;
    std::size_t row_bytes, at;
};

// read_rows' runs in buffer order.
std::vector<Run> row_runs(const LayerTable& table, KvState& kv, int s, std::int64_t first, std::int64_t end) {
    std::vector<Run> runs;
    std::size_t at = 0;
    for (const Source& src : sources(table)) {
        const LayerInfo& info = table[src.layer];
        const KvGroup& g = table.groups()[static_cast<std::size_t>(info.kv_group)];
        const std::int64_t j0 = first / src.ratio, j1 = end / src.ratio;
        if (j1 == j0) {
            continue;
        }
        for (int kind = 0; kind < 2; ++kind) {
            const ttnn::Tensor* t =
                kind == 0 ? &kv.kv_group.at(static_cast<std::size_t>(info.kv_group)) : &kv.index_keys.at(src.layer);
            const std::int64_t base = (kind == 0 ? g.compressed_base : 0) + (s * g.stride);
            const std::size_t row_bytes = kind == 0 ? kKvRowBytes : kKeyRowBytes;
            runs.push_back({t, base + j0, j1 - j0, row_bytes, at});
            at += static_cast<std::size_t>(j1 - j0) * row_bytes;
        }
    }
    return runs;
}

// Layer L's ring as (tensor, first row, slots).
struct RingAt {
    const ttnn::Tensor* tensor;
    std::int64_t base, slots;
};
RingAt ring_at(const LayerTable& table, KvState& kv, int layer, int s, KvRingSel ring) {
    const LayerInfo& info = table[layer];
    const ttnn::Tensor* t = &kv.kv_group.at(static_cast<std::size_t>(info.kv_group));
    if (ring == KvRingSel::chunk || table.sessions() == 1) {
        return {t, info.ring_base + table.chunk_ring_offset(), table.ring_slots()};
    }
    return {t, info.ring_base + table.session_ring_offset(s), table.session_ring_slots()};
}

// The ring runs of positions [max(0, R − 127), R) at slot q mod S, in buffer order; the zero head (positions < 0) is
// left to the caller.
std::vector<Run> ring_runs(const LayerTable& table, KvState& kv, int s, std::int64_t R, KvRingSel ring) {
    std::vector<Run> runs;
    const std::int64_t lo = std::max<std::int64_t>(0, R - kRingPositions);
    const std::size_t per_layer = static_cast<std::size_t>(kRingPositions) * kKvRowBytes;
    for (int L = 0; L < table.num_layers(); ++L) {
        const RingAt at = ring_at(table, kv, L, s, ring);
        std::size_t off = (static_cast<std::size_t>(L) * per_layer) +
                          (static_cast<std::size_t>(lo - (R - kRingPositions)) * kKvRowBytes);
        for (std::int64_t q = lo; q < R;) {
            const std::int64_t slot = q % at.slots;
            const std::int64_t n = std::min(R - q, at.slots - slot);
            runs.push_back({at.tensor, at.base + slot, n, kKvRowBytes, off});
            off += static_cast<std::size_t>(n) * kKvRowBytes;
            q += n;
        }
    }
    return runs;
}

std::vector<Run> state_runs(const LayerTable& table, KvState& kv, int s) {
    std::vector<Run> runs;
    std::size_t at = 0;
    for (const Source& src : sources(table)) {
        if (src.ratio == 2) {
            runs.push_back({&kv.compressor_state.at(src.layer), std::int64_t{2} * s, 1, kStateBytes, at});
            at += kStateBytes;
        }
    }
    return runs;
}

void read_runs(KvState& kv, const std::vector<Run>& runs, std::byte* out) {
    auto& q = queue(kv);
    for (const Run& r : runs) {
        ttnn::copy_to_host(q, *r.tensor, out + r.at, region(r.row, r.rows, r.row_bytes), false);
    }
    tt::tt_metal::distributed::Finish(q);
}

void write_runs(KvState& kv, const std::vector<Run>& runs, const std::byte* in) {
    auto& q = queue(kv);
    for (const Run& r : runs) {
        ttnn::copy_to_device(q, in + r.at, const_cast<ttnn::Tensor&>(*r.tensor), region(r.row, r.rows, r.row_bytes));
    }
    tt::tt_metal::distributed::Finish(q);
}

// Session s's index keys and TILE copy of `source`, as views of its region [s · stride, (s + 1) · stride).
std::pair<ttnn::Tensor, ttnn::Tensor> key_views(const LayerTable& table, KvState& kv, int s, int source) {
    const std::int64_t stride = table.groups()[static_cast<std::size_t>(table[source].kv_group)].stride;
    const ttnn::Tensor& keys = kv.index_keys.at(source);
    const ttnn::Tensor& tiles = kv.index_key_tiles.at(source);
    const auto width = keys.logical_shape()[-1];
    return {
        hc::page_view(
            keys,
            ttnn::Shape({1, 1, u32(stride), width}),
            static_cast<std::uint64_t>(s * stride),
            ttnn::Layout::ROW_MAJOR),
        // A tile row of 128 bfp8_b values is 4 pages, and stride a multiple of 64 at N > 1: page 0 in bank 0.
        hc::page_view(tiles, ttnn::Shape({1, 1, u32(stride), width}), static_cast<std::uint64_t>(s * stride / 8))};
}

}  // namespace

std::vector<Source> sources(const LayerTable& table) {
    std::vector<Source> out;
    for (int L = 0; L < table.num_layers(); ++L) {
        if (table[L].owns_kv) {
            out.push_back({L, table[L].compress_ratio});
        }
    }
    return out;
}

std::size_t rows_bytes(const LayerTable& table, std::int64_t first, std::int64_t end) {
    std::size_t bytes = 0;
    for (const Source& src : sources(table)) {
        bytes += static_cast<std::size_t>((end / src.ratio) - (first / src.ratio)) * (kKvRowBytes + kKeyRowBytes);
    }
    return bytes;
}

std::size_t ring_bytes(const LayerTable& table) {
    return static_cast<std::size_t>(table.num_layers()) * kRingPositions * kKvRowBytes;
}

std::size_t state_bytes(const LayerTable& table) {
    std::size_t n = 0;
    for (const Source& src : sources(table)) {
        n += src.ratio == 2 ? kStateBytes : 0;
    }
    return n;
}

std::size_t point_bytes(const LayerTable& table, std::int64_t R) {
    return ring_bytes(table) + (R % 2 == 1 ? state_bytes(table) : 0);
}

void read_rows(
    const LayerTable& table, KvState& kv, int s, std::int64_t first, std::int64_t end, std::span<std::byte> out) {
    check_range(table, s, first, end, "kv_io::read_rows");
    check_size(out.size(), rows_bytes(table, first, end), "kv_io::read_rows");
    check_row_bytes(kv);
    read_runs(kv, row_runs(table, kv, s, first, end), out.data());
}

void write_rows(
    const LayerTable& table, KvState& kv, int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) {
    check_range(table, s, first, end, "kv_io::write_rows");
    check_size(in.size(), rows_bytes(table, first, end), "kv_io::write_rows");
    check_row_bytes(kv);
    write_runs(kv, row_runs(table, kv, s, first, end), in.data());
}

void retile_region(const LayerTable& table, KvState& kv, int s) {
    check_session(table, s, "kv_io::retile_region");
    for (const Source& src : sources(table)) {
        const auto [keys, tiles] = key_views(table, kv, s, src.layer);
        const ttnn::Tensor t = ttnn::to_layout(keys, ttnn::Layout::TILE);
        ttnn::typecast(t, ttnn::DataType::BFLOAT8_B, std::nullopt, tiles);
    }
}

void read_ring(const LayerTable& table, KvState& kv, int s, std::int64_t R, std::span<std::byte> out, KvRingSel ring) {
    check_ring_position(table, s, R, "kv_io::read_ring");
    check_size(out.size(), ring_bytes(table), "kv_io::read_ring");
    if (R < kRingPositions) {
        const std::size_t head = static_cast<std::size_t>(kRingPositions - R) * kKvRowBytes;
        for (int L = 0; L < table.num_layers(); ++L) {
            std::memset(out.data() + (static_cast<std::size_t>(L) * kRingPositions * kKvRowBytes), 0, head);
        }
    }
    read_runs(kv, ring_runs(table, kv, s, R, ring), out.data());
}

void write_ring(const LayerTable& table, KvState& kv, int s, std::int64_t R, std::span<const std::byte> in) {
    check_ring_position(table, s, R, "kv_io::write_ring");
    check_size(in.size(), ring_bytes(table), "kv_io::write_ring");
    write_runs(kv, ring_runs(table, kv, s, R, KvRingSel::own), in.data());
}

void read_state_slot(const LayerTable& table, KvState& kv, int s, std::span<std::byte> out) {
    check_session(table, s, "kv_io::read_state_slot");
    check_size(out.size(), state_bytes(table), "kv_io::read_state_slot");
    read_runs(kv, state_runs(table, kv, s), out.data());
}

void write_state_slot(const LayerTable& table, KvState& kv, int s, std::span<const std::byte> in) {
    check_session(table, s, "kv_io::write_state_slot");
    check_size(in.size(), state_bytes(table), "kv_io::write_state_slot");
    write_runs(kv, state_runs(table, kv, s), in.data());
}

void read_point(const LayerTable& table, KvState& kv, int s, std::int64_t R, std::span<std::byte> out, KvRingSel ring) {
    check_ring_position(table, s, R, "kv_io::read_point");
    check_size(out.size(), point_bytes(table, R), "kv_io::read_point");
    read_ring(table, kv, s, R, out.first(ring_bytes(table)), ring);
    if (R % 2 == 1) {
        read_state_slot(table, kv, s, out.subspan(ring_bytes(table)));
    }
}

void write_point(const LayerTable& table, KvState& kv, int s, std::int64_t R, std::span<const std::byte> in) {
    check_ring_position(table, s, R, "kv_io::write_point");
    check_size(in.size(), point_bytes(table, R), "kv_io::write_point");
    write_ring(table, kv, s, R, in.first(ring_bytes(table)));
    if (R % 2 == 1) {
        write_state_slot(table, kv, s, in.subspan(ring_bytes(table)));
    }
}

}  // namespace ttiom::dense::kv_io
