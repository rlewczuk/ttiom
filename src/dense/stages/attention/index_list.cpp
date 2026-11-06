// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/index_list.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>

#include "dense/stages/attention/common.hpp"
#include "ttnn_compat/gather.hpp"

namespace ttiom::dense::attn {

namespace {

constexpr std::int32_t kNone = -1;  // kSentinel as int32, and the golden form's padding

const std::vector<std::uint32_t>& host_perm(const HostStepTables& t, int ratio) {
    switch (ratio) {
        case 0: return t.index_perm0;
        case 1: return t.index_perm1;
        default: return t.index_perm2;
    }
}

// The first KV Group row of the layer's compressed rows; past every ring row of a window-only group.
std::int64_t compressed_base(const LayerTable& table, int layer) {
    const KvGroup& g = table.groups()[table[layer].kv_group];
    return g.compressed_base < 0 ? g.rows : g.compressed_base;
}

}  // namespace

int perm_ratio(const LayerTable& table, int layer, bool has_compressed) {
    return has_compressed ? table[layer].compress_ratio : 0;
}

std::vector<std::uint32_t> host_index_list(
    const HostStepTables& t, const LayerTable& table, int layer, std::span<const std::uint32_t> compressed) {
    const auto R = static_cast<std::size_t>(t.R);
    if (!compressed.empty() && compressed.size() != R * kCompressedTopk) {
        throw std::invalid_argument("host_index_list: compressed rows of another shape");
    }
    const auto ring_base = static_cast<std::uint32_t>(table[layer].ring_base);
    const auto base = static_cast<std::uint32_t>(std::max<std::int64_t>(0, compressed_base(table, layer)));
    const std::vector<std::uint32_t>& perm = host_perm(t, perm_ratio(table, layer, !compressed.empty()));
    std::vector<std::uint32_t> list(R * kListWidth);
    std::vector<std::uint32_t> source(kSourceWidth);
    for (std::size_t i = 0; i < R; ++i) {
        for (int k = 0; k < kWindow; ++k) {
            source[k] = t.window_slots[(i * kWindow) + k] + ring_base;  // u32: a sentinel wraps, never selected
        }
        for (int k = 0; k < kCompressedTopk; ++k) {
            source[kWindow + k] = compressed.empty() ? 0 : compressed[(i * kCompressedTopk) + k] + base;
        }
        source[kListWidth] = kSentinel;
        for (int j = 0; j < kListWidth; ++j) {
            list[(i * kListWidth) + j] = source[perm[(i * kListWidth) + j]];
        }
    }
    return list;
}

void add_index_list_buffers(StageEnv& env) {
    const auto u32 = ttnn::DataType::UINT32;
    const auto rm = ttnn::Layout::ROW_MAJOR;
    env.buffers.add("attn.list.source", filled(env.device, env.R, kSourcePadded, kSentinel, u32, rm));
}

void build_index_list(StageEnv& env, int layer, const ttnn::Tensor* compressed, ttnn::Tensor& list) {
    Buffers& b = env.buffers;
    ttnn::Tensor& source = b.get("attn.list.source");
    const auto R = static_cast<std::uint32_t>(env.R);
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    // Writes `part` + base into source columns [first, first + width); the sum is a transient (a binary op takes
    // no output for ROW_MAJOR inputs). A base added to a sentinel entry wraps; the perms never select it.
    const auto place = [&](const ttnn::Tensor& part, std::int64_t base, std::uint32_t first) {
        const std::uint32_t width = part.logical_shape()[-1];
        ttnn::experimental::slice_write(
            ttnn::add(part, static_cast<std::uint32_t>(base)),
            source,
            {0, 0, 0, first},
            {1, 1, R, first + width},
            step);
    };
    place(env.tables.window_slots(), env.layers[layer].ring_base, 0);
    if (compressed != nullptr) {
        place(*compressed, compressed_base(env.layers, layer), kWindow);
    }
    ttnn::gather(
        source,
        -1,
        env.tables.index_perm(perm_ratio(env.layers, layer, compressed != nullptr)),
        false,
        std::nullopt,
        list);
}

PointMap topk_point_map(const LayerTable& table, int layer, std::function<std::int64_t()> start_pos) {
    const std::int64_t S = table.ring_slots();
    const std::int64_t ring_base = table[layer].ring_base;
    const std::int64_t base = compressed_base(table, layer);
    const auto is_window = [base](std::int32_t e) { return e >= 0 && e < base; };
    PointMap map{.golden_width = kListWidth, .to_golden = {}, .from_golden = {}};
    map.to_golden = [=, start_pos = std::move(start_pos)](
                        std::span<const std::int32_t> device, std::span<std::int32_t> golden) {
        std::fill(golden.begin(), golden.end(), kNone);
        // The row's own position p: its last window entry is slot p mod S, and p is in [start_pos, start_pos + S).
        std::int64_t last = -1;
        for (std::int32_t e : device) {
            if (is_window(e)) {
                last = e - ring_base;
            }
        }
        const std::int64_t first = start_pos();
        const std::int64_t p = last < 0 ? -1 : first + ((last - first % S + S) % S);
        int w = 0, c = 0;
        for (std::int32_t e : device) {
            if (e == kNone) {
                break;
            }
            if (is_window(e)) {
                const std::int64_t slot = e - ring_base;
                golden[w++] = static_cast<std::int32_t>(p - ((p - slot) % S + S) % S);
            } else if (c < kCompressedTopk) {
                golden[kWindow + c++] = static_cast<std::int32_t>(e - base);
            }
        }
    };
    map.from_golden = [=](std::span<const std::int32_t> golden, std::span<std::int32_t> device) {
        std::size_t n = 0;
        while (n < device.size() && is_window(device[n])) {
            ++n;
        }
        for (std::size_t k = kWindow; k < golden.size() && n < device.size(); ++k) {
            if (golden[k] >= 0) {
                device[n++] = static_cast<std::int32_t>(golden[k] + base);
            }
        }
        std::fill(device.begin() + static_cast<std::ptrdiff_t>(n), device.end(), kNone);
    };
    return map;
}

PointMap topk_point_map(const StageEnv& env, int layer) {
    return topk_point_map(env.layers, layer, [&tables = env.tables] { return tables.start_pos(); });
}

}  // namespace ttiom::dense::attn
