// SPDX-License-Identifier: Apache-2.0

#include "dense/step_tables.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

namespace ttiom::dense {

namespace {

ttnn::Tensor zero_table(ttnn::MeshDevice& device, const std::vector<std::uint32_t>& shape) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape(shape),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::vector<std::uint32_t>(spec.logical_shape().volume(), 0), spec, &device);
}

void write_whole(ttnn::MeshDevice& device, const std::vector<std::uint32_t>& host, ttnn::Tensor& table) {
    if (host.size() != table.logical_shape().volume()) {
        throw std::invalid_argument("step tables: host table of another shape");
    }
    ttnn::copy_to_device(device.mesh_command_queue(0), reinterpret_cast<const std::byte*>(host.data()), table);
}

}  // namespace

HostStepTables compute_step_tables(const LayerTable& table, std::int64_t start_pos, int rows, int R) {
    if (R < 1 || rows < 0 || rows > R) {
        throw std::invalid_argument("step tables: rows must be in [0, R]");
    }
    if (start_pos < 0 || start_pos + rows > table.context_length()) {
        throw std::invalid_argument("step tables: rows past the context length");
    }
    const std::int64_t S = table.ring_slots();
    if (rows + kWindow - 1 > S) {  // the step's writes would overwrite a slot its first row reads
        throw std::invalid_argument(
            "step tables: " + std::to_string(rows) + " rows overrun the ring of " + std::to_string(S) + " slots");
    }
    const auto n = static_cast<std::size_t>(R);
    constexpr int window = kWindow;
    const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };

    HostStepTables t{
        .R = R,
        .rows = rows,
        .start_pos = start_pos,
        .positions = std::vector<std::uint32_t>(n, 0),
        .group_pos2 = std::vector<std::uint32_t>(n, 0),
        .window_slots = std::vector<std::uint32_t>(n * window, kSentinel),
        .visible2 = std::vector<std::uint32_t>(n, 0),
        .visible1 = std::vector<std::uint32_t>(n, 0),
        .valid_len2 = {u32((start_pos + rows) / 2)},
        .valid_len1 = {u32(start_pos + rows)},
        .window_rows = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows1 = std::vector<std::uint32_t>(n, kSentinel),
        .state_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .candidate_pin = std::vector<std::uint32_t>(n, kSentinel),
        .head_row = std::vector<std::uint32_t>(n, kSentinel),
        .index_perm0 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm1 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm2 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
    };
    for (int i = 0; i < R; ++i) {
        std::uint32_t* slots = &t.window_slots[static_cast<std::size_t>(i) * window];
        const std::array<std::uint32_t*, 3> perms{
            &t.index_perm0[static_cast<std::size_t>(i) * kListWidth],
            &t.index_perm1[static_cast<std::size_t>(i) * kListWidth],
            &t.index_perm2[static_cast<std::size_t>(i) * kListWidth]};
        if (i >= rows) {
            slots[0] = 0;  // no row is all sentinel
            for (std::uint32_t* perm : perms) {
                perm[0] = 0;  // sparse_sdpa reads out of range on an all-sentinel row
            }
            continue;
        }
        const std::int64_t p = start_pos + i;
        const bool last = i == rows - 1;
        t.positions[i] = u32(p);
        t.group_pos2[i] = u32(p - p % 2);
        t.visible2[i] = u32((p + 1) / 2);
        t.visible1[i] = u32(p + 1);
        // model.py 410-427: positions max(0, p - window + 1) .. p, ascending.
        const std::int64_t first = std::max<std::int64_t>(0, p - window + 1);
        for (std::int64_t q = first; q <= p; ++q) {
            *slots++ = u32(q % S);
        }
        // The window's valid slots, then the visible compressed rows, compacted ahead of the sentinels.
        const auto w = static_cast<std::uint32_t>(std::min<std::int64_t>(window, p + 1));
        const std::array<std::int64_t, 3> visible{0, p + 1, (p + 1) / 2};  // by ratio
        for (int ratio = 0; ratio < 3; ++ratio) {
            std::uint32_t* perm = perms.at(ratio);
            for (std::uint32_t k = 0; k < w; ++k) {
                *perm++ = k;
            }
            const auto c = static_cast<std::uint32_t>(std::min<std::int64_t>(kCompressedTopk, visible.at(ratio)));
            for (std::uint32_t k = 0; k < c; ++k) {
                *perm++ = kWindow + k;
            }
        }
        t.window_rows[i] = u32(p % S);
        // An even p whose odd partner is in the step leaves the row to it; the step's last row writes a
        // partial row that visible2 hides until the odd row rewrites it.
        if (p % 2 == 1 || last) {
            t.compressed_rows2[i] = u32(p / 2);
        }
        t.compressed_rows1[i] = u32(p);
        t.candidate_pin[i] = u32(p / kCandidateBlock);  // visible1 = p + 1 >= 1
        if (last && p % 2 == 0) {
            t.state_rows2[i] = 0;  // the group continues into the next step (model.py 467-472)
        }
        if (last) {
            t.head_row[i] = 0;
        }
    }
    return t;
}

StepTables::StepTables(ttnn::MeshDevice& device, int R) : device_(&device), R_(R) {
    if (R < 1) {
        throw std::invalid_argument("step tables: R must be positive");
    }
    const auto r = static_cast<std::uint32_t>(R);
    positions_ = zero_table(device, {1, r});
    group_pos2_ = zero_table(device, {1, r});
    window_slots_ = zero_table(device, {1, 1, r, kWindow});
    visible2_ = zero_table(device, {r});
    visible1_ = zero_table(device, {r});
    valid_len2_ = zero_table(device, {1, 1});
    valid_len1_ = zero_table(device, {1, 1});
    window_rows_ = zero_table(device, {r});
    compressed_rows2_ = zero_table(device, {r});
    compressed_rows1_ = zero_table(device, {r});
    state_rows2_ = zero_table(device, {r});
    candidate_pin_ = zero_table(device, {r});
    head_row_ = zero_table(device, {r});
    index_perm0_ = zero_table(device, {1, 1, r, kListWidth});
    index_perm1_ = zero_table(device, {1, 1, r, kListWidth});
    index_perm2_ = zero_table(device, {1, 1, r, kListWidth});
}

const ttnn::Tensor& StepTables::index_perm(int ratio) const {
    switch (ratio) {
        case 0: return index_perm0_;
        case 1: return index_perm1_;
        case 2: return index_perm2_;
        default: throw std::invalid_argument("step tables: no index_perm for ratio " + std::to_string(ratio));
    }
}

std::size_t StepTables::write(const HostStepTables& t) {
    if (t.R != R_) {
        throw std::invalid_argument("step tables: tables for R " + std::to_string(t.R) + ", not " + std::to_string(R_));
    }
    std::size_t writes = 0;
    for (auto [host, table] : {
             std::pair{&t.positions, &positions_},
             std::pair{&t.group_pos2, &group_pos2_},
             std::pair{&t.window_slots, &window_slots_},
             std::pair{&t.visible2, &visible2_},
             std::pair{&t.visible1, &visible1_},
             std::pair{&t.valid_len2, &valid_len2_},
             std::pair{&t.valid_len1, &valid_len1_},
             std::pair{&t.window_rows, &window_rows_},
             std::pair{&t.compressed_rows2, &compressed_rows2_},
             std::pair{&t.compressed_rows1, &compressed_rows1_},
             std::pair{&t.state_rows2, &state_rows2_},
             std::pair{&t.candidate_pin, &candidate_pin_},
             std::pair{&t.head_row, &head_row_},
             std::pair{&t.index_perm0, &index_perm0_},
             std::pair{&t.index_perm1, &index_perm1_},
             std::pair{&t.index_perm2, &index_perm2_},
         }) {
        write_whole(*device_, *host, *table);
        ++writes;
    }
    start_pos_ = t.start_pos;
    return writes;
}

int check_step(const Step& step, std::int64_t position, const Config& config, int vocab_size) {
    const auto fail = [](const std::string& what) { throw std::invalid_argument("step: " + what); };
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    if (rows < 1) {
        fail("no rows");
    }
    switch (step.mode) {
        case Mode::Decode:
            if (rows != 1) {
                fail("a decode step has 1 row, not " + std::to_string(rows));
            }
            break;
        case Mode::Score:
            if (rows > 16) {
                fail("a score window has at most 16 rows, not " + std::to_string(rows));
            }
            break;
        case Mode::Prefill:
            if (rows > config.chunk_tokens) {
                fail(std::to_string(rows) + " rows exceed chunk_tokens");
            }
            break;
    }
    for (std::int32_t token : step.tokens) {
        if (token < 0 || token >= vocab_size) {
            fail("token " + std::to_string(token) + " outside the vocabulary");
        }
    }
    if (step.start_pos != 0 && step.start_pos != position) {
        fail("start_pos " + std::to_string(step.start_pos) + " is neither 0 nor " + std::to_string(position));
    }
    if (step.start_pos + rows > config.context_length) {
        fail("rows past context_length");
    }
    const int R = step_shape(rows, config.chunk_tokens);
    if (step.logits == Logits::All && R != 32) {
        fail("Logits::All needs the 32-row shape");
    }
    return R;
}

}  // namespace ttiom::dense
