// SPDX-License-Identifier: Apache-2.0

#include "dense/step_tables.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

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

// v1's tables: one Session's rows at start_pos + i, relative to the Session (ring of ring_slots(), region base
// 0, state slot 0).
HostStepTables compute_v1(const LayerTable& table, std::int64_t start_pos, int rows, int R) {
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

    // valid_len_r is at least 1: it is topk_large_indices' valid_length, bound to [1, T]; at 0 its kernel searches
    // the whole row, the stale columns past the prefix (with nothing visible, column 0 is -inf from the mask).
    HostStepTables t{
        .R = R,
        .rows = rows,
        .start_pos = start_pos,
        .positions = std::vector<std::uint32_t>(n, 0),
        .group_pos2 = std::vector<std::uint32_t>(n, 0),
        .window_slots = std::vector<std::uint32_t>(n * window, kSentinel),
        .visible2 = std::vector<std::uint32_t>(n, 0),
        .visible1 = std::vector<std::uint32_t>(n, 0),
        .valid_len2 = {u32(std::max<std::int64_t>((start_pos + rows) / 2, 1))},
        .valid_len1 = {u32(std::max<std::int64_t>(start_pos + rows, 1))},
        .window_rows = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows1 = std::vector<std::uint32_t>(n, kSentinel),
        .state_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .candidate_pin = std::vector<std::uint32_t>(n, kSentinel),
        .head_row = std::vector<std::uint32_t>(n, kSentinel),
        .index_perm0 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm1 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm2 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .ranges2 = {},
        .ranges1 = {},
        .block_ranges1 = {},
        .partner_rows2 = {},
        .state_src2 = {},
        .kv_start2 = {},
        .kv_start1 = {},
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

// The stride of the ratio-r groups (all equal by LayerTable::build); 0 without one.
std::int64_t stride_of(const LayerTable& table, int ratio) {
    for (const KvGroup& group : table.groups()) {
        if (group.ratio == ratio) {
            return group.stride;
        }
    }
    return 0;
}

// A 32-row step at several Sessions: Session s's offsets folded into the tables, the seven new tables filled.
// Row i's Session and position are sessions[i] and positions[i], or 0 and start_pos + i with empty spans.
HostStepTables compute_folded(
    const LayerTable& table,
    std::int64_t start_pos,
    int rows,
    std::span<const std::int32_t> sessions,
    std::span<const std::int64_t> positions,
    int R) {
    const int N = table.sessions();
    const auto session_of = [&](int i) { return sessions.empty() ? 0 : sessions[static_cast<std::size_t>(i)]; };
    const auto position_of = [&](int i) {
        return positions.empty() ? start_pos + i : positions[static_cast<std::size_t>(i)];
    };
    // Each present Session's first and last row (a_s, b_s - 1); -1: absent.
    std::array<int, kMaxSessions> first{}, last{};
    first.fill(-1);
    last.fill(-1);
    for (int i = 0; i < rows; ++i) {
        const int s = session_of(i);
        const std::int64_t p = position_of(i);
        if (s < 0 || s >= N) {
            throw std::invalid_argument(
                "step tables: row " + std::to_string(i) + "'s session " + std::to_string(s) + " is outside [0, " +
                std::to_string(N) + ")");
        }
        if (p < 0 || p + 1 > table.context_length()) {
            throw std::invalid_argument("step tables: rows past the context length");
        }
        const auto u = static_cast<std::size_t>(s);
        if (first[u] < 0) {
            first[u] = i;
        }
        last[u] = i;
    }
    const std::int64_t S = table.session_ring_slots();
    for (int s = 0; s < N; ++s) {
        const auto u = static_cast<std::size_t>(s);
        if (first[u] >= 0 && last[u] - first[u] + 1 + kWindow - 1 > S) {
            throw std::invalid_argument(
                "step tables: session " + std::to_string(s) + "'s rows overrun its ring of " + std::to_string(S) +
                " slots");
        }
    }
    const std::int64_t stride2 = stride_of(table, 2), stride1 = stride_of(table, 1);
    const auto n = static_cast<std::size_t>(R);
    constexpr int window = kWindow;
    const auto u32 = [](std::int64_t v) { return static_cast<std::uint32_t>(v); };

    std::int64_t valid2 = 0, valid1 = 0;
    int min_s = -1;  // the lowest present Session
    for (int s = 0; s < N; ++s) {
        const auto u = static_cast<std::size_t>(s);
        if (first[u] >= 0) {
            if (min_s < 0) {
                min_s = s;
            }
            const std::int64_t P = position_of(last[u]);
            valid2 = std::max(valid2, s * stride2 + (P + 1) / 2);
            valid1 = std::max(valid1, s * stride1 + P + 1);
        }
    }
    // At least 1, as in compute_v1: topk_large_indices' bound.
    HostStepTables t{
        .R = R,
        .rows = rows,
        .start_pos = rows > 0 ? position_of(0) : start_pos,
        .positions = std::vector<std::uint32_t>(n, 0),
        .group_pos2 = std::vector<std::uint32_t>(n, 0),
        .window_slots = std::vector<std::uint32_t>(n * window, kSentinel),
        .visible2 = std::vector<std::uint32_t>(n, 0),
        .visible1 = std::vector<std::uint32_t>(n, 0),
        .valid_len2 = {u32(std::max<std::int64_t>(valid2, 1))},
        .valid_len1 = {u32(std::max<std::int64_t>(valid1, 1))},
        .window_rows = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .compressed_rows1 = std::vector<std::uint32_t>(n, kSentinel),
        .state_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .candidate_pin = std::vector<std::uint32_t>(n, kSentinel),
        .head_row = std::vector<std::uint32_t>(n, kSentinel),
        .index_perm0 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm1 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .index_perm2 = std::vector<std::uint32_t>(n * kListWidth, kListWidth),
        .ranges2 = std::vector<std::uint32_t>(2 * n, 0),
        .ranges1 = std::vector<std::uint32_t>(2 * n, 0),
        .block_ranges1 = std::vector<std::uint32_t>(2 * n, 0),
        .partner_rows2 = std::vector<std::uint32_t>(n, kSentinel),
        .state_src2 = std::vector<std::uint32_t>(static_cast<std::size_t>(table.state_slots()), kSentinel),
        .kv_start2 = {u32(std::max(min_s, 0) * stride2)},
        .kv_start1 = {u32(std::max(min_s, 0) * stride1)},
    };
    for (int s = 0; s < N; ++s) {
        const auto u = static_cast<std::size_t>(s);
        if (first[u] >= 0) {
            t.state_src2[2 * u] = u32(first[u]);
        }
    }
    for (int i = 0; i < R; ++i) {
        const auto row = static_cast<std::size_t>(i);
        std::uint32_t* slots = &t.window_slots[row * window];
        const std::array<std::uint32_t*, 3> perms{
            &t.index_perm0[row * kListWidth], &t.index_perm1[row * kListWidth], &t.index_perm2[row * kListWidth]};
        if (i >= rows) {
            slots[0] = 0;  // as v1's padding rows
            for (std::uint32_t* perm : perms) {
                perm[0] = 0;
            }
            continue;
        }
        const int s = session_of(i);
        const auto u = static_cast<std::size_t>(s);
        const std::int64_t p = position_of(i);
        const bool session_last = i == last[u];
        const std::int64_t ring = table.session_ring_offset(s);
        const std::int64_t base2 = s * stride2, base1 = s * stride1;
        t.positions[row] = u32(p);
        t.group_pos2[row] = u32(p - p % 2);
        t.visible2[row] = u32(base2 + (p + 1) / 2);
        t.visible1[row] = u32(base1 + p + 1);
        for (std::int64_t q = std::max<std::int64_t>(0, p - window + 1); q <= p; ++q) {
            *slots++ = u32(ring + q % S);
        }
        // As v1's: c counts the Session's own visible compressed rows, unfolded.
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
        t.window_rows[row] = u32(ring + p % S);
        if (p % 2 == 1 || session_last) {  // the deferral of v1, per Session
            t.compressed_rows2[row] = u32(base2 + p / 2);
        }
        t.compressed_rows1[row] = u32(base1 + p);
        t.candidate_pin[row] = u32((base1 + p) / kCandidateBlock);
        if (session_last && p % 2 == 0) {
            t.state_rows2[row] = u32(std::int64_t{2} * s);
        }
        if (i == rows - 1) {
            t.head_row[row] = 0;
        }
        const std::int64_t P = position_of(last[u]);
        t.ranges2[2 * row] = u32(base2);
        t.ranges2[2 * row + 1] = u32((P + 1) / 2);
        t.ranges1[2 * row] = u32(base1);
        t.ranges1[2 * row + 1] = u32(P + 1);
        t.block_ranges1[2 * row] = u32(base1 / kCandidateBlock);
        t.block_ranges1[2 * row + 1] = u32(stride1 / kCandidateBlock);
        if (i + 1 < rows && session_of(i + 1) == s) {
            t.partner_rows2[row] = u32(i + 1);
        }
    }
    return t;
}

HostStepTables compute(
    const LayerTable& table,
    std::int64_t start_pos,
    int rows,
    std::span<const std::int32_t> sessions,
    std::span<const std::int64_t> positions,
    int R) {
    if (table.sessions() > 1 && R == 32) {
        if (rows < 0 || rows > R) {
            throw std::invalid_argument("step tables: rows must be in [0, R]");
        }
        return compute_folded(table, start_pos, rows, sessions, positions, R);
    }
    if (positions.empty()) {
        return compute_v1(table, start_pos, rows, R);
    }
    for (const std::int32_t s : sessions.first(static_cast<std::size_t>(rows))) {
        if (s < 0 || s >= table.sessions()) {
            throw std::invalid_argument(
                "step tables: session " + std::to_string(s) + " is outside [0, " + std::to_string(table.sessions()) +
                ")");
        }
    }
    return compute_v1(table, positions[0], rows, R);
}

}  // namespace

HostStepTables compute_step_tables(const LayerTable& table, const Step& step, int R) {
    const std::size_t rows = step.tokens.size();
    if (R < 1 || rows > static_cast<std::size_t>(R)) {
        throw std::invalid_argument("step tables: rows must be in [0, R]");
    }
    if (step.positions.empty()) {
        return compute(table, step.start_pos, static_cast<int>(rows), {}, {}, R);
    }
    if (step.sessions.size() < rows || step.positions.size() < rows) {
        throw std::invalid_argument("step tables: per-row sessions and positions need an entry per row");
    }
    return compute(table, step.start_pos, static_cast<int>(rows), step.sessions, step.positions, R);
}

HostStepTables compute_step_tables(const LayerTable& table, std::int64_t start_pos, int rows, int R) {
    return compute(table, start_pos, rows, {}, {}, R);
}

HostStepTables zero_step_tables(int R, int sessions) {
    const auto n = static_cast<std::size_t>(R);
    const std::vector<std::uint32_t> row(n, 0), lists(n * kListWidth, 0);
    const bool rows_tables = sessions > 1 && R == 32;
    const std::vector<std::uint32_t> pairs(rows_tables ? 2 * n : 0, 0);
    return HostStepTables{
        .R = R,
        .positions = row,
        .group_pos2 = row,
        .window_slots = std::vector<std::uint32_t>(n * kWindow, 0),
        .visible2 = row,
        .visible1 = row,
        .valid_len2 = {0},
        .valid_len1 = {0},
        .window_rows = row,
        .compressed_rows2 = row,
        .compressed_rows1 = row,
        .state_rows2 = row,
        .candidate_pin = row,
        .head_row = row,
        .index_perm0 = lists,
        .index_perm1 = lists,
        .index_perm2 = lists,
        .ranges2 = pairs,
        .ranges1 = pairs,
        .block_ranges1 = pairs,
        .partner_rows2 = rows_tables ? row : std::vector<std::uint32_t>{},
        .state_src2 = std::vector<std::uint32_t>(rows_tables ? 2 * static_cast<std::size_t>(sessions) : 0, 0),
        .kv_start2 = rows_tables ? std::vector<std::uint32_t>{0} : std::vector<std::uint32_t>{},
        .kv_start1 = rows_tables ? std::vector<std::uint32_t>{0} : std::vector<std::uint32_t>{},
    };
}

std::uint32_t changed_tables(const HostStepTables& last, const HostStepTables& next) {
    std::uint32_t mask = 0;
    for (std::size_t i = 0; i < kStepTables; ++i) {
        if (last.*kStepTableMembers[i] != next.*kStepTableMembers[i]) {
            mask |= 1U << i;
        }
    }
    return mask;
}

StepTables::StepTables(ttnn::MeshDevice& device, int R, int sessions) :
    device_(&device), R_(R), rows_tables_(sessions > 1 && R == 32) {
    if (R < 1) {
        throw std::invalid_argument("step tables: R must be positive");
    }
    if (sessions < 1 || sessions > kMaxSessions) {
        throw std::invalid_argument(
            "step tables: sessions " + std::to_string(sessions) + " outside [1, " + std::to_string(kMaxSessions) + "]");
    }
    const auto r = static_cast<std::uint32_t>(R);
    const std::array<std::vector<std::uint32_t>, kStepTables> shapes{{
        {1, r},
        {1, r},
        {1, 1, r, kWindow},
        {r},
        {r},
        {1, 1},
        {1, 1},
        {r},
        {r},
        {r},
        {r},
        {r},
        {r},
        {1, 1, r, kListWidth},
        {1, 1, r, kListWidth},
        {1, 1, r, kListWidth},
        {r, 2},
        {r, 2},
        {r, 2},
        {r},
        {2 * static_cast<std::uint32_t>(sessions)},
        {1, 1},
        {1, 1},
    }};
    for (std::size_t i = 0; i < (rows_tables_ ? kStepTables : kV1StepTables); ++i) {
        tensors_[i] = zero_table(device, shapes[i]);
    }
    last_ = zero_step_tables(R, sessions);
}

const ttnn::Tensor& StepTables::index_perm(int ratio) const {
    if (ratio < 0 || ratio > 2) {
        throw std::invalid_argument("step tables: no index_perm for ratio " + std::to_string(ratio));
    }
    return tensors_[13 + static_cast<std::size_t>(ratio)];
}

const ttnn::Tensor& StepTables::rows_table(std::size_t i) const {
    if (!rows_tables_) {
        throw std::logic_error(
            "step tables: " + std::string(kStepTableNames.at(i)) + " is allocated at several Sessions for R 32 only");
    }
    return tensors_.at(i);
}

const ttnn::Tensor& StepTables::ranges(int ratio) const {
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("step tables: no ranges for ratio " + std::to_string(ratio));
    }
    return rows_table(ratio == 2 ? 16 : 17);
}

const ttnn::Tensor& StepTables::block_ranges1() const { return rows_table(18); }
const ttnn::Tensor& StepTables::partner_rows2() const { return rows_table(19); }
const ttnn::Tensor& StepTables::state_src2() const { return rows_table(20); }

const ttnn::Tensor& StepTables::kv_start(int ratio) const {
    if (ratio != 1 && ratio != 2) {
        throw std::invalid_argument("step tables: no kv_start for ratio " + std::to_string(ratio));
    }
    return rows_table(ratio == 2 ? 21 : 22);
}

std::size_t StepTables::write(const HostStepTables& t) {
    if (t.R != R_) {
        throw std::invalid_argument("step tables: tables for R " + std::to_string(t.R) + ", not " + std::to_string(R_));
    }
    for (std::size_t i = kV1StepTables; i < kStepTables && !rows_tables_; ++i) {
        if (!(t.*kStepTableMembers[i]).empty()) {
            throw std::invalid_argument(
                "step tables: " + std::string(kStepTableNames[i]) + " has no tensor at one Session or R " +
                std::to_string(R_));
        }
    }
    const std::uint32_t changed = changed_tables(last_, t);
    std::size_t writes = 0;
    for (std::size_t i = 0; i < kStepTables; ++i) {
        if (((changed >> i) & 1U) == 0) {
            continue;
        }
        const std::vector<std::uint32_t>& host = t.*kStepTableMembers[i];
        write_whole(*device_, host, tensors_[i]);
        last_.*kStepTableMembers[i] = host;
        ++writes;
    }
    start_pos_ = t.start_pos;
    return writes;
}

namespace {

[[noreturn]] void step_fail(const std::string& what) { throw std::invalid_argument("step: " + what); }

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::Decode: return "decode";
        case Mode::Prefill: return "prefill";
        case Mode::Score: return "score";
    }
    return "?";
}

// v1's step: every row Session 0, at start_pos + i, in the step's mode.
void check_uniform_step(const Step& step, std::int64_t position, const Config& config) {
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    switch (step.mode) {
        case Mode::Decode:
            if (rows != 1) {
                step_fail("a decode step has 1 row, not " + std::to_string(rows));
            }
            break;
        case Mode::Score:
            if (rows > 16) {
                step_fail("a score window has at most 16 rows, not " + std::to_string(rows));
            }
            break;
        case Mode::Prefill:
            if (rows > sweep_rows(config)) {
                step_fail(
                    std::to_string(rows) + " rows exceed " +
                    (sweep_rows(config) > config.chunk_tokens ? "sweep_tokens" : "chunk_tokens"));
            }
            break;
    }
    if (step.start_pos != 0 && step.start_pos != position) {
        step_fail("start_pos " + std::to_string(step.start_pos) + " is neither 0 nor " + std::to_string(position));
    }
    if (step.start_pos + rows > config.context_length) {
        step_fail("rows past context_length");
    }
}

// The per-row rules 1-7 of docs/architecture.md § 8.2.4, in one pass over the rows and without allocation.
void check_row_step(const Step& step, std::span<const std::int64_t> session_positions, const Config& config) {
    const std::size_t rows = step.tokens.size();
    // Rule 1.
    if (step.sessions.size() != rows || step.positions.size() != rows || step.modes.size() != rows) {
        step_fail(
            "per-row fields sessions, positions and modes need " + std::to_string(rows) + " entries each, not " +
            std::to_string(step.sessions.size()) + ", " + std::to_string(step.positions.size()) + " and " +
            std::to_string(step.modes.size()));
    }
    if (!step.logit_rows.empty() && step.logit_rows.size() != rows) {
        step_fail(
            "per-row field logit_rows needs 0 or " + std::to_string(rows) + " entries, not " +
            std::to_string(step.logit_rows.size()));
    }
    for (std::uint8_t marked : step.logit_rows) {
        if (marked > 1) {
            step_fail("logit_rows entry " + std::to_string(marked) + " is neither 0 nor 1");
        }
    }

    std::array<std::int64_t, kMaxSessions> count{};
    std::array<std::size_t, kMaxSessions> last_row{};
    std::array<std::int64_t, kMaxSessions> last_pos{};
    std::array<Mode, kMaxSessions> mode{};
    int sessions = 0;
    for (std::size_t i = 0; i < rows; ++i) {
        const int s = step.sessions[i];
        const std::int64_t p = step.positions[i];
        const Mode m = step.modes[i];
        const auto row = [i] { return "row " + std::to_string(i); };  // built on failure only
        // Rule 2.
        if (s < 0 || s >= config.sessions) {
            step_fail(
                row() + "'s session " + std::to_string(s) + " is outside [0, " + std::to_string(config.sessions) + ")");
        }
        const auto u = static_cast<std::size_t>(s);
        // Rules 3 and 4 (the mode).
        if (count[u] == 0) {
            ++sessions;
            if (p != session_positions[u] && p != 0) {
                step_fail(
                    "session " + std::to_string(s) + " starts at " + std::to_string(p) + ", neither its position " +
                    std::to_string(session_positions[u]) + " nor 0");
            }
            mode[u] = m;
        } else {
            if (last_row[u] + 1 != i) {
                step_fail("session " + std::to_string(s) + "'s rows are not contiguous at " + row());
            }
            if (p != last_pos[u] + 1) {
                step_fail("session " + std::to_string(s) + "'s positions are not consecutive at " + row());
            }
            if (m != mode[u]) {
                step_fail(
                    "session " + std::to_string(s) + " has two modes, " + mode_name(mode[u]) + " and " + mode_name(m));
            }
        }
        // Rule 6.
        if (p < 0 || p + 1 > config.context_length) {
            step_fail(row() + " at position " + std::to_string(p) + " is past context_length");
        }
        ++count[u];
        last_row[u] = i;
        last_pos[u] = p;
    }
    // Rule 4 (the row counts).
    for (std::size_t s = 0; s < static_cast<std::size_t>(config.sessions); ++s) {
        const auto session = [s] { return "session " + std::to_string(s); };
        if (count[s] == 0) {
            continue;
        }
        if (mode[s] == Mode::Decode && count[s] != 1) {
            step_fail(session() + ": a decode part has 1 row, not " + std::to_string(count[s]));
        }
        if (mode[s] == Mode::Score && count[s] > 16) {
            step_fail(session() + ": a score window has at most 16 rows, not " + std::to_string(count[s]));
        }
        const std::int64_t prefill_max = sessions > 1 ? 32 : sweep_rows(config);
        if (mode[s] == Mode::Prefill && count[s] > prefill_max) {
            step_fail(
                session() + ": a prefill of " + std::to_string(count[s]) + " rows exceeds " +
                std::to_string(prefill_max));
        }
    }
    // Rule 5.
    if (rows > 32 && sessions > 1) {
        step_fail("more than 32 rows need one Session, not " + std::to_string(sessions));
    }
    // Rule 7.
    if (!step.logit_rows.empty() && step.logits != Logits::All) {
        step_fail("logit_rows need Logits::All");
    }
    if (step.logits == Logits::Last && sessions > 1) {
        step_fail("Logits::Last needs one Session, not " + std::to_string(sessions));
    }
    if (step.start_pos != step.positions[0]) {
        step_fail(
            "start_pos " + std::to_string(step.start_pos) + " is not row 0's position " +
            std::to_string(step.positions[0]));
    }
    if (step.mode != step.modes[0]) {
        step_fail(std::string("mode ") + mode_name(step.mode) + " is not row 0's mode " + mode_name(step.modes[0]));
    }
}

}  // namespace

int check_step(const Step& step, std::span<const std::int64_t> positions, const Config& config, int vocab_size) {
    if (config.sessions < 1 || config.sessions > kMaxSessions ||
        positions.size() != static_cast<std::size_t>(config.sessions)) {
        step_fail(
            std::to_string(positions.size()) + " Session positions for " + std::to_string(config.sessions) +
            " sessions");
    }
    const auto rows = static_cast<std::int64_t>(step.tokens.size());
    if (rows < 1) {
        step_fail("no rows");
    }
    if (step.sessions.empty() && step.positions.empty() && step.modes.empty() && step.logit_rows.empty()) {
        check_uniform_step(step, positions[0], config);
    } else {
        check_row_step(step, positions, config);
    }
    for (std::int32_t token : step.tokens) {
        if (token < 0 || token >= vocab_size) {
            step_fail("token " + std::to_string(token) + " outside the vocabulary");
        }
    }
    const int R = step_shape(rows, config.chunk_tokens);
    if (step.logits == Logits::All && R != 32) {
        step_fail("Logits::All needs the 32-row shape");
    }
    if (step.full_from != 0) {  // prefill.layer_skip's variant (a): a whole chunk before the prompt's tail
        const auto fail = [&](const std::string& why) {
            step_fail("full_from " + std::to_string(step.full_from) + " of " + std::to_string(rows) + " rows: " + why);
        };
        if (step.full_from != static_cast<std::size_t>(rows)) {
            fail("0 or the step's rows");
        }
        if (!config.layer_skip) {
            fail("needs Config::layer_skip");
        }
        const bool prefill =
            step.modes.empty()
                ? step.mode == Mode::Prefill
                : std::all_of(step.modes.begin(), step.modes.end(), [](Mode m) { return m == Mode::Prefill; });
        if (!prefill) {
            fail("needs Prefill rows only");
        }
        if (step.logits != Logits::None) {
            fail("needs Logits::None");
        }
        if (R == 32) {
            fail("needs a chunk step (over 32 rows)");
        }
        if (rows > R) {
            fail("not in a Prefill Sweep");
        }
    }
    return R;
}

std::vector<SweepChunk> sweep_chunks(const Step& step, int R) {
    if (R < 1) {
        throw std::invalid_argument("sweep_chunks: R must be at least 1");
    }
    const auto n = static_cast<int>(step.tokens.size());
    const auto sub = [](auto span, int first, int rows) {
        return span.empty() ? span : span.subspan(static_cast<std::size_t>(first), static_cast<std::size_t>(rows));
    };
    std::vector<SweepChunk> out;
    for (int first = 0; first < n; first += R) {
        const int rows = std::min(R, n - first);
        const bool last = first + rows == n;
        out.push_back(SweepChunk{
            .step =
                Step{
                    .mode = step.modes.empty() ? step.mode : step.modes[static_cast<std::size_t>(first)],
                    .tokens = sub(step.tokens, first, rows),
                    .start_pos = step.positions.empty() ? step.start_pos + first
                                                        : step.positions[static_cast<std::size_t>(first)],
                    .logits = last ? step.logits : Logits::None,
                    .sessions = sub(step.sessions, first, rows),
                    .positions = sub(step.positions, first, rows),
                    .modes = sub(step.modes, first, rows),
                    .logit_rows = sub(step.logit_rows, first, rows)},
            .first_row = first,
            .rows = rows});
    }
    return out;
}

std::vector<int> restarted_sessions(const Step& step) {
    if (step.sessions.empty()) {
        return step.start_pos == 0 ? std::vector<int>{0} : std::vector<int>{};
    }
    std::vector<int> out;
    std::vector<bool> seen;
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        const auto s = static_cast<std::size_t>(step.sessions[i]);
        if (s >= seen.size()) {
            seen.resize(s + 1, false);
        }
        if (!seen[s]) {
            seen[s] = true;
            if (step.positions[i] == 0) {
                out.push_back(static_cast<int>(s));
            }
        }
    }
    return out;
}

void advance_positions(const Step& step, std::span<std::int64_t> positions) {
    if (step.sessions.empty()) {
        positions[0] = step.start_pos + static_cast<std::int64_t>(step.tokens.size());
        return;
    }
    for (std::size_t i = 0; i < step.tokens.size(); ++i) {
        positions[static_cast<std::size_t>(step.sessions[i])] = step.positions[i] + 1;
    }
}

}  // namespace ttiom::dense
