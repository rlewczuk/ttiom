// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/layer_table.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/ops/row_write.hpp"

namespace ttiom::dense {

inline constexpr std::uint32_t kSentinel = 0xFFFFFFFF;  // write_rows' skip value and sparse_sdpa's tail (E1)
static_assert(kSentinel == ttiom::ops::skip_row);

// An attention index list (ATTN spec § Index lists): 128 window entries | 512 compressed ones, gathered from a
// source row that adds one sentinel column.
inline constexpr int kCompressedTopk = 512;
inline constexpr int kListWidth = kWindow + kCompressedTopk;  // 640
inline constexpr int kSourceWidth = kListWidth + 1;           // 641: the sentinel column last
inline constexpr int kCandidateBlock = 8;                     // candidate_block_size (model.py 584-611)

// One step's tables on the host, R entries per row. Row i < rows is at position p = start_pos + i; the
// rest are padding. Targets are kSentinel for padding rows and rows that must not write.
struct HostStepTables {
    int R = 0, rows = 0;
    std::int64_t start_pos = 0;
    std::vector<std::uint32_t> positions;         // [R] p; padding 0
    std::vector<std::uint32_t> group_pos2;        // [R] p - p mod 2, the RoPE position of a ratio-2 latent
    std::vector<std::uint32_t> window_slots;      // [R, kWindow] slots of max(0, p-127) .. p, then kSentinel
    std::vector<std::uint32_t> visible2;          // [R] (p + 1) div 2; padding 0
    std::vector<std::uint32_t> visible1;          // [R] p + 1; padding 0
    std::vector<std::uint32_t> valid_len2;        // [1] (start_pos + rows) div 2
    std::vector<std::uint32_t> valid_len1;        // [1] start_pos + rows
    std::vector<std::uint32_t> window_rows;       // [R] p mod S
    std::vector<std::uint32_t> compressed_rows2;  // [R] p div 2 at odd p, or at the step's last row
    std::vector<std::uint32_t> compressed_rows1;  // [R] p
    std::vector<std::uint32_t> state_rows2;       // [R] slot 0 from the last row at an even p
    std::vector<std::uint32_t> candidate_pin;     // [R] (visible1 - 1) div 8, the block of p; kSentinel at visible1 0
    std::vector<std::uint32_t> head_row;          // [R] 0 at the step's last row: the head's row of it
    // [R, kListWidth] source columns of the index list, per compress ratio 0, 1, 2: a valid row's w = min(128,
    // p + 1) window columns 0 .. w-1, then c = min(512, visible) compressed columns 128 .. 128+c-1 (none for
    // ratio 0), then the sentinel column; a padding row column 0 (a real slot), then the sentinel column.
    std::vector<std::uint32_t> index_perm0, index_perm1, index_perm2;
};

// The 16 tables in StepTables' order, which the bits of changed_tables() follow.
inline constexpr std::size_t kStepTables = 16;
using TableMember = std::vector<std::uint32_t> HostStepTables::*;
inline constexpr std::array<TableMember, kStepTables> kStepTableMembers{
    &HostStepTables::positions,
    &HostStepTables::group_pos2,
    &HostStepTables::window_slots,
    &HostStepTables::visible2,
    &HostStepTables::visible1,
    &HostStepTables::valid_len2,
    &HostStepTables::valid_len1,
    &HostStepTables::window_rows,
    &HostStepTables::compressed_rows2,
    &HostStepTables::compressed_rows1,
    &HostStepTables::state_rows2,
    &HostStepTables::candidate_pin,
    &HostStepTables::head_row,
    &HostStepTables::index_perm0,
    &HostStepTables::index_perm1,
    &HostStepTables::index_perm2};
inline constexpr std::array<std::string_view, kStepTables> kStepTableNames{
    "positions",
    "group_pos2",
    "window_slots",
    "visible2",
    "visible1",
    "valid_len2",
    "valid_len1",
    "window_rows",
    "compressed_rows2",
    "compressed_rows1",
    "state_rows2",
    "candidate_pin",
    "head_row",
    "index_perm0",
    "index_perm1",
    "index_perm2"};

// The tables as StepTables allocates them: every entry 0.
HostStepTables zero_step_tables(int R);

// Bit i set: table i of `next` differs from `last` (its contents or its size).
std::uint32_t changed_tables(const HostStepTables& last, const HostStepTables& next);

// Throws std::invalid_argument unless 0 <= rows <= R, rows + kWindow - 1 <= ring_slots() (no write overruns a
// slot the step reads) and 0 <= start_pos, start_pos + rows <= context_length.
HostStepTables compute_step_tables(const LayerTable&, std::int64_t start_pos, int rows, int R);

// A step's shape R: 32 when rows <= 32, else chunk_tokens (docs/architecture.md § 3.1).
inline int step_shape(std::int64_t rows, int chunk_tokens) { return rows <= 32 ? 32 : chunk_tokens; }

// Returns step_shape(rows, config.chunk_tokens). positions[s] is Session s's next position; its size must be
// config.sessions. Throws std::invalid_argument for a step DENSE does not run: v1's checks with empty per-row
// fields (at Session 0's position), else the per-row rules of docs/architecture.md § 8.2.4.
int check_step(const Step&, std::span<const std::int64_t> positions, const Config&, int vocab_size);

// One Session at `position`.
inline int check_step(const Step& step, std::int64_t position, const Config& config, int vocab_size) {
    return check_step(step, std::span<const std::int64_t>(&position, 1), config, vocab_size);
}

// One shape's step tables on the device: u32 ROW_MAJOR, DRAM interleaved, allocated zero-filled, shaped as
// TABLES spec § Step tables; window_slots holds kWindow entries per row.
class StepTables {
public:
    StepTables(ttnn::MeshDevice&, int R);

    // Transfer P: each tensor whose host table differs from the one last written to it (at first the zero-filled
    // allocation) is written whole, on CQ0, non-blocking; the rest already hold their bytes. Throws
    // std::invalid_argument for tables of another shape. Returns the number of writes (0 to 16).
    std::size_t write(const HostStepTables&);

    int R() const { return R_; }
    const ttnn::Tensor& positions() const { return tensors_[0]; }         // [1, R]
    const ttnn::Tensor& group_pos2() const { return tensors_[1]; }        // [1, R]
    const ttnn::Tensor& window_slots() const { return tensors_[2]; }      // [1, 1, R, kWindow]
    const ttnn::Tensor& visible2() const { return tensors_[3]; }          // [R]
    const ttnn::Tensor& visible1() const { return tensors_[4]; }          // [R]
    const ttnn::Tensor& valid_len2() const { return tensors_[5]; }        // [1, 1]
    const ttnn::Tensor& valid_len1() const { return tensors_[6]; }        // [1, 1]
    const ttnn::Tensor& window_rows() const { return tensors_[7]; }       // [R]
    const ttnn::Tensor& compressed_rows2() const { return tensors_[8]; }  // [R]
    const ttnn::Tensor& compressed_rows1() const { return tensors_[9]; }  // [R]
    const ttnn::Tensor& state_rows2() const { return tensors_[10]; }      // [R]
    const ttnn::Tensor& candidate_pin() const { return tensors_[11]; }    // [R]
    const ttnn::Tensor& head_row() const { return tensors_[12]; }         // [R]
    const ttnn::Tensor& index_perm(int ratio) const;                      // [1, 1, R, kListWidth]
    std::int64_t start_pos() const { return start_pos_; }                 // of the tables last written (host only)

private:
    ttnn::MeshDevice* device_;
    int R_;
    std::array<ttnn::Tensor, kStepTables> tensors_;  // in kStepTableMembers' order
    HostStepTables last_;                            // what each tensor holds
    std::int64_t start_pos_ = 0;
};

}  // namespace ttiom::dense
