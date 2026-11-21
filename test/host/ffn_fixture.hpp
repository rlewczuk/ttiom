// SPDX-License-Identifier: Apache-2.0

#pragma once

// The synthetic model of the ffn and determinism suites: 4 layers with the real
// dimensions and 64 experts, one per type pairing of the fixture layers, plus the
// fp64 oracle of the Cold Expert FFN.

#include <cstddef>
#include <vector>

#include "host/expert_weights.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom::test::host {

inline constexpr int hidden = 5120;
inline constexpr int inter = 2304;
inline constexpr int n_experts = 64;

struct Pairing {
    int gate_up;  // type id of gate and up
    int down;
};

// Layer i of the synthetic model: the types of ISTA layers 0, 17, 23 and 25.
extern const Pairing pairings[4];

class SyntheticModel {
public:
    static const SyntheticModel& get();  // built once per process (≈ 2.9 GB)

    ttiom::host::detail::ExpertSource source() const;
    const ttiom::gguf::Reader& metadata() const { return metadata_; }

private:
    SyntheticModel();
    ttiom::gguf::Reader metadata_;
    std::vector<std::byte> buffers_[4][3];
    std::vector<IstaExperts> experts_;
    std::vector<const std::byte*> data_;  // experts_[i]'s first byte
};

struct Batch {
    int n_rows = 0;
    std::vector<float> x;  // n_rows × hidden
    std::vector<ttiom::host::ColdPick> picks;
};

// The batch builders' experts default to the 64 of SyntheticModel; RecordModel's tests pass its 16.
// 1 row with 6 distinct experts.
Batch decode_batch(std::uint64_t seed, double x_scale, int experts = n_experts);
// 512 rows; expert e has e + 1 rows (1 to 64), no row more than 6 picks, and row 511
// has none. The picks are shuffled.
Batch prefill_batch(std::uint64_t seed, double x_scale);
// 512 rows; each of experts (≤ 16) has 1 to 64 rows (expert 0: 1, expert e ≥ 1: 4e + 4), no row more than 6 picks,
// and row 511 has none. The picks are shuffled.
Batch spread_batch(std::uint64_t seed, double x_scale, int experts);
// 300 rows; expert 9 has 260 of them, a second tiled window of 4 rows, and every row
// has one more pick of another expert. The picks are shuffled.
Batch skewed_batch(std::uint64_t seed, double x_scale, int experts = n_experts);
// 32 rows, row i in group i, 6 distinct experts each: rows 0-11 pick expert 5 and 5 others,
// rows 12-31 6 experts other than 5.
Batch groups_batch(std::uint64_t seed, double x_scale, int experts = n_experts);
// n_rows rows, each with the single pick of expert.
Batch one_expert_batch(std::uint64_t seed, double x_scale, int n_rows, int expert);

struct OracleFfn {
    std::vector<double> y;  // n_rows × hidden
    double gate_over = 0;   // fraction of gate values > 10, before the clamp
    double up_over = 0;     // fraction of up values with |up| > 10
};

// Spec § Test data: x and h (rounded to fp32) quantized with quantize_row_q8_K_ref,
// everything else in fp64, rows summed in ascending expert ID.
OracleFfn oracle_ffn(int layer, const Batch& batch);

// Per-row relative L2 of y against the oracle over the rows with picks: mean and max.
struct RowErrors {
    double mean = 0;
    double max = 0;
    bool empty_rows_zero = true;  // every row without picks is exactly 0
};
RowErrors row_errors(const std::vector<float>& y, const OracleFfn& want, const Batch& batch);

}  // namespace ttiom::test::host
