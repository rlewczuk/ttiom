// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/points.hpp"
#include "ttiom/dense/layer_stack.hpp"

// The test-only eager mode: probes and overrides at the points RUNTIME and the stages publish, and direct
// access to the cache.* state. Values are a step's valid rows, row-major; a width flattens the point's
// trailing dims. All device traffic is on CQ0 and finishes before the call returns. In a Prefill Sweep a point
// fires once per chunk: a probe holds each chunk's first read in chunk order, so the step's rows, and an override of
// the step's rows gives each chunk its own (one of a point's own rows, e.g. the head's last row, as it is).
namespace ttiom::dense {

// A point whose device form differs from the golden form: an int32 index list through the two functions, or a
// floating point at hc::kColumnPitch (HC's mixes: golden column c is device column 32c, the other device columns of
// a valid row written 0 by an override; hc::to_columns and from_columns).
struct PointMap {
    int golden_width;  // 640 for attn.topk, 4 or 16 for the mixes
    std::function<void(std::span<const std::int32_t> device_row, std::span<std::int32_t> golden_row)> to_golden;
    std::function<void(std::span<const std::int32_t> golden_row, std::span<std::int32_t> device_row)> from_golden;
    int column_pitch = 0;  // hc::kColumnPitch: a floating point's map, the functions unused; any other > 0 throws
};

class EagerMode : public PointSink {
public:
    void probe(std::string name, int layer);  // kept until clear()
    void override(std::string name, int layer, std::vector<float> values, bool required = true);
    void override(std::string name, int layer, std::vector<std::int32_t> values, bool required = true);
    void only_layer(std::optional<int> layer);                              // runs_layer(L) = !layer || L == *layer
    std::span<const float> probed(std::string_view name, int layer) const;  // std::out_of_range if not read
    std::span<const std::int32_t> probed_indices(std::string_view name, int layer) const;
    void clear();  // probes, overrides, results, only_layer

    // Takes the overrides set since the last step_begin, dropping the previous run's (a run that threw);
    // std::invalid_argument for an override that is empty or not a multiple of the step's rows.
    void step_begin(const Step&) override;
    bool runs_layer(int layer) const override;
    // std::invalid_argument for an override of the wrong size or value kind, or a dtype it cannot convert.
    void at_point(std::string_view name, int layer, ttnn::Tensor&, int rows, const PointMap*) override;
    void chunk_begin(int first_row) override;
    // Drops the overrides; then std::logic_error naming the required ones no point reached.
    void step_end() override;

private:
    using Key = std::pair<std::string, int>;
    using Values = std::variant<std::vector<float>, std::vector<std::int32_t>>;
    struct Override {
        Values values;
        bool required = true;
        bool reached = false;
    };

    std::set<Key> probes_;
    std::map<Key, Override> pending_;  // set for the next run
    std::map<Key, Override> active_;   // the current run's
    std::map<Key, Values> results_;    // the step's first reads
    std::optional<int> only_layer_;
    // The step's rows, and in a Prefill Sweep the bound chunk's first row and the (point, chunk) pairs read.
    std::size_t step_rows_ = 0;
    bool sweep_ = false;
    int first_row_ = 0;
    std::set<std::pair<Key, int>> chunk_reads_;
};

namespace testing {

void set_eager(LayerStack&, EagerMode*);  // null: normal path

// The cache.* state by layer (PROBES spec § State access) of Session 0; between steps, blocking on CQ0, fp32 on the
// host. window: positions q in [max(0, position() - S), position()), at row ring_base + q mod S (S: Session 0's ring
// slots), width 512; compressed (512) and index_key (128): Session 0's region of the layer's KV source (its stride
// rows); compressor: slots 0-1 of a ratio-2
// KV source, width 1024 (kv ‖ score). std::invalid_argument for a layer without the state or a size that is
// not a multiple of the width; std::out_of_range for rows or positions outside it.
// NOLINTNEXTLINE(performance-enum-size): the Spec's declaration
enum class State { window, compressed, index_key, compressor };
std::vector<float> read_state(LayerStack&, State, int layer, std::int64_t first, std::int64_t count);
void write_state(LayerStack&, State, int layer, std::int64_t first, std::span<const float> rows);

}  // namespace testing

}  // namespace ttiom::dense
