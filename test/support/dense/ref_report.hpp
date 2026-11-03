// SPDX-License-Identifier: Apache-2.0
//
// REF's measured gap to the GPU, from refdata/reports/ref-<commit>/<mode>-<set>.json
// (docs/REFDATA.md § Noise floor), for the dense tests to print beside the device's.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "metrics.hpp"

namespace ttiom::test::dense {

struct RefPoint {
    double rel_l2, max_abs, identical;
};
struct RefLogits {
    std::int64_t positions;
    double mean_kl, max_kl, top1;
};

class RefReport {
public:
    // nullopt where REF has no such run; mode as REF names it ("per-layer", "forced").
    static std::optional<RefReport> open(std::string_view set, std::string_view mode);
    // A float point of the prefill (decode_step nullopt) or a decode step; nullopt where absent.
    std::optional<RefPoint> point(std::optional<int> decode_step, int layer, std::string_view point) const;
    // The decode step with the largest rel_l2.
    std::optional<RefPoint> decode_max(int layer, std::string_view point) const;
    // KL and top-1 over the prefill's or the decode steps' positions; nullopt when there are none.
    std::optional<RefLogits> logits(bool decode) const;
    // The report's `sets` for a set point (attn.topk, router.picks, indexer.candidates) and layer.
    std::optional<SetStats> sets(std::string_view point, int layer) const;

private:
    explicit RefReport(nlohmann::json report) : report_(std::move(report)) {}
    nlohmann::json report_;
};

// "<what>: rel_l2 %.3e max_abs %.3e pcc %.6f | REF rel_l2 %.3e max_abs %.3e", or "| REF —" without REF's number.
std::string report_line(std::string_view what, const Metrics& device, const std::optional<RefPoint>& ref);

}  // namespace ttiom::test::dense
