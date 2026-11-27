// SPDX-License-Identifier: Apache-2.0

#include "engine/hardware_defaults.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

namespace ttiom::engine {

// 005-SSD-STREAMING/FINAL-BENCH's selection (docs/engine.md § Hardware defaults, docs/PERF.md § SSD-Streaming
// matrix): MXFP4 in every row but (8 cores, top), where IQ2_XS passes the KL gate (median 0.0804 ≤ 0.0808; 0.0813 at
// 16 cores); MXFP4 takes chunk 2,048 with an 8,192-row sweep everywhere, IQ2_XS too where records stay Offline, and at
// the top cap (all resident) chunk 2,048 at 8 cores and 4,096 at 16 with prefill.layer_skip. The top rows' cap is the
// "auto" cap at RLIMIT_MEMLOCK 160 GiB. No 64 GiB rows (user, 2026-11-27: configurations under 128 GB are not
// targets): smaller caps take the 128 GiB rows, whose values the 64 GiB selection matched. Values every row shares are
// built-in defaults (placement.policy tiered, placement.tiered.swap_io_budget 4 MiB).
const std::vector<HardwareRow>& hardware_rows() {
    static const std::vector<HardwareRow> rows = [] {
        using Values = std::vector<std::pair<std::string, nlohmann::json>>;
        const auto values = [](int chunk, int sweep_tokens, bool layer_skip) {
            return Values{
                {"prefill.chunk_tokens", chunk},
                {"prefill.sweep_tokens", sweep_tokens},
                {"prefill.layer_skip", layer_skip}};
        };
        // One row per measured (cores, cap), as docs/engine.md § Hardware defaults lists them.
        const auto row =
            [](int cores, std::uint64_t gib, std::string name, std::string form, Values mxfp4, Values iq2_xs) {
                return HardwareRow{
                    .cores = cores,
                    .cap_mib = gib * 1024,
                    .name = std::move(name),
                    .form = std::move(form),
                    .forms = {
                        {.form = "mxfp4", .values = std::move(mxfp4)},
                        {.form = "iq2_xs", .values = std::move(iq2_xs)}}};
            };
        return std::vector<HardwareRow>{
            //  cores, cap GiB, name, host.form, MXFP4's values, IQ2_XS's values
            row(8, 128, "8c-128", "mxfp4", values(2048, 8192, false), values(2048, 8192, false)),
            row(8, 160, "8c-top", "iq2_xs", values(2048, 8192, false), values(2048, 2048, true)),
            row(16, 128, "16c-128", "mxfp4", values(2048, 8192, false), values(2048, 8192, false)),
            row(16, 160, "16c-top", "mxfp4", values(2048, 8192, false), values(4096, 4096, true))};
    }();
    return rows;
}

const HardwareRow* hardware_row(const std::vector<HardwareRow>& rows, int cores, std::uint64_t cap_mib) {
    if (rows.empty()) {
        return nullptr;
    }
    // The largest key ≤ x among `keys`, else the smallest.
    const auto pick = [](const auto& keys, auto x) {
        std::optional<std::decay_t<decltype(x)>> below, smallest;
        for (const auto k : keys) {
            if (k <= x && (!below || k > *below)) {
                below = k;
            }
            if (!smallest || k < *smallest) {
                smallest = k;
            }
        }
        return below ? *below : *smallest;
    };
    std::vector<int> core_keys;
    for (const HardwareRow& r : rows) {
        core_keys.push_back(r.cores);
    }
    const int c = pick(core_keys, cores);
    std::vector<std::uint64_t> cap_keys;
    for (const HardwareRow& r : rows) {
        if (r.cores == c) {
            cap_keys.push_back(r.cap_mib);
        }
    }
    const std::uint64_t cap = pick(cap_keys, cap_mib);
    const auto it =
        std::find_if(rows.begin(), rows.end(), [&](const HardwareRow& r) { return r.cores == c && r.cap_mib == cap; });
    return &*it;
}

const HardwareForm* hardware_form(const HardwareRow& row, const std::string& form) {
    const auto it = std::find_if(row.forms.begin(), row.forms.end(), [&](const auto& f) { return f.form == form; });
    return it == row.forms.end() ? nullptr : &*it;
}

}  // namespace ttiom::engine
