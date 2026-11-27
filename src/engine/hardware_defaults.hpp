// SPDX-License-Identifier: Apache-2.0

// The hardware-defaults table (docs/engine.md § Hardware defaults, 005-SSD-STREAMING/FINAL-BENCH): one row per
// measured (cores, cap), each holding the default Host Form and, per Host Form, the values selected for it. A row's
// values replace only built-in defaults (Config::finish).

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::engine {

struct HardwareForm {
    std::string form;                                            // a host.form value
    std::vector<std::pair<std::string, nlohmann::json>> values;  // key, value
};

struct HardwareRow {
    int cores;              // physical cores of the affinity mask
    std::uint64_t cap_mib;  // the resolved memory.cap_mib
    std::string name;       // the config event's hardware.row
    std::string form;       // the default host.form
    std::vector<HardwareForm> forms;
};

// The measured table, compiled in.
const std::vector<HardwareRow>& hardware_rows();

// The row of (cores, cap_mib): the largest core count of `rows` ≤ cores (below every row's: the smallest), then
// among its rows the largest cap ≤ cap_mib (below every row's: the smallest). nullptr when `rows` is empty.
const HardwareRow* hardware_row(const std::vector<HardwareRow>& rows, int cores, std::uint64_t cap_mib);

// The values of `form` in `row`; nullptr when the row has none for it.
const HardwareForm* hardware_form(const HardwareRow& row, const std::string& form);

}  // namespace ttiom::engine
