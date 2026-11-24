// SPDX-License-Identifier: Apache-2.0
//
// ttiom_device_probe: is device 0 healthy? The test guard runs it under the device lock before a device
// entry that follows a failed one (cmake/ttiom-test-guard.sh, --probe). UMD only, no tt-metal open:
// a BAR read, a NOC0 and a NOC1 read of the PCIe core, then the ARC telemetry read that tt-metal's
// device init does first (the read that hung on 2026-11-24). Prints one line.
//
// Exit: 0 healthy, 1 hung, 2 the board cannot be opened or a read threw (also unhealthy).

#include <tt-umd/arch/architecture_registers.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <tt-umd/types/noc_id.hpp>

#include <cstdio>
#include <exception>
#include <string>

namespace {

using tt::umd::NocId;
using tt::umd::TTDevice;

int probe() {
    auto device = TTDevice::create(0);
    std::string hung;
    // is_pcie_hung reads its check register over BAR only when given the hang value.
    if (device->is_pcie_hung(tt::umd::HANG_READ_VALUE, TTDevice::HangAction::RETURN)) {
        hung += " PCIe";
    }
    for (NocId noc : {NocId::NOC0, NocId::NOC1}) {
        if (device->is_noc_hung(noc, TTDevice::HangAction::RETURN)) {
            hung += " NOC" + std::to_string(static_cast<int>(noc));
        }
    }
    if (!hung.empty()) {
        std::printf("hung:%s\n", hung.c_str());
        return 1;
    }
    device->init_tt_device();
    const unsigned aiclk = device->get_clock();
    std::printf("healthy (aiclk %u MHz)\n", aiclk);
    return 0;
}

}  // namespace

int main() {
    try {
        return probe();
    } catch (const std::exception& e) {
        std::printf("cannot probe: %s\n", e.what());
        return 2;
    }
}
