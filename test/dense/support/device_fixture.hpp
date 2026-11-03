// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/device.hpp>

namespace ttiom::test::dense {

// The device of a DENSE device test binary: opened on the first call with DeviceConfig{}, the
// same device for the whole binary, closed once after doctest's run. Tests free their tensors
// and traces before they return.
ttnn::MeshDevice& device();

}  // namespace ttiom::test::dense
