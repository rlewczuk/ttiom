// SPDX-License-Identifier: Apache-2.0

// A placeholder until 002-ENGINE/ENGINE/DEVICE replaces this file, so the engine links without the device backend.

#include <memory>

#include "ttiom/engine/backend.hpp"

namespace ttiom::engine {

std::unique_ptr<Backend> make_device_backend(const Config&, Notices&) { throw DeviceError("device backend not built"); }

}  // namespace ttiom::engine
