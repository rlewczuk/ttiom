// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <nlohmann/json.hpp>

namespace ttiom::test::server {

// The --set value that makes build/ttiom-server run the fake engine. Tests start build/ttiom only with
// --fake-backend.
inline std::string fake_engine_command() {
    return "engine.command=" + nlohmann::json::array({TTIOM_FAKE_ENGINE_BIN, "--fake-backend"}).dump();
}

}  // namespace ttiom::test::server
