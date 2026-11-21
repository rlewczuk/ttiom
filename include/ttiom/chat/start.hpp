// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>

// Where a rendered prompt's output begins (shared by the chat template and the output parser, 003-SERVER).
namespace ttiom::chat {

struct Start {
    enum class Kind : std::uint8_t { reasoning, content, calls, invoke } kind;
    std::string tool;  // qualified name, invoke only
};

}  // namespace ttiom::chat
