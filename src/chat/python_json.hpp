// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include "ttiom/chat/template.hpp"

namespace ttiom::chat::detail {

// Python's json.dumps(v, ensure_ascii=False), encoding.py's to_json: separators ", " and ": ", key order kept,
// non-ASCII raw (invalid UTF-8 passed through), Python's escapes, floats as Python repr.
std::string to_json(const ordered_json& v);

}  // namespace ttiom::chat::detail
