// SPDX-License-Identifier: MIT
//
// From llama.cpp src/unicode-data.h at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors. Changed: only the codepoint flag ranges and the whitespace set are
// kept, in namespace ttiom::tokenizer_detail. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <cstdint>
#include <initializer_list>
#include <unordered_set>
#include <utility>

namespace ttiom::tokenizer_detail {

inline constexpr uint32_t MAX_CODEPOINTS = 0x110000;

extern const std::initializer_list<std::pair<uint32_t, uint16_t>> unicode_ranges_flags;
extern const std::unordered_set<uint32_t> unicode_set_whitespace;

}  // namespace ttiom::tokenizer_detail
