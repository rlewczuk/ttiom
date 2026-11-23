// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/impl.hpp"

namespace ttiom::grammar::detail {

struct Item;
using Seq = std::vector<Item>;
using Alts = std::vector<Seq>;

struct Item {
    enum class Kind : std::uint8_t { string, cls, special, ref, group };
    Kind kind = Kind::string;
    std::size_t offset = 0;
    std::vector<std::uint32_t> code_points;  // string
    Ranges ranges;                           // cls
    std::uint32_t value = 0;                 // special: its id; ref: the rule's index
    Alts alts;                               // group
    char postfix = 0;                        // 0, '*', '+' or '?'
    std::size_t postfix_offset = 0;
};

struct RuleDef {
    std::string name;
    std::size_t offset = 0;  // of the name
    Alts alts;
};

// The rules in definition order, refs resolved, root among them; GrammarError for refusals 1, 2, 5 (empty
// class), 6 and 7. The rest is checked on the lowered form.
std::vector<RuleDef> parse(std::string_view text, const VocabularyImpl& vocabulary);

}  // namespace ttiom::grammar::detail
