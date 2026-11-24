// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "grammar/impl.hpp"
#include "grammar/utf8.hpp"
#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar {

namespace detail {

bool class_has(const Ranges& r, std::uint32_t cp) {
    const auto it =
        std::upper_bound(r.begin(), r.end(), cp, [](std::uint32_t c, const std::pair<std::uint32_t, std::uint32_t>& x) {
            return c < x.first;
        });
    return it != r.begin() && std::prev(it)->second >= cp;
}

bool class_meets(const Ranges& r, std::uint32_t lo, std::uint32_t hi) {
    const auto it =
        std::lower_bound(r.begin(), r.end(), lo, [](const std::pair<std::uint32_t, std::uint32_t>& x, std::uint32_t c) {
            return x.second < c;
        });
    return it != r.end() && it->first <= hi;
}

bool expand(const GrammarImpl& g, StackSet& work, StackSet& out) {
    // n ambiguous nullable items in a row lead 2^n paths to the same stacks. Past the first few expansions (the
    // usual case never gets there, and pays no hashing), a stack this call has already reached is dropped.
    constexpr std::size_t dedup_after = 64;
    std::size_t steps = 0;
    if (!work.seen.empty()) {
        work.seen.clear();
    }
    const auto reached_before = [&](const Stack& s) { return ++steps > dedup_after && !work.seen.insert(s).second; };
    Stack& cur = work.spare;
    while (work.n > 0) {
        std::swap(cur, work.items[--work.n]);
        bool dropped = false;
        while (!cur.empty()) {
            const Elem& e = g.elems[cur.back()];
            if (e.type == ElemType::end) {
                cur.pop_back();
                continue;
            }
            if (e.type != ElemType::ref) {
                break;
            }
            if (reached_before(cur)) {
                dropped = true;
                break;
            }
            const Rule& rule = g.rules[e.value];
            const std::uint32_t ret = cur.back() + 1;
            // A return position at the end of its alternative is not kept (a tail call), so x* does not grow.
            if (g.elems[ret].type == ElemType::end) {
                cur.pop_back();
            } else {
                cur.back() = ret;
            }
            for (std::size_t k = 1; k < rule.alts.size(); ++k) {
                Stack& fork = work.push();
                fork.assign(cur.begin(), cur.end());
                fork.push_back(rule.alts[k]);
            }
            cur.push_back(rule.alts[0]);
        }
        if (!dropped && !reached_before(cur)) {
            if (out.n == max_stacks) {
                work.n = 0;
                return true;
            }
            std::swap(out.push(), cur);
        }
    }
    return false;
}

void sort_unique(StackSet& stacks) {
    auto& items = stacks.items;
    if (stacks.n > 16) {
        std::sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(stacks.n));
    } else {
        // The usual set is a few stacks: an insertion sort by swaps, which moves no element's storage.
        for (std::size_t i = 1; i < stacks.n; ++i) {
            for (std::size_t j = i; j > 0 && items[j] < items[j - 1]; --j) {
                std::swap(items[j], items[j - 1]);
            }
        }
    }
    std::size_t w = 0;
    for (std::size_t i = 0; i < stacks.n; ++i) {
        if (w == 0 || items[i] != items[w - 1]) {
            if (i != w) {
                std::swap(items[w], items[i]);
            }
            ++w;
        }
    }
    stacks.n = w;
}

namespace {

const Elem* top(const GrammarImpl& g, const Stack& s) { return s.empty() ? nullptr : &g.elems[s.back()]; }

// One byte: the stacks of `in` that survive it, and `p` the new pending state; empty when none does or the byte
// is invalid UTF-8 (`p` is then unspecified). The result is `in` itself when a pending byte drops no stack,
// otherwise `out`'s stacks. Sets `capped` (never clears it) when the expansion stopped at max_stacks.
std::span<const Stack> step_byte(
    const GrammarImpl& g,
    std::span<const Stack> in,
    Pending& p,
    std::uint8_t b,
    StackSet& out,
    StackSet& work,
    bool& capped) {
    const ByteResult r = step_utf8(p, b);
    if (!r.ok) {
        return {};
    }
    out.n = 0;
    if (r.cp) {
        work.n = 0;
        for (const Stack& s : in) {
            const Elem* e = top(g, s);
            if (e && e->type == ElemType::cls && class_has(g.classes[e->value], *r.cp)) {
                Stack& c = work.push();
                c.assign(s.begin(), s.end());
                ++c.back();
            }
        }
        if (expand(g, work, out)) {
            capped = true;
        }
        sort_unique(out);
        return out.view();
    }
    const auto meets = [&](const Stack& s) {
        const Elem* e = top(g, s);
        return e && e->type == ElemType::cls && class_meets(g.classes[e->value], p.lo, p.hi);
    };
    if (std::all_of(in.begin(), in.end(), meets)) {
        return in;
    }
    for (const Stack& s : in) {
        if (meets(s)) {
            out.push().assign(s.begin(), s.end());
        }
    }
    return out.view();
}

void set_bit(std::span<std::uint64_t> bits, std::int32_t id) { bits[id / 64] |= std::uint64_t{1} << (id % 64); }

// The depth-first walk of the trie: one stack set per depth, its storage reused across siblings.
struct Walker {
    const GrammarImpl& g;
    const VocabularyImpl& v;
    std::span<std::uint64_t> bits;
    std::deque<StackSet> levels;  // a deque: growing it keeps the shallower levels in place
    StackSet work;

    void walk(std::uint32_t node, std::span<const Stack> set, const Pending& p, std::size_t depth) {
        if (levels.size() <= depth) {
            levels.emplace_back();
        }
        StackSet& next = levels[depth];
        const TrieNode& n = v.nodes[node];
        for (std::uint32_t e = n.edge_begin; e < n.edge_end; ++e) {
            const TrieEdge& edge = v.edges[e];
            Pending q = p;
            bool capped = false;  // accept of the same bytes reaches the same capped set and records it
            const std::span<const Stack> after = step_byte(g, set, q, edge.byte, next, work, capped);
            if (after.empty()) {
                continue;
            }
            const TrieNode& child = v.nodes[edge.child];
            for (std::uint32_t i = child.id_begin; i < child.id_end; ++i) {
                set_bit(bits, v.ids[i]);
            }
            if (child.edge_begin != child.edge_end) {
                walk(edge.child, after, q, depth + 1);
            }
        }
    }
};

}  // namespace

}  // namespace detail

using detail::ElemType;

Matcher::Matcher(const Grammar& grammar) : grammar_(grammar), stacks_(grammar.impl_->initial) {}

void Matcher::mask(std::span<std::uint64_t> bits) const {
    const detail::GrammarImpl& g = *grammar_.impl_;
    const detail::VocabularyImpl& v = *g.vocabulary.impl_;
    if (bits.size() != v.words) {
        throw std::invalid_argument(
            "grammar mask: " + std::to_string(bits.size()) + " words, expected " + std::to_string(v.words));
    }
    const bool any_text = std::any_of(stacks_.begin(), stacks_.end(), [&](const detail::Stack& s) {
        const detail::Elem* e = detail::top(g, s);
        return e && e->any_text;
    });
    if (any_text) {
        const auto& m = v.any_text[detail::pending_class(pending_)];
        std::copy(m.begin(), m.end(), bits.begin());
    } else {
        std::fill(bits.begin(), bits.end(), 0);
        detail::Walker w{g, v, bits, {}, {}};
        w.walk(0, stacks_, pending_, 0);
    }
    if (pending_.remaining == 0) {
        for (const detail::Stack& s : stacks_) {
            const detail::Elem* e = detail::top(g, s);
            if (e && e->type == ElemType::special) {
                detail::set_bit(bits, static_cast<std::int32_t>(e->value));
            }
        }
    }
}

bool Matcher::accept(std::int32_t id) {
    const detail::VocabularyImpl& v = *grammar_.impl_->vocabulary.impl_;
    if (id < 0 || static_cast<std::size_t>(id) >= v.tokens.size()) {
        throw std::out_of_range("grammar accept: id " + std::to_string(id) + " outside the vocabulary");
    }
    const Token& t = v.tokens[id];
    if (t.special) {
        return accept_special_id(id);
    }
    if (t.bytes.empty()) {
        return false;
    }
    return accept_bytes(t.bytes);
}

bool Matcher::accept_bytes(std::string_view bytes) {
    const detail::GrammarImpl& g = *grammar_.impl_;
    detail::Pending p = pending_;
    detail::StackSet sets[2], work;
    std::span<const detail::Stack> cur = stacks_;
    int k = 0;
    bool capped = false;
    for (const char c : bytes) {
        const std::span<const detail::Stack> next =
            detail::step_byte(g, cur, p, static_cast<std::uint8_t>(c), sets[k], work, capped);
        if (next.empty()) {
            return false;
        }
        if (next.data() != cur.data()) {
            k ^= 1;
        }
        cur = next;
    }
    stacks_ = std::vector<detail::Stack>(cur.begin(), cur.end());
    pending_ = p;
    pruned_ = pruned_ || capped;
    return true;
}

bool Matcher::accept_special(std::string_view text) {
    const auto& specials = grammar_.impl_->vocabulary.impl_->specials;
    const auto it = specials.find(std::string(text));
    return it != specials.end() && accept_special_id(it->second);
}

bool Matcher::accept_special_id(std::int32_t id) {
    if (pending_.remaining != 0) {
        return false;
    }
    const detail::GrammarImpl& g = *grammar_.impl_;
    detail::StackSet work, out;
    for (const detail::Stack& s : stacks_) {
        const detail::Elem* e = detail::top(g, s);
        if (e && e->type == ElemType::special && e->value == static_cast<std::uint32_t>(id)) {
            detail::Stack& c = work.push();
            c.assign(s.begin(), s.end());
            ++c.back();
        }
    }
    if (work.n == 0) {
        return false;
    }
    if (detail::expand(g, work, out)) {
        pruned_ = true;
    }
    detail::sort_unique(out);
    stacks_.assign(out.items.begin(), out.items.begin() + static_cast<std::ptrdiff_t>(out.n));
    return true;
}

bool Matcher::accepting() const { return pending_.remaining == 0 && !stacks_.empty() && stacks_.front().empty(); }

}  // namespace ttiom::grammar
