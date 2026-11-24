// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "grammar/impl.hpp"
#include "grammar/parse.hpp"
#include "grammar/utf8.hpp"
#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar {

GrammarError::GrammarError(std::size_t offset, const std::string& message) :
    std::runtime_error(message), offset_(offset) {}

namespace detail {

namespace {

bool is_full(const Ranges& r) {
    return r.size() == 2 && r[0] == std::pair<std::uint32_t, std::uint32_t>{0, surrogate_lo - 1} &&
           r[1] == std::pair<std::uint32_t, std::uint32_t>{surrogate_hi + 1, max_code_point};
}

// AST → flat elements: groups and postfixes become generated rules (x? → G ::= x | ε, x* → G ::= x G | ε,
// x+ → x G*), named rules keep their definition index.
class Lowerer {
public:
    explicit Lowerer(GrammarImpl& g) : g_(g) {}

    void run(const std::vector<RuleDef>& defs) {
        for (const auto& d : defs) {
            new_rule(d.offset);
        }
        for (std::size_t i = 0; i < defs.size(); ++i) {
            for (const auto& seq : defs[i].alts) {
                std::vector<Elem> run;
                lower_seq(seq, run);
                add_alt(static_cast<std::uint32_t>(i), std::move(run));
            }
        }
    }

    struct StarUnit {
        Elem unit;
        std::size_t postfix_offset;
    };
    std::vector<StarUnit> stars;

private:
    std::uint32_t new_rule(std::size_t offset) {
        g_.rules.push_back(Rule{{}, offset});
        return static_cast<std::uint32_t>(g_.rules.size() - 1);
    }

    void add_alt(std::uint32_t rule, std::vector<Elem> run) {
        g_.rules[rule].alts.push_back(static_cast<std::uint32_t>(g_.elems.size()));
        g_.elems.insert(g_.elems.end(), run.begin(), run.end());
        g_.elems.push_back(Elem{});
    }

    Elem class_elem(Ranges r, std::size_t offset) {
        g_.classes.push_back(std::move(r));
        return Elem{ElemType::cls, false, static_cast<std::uint32_t>(g_.classes.size() - 1), offset};
    }

    void lower_seq(const Seq& seq, std::vector<Elem>& run) {
        for (const auto& it : seq) {
            lower_item(it, run);
        }
    }

    void lower_unit(const Item& it, std::vector<Elem>& run) {
        switch (it.kind) {
            case Item::Kind::string:
                for (const std::uint32_t cp : it.code_points) {
                    run.push_back(class_elem({{cp, cp}}, it.offset));
                }
                break;
            case Item::Kind::cls: run.push_back(class_elem(it.ranges, it.offset)); break;
            case Item::Kind::special: run.push_back(Elem{ElemType::special, false, it.value, it.offset}); break;
            case Item::Kind::ref: run.push_back(Elem{ElemType::ref, false, it.value, it.offset}); break;
            case Item::Kind::group:
                if (it.alts.size() == 1) {
                    lower_seq(it.alts[0], run);
                } else {
                    const std::uint32_t r = new_rule(it.offset);
                    for (const auto& seq : it.alts) {
                        std::vector<Elem> alt;
                        lower_seq(seq, alt);
                        add_alt(r, std::move(alt));
                    }
                    run.push_back(Elem{ElemType::ref, false, r, it.offset});
                }
                break;
        }
    }

    void lower_item(const Item& it, std::vector<Elem>& run) {
        if (it.postfix == 0) {
            lower_unit(it, run);
            return;
        }
        std::vector<Elem> unit;
        lower_unit(it, unit);
        if (unit.size() != 1) {
            const std::uint32_t r = new_rule(it.offset);
            add_alt(r, std::move(unit));
            unit = {Elem{ElemType::ref, false, r, it.offset}};
        }
        const Elem e = unit[0];
        if (it.postfix == '?') {
            const std::uint32_t r = new_rule(it.postfix_offset);
            add_alt(r, {e});
            add_alt(r, {});
            run.push_back(Elem{ElemType::ref, false, r, it.offset});
            return;
        }
        Elem looped = e;
        looped.any_text = e.type == ElemType::cls && is_full(g_.classes[e.value]);
        if (it.postfix == '+') {
            run.push_back(looped);  // x+ → x x*: the leading x is flagged too, so .+ is fast from its first character
        }
        const std::uint32_t r = new_rule(it.postfix_offset);
        add_alt(r, {looped, Elem{ElemType::ref, false, r, it.postfix_offset}});
        add_alt(r, {});
        run.push_back(Elem{ElemType::ref, false, r, it.offset});
        stars.push_back({e, it.postfix_offset});
    }

    GrammarImpl& g_;
};

// The least fixpoint over rules: a rule holds when one of its alternatives has every element holding. A terminal
// holds iff `terminals`; a ref holds iff its rule does. Linear in the elements.
std::vector<bool> fixpoint(const GrammarImpl& g, bool terminals) {
    const std::size_t n = g.rules.size();
    std::vector<bool> holds(n, false);
    std::vector<std::uint32_t> alt_rule;
    std::vector<std::uint32_t> missing;               // per alternative: refs whose rule does not hold yet
    std::vector<std::vector<std::uint32_t>> uses(n);  // per rule: the alternatives with a ref to it, once per ref
    std::vector<std::uint32_t> ready;
    for (std::uint32_t r = 0; r < n; ++r) {
        for (const std::uint32_t start : g.rules[r].alts) {
            const auto a = static_cast<std::uint32_t>(alt_rule.size());
            alt_rule.push_back(r);
            std::uint32_t count = 0;
            bool dead = false;
            for (std::uint32_t p = start; g.elems[p].type != ElemType::end; ++p) {
                if (g.elems[p].type == ElemType::ref) {
                    ++count;
                    uses[g.elems[p].value].push_back(a);
                } else if (!terminals) {
                    dead = true;
                }
            }
            missing.push_back(dead ? 1u << 31 : count);
            if (!dead && count == 0 && !holds[r]) {
                holds[r] = true;
                ready.push_back(r);
            }
        }
    }
    while (!ready.empty()) {
        const std::uint32_t r = ready.back();
        ready.pop_back();
        for (const std::uint32_t a : uses[r]) {
            if (--missing[a] == 0 && !holds[alt_rule[a]]) {
                holds[alt_rule[a]] = true;
                ready.push_back(alt_rule[a]);
            }
        }
    }
    return holds;
}

[[noreturn]] void fail(std::size_t offset, const std::string& message) { throw GrammarError(offset, message); }

// Refusal 3: a ref reachable from its own rule without consuming anything. Iterative DFS over the left edges.
void check_left_recursion(const GrammarImpl& g, const std::vector<bool>& nullable) {
    const std::size_t n = g.rules.size();
    std::vector<std::vector<std::uint32_t>> left(n);  // element positions of left refs
    for (std::uint32_t r = 0; r < n; ++r) {
        for (const std::uint32_t start : g.rules[r].alts) {
            for (std::uint32_t p = start; g.elems[p].type != ElemType::end; ++p) {
                if (g.elems[p].type != ElemType::ref) {
                    break;
                }
                left[r].push_back(p);
                if (!nullable[g.elems[p].value]) {
                    break;
                }
            }
        }
    }
    enum : std::uint8_t { white, gray, black };
    std::vector<std::uint8_t> color(n, white);
    std::vector<std::pair<std::uint32_t, std::size_t>> stack;
    for (std::uint32_t root = 0; root < n; ++root) {
        if (color[root] != white) {
            continue;
        }
        color[root] = gray;
        stack.emplace_back(root, 0);
        while (!stack.empty()) {
            auto& [r, k] = stack.back();
            if (k == left[r].size()) {
                color[r] = black;
                stack.pop_back();
                continue;
            }
            const Elem& e = g.elems[left[r][k++]];
            if (color[e.value] == gray) {
                fail(e.offset, "left recursion");
            }
            if (color[e.value] == white) {
                color[e.value] = gray;
                stack.emplace_back(e.value, 0);
            }
        }
    }
}

}  // namespace

}  // namespace detail

Grammar compile(std::string_view text, const Vocabulary& vocabulary) {
    using namespace detail;
    const std::vector<RuleDef> defs = parse(text, *vocabulary.impl_);
    auto g = std::make_shared<GrammarImpl>(GrammarImpl{vocabulary, {}, {}, {}, {}});
    Lowerer lowerer(*g);
    lowerer.run(defs);
    const std::vector<bool> nullable = fixpoint(*g, false);
    for (const auto& s : lowerer.stars) {
        if (s.unit.type == ElemType::ref && nullable[s.unit.value]) {
            fail(s.postfix_offset, "'*' or '+' on an item that can match the empty text");
        }
    }
    check_left_recursion(*g, nullable);
    const std::vector<bool> productive = fixpoint(*g, true);
    for (std::size_t r = 0; r < g->rules.size(); ++r) {
        if (!productive[r]) {
            fail(g->rules[r].offset, "a rule that matches no finite text");
        }
    }
    std::uint32_t root = 0;
    while (defs[root].name != "root") {
        ++root;
    }
    StackSet work, expanded;
    for (const std::uint32_t start : g->rules[root].alts) {
        work.push() = Stack{start};
    }
    if (expand(*g, work, expanded)) {
        fail(g->rules[root].offset, "more than " + std::to_string(max_stacks) + " parse stacks at the start");
    }
    sort_unique(expanded);
    g->initial.assign(expanded.items.begin(), expanded.items.begin() + static_cast<std::ptrdiff_t>(expanded.n));
    Grammar out;
    out.impl_ = std::move(g);
    return out;
}

}  // namespace ttiom::grammar
