// SPDX-License-Identifier: Apache-2.0

#include "ttiom/chat/output_constraint.hpp"

#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "chat/grammar_writer.hpp"
#include "chat/json_schema_grammar.hpp"

namespace ttiom::chat {

namespace {

using detail::Alt;
using detail::GrammarWriter;
using detail::literal;
using detail::member;
using detail::SchemaConverter;

// encoding.py's DSML layout: `<` then the special ｜DSML｜ then the tag name.
constexpr const char* dsml = R"(<"｜DSML｜">)";
constexpr const char* free_text = ".*";  // the engine's any-text fast path; never a special

std::string close_tag(const char* tag) { return std::string(R"("</" )") + dsml + " \" " + tag + ">\""; }

class Builder {
public:
    Builder(const OutputConstraint& c, bool loose) : c_(c), loose_(loose) {}

    std::string text() {
        std::string root;
        if (c_.reasoning) {
            root = std::string(free_text) + R"( <"</think>"> )";
        }
        using Calls = OutputConstraint::Calls;
        if (c_.calls == Calls::required) {
            root += wblock();
        } else if (!c_.json) {
            root += free_text;
            if (c_.calls == Calls::optional) {
                root += " " + block() + "?";  // .* already takes the whitespace before the opener
            }
        } else {
            const std::string ws = detail::jws(w_);
            SchemaConverter conv(w_, *c_.json, loose_);
            const std::string v = conv.root_value();
            if (c_.calls == Calls::none) {
                root += ws + " " + v + " " + ws;
            } else {
                // Bounded whitespace and EOS after the value, or any opener whitespace and the block; or no
                // content and the block.
                const std::string wb = wblock();
                const std::string after = w_.rule(ws + " | " + wb, {Alt{{ws}}, Alt{{wb}}});
                const std::string content = w_.rule(ws + " " + v + " " + after, {Alt{{v, after}}});
                root += w_.rule(content + " | " + wb, {Alt{{content}}, Alt{{wb}}});
            }
        }
        return w_.text(root);
    }

    const GrammarWriter& writer() const { return w_; }

private:
    // The output parser's whitespace (output_parser.cpp is_space), any amount, then the calls block.
    std::string wblock() {
        const std::string b = block();
        const std::string name = w_.reserve();
        w_.define(name, "[ \\t\\n\\r] " + name + " | " + b, {Alt{{name}}, Alt{{b}}});
        return name;
    }

    std::string block() {
        if (!block_.empty()) {
            return block_;
        }
        // Invokes: the tools' alternatives after one shared opening; the first one fixed with first_tool.
        std::set<std::string> names;
        std::vector<std::string> tools;
        std::string first;
        for (const ConstraintTool& t : c_.tools) {
            if (!names.insert(t.name).second) {
                continue;  // the first one's parameters win
            }
            const std::string params = parameters(t.parameters);
            tools.push_back(
                w_.rule(literal(t.name + "\">\n") + " " + params + " \"\\n\" " + close_tag("invoke"), {Alt{{params}}}));
            if (c_.first_tool && *c_.first_tool == t.name) {
                first = tools.back();
            }
        }
        const std::string open = std::string("\"<\" ") + dsml + R"( " invoke name=\"" )";
        std::string body;
        std::vector<Alt> alts;
        for (const std::string& t : tools) {
            body += (body.empty() ? "" : " | ") + t;
            alts.push_back(Alt{{t}});
        }
        const std::string any_tool = tools.size() == 1 ? tools[0] : w_.rule(body, std::move(alts));
        const std::string invoke = w_.rule(open + any_tool, {Alt{{any_tool}}});
        const std::string first_invoke = first.empty() ? invoke : w_.rule(open + first, {Alt{{first}}});
        const std::string invokes = c_.single_invoke
                                        ? first_invoke
                                        : w_.rule(first_invoke + " ( \"\\n\" " + invoke + " )*", {Alt{{first_invoke}}});
        block_ = w_.rule(
            std::string("\"<\" ") + dsml + R"( " calls>\n" )" + invokes + " \"\\n\" " + close_tag("calls"),
            {Alt{{invokes}}});
        return block_;
    }

    // A tool's parameters: any sequence of its declared names joined by \n, each with its value forms.
    std::string parameters(const ordered_json& schema) {
        SchemaConverter conv(w_, schema, loose_);
        const ordered_json* props = member(schema, "properties");
        const ordered_json* add = member(schema, "additionalProperties");
        std::string names;
        std::vector<Alt> alts;
        if (props && props->is_object()) {
            for (const auto& [key, sub] : props->items()) {
                const std::string forms = value_forms(conv, sub);
                names += names.empty() ? "" : " | ";
                names += literal(key + "\" string=\"");
                names += " ";
                names += forms;
                alts.push_back(Alt{{forms}});
            }
        } else if (!(add && add->is_boolean() && !add->get<bool>())) {
            const std::string forms = value_forms(conv, nullptr);
            names = R"([^"\n]+ "\" string=\"" )" + forms;
            alts.push_back(Alt{{forms}});
        }
        if (names.empty()) {
            return w_.rule("\"\"");
        }
        const std::string name_rule = w_.rule(names, std::move(alts));
        const std::string param =
            w_.rule(std::string("\"<\" ") + dsml + R"( " parameter name=\"" )" + name_rule, {Alt{{name_rule}}});
        return w_.rule("( " + param + " ( \"\\n\" " + param + " )* )?");
    }

    // From `string="`: `true">` with the raw text, and/or `false">` with the JSON value, then the close tag.
    std::string value_forms(SchemaConverter& conv, const ordered_json& schema) {
        const SchemaConverter::Forms f = conv.forms(schema);
        std::string body;
        std::vector<std::string> needs;  // the JSON value's rule, when it is the only form
        int forms = 0;
        if (f.strings) {
            std::string text = free_text;
            if (f.string_literals && !loose_) {
                std::string lits;
                for (const std::string& s : *f.string_literals) {
                    lits += (lits.empty() ? "" : " | ") + literal(s);
                }
                text = w_.rule(lits);
            }
            body = R"("true\">" )" + text;
            ++forms;
        }
        if (f.others) {
            const std::string v = conv.value(schema);
            body += (body.empty() ? "" : " | ") + std::string(R"("false\">" )") + v;
            if (forms++ == 0) {
                needs.push_back(v);
            }
        }
        return w_.rule(
            (forms == 1 ? body : "( " + body + " )") + " " + close_tag("parameter"),
            {Alt{forms == 1 ? needs : std::vector<std::string>{}}});
    }

    const OutputConstraint& c_;
    bool loose_;
    GrammarWriter w_;
    std::string block_;
};

}  // namespace

std::string output_grammar(const OutputConstraint& c) {
    if (c.calls != OutputConstraint::Calls::none) {
        if (c.tools.empty()) {
            throw std::invalid_argument("output constraint: calls without tools");
        }
        if (c.first_tool) {
            bool found = false;
            for (const ConstraintTool& t : c.tools) {
                found = found || t.name == *c.first_tool;
            }
            if (!found) {
                throw std::invalid_argument("output constraint: first_tool is not one of tools");
            }
        }
    }
    Builder exact(c, false);
    std::string text = exact.text();
    const GrammarWriter& w = exact.writer();
    if (text.size() <= detail::max_grammar_bytes && w.rules() <= detail::max_grammar_rules && !w.unproductive()) {
        return text;
    }
    // Too large, or a schema with no finite instance: every schema becomes any JSON value. Still too large, the
    // text goes as built and the engine refuses it.
    Builder loose(c, true);
    return loose.text();
}

}  // namespace ttiom::chat
