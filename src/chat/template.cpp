// SPDX-License-Identifier: Apache-2.0

// A C++ port of DeepSeek-V4.1's encoding/encoding.py (rendering only; THIRD_PARTY_NOTICES.md § DeepSeek), function
// for function, rendering parts instead of text, plus render()'s server additions (003-SERVER/CHAT-TEMPLATE spec).

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chat/encode.hpp"
#include "chat/python_json.hpp"
#include "ttiom/chat/client_json.hpp"
#include "ttiom/chat/template.hpp"

namespace ttiom::chat {
namespace detail {
namespace {

constexpr std::string_view bos_token = "<｜begin▁of▁sentence｜>";
constexpr std::string_view eos_token = "<｜end▁of▁sentence｜>";
constexpr std::string_view user_token = "<｜User｜>";
constexpr std::string_view assistant_token = "<｜Assistant｜>";
constexpr std::string_view system_token = "<｜System｜>";
constexpr std::string_view latest_reminder_token = "<｜latest_reminder｜>";
constexpr std::string_view think_start = "<think>";
constexpr std::string_view think_end = "</think>";
constexpr std::string_view dsml_token = "｜DSML｜";
constexpr std::string_view image_placeholder = "<｜deepseek_image｜>";

constexpr std::string_view task_token(Task t) {
    switch (t) {
        case Task::action: return "<｜action｜>";
        case Task::query: return "<｜query｜>";
        case Task::authority: return "<｜authority｜>";
        case Task::domain: return "<｜domain｜>";
        case Task::title: return "<｜title｜>";
        case Task::read_url: return "<｜read_url｜>";
    }
    return "";
}

// TOOLS_TEMPLATE, formatted, around {tool_schemas}.
constexpr std::string_view tools_head =
    "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
    "\"<｜DSML｜ calls>\" block like the following:\n"
    "\n"
    "<｜DSML｜ calls>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
    "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n"
    "\n"
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n"
    "\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n";
constexpr std::string_view tools_tail =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
constexpr std::string_view response_format_head =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

// Python truthiness of a JSON value.
bool truthy(const ordered_json& v) {
    switch (v.type()) {
        case ordered_json::value_t::null: return false;
        case ordered_json::value_t::boolean: return v.get<bool>();
        case ordered_json::value_t::number_integer:
        case ordered_json::value_t::number_unsigned:
        case ordered_json::value_t::number_float: return v.get<double>() != 0;
        case ordered_json::value_t::string: return !v.get_ref<const std::string&>().empty();
        case ordered_json::value_t::array:
        case ordered_json::value_t::object: return !v.empty();
        default: return false;
    }
}

// A content block after merge_tool_messages and process_image_messages.
struct Seg {
    enum class Kind : std::uint8_t { text, image, tool_result } kind;
    std::string text;            // text
    std::vector<Block> content;  // tool_result
    std::string tool_use_id;     // tool_result
    int index = -1;              // its source message's Item::index
};

// A message after merge_tool_messages: user and tool messages carry content_blocks, the others their content.
struct Turn {
    Role role;
    std::vector<Seg> blocks{};                             // user
    std::vector<std::pair<std::size_t, int>> blockless{};  // user: (place in blocks, index) of messages with no blocks
    std::vector<Block> content{};                          // system, assistant, latest_reminder
    std::optional<std::string> reasoning{};
    std::vector<ToolCall> tool_calls{};
    ordered_json tools{}, response_format{};
    std::optional<Task> task{};
    bool open = false, instruction = false;
    int index = -1, request_tools_from = -1;
};

std::string message_param(int index) { return "messages[" + std::to_string(index) + "]"; }

// The param of a message's tools[j], given its index and request_tools_from (Item's fields).
std::string tool_param(int index, int request_tools_from, std::size_t j) {
    if (request_tools_from >= 0 && j >= static_cast<std::size_t>(request_tools_from)) {
        return "tools[" + std::to_string(j - static_cast<std::size_t>(request_tools_from)) + "]";
    }
    return message_param(index) + ".tools[" + std::to_string(j) + "]";
}

struct Split {
    std::optional<std::string> ns;
    std::string name;
};

// _split_tool_name; its asserts become RenderError.
Split split_tool_name(const std::string& name, std::optional<std::string> ns, const std::string& param) {
    Split out{std::move(ns), name};
    if (const auto pos = name.find("::"); pos != std::string::npos) {
        std::string prefix = name.substr(0, pos);
        if (out.ns && *out.ns != prefix) {
            throw RenderError(param, "Conflicting tool namespaces: " + *out.ns + " != " + prefix);
        }
        out.ns = std::move(prefix);
        out.name = name.substr(pos + 2);
    }
    if (out.name.find("::") != std::string::npos) {
        throw RenderError(param, "Tool name must not contain '::': " + out.name);
    }
    if (out.ns && out.ns->find("::") != std::string::npos) {
        throw RenderError(param, "Tool namespace must not contain '::': " + *out.ns);
    }
    return out;
}

std::string qualified(const Split& s) { return s.ns ? *s.ns + "::" + s.name : s.name; }

// tools_from_openai_format, with the namespace-qualified names.
std::vector<ordered_json> tools_from_openai_format(const ordered_json& tools, int index, int request_tools_from) {
    std::vector<ordered_json> functions;
    if (!tools.is_array()) {
        throw RenderError(message_param(index) + ".tools", "tools must be an array");
    }
    for (std::size_t j = 0; j < tools.size(); ++j) {
        const std::string param = tool_param(index, request_tools_from, j);
        const ordered_json& tool = tools[j];
        if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object()) {
            throw RenderError(param, "a tool needs a function object");
        }
        ordered_json function = tool["function"];
        if (tool.contains("namespace") && !tool["namespace"].is_null()) {
            function["namespace"] = tool["namespace"];
        }
        if (!function.contains("name") || !function["name"].is_string()) {
            throw RenderError(param, "a tool's function needs a name");
        }
        ordered_json namespace_ = function.contains("namespace") ? function["namespace"] : ordered_json();
        std::optional<std::string> ns;
        const ordered_json& ns_name =
            namespace_.is_object() && namespace_.contains("name") ? namespace_["name"] : namespace_;
        if (ns_name.is_string()) {
            ns = ns_name.get<std::string>();
        } else if (!ns_name.is_null()) {
            throw RenderError(param, "a tool's namespace must be a string or an object with a name");
        }
        function["name"] = qualified(split_tool_name(function["name"].get<std::string>(), ns, param));
        function.erase("namespace");
        if (namespace_.is_object() && namespace_.contains("description") && truthy(namespace_["description"])) {
            if (!namespace_["description"].is_string()) {
                throw RenderError(param, "a tool's namespace description must be a string");
            }
            const ordered_json& own = function.contains("description") ? function["description"] : ordered_json();
            const std::string own_text = truthy(own) && own.is_string() ? own.get<std::string>() : "";
            function["description"] = namespace_["description"].get<std::string>() + "\n" + own_text;
        }
        functions.push_back(std::move(function));
    }
    return functions;
}

// merge_tool_messages (with process_image_messages' image placeholders, which are rendered as specials).
std::vector<Turn> merge_tool_messages(std::vector<Item> items) {
    std::vector<Turn> merged;
    for (Item& item : items) {
        Message& m = item.msg;
        if (m.role == Role::tool) {
            Seg block{Seg::Kind::tool_result, {}, std::move(m.content), m.tool_call_id, item.index};
            if (!merged.empty() && merged.back().role == Role::user) {
                merged.back().blocks.push_back(std::move(block));
            } else {
                Turn t{Role::user};
                t.blocks.push_back(std::move(block));
                merged.push_back(std::move(t));
            }
            continue;
        }
        Turn t{m.role == Role::developer ? Role::system : m.role};
        t.reasoning = std::move(m.reasoning);
        t.tool_calls = std::move(m.tool_calls);
        t.tools = std::move(m.tools);
        t.response_format = std::move(m.response_format);
        t.task = m.task;
        t.open = item.open;
        t.instruction = item.instruction;
        t.index = item.index;
        t.request_tools_from = item.request_tools_from;
        if (m.role == Role::user) {
            std::vector<Seg> blocks;
            blocks.reserve(m.content.size());
            for (Block& b : m.content) {
                blocks.push_back(
                    Seg{b.kind == Block::Kind::image ? Seg::Kind::image : Seg::Kind::text,
                        std::move(b.text),
                        {},
                        {},
                        item.index});
            }
            if (!merged.empty() && merged.back().role == Role::user && !merged.back().task) {
                if (blocks.empty()) {
                    merged.back().blockless.emplace_back(merged.back().blocks.size(), item.index);
                }
                for (Seg& s : blocks) {
                    merged.back().blocks.push_back(std::move(s));
                }
            } else {
                if (blocks.empty()) {
                    t.blockless.emplace_back(0, item.index);
                }
                t.blocks = std::move(blocks);
                merged.push_back(std::move(t));
            }
            continue;
        }
        t.content = std::move(m.content);
        merged.push_back(std::move(t));
    }
    return merged;
}

void sort_tool_results_by_call_order(std::vector<Turn>& turns) {
    std::vector<std::string> order;  // the ids of the last assistant tool calls, by call index
    for (Turn& t : turns) {
        if (t.role == Role::assistant && !t.tool_calls.empty()) {
            order.clear();
            for (const ToolCall& c : t.tool_calls) {
                order.push_back(c.id);
            }
        } else if (t.role == Role::user && !t.blocks.empty()) {
            const bool any_id = std::any_of(order.begin(), order.end(), [](const auto& id) { return !id.empty(); });
            const auto n_tool = std::count_if(
                t.blocks.begin(), t.blocks.end(), [](const Seg& s) { return s.kind == Seg::Kind::tool_result; });
            if (n_tool <= 1 || !any_id) {
                continue;
            }
            auto rank = [&](const Seg& s) -> std::size_t {
                if (s.tool_use_id.empty()) {
                    return 0;
                }
                std::size_t r = 0;  // the last call with this id, as the dict encoding.py builds
                bool found = false;
                for (std::size_t i = 0; i < order.size(); ++i) {
                    if (order[i] == s.tool_use_id) {
                        r = i, found = true;
                    }
                }
                return found ? r : 0;
            };
            std::vector<Seg> sorted;
            for (const Seg& s : t.blocks) {
                if (s.kind == Seg::Kind::tool_result) {
                    sorted.push_back(s);
                }
            }
            std::stable_sort(
                sorted.begin(), sorted.end(), [&](const Seg& a, const Seg& b) { return rank(a) < rank(b); });
            std::size_t k = 0;
            for (Seg& s : t.blocks) {
                if (s.kind == Seg::Kind::tool_result) {
                    s = std::move(sorted[k++]);
                }
            }
        }
    }
}

int find_last_user_index(const std::vector<Turn>& turns) {
    for (int idx = static_cast<int>(turns.size()) - 1; idx >= 0; --idx) {
        const Turn& t = turns[static_cast<std::size_t>(idx)];
        if (t.role == Role::user || (t.role == Role::system && idx > 0)) {
            const bool only_results =
                !t.blocks.empty() && std::none_of(t.blocks.begin(), t.blocks.end(), [](const Seg& s) {
                    return s.kind != Seg::Kind::tool_result;
                });
            if (only_results) {
                continue;
            }
            return idx;
        }
    }
    return -1;
}

// Text and image blocks joined by "\n\n" (process_image_messages' content, tool_result list content).
void put_blocks(PartsBuilder& out, const std::vector<Block>& blocks) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (i > 0) {
            out.tmpl("\n\n");
        }
        if (blocks[i].kind == Block::Kind::image) {
            out.special(image_placeholder);
        } else {
            out.plain(blocks[i].text);
        }
    }
}

// With the "\n\n" before it. message: the holding system message's index, for the segments.
void render_tools(PartsBuilder& out, const std::vector<ordered_json>& functions, Recorder* rec, int message) {
    if (rec) {
        rec->begin(Segment::Kind::tools, message);
    }
    out.tmpl("\n\n");
    out.tmpl(tools_head);
    for (std::size_t i = 0; i < functions.size(); ++i) {
        if (rec) {
            rec->begin(Segment::Kind::tool_schema, message, functions[i]["name"].get<std::string>());
        }
        if (i > 0) {
            out.tmpl("\n");
        }
        out.plain(to_json(functions[i]));
    }
    if (rec) {
        rec->begin(Segment::Kind::tools, message);
    }
    out.tmpl(tools_tail);
}

// The name of the latest assistant turn's call this tool result answers, "" when none does.
std::string answered_call(const Recorder& rec, const std::string& id) {
    std::string name;
    if (!id.empty()) {
        for (const auto& [call_id, call_name] : rec.calls) {
            if (call_id == id) {
                name = call_name;  // the last call with this id, as sort_tool_results_by_call_order
            }
        }
    }
    return name;
}

// param: the call's, messages[i].tool_calls[j].
void encode_arguments_to_dsml(PartsBuilder& out, const std::string& raw, const std::string& param) {
    // Tolerate JSON strings, including double-encoded ones. Accepted divergences from json.loads: NaN and Infinity
    // are rejected, a duplicate key keeps nlohmann's choice, integers beyond 64 bits become floats. Too deep is an
    // error, not text: to_json recurses once per level.
    ordered_json args = raw;
    for (int i = 0; i < 2 && args.is_string(); ++i) {
        ParsedJson parsed = parse_json(args.get<std::string>());
        if (parsed.too_deep) {
            throw RenderError(
                param + ".function.arguments",
                "arguments are nested deeper than " + std::to_string(max_json_depth) + " levels");
        }
        if (parsed.value.is_discarded()) {
            break;
        }
        args = std::move(parsed.value);
    }
    if (!args.is_object()) {
        args = ordered_json{{"arguments", raw}};
    }
    bool first = true;
    for (const auto& [k, v] : args.items()) {
        if (!first) {
            out.tmpl("\n");
        }
        first = false;
        out.tmpl("<｜DSML｜ parameter name=\"");
        out.plain(k);
        out.tmpl(v.is_string() ? "\" string=\"true\">" : "\" string=\"false\">");
        out.plain(v.is_string() ? v.get<std::string>() : to_json(v));
        out.tmpl("</｜DSML｜ parameter>");
    }
}

void render_message(
    PartsBuilder& out,
    std::size_t index,
    const std::vector<Turn>& turns,
    Mode mode,
    bool drop_thinking,
    int effort,
    Recorder* rec) {
    const Turn& msg = turns[index];
    auto begin = [&](Segment::Kind kind, int message, std::string tool = {}) {
        if (rec) {
            rec->begin(kind, message, std::move(tool));
        }
    };
    using K = Segment::Kind;
    const int last_user_idx = find_last_user_index(turns);
    const bool thinking = mode == Mode::thinking;

    std::vector<ordered_json> tools;
    if (truthy(msg.tools)) {
        tools = tools_from_openai_format(msg.tools, msg.index, msg.request_tools_from);
    }
    std::vector<std::string> call_names;
    for (std::size_t j = 0; j < msg.tool_calls.size(); ++j) {
        const ToolCall& c = msg.tool_calls[j];
        const std::string param = message_param(msg.index) + ".tool_calls[" + std::to_string(j) + "]";
        call_names.push_back(
            qualified(split_tool_name(c.name, c.ns.empty() ? std::nullopt : std::optional(c.ns), param)));
    }

    // The effort prompt (and its <｜System｜>, which a system message at index 0 then shares) is the header's.
    const bool effort_prompt = index == 0 && thinking;
    if (effort_prompt) {
        out.tmpl(system_token);
        out.tmpl(
            "Reasoning Effort: " + std::to_string(effort) +
            " (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
    }

    switch (msg.role) {
        case Role::system:
        case Role::developer:
            begin(msg.instruction ? K::turn_instruction : K::system, msg.index);
            if (!effort_prompt) {
                out.tmpl(system_token);
            }
            put_blocks(out, msg.content);
            if (!tools.empty()) {
                render_tools(out, tools, msg.instruction ? nullptr : rec, msg.index);
            }
            if (truthy(msg.response_format)) {
                if (!msg.instruction) {
                    begin(K::system, msg.index);
                }
                out.tmpl("\n\n");
                out.tmpl(response_format_head);
                out.plain(to_json(msg.response_format));
            }
            break;
        case Role::user: {
            // A segment per source message, and one per tool result. A message with no blocks gets an empty one
            // where it stands in prompt order, so it ends where the segment before it does; a turn with no blocks
            // at all is its first message's <｜User｜>.
            std::size_t next_blockless = 0;
            auto mark_blockless = [&](std::size_t place) {
                bool marked = false;
                for (; next_blockless < msg.blockless.size() && msg.blockless[next_blockless].first == place;
                     ++next_blockless) {
                    begin(K::user, msg.blockless[next_blockless].second);
                    marked = true;
                }
                return marked;
            };
            if (msg.blocks.empty()) {
                begin(K::user, msg.index);
                out.tmpl(user_token);
                for (const auto& [place, index] : msg.blockless) {
                    if (index != msg.index) {
                        begin(K::user, index);
                    }
                }
            }
            for (std::size_t i = 0; i < msg.blocks.size(); ++i) {
                const Seg& s = msg.blocks[i];
                const bool result = s.kind == Seg::Kind::tool_result;
                const bool marked = mark_blockless(i);
                if (rec && (i == 0 || marked || result || msg.blocks[i - 1].kind == Seg::Kind::tool_result ||
                            msg.blocks[i - 1].index != s.index)) {
                    rec->begin(
                        result ? K::tool_result : K::user, s.index, result ? answered_call(*rec, s.tool_use_id) : "");
                }
                if (i == 0) {
                    out.tmpl(user_token);
                } else {
                    out.tmpl("\n\n");
                }
                switch (s.kind) {
                    case Seg::Kind::text: out.plain(s.text); break;
                    case Seg::Kind::image: out.special(image_placeholder); break;
                    case Seg::Kind::tool_result:
                        out.tmpl("<tool_result>");
                        put_blocks(out, s.content);
                        out.tmpl("</tool_result>");
                        break;
                }
            }
            if (!msg.blocks.empty()) {
                mark_blockless(msg.blocks.size());
            }
            break;
        }
        case Role::latest_reminder:
            begin(K::latest_reminder, msg.index);
            out.tmpl(latest_reminder_token);
            put_blocks(out, msg.content);
            break;
        case Role::tool: break;  // merged into user turns
        case Role::assistant: {
            const bool prev_has_task = index >= 1 && turns[index - 1].task.has_value();
            // The transition before may have opened this message's first segment.
            if (thinking && !prev_has_task && (!drop_thinking || static_cast<int>(index) > last_user_idx)) {
                if (rec && !rec->in(K::reasoning, msg.index)) {
                    rec->begin(K::reasoning, msg.index);
                }
                out.plain(msg.reasoning.value_or(""));
                out.tmpl(think_end);
            }
            if (rec && !rec->in(K::content, msg.index)) {
                rec->begin(K::content, msg.index);
            }
            put_blocks(out, msg.content);
            if (!msg.tool_calls.empty()) {
                for (std::size_t j = 0; j < msg.tool_calls.size(); ++j) {
                    begin(K::tool_call, msg.index, call_names[j]);
                    out.tmpl(j == 0 ? "\n\n<｜DSML｜ calls>\n" : "\n");
                    out.tmpl("<｜DSML｜ invoke name=\"");
                    out.plain(call_names[j]);
                    out.tmpl("\">\n");
                    encode_arguments_to_dsml(
                        out,
                        msg.tool_calls[j].arguments,
                        message_param(msg.index) + ".tool_calls[" + std::to_string(j) + "]");
                    out.tmpl("\n</｜DSML｜ invoke>");
                }
                out.tmpl("\n</｜DSML｜ calls>");
                if (rec) {
                    rec->calls.clear();
                    for (std::size_t j = 0; j < msg.tool_calls.size(); ++j) {
                        rec->calls.emplace_back(msg.tool_calls[j].id, call_names[j]);
                    }
                }
            }
            if (!msg.open) {
                begin(K::eos, msg.index);
                out.tmpl(eos_token);
            }
            break;
        }
    }

    // Transition tokens, by what follows.
    if (index + 1 < turns.size() && turns[index + 1].role != Role::assistant &&
        turns[index + 1].role != Role::latest_reminder) {
        return;
    }
    if (msg.task) {
        if (*msg.task != Task::action) {
            out.tmpl(task_token(*msg.task));
        } else {
            out.tmpl(assistant_token);
            out.tmpl(thinking ? think_start : think_end);
            out.tmpl(task_token(*msg.task));
        }
    } else if (msg.role == Role::user || (msg.role == Role::system && index > 0)) {
        // The opening is the next assistant message's first segment (reasoning exactly when it renders its reasoning),
        // or the generation prompt; before a latest_reminder it stays in this message's.
        const bool think = thinking && (!drop_thinking || static_cast<int>(index) >= last_user_idx);
        if (index + 1 == turns.size()) {
            begin(K::generation_prompt, -1);
        } else if (turns[index + 1].role == Role::assistant) {
            begin(think ? K::reasoning : K::content, turns[index + 1].index);
        }
        out.tmpl(assistant_token);
        out.tmpl(think ? think_start : think_end);
    }
}

}  // namespace

const std::vector<std::string_view>& special_tokens() {
    static const std::vector<std::string_view> tokens{
        bos_token,
        eos_token,
        user_token,
        assistant_token,
        system_token,
        latest_reminder_token,
        think_start,
        think_end,
        dsml_token,
        image_placeholder,
        task_token(Task::action),
        task_token(Task::query),
        task_token(Task::authority),
        task_token(Task::domain),
        task_token(Task::title),
        task_token(Task::read_url),
    };
    return tokens;
}

void PartsBuilder::plain(std::string_view text) {
    if (text.empty()) {
        return;
    }
    if (!std::exchange(cut_, false) && !parts_.parts.empty()) {
        if (auto* s = std::get_if<std::string>(&parts_.parts.back())) {
            *s += text;
            return;
        }
    }
    parts_.parts.emplace_back(std::string(text));
}

void Recorder::begin(Segment::Kind kind, int message, std::string tool) {
    out.cut();
    starts.push_back(Start{kind, static_cast<std::int64_t>(out.parts().parts.size()), message, std::move(tool)});
}

void PartsBuilder::special(std::string_view token) {
    cut_ = false;
    parts_.parts.emplace_back(protocol::Special{std::string(token)});
}

void PartsBuilder::tmpl(std::string_view text) {
    while (!text.empty()) {
        std::size_t best = std::string_view::npos;
        std::string_view match;
        for (const std::string_view t : special_tokens()) {
            const std::size_t pos = text.find(t);
            if (pos < best || (pos == best && pos != std::string_view::npos && t.size() > match.size())) {
                best = pos;
                match = t;
            }
        }
        if (best == std::string_view::npos) {
            plain(text);
            return;
        }
        plain(text.substr(0, best));
        special(match);
        text.remove_prefix(best + match.size());
    }
}

std::vector<ConstraintTool> constraint_tools(const Item& item) {
    std::vector<ConstraintTool> tools;
    if (!truthy(item.msg.tools)) {
        return tools;
    }
    for (ordered_json& f : tools_from_openai_format(item.msg.tools, item.index, item.request_tools_from)) {
        ordered_json parameters;
        if (const auto it = f.find("parameters"); it != f.end()) {
            parameters = std::move(*it);
        }
        tools.push_back(ConstraintTool{f["name"].get<std::string>(), std::move(parameters)});
    }
    return tools;
}

void encode(PartsBuilder& out, std::vector<Item> items, Mode mode, int effort, bool drop_thinking, Recorder* rec) {
    if (!items.empty() && (effort < 1 || effort > 100)) {
        throw RenderError("reasoning_effort", "reasoning effort must be within [1, 100]: " + std::to_string(effort));
    }
    std::vector<Turn> turns = merge_tool_messages(std::move(items));
    sort_tool_results_by_call_order(turns);

    // Thinking is not dropped when any message has tools.
    const bool drop =
        drop_thinking && std::none_of(turns.begin(), turns.end(), [](const Turn& t) { return truthy(t.tools); });
    if (mode == Mode::thinking && drop) {  // _drop_thinking_messages
        const int last_user_idx = find_last_user_index(turns);
        for (int idx = 0; idx < last_user_idx; ++idx) {
            Turn& t = turns[static_cast<std::size_t>(idx)];
            if (t.role == Role::assistant) {
                t.reasoning.reset();
            }
        }
    }

    if (rec) {
        rec->begin(Segment::Kind::header, -1);
    }
    out.tmpl(bos_token);
    for (std::size_t idx = 0; idx < turns.size(); ++idx) {
        render_message(out, idx, turns, mode, drop, effort, rec);
    }
}

protocol::Parts encode_messages(const std::vector<Message>& messages, Mode mode, int effort, bool drop_thinking) {
    std::vector<Item> items;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        items.push_back(Item{messages[i]});
        items.back().index = static_cast<int>(i);
    }
    PartsBuilder out;
    encode(out, std::move(items), mode, effort, drop_thinking);
    return out.take();
}

}  // namespace detail

std::string_view name(Segment::Kind kind) {
    using K = Segment::Kind;
    switch (kind) {
        case K::header: return "header";
        case K::system: return "system";
        case K::tools: return "tools";
        case K::tool_schema: return "tool_schema";
        case K::user: return "user";
        case K::tool_result: return "tool_result";
        case K::latest_reminder: return "latest_reminder";
        case K::reasoning: return "reasoning";
        case K::content: return "content";
        case K::tool_call: return "tool_call";
        case K::eos: return "eos";
        case K::turn_instruction: return "turn_instruction";
        case K::generation_prompt: return "generation_prompt";
    }
    return "";
}

namespace {

// The segments, Anchor, end of history and message ends of r's parts, from the recorded starts.
void marks(Rendered& r, const std::vector<detail::Recorder::Start>& starts, std::size_t n_messages) {
    using K = Segment::Kind;
    const auto& parts = std::get<protocol::Parts>(r.prompt).parts;
    const auto n = static_cast<std::int64_t>(parts.size());
    // Every message records a start, an empty one where it renders nothing; -1 would mean one did not.
    r.message_ends.assign(n_messages, -1);
    std::optional<std::int64_t> trailer;  // the start of the first turn_instruction or generation_prompt
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const detail::Recorder::Start& s = starts[k];
        const std::int64_t end = k + 1 < starts.size() ? starts[k + 1].start : n;
        if (s.message >= 0) {
            r.message_ends.at(static_cast<std::size_t>(s.message)) = end;
        }
        if (!trailer && (s.kind == K::turn_instruction || s.kind == K::generation_prompt)) {
            trailer = s.start;
        }
        if (end > s.start) {
            r.segments.push_back(Segment{s.kind, end, s.message, s.tool});
        }
    }

    // The engine's kept_points (src/engine/prompt_cache.cpp) reads the same kinds for the Anchor's Restore Point.
    bool lead_other = false;  // the leading run holds a segment other than the header
    for (const Segment& s : r.segments) {
        if (s.kind != K::header && s.kind != K::system && s.kind != K::tools && s.kind != K::tool_schema) {
            break;
        }
        lead_other = lead_other || s.kind != K::header;
        if (lead_other) {
            r.anchor = s.end;
        }
    }

    // From the first special item of the trailer, so a slice from history_end tokenizes as in the whole prompt.
    r.history_end = n;
    if (trailer) {
        for (std::int64_t k = *trailer; k < n; ++k) {
            if (std::holds_alternative<protocol::Special>(parts[static_cast<std::size_t>(k)])) {
                r.history_end = k;
                break;
            }
        }
    }
}

}  // namespace

// encoding.py's rendering plus the server additions, in the order of the Spec's list.
Rendered render(const Chat& chat) {
    using detail::Item;
    using detail::truthy;

    if (!chat.tools.is_null() && !chat.tools.is_array()) {
        throw RenderError("tools", "tools must be an array");
    }
    std::vector<Item> items;
    for (std::size_t i = 0; i < chat.messages.size(); ++i) {
        Item item{chat.messages[i]};
        item.index = static_cast<int>(i);
        if (item.msg.role == Role::developer) {
            item.msg.role = Role::system;
        }
        items.push_back(std::move(item));
    }
    const bool has_tools = truthy(chat.tools) || std::any_of(items.begin(), items.end(), [](const Item& it) {
                               return it.msg.role == Role::system && truthy(it.msg.tools);
                           });

    // A trailing assistant message with prefix is an open prefix (DeepSeek's prefix completion); without it, it is a
    // closed history turn and a new assistant turn follows.
    const bool open_prefix = !items.empty() && items.back().msg.role == Role::assistant && items.back().msg.prefix;

    // Turn instructions: one mid-conversation system message after the last message (before an open trailing
    // assistant message), so every earlier prefix is unchanged. Exception (review R1-5, awaiting a Spec decision): when
    // thinking is dropped, the message counts as the last user turn of _drop_thinking_messages, so an in-progress
    // assistant turn after the last real user message loses its reasoning, as encoding.py itself does.
    std::vector<std::string> sentences;
    if (chat.tool_choice.kind == ToolChoice::Kind::none && has_tools && !chat.constrain_calls) {
        sentences.emplace_back("Do not call any tools in your next reply; answer directly.");
    }
    if (chat.response_format.kind != ResponseFormat::Kind::text && !chat.constrain_json) {
        sentences.emplace_back("Reply with one valid JSON value only, with no other text and no code fences.");
    }
    // The Response Format block: json_schema's schema; json_object's under the constraint, as DeepSeek's toolkit.
    ordered_json format_block;
    if (chat.response_format.kind == ResponseFormat::Kind::json_schema) {
        format_block = chat.response_format.schema;
    } else if (chat.response_format.kind == ResponseFormat::Kind::json_object && chat.constrain_json) {
        format_block = ordered_json{{"type", "json_object"}};
    }
    if (!sentences.empty() || !format_block.is_null()) {
        std::string text;
        for (const std::string& s : sentences) {
            text += (text.empty() ? "" : "\n\n") + s;
        }
        Item instructions{Message{Role::system, {Block{Block::Kind::text, std::move(text)}}}};
        instructions.msg.response_format = std::move(format_block);
        instructions.instruction = true;
        items.insert(open_prefix ? items.end() - 1 : items.end(), std::move(instructions));
    }

    // Request tools: on a leading system message, else on an empty system message of their own at index 0, as
    // DeepSeek's toolkit renders them.
    if (truthy(chat.tools)) {
        if (!items.empty() && items.front().msg.role == Role::system) {
            ordered_json& tools = items.front().msg.tools;
            if (tools.is_null()) {
                tools = ordered_json::array();
            } else if (!tools.is_array()) {
                throw RenderError(detail::message_param(items.front().index) + ".tools", "tools must be an array");
            }
            items.front().request_tools_from = static_cast<int>(tools.size());
            for (const auto& t : chat.tools) {
                tools.push_back(t);
            }
        } else {
            Item tools_message{Message{Role::system}};
            tools_message.msg.tools = chat.tools;
            tools_message.request_tools_from = 0;
            items.insert(items.begin(), std::move(tools_message));
        }
    }

    std::vector<ConstraintTool> tools;
    for (const Item& it : items) {
        if (it.msg.role == Role::system) {
            for (ConstraintTool& t : detail::constraint_tools(it)) {
                tools.push_back(std::move(t));
            }
        }
    }

    // Forced calls: a declared tool; without the call constraint, chat mode and the DSML opener.
    const ToolChoice& choice = chat.tool_choice;
    const bool forced = choice.kind == ToolChoice::Kind::required || choice.kind == ToolChoice::Kind::named;
    const bool opener = forced && !chat.constrain_calls;
    const Mode mode = opener ? Mode::chat : chat.mode;
    if (choice.kind == ToolChoice::Kind::required && tools.empty()) {
        throw RenderError("tool_choice", "tool_choice required needs tools");
    }
    if (choice.kind == ToolChoice::Kind::named &&
        std::none_of(tools.begin(), tools.end(), [&](const ConstraintTool& t) { return t.name == choice.name; })) {
        throw RenderError("tool_choice", "tool_choice names an undeclared tool: " + choice.name);
    }

    if (open_prefix) {
        items.back().open = true;
    }
    // encoding.py emits the generation header only after user and system turns: after a closed assistant turn it is
    // the recipe's render_conversation header.
    const bool closed_assistant = !open_prefix && !items.empty() && items.back().msg.role == Role::assistant;

    detail::PartsBuilder out;
    detail::Recorder rec(out);
    detail::encode(out, std::move(items), mode, chat.effort, chat.drop_thinking, &rec);
    if (closed_assistant) {
        rec.begin(Segment::Kind::generation_prompt, -1);
        out.tmpl("<｜Assistant｜>");
        out.tmpl(mode == Mode::thinking ? "<think>" : "</think>");
    }

    Start start{Start::Kind::content, {}};
    if (opener) {
        if (!rec.in(Segment::Kind::generation_prompt, -1)) {  // after an open prefix
            rec.begin(Segment::Kind::generation_prompt, -1);
        }
        out.tmpl("\n\n<｜DSML｜ calls>\n");
        start.kind = Start::Kind::calls;
        if (choice.kind == ToolChoice::Kind::named) {
            out.tmpl("<｜DSML｜ invoke name=\"");
            out.plain(choice.name);
            out.tmpl("\">\n");
            start = Start{Start::Kind::invoke, choice.name};
        }
    } else if (const auto& p = out.parts().parts;
               !p.empty() && p.back() == protocol::Part{protocol::Special{"<think>"}}) {
        start.kind = Start::Kind::reasoning;
    }
    Rendered r;
    r.prompt = out.take();
    r.start = std::move(start);
    r.tools = std::move(tools);
    marks(r, rec.starts, chat.messages.size());
    return r;
}

}  // namespace ttiom::chat
