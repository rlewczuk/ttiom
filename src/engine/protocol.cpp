// SPDX-License-Identifier: Apache-2.0

#include "engine/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <string_view>

namespace ttiom::engine {

namespace {

using nlohmann::json;

constexpr std::size_t max_id_chars = 128;
constexpr std::size_t max_stop_strings = 16;

// Code points of valid UTF-8 (nlohmann has validated it): the bytes that do not continue a character.
std::size_t code_points(std::string_view s) {
    return static_cast<std::size_t>(
        std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

bool blank(std::string_view line) {
    return std::all_of(line.begin(), line.end(), [](char c) { return c == ' ' || c == '\t' || c == '\r'; });
}

// The usable id of an object, or the reason it has none.
std::optional<std::string> id_problem(const json& o) {
    const auto it = o.find("id");
    if (it == o.end()) {
        return "id: missing";
    }
    if (!it->is_string()) {
        return "id: not a string";
    }
    const std::size_t n = code_points(it->get_ref<const std::string&>());
    if (n < 1 || n > max_id_chars) {
        return "id: " + std::to_string(n) + " characters, not 1-128";
    }
    return std::nullopt;
}

[[noreturn]] void bad(std::string_view field, std::string_view reason) {
    throw detail::BadField(std::string(field) + ": " + std::string(reason));
}

std::int64_t integer(const json& v, std::string_view field, std::int64_t min, std::int64_t max) {
    if (!v.is_number_integer()) {
        bad(field, "not an integer");
    }
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(max) || static_cast<std::int64_t>(u) < min) {
            bad(field, "out of range " + std::to_string(min) + ".." + std::to_string(max));
        }
        return static_cast<std::int64_t>(u);
    }
    const auto i = v.get<std::int64_t>();
    if (i < min || i > max) {
        bad(field, "out of range " + std::to_string(min) + ".." + std::to_string(max));
    }
    return i;
}

double number(const json& v, std::string_view field) {
    if (!v.is_number()) {
        bad(field, "not a number");
    }
    const auto d = v.get<double>();
    if (!std::isfinite(d)) {
        bad(field, "not finite");
    }
    return d;
}

// The seed every final of an accepted id reports (decision 3): a valid `seed` field, else 0 for an invalid one
// (its check names it in order), else one drawn now.
std::uint64_t arrival_seed(const json& o) {
    if (const auto it = o.find("seed"); it != o.end()) {
        return it->is_number_unsigned() ? it->get<std::uint64_t>() : 0;
    }
    std::random_device rd;
    return (static_cast<std::uint64_t>(rd()) << 32) | rd();
}

}  // namespace

void detail::parse_generate(const json& o, Request& r, const Limits& limits) {
    r.kind = Kind::generate;  // r.sampling.seed: the arrival seed (parse())
    if (const auto it = o.find("text"); it != o.end()) {
        if (!it->is_string()) {
            bad("text", "not a string");
        }
        r.text = it->get<std::string>();
    }
    if (const auto it = o.find("tokens"); it != o.end()) {
        if (!it->is_array()) {
            bad("tokens", "not an array");
        }
        if (it->empty()) {
            bad("tokens", "empty");
        }
        if (static_cast<std::int64_t>(it->size()) >= limits.context_length) {
            bad("tokens",
                std::to_string(it->size()) + " tokens reach context_length " + std::to_string(limits.context_length));
        }
        for (const json& t : *it) {
            r.tokens.push_back(
                static_cast<std::int32_t>(integer(t, "tokens", 0, std::numeric_limits<std::int32_t>::max())));
        }
    }
    if (const auto it = o.find("temperature"); it != o.end()) {
        const double t = number(*it, "temperature");
        if (t < 0) {
            bad("temperature", "negative");
        }
        r.sampling.temperature = static_cast<float>(t);
        r.asks_sampling = r.asks_sampling || t != 0;
    }
    if (const auto it = o.find("top_p"); it != o.end()) {
        const double p = number(*it, "top_p");
        if (!(p > 0 && p <= 1)) {
            bad("top_p", "outside (0, 1]");
        }
        r.sampling.top_p = static_cast<float>(p);
        r.asks_sampling = r.asks_sampling || p != 1;
    }
    if (const auto it = o.find("top_k"); it != o.end()) {
        r.sampling.top_k =
            static_cast<std::int32_t>(integer(*it, "top_k", 0, std::numeric_limits<std::int32_t>::max()));
        r.asks_sampling = r.asks_sampling || r.sampling.top_k != 0;
    }
    if (const auto it = o.find("seed"); it != o.end()) {
        if (!it->is_number_integer() || (!it->is_number_unsigned() && it->get<std::int64_t>() < 0)) {
            bad("seed", "not an integer in 0..2^64-1");
        }
        r.sampling.seed = it->get<std::uint64_t>();
        r.asks_sampling = r.asks_sampling || r.sampling.seed != 0;
    }
    if (const auto it = o.find("max_tokens"); it != o.end()) {
        r.max_tokens = integer(*it, "max_tokens", 1, std::numeric_limits<std::int64_t>::max());
    }
    if (const auto it = o.find("stop"); it != o.end()) {
        if (!it->is_array()) {
            bad("stop", "not an array");
        }
        if (it->size() > max_stop_strings) {
            bad("stop", std::to_string(it->size()) + " strings, more than 16");
        }
        for (const json& s : *it) {
            if (!s.is_string() || s.get_ref<const std::string&>().empty()) {
                bad("stop", "not a non-empty string");
            }
            r.stop.push_back(s.get<std::string>());
        }
    }
    if (const auto it = o.find("ignore_eos"); it != o.end()) {
        if (!it->is_boolean()) {
            bad("ignore_eos", "not a boolean");
        }
        r.ignore_eos = it->get<bool>();
    }
    const bool text = o.contains("text"), tokens = o.contains("tokens");
    if (text == tokens) {
        bad("text, tokens", text ? "both given, exactly one is allowed" : "neither given, one is required");
    }
}

namespace protocol {

Parsed parse(
    std::string_view line,
    const detail::Limits& limits,
    const std::function<bool(const std::string&)>& live,
    detail::Clock::time_point now) {
    if (blank(line)) {
        return Blank{};
    }
    json o;
    try {
        o = json::parse(line);
    } catch (const json::exception& e) {
        return Rejection{.code = "bad_json", .message = std::string("not JSON: ") + e.what()};
    }
    if (!o.is_object()) {
        return Rejection{.code = "bad_json", .message = "not a JSON object"};
    }
    const auto problem = id_problem(o);
    std::optional<std::string> id;
    if (!problem) {
        id = o["id"].get<std::string>();
    }
    const auto type = o.find("type");
    const bool is_cancel = type != o.end() && type->is_string() && *type == "cancel";
    if (problem) {
        return Rejection{.code = "bad_request", .message = *problem};
    }
    if (is_cancel) {
        for (const auto& item : o.items()) {
            if (item.key() != "type" && item.key() != "id") {
                return Rejection{
                    .code = "bad_request", .message = "unknown field " + item.key() + " in a cancel", .id = id};
            }
        }
        return Cancel{*id};
    }
    if (live(*id)) {
        return Rejection{.code = "bad_request", .message = "id: a queued or running request has it", .id = id};
    }
    Rejection rejected{.code = "bad_request", .id = id, .final = true, .seed = arrival_seed(o)};
    if (type == o.end() || !type->is_string()) {
        rejected.message = type == o.end() ? "type: missing" : "type: not a string";
        return rejected;
    }
    const auto parser = std::find_if(detail::parsers.begin(), detail::parsers.end(), [&](const detail::Parser& p) {
        return p.type == type->get_ref<const std::string&>();
    });
    if (parser == detail::parsers.end()) {
        rejected.message = "type: unknown " + type->get<std::string>();
        return rejected;
    }
    for (const auto& item : o.items()) {
        if (item.key() != "type" && item.key() != "id" &&
            std::find(parser->fields.begin(), parser->fields.end(), item.key()) == parser->fields.end()) {
            rejected.message = "unknown field " + item.key();
            return rejected;
        }
    }
    detail::Request r;
    r.id = *id;
    r.arrived = now;
    r.sampling.seed = rejected.seed;
    try {
        parser->parse(o, r, limits);
    } catch (const detail::BadField& e) {
        rejected.message = e.what();
        return rejected;
    }
    return r;
}

json error_object(std::string_view code, std::string_view message) { return {{"code", code}, {"message", message}}; }

std::string event_line(const json& event) { return event.dump(-1, ' ', false, json::error_handler_t::replace) + '\n'; }

Counters operator-(const Counters& a, const Counters& b) {
    return {
        .routed_picks = a.routed_picks - b.routed_picks,
        .hot_picks = a.hot_picks - b.hot_picks,
        .promotions = a.promotions - b.promotions,
        .promotion_failures = a.promotion_failures - b.promotion_failures,
        .evictions = a.evictions - b.evictions};
}

double per_second(std::int64_t n, double ms) { return ms > 0 ? static_cast<double>(n) * 1000.0 / ms : 0.0; }

json phase_breakdown(const perf::Totals& t, double total_ms) {
    json j{{"steps", t.steps}, {"total_ms", total_ms}};
    for (std::size_t i = 0; i < perf::kParts; ++i) {
        j[std::string(perf::kPartNames[i])] = t.ms[i];
    }
    j["other_ms"] = total_ms - t.sum_ms();
    j["writes"] = t.writes;
    j["readbacks"] = t.readbacks;
    j["replays"] = t.replays;
    return j;
}

json final_event(
    const std::string& id,
    std::string_view reason,
    std::int64_t prompt_tokens,
    std::int64_t completion_tokens,
    std::uint64_t seed,
    bool reproducible,
    const detail::Timings& t,
    const Counters& stats) {
    return {
        {"type", "final"},
        {"id", id},
        {"finish_reason", reason},
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"seed", seed},
        {"reproducible", reproducible},
        {"timings",
         {{"queue_ms", t.queue_ms},
          {"tokenize_ms", t.tokenize_ms},
          {"prefill_ms", t.prefill_ms},
          {"decode_ms", t.decode_ms},
          {"score_ms", t.score_ms},
          {"prefill_tok_s", per_second(prompt_tokens, t.prefill_ms)},
          {"decode_tok_s", per_second(completion_tokens, t.decode_ms)},
          {"breakdown",
           {{"prefill", phase_breakdown(t.prefill, t.prefill_ms)},
            {"decode", phase_breakdown(t.decode, t.decode_ms)},
            {"score", phase_breakdown(t.score, t.score_ms)}}}}},
        {"stats",
         {{"routed_picks", stats.routed_picks},
          {"hot_picks", stats.hot_picks},
          {"promotions", stats.promotions},
          {"promotion_failures", stats.promotion_failures},
          {"evictions", stats.evictions}}}};
}

}  // namespace protocol

}  // namespace ttiom::engine
