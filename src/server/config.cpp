// SPDX-License-Identifier: Apache-2.0

#include "server/config.hpp"

#include <arpa/inet.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <utility>

#include "engine/build_info.hpp"

namespace ttiom::server {

using nlohmann::json;
using nlohmann::ordered_json;

namespace {

// number: seconds and sampling values, stored as double (JSON integers accepted). address: a listen address or
// "" (off). string_list: a JSON array of strings, or a plain string as a one-element list.
enum class Kind : std::uint8_t { boolean, integer, number, string, path, enumeration, address, string_list };

constexpr std::int64_t int64_max = std::numeric_limits<std::int64_t>::max();
constexpr double no_max = std::numeric_limits<double>::infinity();

}  // namespace

struct Config::KeyDef {
    std::string_view key;
    Kind kind;
    json def;              // null: computed by the constructor (engine.command)
    std::int64_t min = 0;  // integer
    std::int64_t max = int64_max;
    double min_number = 0;                       // number
    bool min_open = false;                       // number: > min_number, else >=
    double max_number = no_max;                  // number, inclusive
    std::vector<std::string_view> choices = {};  // enumeration
    bool non_empty = false;                      // string: not ""; string_list: every item not ""
    bool non_empty_list = false;                 // string_list: at least one item
};

namespace {

using KeyDef = Config::KeyDef;

KeyDef boolean(std::string_view key, bool def) { return {.key = key, .kind = Kind::boolean, .def = def}; }

KeyDef integer(std::string_view key, std::int64_t def, std::int64_t min, std::int64_t max = int64_max) {
    return {.key = key, .kind = Kind::integer, .def = def, .min = min, .max = max};
}

// Seconds or a sampling value: > min when min_open, else >= min; <= max.
KeyDef number(std::string_view key, double def, double min, bool min_open, double max = no_max) {
    return {.key = key, .kind = Kind::number, .def = def, .min_number = min, .min_open = min_open, .max_number = max};
}

KeyDef seconds_over_0(std::string_view key, double def) { return number(key, def, 0, true); }

KeyDef enumeration(std::string_view key, std::string_view def, std::vector<std::string_view> choices) {
    return {.key = key, .kind = Kind::enumeration, .def = std::string(def), .choices = std::move(choices)};
}

KeyDef of_kind(std::string_view key, Kind kind, json def) { return {.key = key, .kind = kind, .def = std::move(def)}; }

KeyDef list(std::string_view key, bool non_empty_items, bool non_empty_list = false) {
    return {
        .key = key,
        .kind = Kind::string_list,
        .def = non_empty_list ? json(nullptr) : json::array(),
        .non_empty = non_empty_items,
        .non_empty_list = non_empty_list};
}

// SERVER-BASE spec § Keys; 003-SERVER plan decision 1: every key of the Epic, in one table.
const std::vector<KeyDef>& server_keys() {
    static const std::vector<KeyDef> keys = {
        of_kind("listen.http", Kind::address, "127.0.0.1:8080"),
        of_kind("listen.https", Kind::address, ""),
        of_kind("tls.cert", Kind::path, ""),
        of_kind("tls.key", Kind::path, ""),
        list("auth.keys", true),
        of_kind("auth.keys_file", Kind::path, ""),
        {.key = "model.id", .kind = Kind::string, .def = "deepseek-v4.1-flash", .non_empty = true},
        list("model.aliases", true),
        integer("queue.max", 64, 0, 100000),
        number("queue.timeout_s", 0, 0, false),
        seconds_over_0("stream.keepalive_s", 15),
        seconds_over_0("nonstream.keepalive_s", 60),
        boolean("defaults.thinking", true),
        enumeration("defaults.effort", "high", {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}),
        integer("defaults.max_tokens.chat", 8192, 1),
        integer("defaults.max_tokens.thinking", 65536, 1),
        integer("defaults.max_tokens.max", 131072, 1),
        number("defaults.temperature", 1.0, 0, false, 2),
        number("defaults.top_p", 1.0, 0, true, 1),
        boolean("sampling.thinking_overrides", true),
        number("sampling.thinking.temperature", 1.0, 0, false, 2),
        number("sampling.thinking.min_top_p", 0.95, 0, true, 1),
        boolean("constraints.tool_calls", true),
        boolean("constraints.response_format", true),
        integer("limits.connections", 128, 1, 4096),
        integer("limits.body_bytes", 33554432, 1),
        seconds_over_0("limits.header_timeout_s", 10),
        seconds_over_0("limits.idle_timeout_s", 30),
        // A socket write that cannot finish within it counts as a disconnect.
        seconds_over_0("limits.send_timeout_s", 30),
        list("engine.command", false, true),
        of_kind("engine.config", Kind::path, ""),
        list("engine.set", false),  // each entry KEY=VALUE: finish()
        list("engine.reset_command", false),
        seconds_over_0("engine.startup_timeout_s", 600),
        seconds_over_0("engine.stop_timeout_s", 60),
        number("server.shutdown_grace_s", 30, 0, false),
        boolean("responses.compress_reasoning", false),
        enumeration("responses.dialect", "openai", {"openai", "openresponses"}),
        boolean("prompt_cache.api", true),
        enumeration("log.level", "info", {"warning", "info", "debug"}),
        boolean("log.access", true),
        enumeration("log.cache", "breaks", {"off", "breaks", "all"}),
        enumeration("log.traffic", "off", {"off", "http", "all"}),
        enumeration("log.engine", "warnings", {"all", "warnings", "off"}),
    };
    return keys;
}

const char* source_name(Source s) {
    switch (s) {
        case Source::default_value: return "default";
        case Source::file: return "file";
        case Source::set: return "set";
    }
    return "?";
}

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open");
    }
    std::ostringstream s;
    s << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error("cannot read");
    }
    return s.str();
}

std::string format_number(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

std::string number_rule(const KeyDef& def) {
    std::string rule = "must be a number " + std::string(def.min_open ? "> " : ">= ") + format_number(def.min_number);
    if (def.max_number != no_max) {
        rule += " and <= " + format_number(def.max_number);
    }
    return rule;
}

// The reason a raw value does not fit the key's kind, or "" with `raw` coerced to its stored form.
std::string check_value(const KeyDef& def, json& raw) {
    switch (def.kind) {
        case Kind::boolean: return raw.is_boolean() ? "" : "must be true or false";
        case Kind::integer: {
            std::string rule = def.max == int64_max ? "must be an integer >= " + std::to_string(def.min)
                                                    : "must be an integer in " + std::to_string(def.min) + ".." +
                                                          std::to_string(def.max);
            if (!raw.is_number_integer()) {
                return rule;
            }
            const bool too_big =
                raw.is_number_unsigned() && raw.get<std::uint64_t>() > static_cast<std::uint64_t>(def.max);
            const std::int64_t v = too_big ? def.max : raw.get<std::int64_t>();
            return too_big || v < def.min || v > def.max ? rule : "";
        }
        case Kind::number: {
            if (!raw.is_number()) {
                return number_rule(def);
            }
            const double v = raw.get<double>();
            if (!std::isfinite(v) || (def.min_open ? v <= def.min_number : v < def.min_number) || v > def.max_number) {
                return number_rule(def);
            }
            raw = v;
            return "";
        }
        case Kind::string:
            if (!raw.is_string()) {
                return "must be a string";
            }
            return def.non_empty && raw.get<std::string>().empty() ? "must not be empty" : "";
        case Kind::path: return raw.is_string() ? "" : "must be a string (a path, or \"\")";
        case Kind::enumeration: {
            if (raw.is_string()) {
                const auto s = raw.get<std::string>();
                if (std::find(def.choices.begin(), def.choices.end(), s) != def.choices.end()) {
                    return "";
                }
            }
            std::string list;
            for (const auto c : def.choices) {
                list += (list.empty() ? "" : ", ") + std::string(c);
            }
            return "must be one of " + list;
        }
        case Kind::address:
            if (!raw.is_string()) {
                return "must be a string \"<IPv4>:<port>\", \"[<IPv6>]:<port>\", \"localhost:<port>\" or \"\"";
            }
            if (raw.get<std::string>().empty()) {
                return "";
            }
            try {
                (void)parse_listen_address(raw.get<std::string>());
            } catch (const std::invalid_argument& e) {
                return e.what();
            }
            return "";
        case Kind::string_list: {
            if (raw.is_string()) {
                raw = json::array({raw});
            }
            if (!raw.is_array()) {
                return "must be a list of strings, or one string";
            }
            for (const auto& item : raw) {
                if (!item.is_string()) {
                    return "must be a list of strings, or one string";
                }
                if (def.non_empty && item.get<std::string>().empty()) {
                    return "must not hold an empty string";
                }
            }
            return def.non_empty_list && raw.empty() ? "must not be empty" : "";
        }
    }
    return "unknown kind";
}

}  // namespace

ListenAddress parse_listen_address(std::string_view text) {
    const std::size_t colon = text.rfind(':');
    if (colon == std::string_view::npos) {
        throw std::invalid_argument("missing \":<port>\"");
    }
    const std::string_view port_text = text.substr(colon + 1);
    unsigned port = 0;
    const auto [end, ec] = std::from_chars(port_text.data(), port_text.data() + port_text.size(), port);
    if (port_text.empty() || ec != std::errc{} || end != port_text.data() + port_text.size() || port > 65535) {
        throw std::invalid_argument("port must be 0..65535");
    }
    std::string_view host = text.substr(0, colon);
    int family = AF_INET;
    if (host == "localhost") {
        host = "127.0.0.1";
    } else if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        family = AF_INET6;
        host = host.substr(1, host.size() - 2);
    }
    unsigned char bytes[16];
    char canonical[INET6_ADDRSTRLEN];
    const std::string h(host);
    if (h.empty() || inet_pton(family, h.c_str(), bytes) != 1 ||
        inet_ntop(family, bytes, canonical, sizeof canonical) == nullptr) {
        throw std::invalid_argument("host must be a numeric IPv4 address, an IPv6 address in brackets or localhost");
    }
    return {canonical, static_cast<std::uint16_t>(port)};
}

ConfigError::ConfigError(std::string key, const std::string& reason) :
    std::runtime_error(key + ": " + reason), key_(std::move(key)) {}

Config::Config(const ConfigOptions& options) {
    for (const auto& def : server_keys()) {
        entries_[std::string(def.key)] = {&def, def.def, Source::default_value};
    }
    const std::filesystem::path dir =
        options.server_dir ? *options.server_dir : std::filesystem::read_symlink("/proc/self/exe").parent_path();
    entries_.at("engine.command").value = json::array({(dir / "ttiom").string()});
}

void Config::check_mutable(const char* what) const {
    if (state_ == State::finished || state_ == State::broken) {
        throw std::logic_error(std::string("Config::") + what + " after finish() or a ConfigError");
    }
}

void Config::assign(const std::string& key, json raw, Source source) {
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        throw ConfigError(key, "unknown key");
    }
    if (const std::string why = check_value(*it->second.def, raw); !why.empty()) {
        throw ConfigError(key, why);
    }
    it->second.value = std::move(raw);
    it->second.source = source;
}

bool Config::is_prefix(const std::string& path) const {
    const std::string dotted = path + ".";
    const auto it = entries_.lower_bound(dotted);
    return it != entries_.end() && it->first.rfind(dotted, 0) == 0;
}

void Config::apply_file_object(const json& object, const std::string& prefix) {
    for (const auto& item : object.items()) {
        const std::string key = prefix.empty() ? item.key() : prefix + "." + item.key();
        if (item.value().is_object() && entries_.find(key) == entries_.end()) {
            if (!is_prefix(key)) {
                throw ConfigError(key, "unknown key");
            }
            apply_file_object(item.value(), key);
        } else {
            assign(key, item.value(), Source::file);
        }
    }
}

void Config::load_file(const std::filesystem::path& file) {
    check_mutable("load_file");
    if (state_ != State::open) {
        throw std::logic_error("Config::load_file: at most once, before any --set");
    }
    state_ = State::broken;  // until it succeeds
    json j;
    try {
        j = json::parse(read_text(file));
    } catch (const json::exception& e) {
        throw ConfigError("", file.string() + ": not JSON: " + e.what());
    } catch (const std::runtime_error& e) {
        throw ConfigError("", file.string() + ": " + e.what());
    }
    if (!j.is_object()) {
        throw ConfigError("", file.string() + ": not a JSON object");
    }
    apply_file_object(j, "");
    state_ = State::setting;
}

void Config::apply_set(std::string_view key_equals_value) {
    check_mutable("apply_set");
    state_ = State::broken;
    const std::size_t eq = key_equals_value.find('=');
    if (eq == std::string_view::npos) {
        throw ConfigError(std::string(key_equals_value), "--set takes KEY=VALUE");
    }
    const std::string_view text = key_equals_value.substr(eq + 1);
    json value = json::parse(text, nullptr, false);
    if (value.is_discarded()) {
        value = std::string(text);
    }
    assign(std::string(key_equals_value.substr(0, eq)), std::move(value), Source::set);
    state_ = State::setting;
}

void Config::check_cross_keys() const {
    const auto str = [&](const char* key) { return entries_.at(key).value.get<std::string>(); };
    const std::string http = str("listen.http");
    const std::string https = str("listen.https");
    if (http.empty() && https.empty()) {
        throw ConfigError("listen.http", "no listener: set listen.http or listen.https");
    }
    if (!https.empty()) {
        for (const char* key : {"tls.cert", "tls.key"}) {
            if (str(key).empty()) {
                throw ConfigError(key, "required with listen.https");
            }
        }
        if (!http.empty()) {
            // Two port-0 listeners are two free ports.
            const ListenAddress a = parse_listen_address(http);
            const ListenAddress b = parse_listen_address(https);
            if (a.port != 0 && a.port == b.port && a.host == b.host) {
                throw ConfigError("listen.https", "the same address as listen.http");
            }
        }
    }
    const std::string id = str("model.id");
    std::set<std::string> aliases;
    for (const auto& alias : entries_.at("model.aliases").value) {
        const auto& a = alias.get_ref<const std::string&>();
        if (a == id) {
            throw ConfigError("model.aliases", "\"" + a + "\" is model.id");
        }
        if (!aliases.insert(a).second) {
            throw ConfigError("model.aliases", "\"" + a + "\" given twice");
        }
    }
    for (const auto& entry : entries_.at("engine.set").value) {
        const auto& e = entry.get_ref<const std::string&>();
        if (e.find('=') == std::string::npos) {
            throw ConfigError("engine.set", "entry \"" + e + "\" is not KEY=VALUE");
        }
    }
}

void Config::finish() {
    check_mutable("finish");
    state_ = State::broken;
    check_cross_keys();
    state_ = State::finished;
}

const Config::Entry& Config::entry(std::string_view key, const char* getter) const {
    if (state_ != State::finished) {
        throw std::logic_error(std::string("Config::") + getter + " before finish()");
    }
    const auto it = entries_.find(key);
    if (it == entries_.end()) {
        throw std::logic_error(std::string("Config::") + getter + ": unknown key " + std::string(key));
    }
    return it->second;
}

namespace {

const KeyDef& checked(const KeyDef* def, std::initializer_list<Kind> kinds, const char* getter, std::string_view key) {
    if (std::find(kinds.begin(), kinds.end(), def->kind) == kinds.end()) {
        throw std::logic_error(std::string("Config::") + getter + ": wrong type for " + std::string(key));
    }
    return *def;
}

}  // namespace

bool Config::get_bool(std::string_view key) const {
    const Entry& e = entry(key, "get_bool");
    checked(e.def, {Kind::boolean}, "get_bool", key);
    return e.value.get<bool>();
}

std::int64_t Config::get_int(std::string_view key) const {
    const Entry& e = entry(key, "get_int");
    checked(e.def, {Kind::integer}, "get_int", key);
    return e.value.get<std::int64_t>();
}

double Config::get_number(std::string_view key) const {
    const Entry& e = entry(key, "get_number");
    checked(e.def, {Kind::number}, "get_number", key);
    return e.value.get<double>();
}

std::string Config::get_string(std::string_view key) const {
    const Entry& e = entry(key, "get_string");
    checked(e.def, {Kind::string, Kind::path, Kind::enumeration, Kind::address}, "get_string", key);
    return e.value.get<std::string>();
}

std::vector<std::string> Config::get_strings(std::string_view key) const {
    const Entry& e = entry(key, "get_strings");
    checked(e.def, {Kind::string_list}, "get_strings", key);
    return e.value.get<std::vector<std::string>>();
}

const json& Config::value(std::string_view key) const { return entry(key, "value").value; }

Source Config::source(std::string_view key) const { return entry(key, "source").source; }

ordered_json Config::config_event() const {
    if (state_ != State::finished) {
        throw std::logic_error("Config::config_event before finish()");
    }
    const engine::detail::BuildInfo build = engine::detail::build_info();
    ordered_json config = ordered_json::object();
    ordered_json source = ordered_json::object();
    for (const auto& [key, e] : entries_) {  // std::map: sorted
        ordered_json v = e.value;
        if (key == "auth.keys") {
            for (auto& item : v) {
                item = "[redacted]";
            }
        }
        config[key] = std::move(v);
        source[key] = source_name(e.source);
    }
    ordered_json event;
    event["type"] = "config";
    event["version"] = build.version;
    event["build"] = {{"ttiom_commit", build.ttiom_commit}, {"ttiom_dirty", build.ttiom_dirty}};
    event["config"] = std::move(config);
    event["source"] = std::move(source);
    return event;
}

}  // namespace ttiom::server
