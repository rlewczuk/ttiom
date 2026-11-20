// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom::server {

// A bad config key or value: the fatal bad_config, exit 2.
class ConfigError : public std::runtime_error {  // what(): "<key>: <reason>"
public:
    ConfigError(std::string key, const std::string& reason);
    const std::string& key() const { return key_; }  // the dotted key; "" for a --config file that is not one object

private:
    std::string key_;
};

enum class Source : std::uint8_t { default_value, file, set };  // event names: default, file, set

struct ConfigOptions {
    std::optional<std::filesystem::path> server_dir;  // unset: the directory of /proc/self/exe
};

struct ListenAddress {
    std::string host;  // a numeric IPv4 or IPv6 literal, in inet_ntop's form; localhost is 127.0.0.1
    std::uint16_t port;
};

// "<IPv4>:<port>", "[<IPv6>]:<port>" or "localhost:<port>", port 0-65535 (0: a free port).
// std::invalid_argument with the reason.
ListenAddress parse_listen_address(std::string_view text);

// The registry of every server config key (SERVER-BASE spec § Keys), in the engine's call order: the
// constructor, load_file at most once, apply_set in command-line order, finish() once; then only the const
// members, from any thread. A mutator that throws ConfigError leaves the object unusable. Another order, a
// getter before finish(), an unknown key or the wrong getter for a key's type throws std::logic_error.
class Config {
public:
    explicit Config(const ConfigOptions& options = {});
    void load_file(const std::filesystem::path& file);  // source file
    void apply_set(std::string_view key_equals_value);  // "KEY=VALUE" split at the first '='; source set
    void finish();                                      // the cross-key checks

    bool get_bool(std::string_view key) const;
    std::int64_t get_int(std::string_view key) const;
    double get_number(std::string_view key) const;                     // number keys (seconds, sampling)
    std::string get_string(std::string_view key) const;                // strings, paths, enums, addresses
    std::vector<std::string> get_strings(std::string_view key) const;  // list keys
    const nlohmann::json& value(std::string_view key) const;
    Source source(std::string_view key) const;
    nlohmann::ordered_json config_event() const;  // {"type":"config",…} without "t"; auth.keys redacted

    struct KeyDef;

private:
    struct Entry {
        const KeyDef* def;
        nlohmann::json value;
        Source source;
    };
    enum class State : std::uint8_t { open, setting, finished, broken };

    void assign(const std::string& key, nlohmann::json raw, Source source);
    void check_mutable(const char* what) const;
    const Entry& entry(std::string_view key, const char* getter) const;
    void apply_file_object(const nlohmann::json& object, const std::string& prefix);
    bool is_prefix(const std::string& path) const;
    void check_cross_keys() const;

    State state_ = State::open;
    std::map<std::string, Entry, std::less<>> entries_;
};

}  // namespace ttiom::server
