// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::test::server {

// SERVER-BASE spec § Keys, typed (not read back from the registry): every key with its default; engine.command
// is the ttiom beside the server.
inline std::vector<std::pair<std::string, nlohmann::json>> spec_defaults(const std::filesystem::path& server_dir) {
    using nlohmann::json;
    return {
        {"listen.http", "127.0.0.1:8080"},
        {"listen.https", ""},
        {"tls.cert", ""},
        {"tls.key", ""},
        {"auth.keys", json::array()},
        {"auth.keys_file", ""},
        {"model.id", "deepseek-v4.1-flash"},
        {"model.aliases", json::array()},
        {"queue.max", 64},
        {"queue.timeout_s", 0},
        {"stream.keepalive_s", 15},
        {"nonstream.keepalive_s", 60},
        {"defaults.thinking", true},
        {"defaults.effort", "high"},
        {"defaults.max_tokens.chat", 8192},
        {"defaults.max_tokens.thinking", 65536},
        {"defaults.max_tokens.max", 131072},
        {"defaults.temperature", 1.0},
        {"defaults.top_p", 1.0},
        {"sampling.thinking_overrides", true},
        {"sampling.thinking.temperature", 1.0},
        {"sampling.thinking.min_top_p", 0.95},
        {"constraints.tool_calls", true},
        {"constraints.response_format", true},
        {"limits.connections", 128},
        {"limits.body_bytes", 33554432},
        {"limits.header_timeout_s", 10},
        {"limits.idle_timeout_s", 30},
        {"limits.send_timeout_s", 30},
        {"engine.command", json::array({(server_dir / "ttiom").string()})},
        {"engine.config", ""},
        {"engine.set", json::array()},
        {"engine.reset_command", json::array()},
        {"engine.startup_timeout_s", 600},
        {"engine.stop_timeout_s", 60},
        {"server.shutdown_grace_s", 30},
        {"responses.compress_reasoning", false},
        {"responses.dialect", "openai"},
        {"prompt_cache.api", true},
        {"log.level", "info"},
        {"log.access", true},
        {"log.cache", "breaks"},
        {"log.traffic", "off"},
        {"log.engine", "warnings"},
    };
}

}  // namespace ttiom::test::server
