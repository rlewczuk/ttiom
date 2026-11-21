// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <nlohmann/json.hpp>
#include <ostream>
#include <string_view>

namespace ttiom::server {

// A wall-clock time as the log's "t": Unix seconds, rounded to ms.
double wall_seconds(std::chrono::system_clock::time_point t);

enum class Level : std::uint8_t { warning, info, debug };  // log.level: each adds to the one before

// The server's JSONL log (003-SERVER spec § Configuration and logging): one flushed line per event,
// {"t":<Unix seconds, ms resolution>,"type":…,…the event's other fields in order}. Thread-safe.
// An event without "type" is a std::logic_error.
class Log {
public:
    Log(std::ostream& os, Level level);

    bool enabled(Level level) const { return level <= level_; }
    void write(Level level, nlohmann::ordered_json event);  // dropped above the level
    void always(nlohmann::ordered_json event);              // config, error, access, traffic: never filtered
    void warning(std::string_view code, std::string_view message, nlohmann::ordered_json extra = {});
    void error(std::string_view code, std::string_view message, nlohmann::ordered_json extra = {});  // always

private:
    void emit(nlohmann::ordered_json event);

    std::ostream& os_;
    Level level_;
    std::mutex mutex_;
};

}  // namespace ttiom::server
