// SPDX-License-Identifier: Apache-2.0

#include "server/log.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ttiom::server {

using nlohmann::ordered_json;

// Wall clock: the server runs for days and its lines are matched against client logs.
double wall_seconds(std::chrono::system_clock::time_point t) {
    const double ms = std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
    return std::round(ms) / 1000.0;
}

namespace {

ordered_json coded(std::string_view type, std::string_view code, std::string_view message, ordered_json extra) {
    ordered_json event{{"type", type}, {"code", code}, {"message", message}};
    if (extra.is_object()) {
        for (auto& item : extra.items()) {
            event[item.key()] = std::move(item.value());
        }
    }
    return event;
}

}  // namespace

Log::Log(std::ostream& os, Level level) : os_(os), level_(level) {}

void Log::write(Level level, ordered_json event) {
    if (enabled(level)) {
        emit(std::move(event));
    }
}

void Log::always(ordered_json event) { emit(std::move(event)); }

void Log::warning(std::string_view code, std::string_view message, ordered_json extra) {
    write(Level::warning, coded("warning", code, message, std::move(extra)));
}

void Log::error(std::string_view code, std::string_view message, ordered_json extra) {
    emit(coded("error", code, message, std::move(extra)));
}

void Log::emit(ordered_json event) {
    const auto type = event.find("type");
    if (!event.is_object() || type == event.end()) {
        throw std::logic_error("Log: an event without \"type\"");
    }
    ordered_json line{{"t", wall_seconds(std::chrono::system_clock::now())}, {"type", *type}};
    for (auto& item : event.items()) {
        if (item.key() != "type") {
            line[item.key()] = std::move(item.value());
        }
    }
    // Text from clients and the command line need not be UTF-8: replace, rather than throw.
    std::string text = line.dump(-1, ' ', false, ordered_json::error_handler_t::replace);
    text += '\n';
    const std::lock_guard<std::mutex> lock(mutex_);
    os_ << text << std::flush;
}

}  // namespace ttiom::server
