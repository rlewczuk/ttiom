// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

#include "ttiom/protocol/version.hpp"

namespace ttiom::protocol {

namespace {

// The names in enumerator order, `unknown` last.
constexpr std::array<std::string_view, 6> finish_names{"stop", "length", "done", "cancel", "error", "unknown"};
constexpr std::array<std::string_view, 11> error_names{
    "bad_json",
    "bad_request",
    "line_too_long",
    "context_length_exceeded",
    "bad_config",
    "startup_failed",
    "backend_error",
    "step_timeout",
    "unsupported_grammar",
    "unknown_entry",
    "unknown"};
constexpr std::array<std::string_view, 23> warning_names{
    "promotion_failed",
    "host_load_failed",
    "reader_cpus_ignored",
    "reader_uncalibrated",
    "fill_cpus_ignored",
    "profile_save_failed",
    "perf_sync_segments",
    "sampling_overridden",
    "unknown_cancel",
    "skip_inactive",
    "grammar_pruned",
    "prompt_cache_reproducible",
    "prompt_cache_save_failed",
    "prompt_cache_evict_explicit",
    "prompt_cache_restore_failed",
    "cache_dump_dropped",
    "cache_dump_failed",
    "prompt_cache_dir_unusable",
    "prompt_cache_read_failed",
    "prompt_cache_ssd_full",
    "prompt_cache_write_failed",
    "prompt_cache_entry_corrupt",
    "unknown"};

template <class E, std::size_t N>
std::string_view name_of(const std::array<std::string_view, N>& names, E e) {
    const auto i = static_cast<std::size_t>(e);
    return i < N ? names[i] : names[N - 1];
}

// "unknown" itself parses as unknown, as any other string does.
template <class E, std::size_t N>
E parse_of(const std::array<std::string_view, N>& names, std::string_view s) {
    const auto it = std::find(names.begin(), names.end() - 1, s);
    return static_cast<E>(it - names.begin());
}

}  // namespace

std::string_view name(FinishReason e) { return name_of(finish_names, e); }
std::string_view name(ErrorCode e) { return name_of(error_names, e); }
std::string_view name(WarningCode e) { return name_of(warning_names, e); }

std::string_view name(ExitCode e) {
    switch (e) {
        case ExitCode::ok: return "ok";
        case ExitCode::bad_config:
        case ExitCode::startup_failed:
        case ExitCode::backend_error:
        case ExitCode::step_timeout:
            if (const auto code = fatal_code(static_cast<int>(e))) {
                return name(*code);
            }
            break;
    }
    return "unknown";
}

FinishReason parse_finish_reason(std::string_view s) { return parse_of<FinishReason>(finish_names, s); }
ErrorCode parse_error_code(std::string_view s) { return parse_of<ErrorCode>(error_names, s); }
WarningCode parse_warning_code(std::string_view s) { return parse_of<WarningCode>(warning_names, s); }

std::optional<ErrorCode> fatal_code(int exit_status) {
    switch (exit_status) {
        case 2: return ErrorCode::bad_config;
        case 3: return ErrorCode::startup_failed;
        case 4: return ErrorCode::backend_error;
        case 5: return ErrorCode::step_timeout;
        default: return std::nullopt;
    }
}

}  // namespace ttiom::protocol
