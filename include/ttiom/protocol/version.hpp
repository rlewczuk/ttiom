// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

// Engine JSONL protocol 4 (docs/ENGINE-JSONL.md): its version, limits and codes.
namespace ttiom::protocol {

inline constexpr int version = 4;  // `protocol` of the config and ready events
inline constexpr std::size_t max_id_code_points = 128, max_stop_strings = 16;
inline constexpr std::size_t default_max_line_bytes = 8u << 20;  // input.max_line_bytes's default

struct Limits {
    std::int64_t context_length = 131072;                 // L, ready.context_length
    std::size_t max_line_bytes = default_max_line_bytes;  // for LineSplitter; parse() never reads it
    bool operator==(const Limits&) const = default;
};

// Each enum has name(E) and parse_<e>(), which gives `unknown` for any other string. The enumerators run from 0 to
// `unknown` without gaps.
enum class FinishReason : std::uint8_t { stop, length, done, cancel, error, unknown };
enum class ErrorCode : std::uint8_t {
    bad_json,
    bad_request,
    line_too_long,
    context_length_exceeded,
    bad_config,
    startup_failed,
    backend_error,
    step_timeout,
    unsupported_grammar,
    unknown_entry,
    unknown
};
enum class WarningCode : std::uint8_t {
    promotion_failed,
    host_load_failed,
    reader_cpus_ignored,
    reader_uncalibrated,
    fill_cpus_ignored,
    profile_save_failed,
    perf_sync_segments,
    sampling_overridden,
    unknown_cancel,
    skip_inactive,
    grammar_pruned,
    prompt_cache_reproducible,
    prompt_cache_save_failed,
    prompt_cache_evict_explicit,
    prompt_cache_restore_failed,
    cache_dump_dropped,
    cache_dump_failed,
    prompt_cache_dir_unusable,
    prompt_cache_read_failed,
    prompt_cache_ssd_full,
    prompt_cache_write_failed,
    prompt_cache_entry_corrupt,
    unknown
};
// Never a string on the wire: fatal_code() is its conversion, and name() gives "ok" or the fatal code's name.
enum class ExitCode : std::uint8_t { ok = 0, bad_config = 2, startup_failed = 3, backend_error = 4, step_timeout = 5 };

std::string_view name(FinishReason);
std::string_view name(ErrorCode);
std::string_view name(WarningCode);
std::string_view name(ExitCode);  // "unknown" for a value that is not an enumerator
FinishReason parse_finish_reason(std::string_view);
ErrorCode parse_error_code(std::string_view);
WarningCode parse_warning_code(std::string_view);

std::optional<ErrorCode> fatal_code(int exit_status);  // 2-5 -> their fatal code, nullopt otherwise

}  // namespace ttiom::protocol
