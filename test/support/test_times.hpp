// SPDX-License-Identifier: Apache-2.0
#pragma once

// Per-case times (docs/TESTING_MANUAL.md § Measuring): while TTIOM_TEST_TIMES names a
// file, every test case that runs appends "<seconds>\t<ctest name>\t<case>" to it, the
// ctest name coming from TTIOM_TEST_NAME (set by cmake/ttiom-test-guard.sh). Per-case
// writes (§ Test disk writes), the same way: while TTIOM_TEST_WRITES names a file, every
// case appends "<bytes>\t<ctest name>\t<case>", the write_bytes of this process (its
// threads and the children it reaped) from the case's start to its end. In a device entry,
// where the guard names tt-metal's kernel cache in TTIOM_TEST_TT_METAL_CACHE, a case that wrote
// over 1 MiB has the sizes of the files changed there during it left out of its line, and
// written on a line "<case> (tt-metal cache)": tt-metal rewrites them at every device open,
// outside the temp directory, and its budget is not the case thresholds'. Child processes
// that rewrite the same files count once in the sizes but each time in write_bytes, so the
// case takes the larger of those sizes and its children's own such lines. Include this once
// per executable, in the file that implements doctest's main.

#include <doctest/doctest.h>

#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <system_error>

namespace ttiom::test {

struct TestTimes : doctest::IReporter {
    explicit TestTimes(const doctest::ContextOptions&) {}

    void test_case_start(const doctest::TestCaseData& in) override {
        current_ = &in;
        if (!writes_path_.empty()) {
            written_at_start_ = written();
            if (!tt_metal_cache_.empty()) {
                // The clock file times are taken from, so a file written after this is not older.
                clock_gettime(CLOCK_REALTIME_COARSE, &started_);
                struct stat st{};
                lines_at_start_ = ::stat(writes_path_.c_str(), &st) == 0 ? st.st_size : 0;
            }
        }
    }

    void test_case_end(const doctest::CurrentTestCaseStats& in) override {
        if (current_ == nullptr) {
            return;
        }
        if (!writes_path_.empty()) {
            std::int64_t bytes = written() - written_at_start_;
            const std::int64_t rewritten = !tt_metal_cache_.empty() && bytes > (std::int64_t{1} << 20)
                                               ? std::max(tt_metal_rewritten(), children_rewritten())
                                               : 0;
            bytes = bytes > rewritten ? bytes - rewritten : 0;
            append(writes_path_, std::to_string(bytes));
            if (rewritten > 0) {
                append(writes_path_, std::to_string(rewritten), " (tt-metal cache)");
            }
        }
        if (!path_.empty()) {
            char seconds[32];
            std::snprintf(seconds, sizeof seconds, "%.3f", in.seconds);
            append(path_, seconds);
        }
    }

    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}

private:
    static std::string env(const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr ? value : "";
    }

    // write_bytes of /proc/self/io: the bytes this process dirtied in the page cache, at dirty time.
    static std::int64_t written() {
        std::int64_t bytes = 0;
        if (std::FILE* io = std::fopen("/proc/self/io", "r")) {
            char key[64];
            long long value = 0;
            while (std::fscanf(io, "%63s %lld", key, &value) == 2) {
                if (std::string(key) == "write_bytes:") {
                    bytes = value;
                }
            }
            std::fclose(io);
        }
        return bytes;
    }

    // The sizes of the files under tt_metal_cache_ changed since the case started. Each device process's first walk
    // that finds some covers the whole cache (~135,000 files here, ~0.2 s, after doctest has timed the case), later
    // ones only its top directories that held them (one per tt-metal build key, a few thousand files): one more key in
    // a later case would show as that case's own bytes. With the guard's walk per entry, ~26 full walks, ~5 s of a
    // Quickcheck's device step, growing with the cache, which nothing prunes.
    std::int64_t tt_metal_rewritten() {
        namespace fs = std::filesystem;
        std::int64_t bytes = 0;
        const auto walk = [&](const fs::path& dir, bool remember) {
            std::error_code error;
            for (fs::recursive_directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
                struct stat st{};
                if (::lstat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                    st.st_mtim.tv_sec < started_.tv_sec ||
                    (st.st_mtim.tv_sec == started_.tv_sec && st.st_mtim.tv_nsec < started_.tv_nsec)) {
                    continue;
                }
                bytes += st.st_size;
                if (remember) {
                    tt_metal_tops_.insert(dir / *it->path().lexically_relative(dir).begin());
                }
            }
        };
        if (tt_metal_tops_.empty()) {
            walk(tt_metal_cache_, true);
        } else {
            for (const auto& top : tt_metal_tops_) {
                walk(top, false);
            }
        }
        return bytes;
    }

    // The sum of the "<case> (tt-metal cache)" lines of this ctest name appended since the case started: those of
    // the child processes it ran (its own come after it ends).
    std::int64_t children_rewritten() const {
        std::int64_t bytes = 0;
        if (std::FILE* file = std::fopen(writes_path_.c_str(), "r")) {
            std::fseek(file, static_cast<long>(lines_at_start_), SEEK_SET);
            const std::string prefix = "\t" + name_ + "\t";
            const char* suffix = " (tt-metal cache)\n";
            char line[4096];
            while (std::fgets(line, sizeof line, file) != nullptr) {
                const std::size_t n = std::strlen(line);
                if (n > std::strlen(suffix) && std::strcmp(line + n - std::strlen(suffix), suffix) == 0 &&
                    std::strstr(line, prefix.c_str()) != nullptr) {
                    bytes += std::strtoll(line, nullptr, 10);
                }
            }
            std::fclose(file);
        }
        return bytes;
    }

    // One line "<value>\t<ctest name>\t<case><suffix>" appended to the file at path.
    void append(const std::string& path, const std::string& value, const char* suffix = "") const {
        if (std::FILE* file = std::fopen(path.c_str(), "a")) {
            std::fprintf(file, "%s\t%s\t%s%s\n", value.c_str(), name_.c_str(), current_->m_name, suffix);
            std::fclose(file);
        }
    }

    std::string path_ = env("TTIOM_TEST_TIMES");
    std::string writes_path_ = env("TTIOM_TEST_WRITES");
    std::string name_ = env("TTIOM_TEST_NAME");
    std::string tt_metal_cache_ = env("TTIOM_TEST_TT_METAL_CACHE");
    std::set<std::filesystem::path> tt_metal_tops_;
    const doctest::TestCaseData* current_ = nullptr;
    std::int64_t written_at_start_ = 0;
    timespec started_{};
    std::int64_t lines_at_start_ = 0;
};

}  // namespace ttiom::test

REGISTER_LISTENER("ttiom_test_times", 1, ttiom::test::TestTimes);
