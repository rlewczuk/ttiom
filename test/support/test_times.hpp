// SPDX-License-Identifier: Apache-2.0
#pragma once

// Per-case times (docs/TESTING_MANUAL.md § Measuring): while TTIOM_TEST_TIMES names a
// file, every test case that runs appends "<seconds>\t<ctest name>\t<case>" to it, the
// ctest name coming from TTIOM_TEST_NAME (set by cmake/ttiom-test-guard.sh). Per-case
// writes (§ Test disk writes), the same way: while TTIOM_TEST_WRITES names a file, every
// case appends "<bytes>\t<ctest name>\t<case>", the write_bytes of this process (its
// threads and the children it reaped) from the case's start to its end. In a device entry,
// where the guard names tt-metal's kernel cache in TTIOM_TEST_TT_METAL_CACHE, a case that wrote
// over 1 MiB has the sizes of the files changed there during it (in the directories whose
// mtime moved, tt_metal_rewritten()) left out of its line, and written on a line
// "<case> (tt-metal cache)": tt-metal writes them when it compiles or relinks, outside the temp
// directory, and its budget is not the case thresholds'. Child processes that rewrite the
// same files count once in the sizes but each time in write_bytes, so the case takes the
// larger of those sizes and its children's own such lines. Such a case
// whose cache files include compiler outputs (*.o, *.elf, *.log, *.gch: a cold kernel compile ran)
// also has what the processes it reaped wrote (RUSAGE_CHILDREN), less those outputs, the lines its
// child test executables appended and its children's share of the cache and log files (what of
// them this process's own writes cannot hold: a child device process such as build/ttiom wrote
// them), left out of its line when over 64 KiB, and written on a line "<case> (kernel compile)":
// GCC's temporaries of a cold kernel compile, written and removed in $TMPDIR by the compilers
// tt-metal spawns and reaps, are once-per-kernel bytes, not the test's own (a child device
// process's own writes go with them). Without compiler outputs no compile ran, and what its
// children wrote stays on its line. Where the guard also names tt-metal's logs
// directory (generated/: inspector, watcher) in TTIOM_TEST_TT_METAL_LOGS, such a case has what
// it wrote there left out of its line too, and written on a line "<case> (tt-metal logs)":
// tt-metal truncates each of those files at a process's first open and then appends to it, so a
// file the case changed counts whole when it is new, was last changed before this process
// started or shrank, and else by its growth (tt_metal_logged()); the larger of that and its
// children's own such lines. Include this once per executable, in the file that implements
// doctest's main.

#include <doctest/doctest.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <map>
#include <string>

namespace ttiom::test {

struct TestTimes : doctest::IReporter {
    explicit TestTimes(const doctest::ContextOptions&) {
        // The clock file times are taken from: a log last changed before this was last opened by another process.
        clock_gettime(CLOCK_REALTIME_COARSE, &process_started_);
    }

    void test_case_start(const doctest::TestCaseData& in) override {
        current_ = &in;
        if (!writes_path_.empty()) {
            written_at_start_ = written();
            if (device()) {
                // The clock file times are taken from, so a file written after this is not older.
                clock_gettime(CLOCK_REALTIME_COARSE, &started_);
                struct stat st{};
                lines_at_start_ = ::stat(writes_path_.c_str(), &st) == 0 ? st.st_size : 0;
                children_at_start_ = children_written();
                logs_at_start_.clear();
                files(AT_FDCWD, tt_metal_logs_.c_str(), "", [&](const std::string& path, const struct stat& file) {
                    logs_at_start_[path] = {file.st_size, file.st_mtim};
                });
            }
        }
    }

    void test_case_end(const doctest::CurrentTestCaseStats& in) override {
        if (current_ == nullptr) {
            return;
        }
        if (!writes_path_.empty()) {
            const std::int64_t bytes = written() - written_at_start_;
            std::int64_t rewritten = 0;
            std::int64_t compiled = 0;
            std::int64_t logged = 0;
            if (device() && bytes > (std::int64_t{1} << 20)) {
                compiler_outputs_ = 0;
                const std::int64_t walked = tt_metal_rewritten();
                const ChildLines lines = children_lines();
                rewritten = std::max(walked, lines.tt_metal_cache);
                logged = std::max(tt_metal_logged(), lines.tt_metal_logs);
                if (compiler_outputs_ > 0) {
                    const std::int64_t children = children_written() - children_at_start_;
                    const std::int64_t unowned = std::max<std::int64_t>(
                        0,
                        logged + rewritten - compiler_outputs_ - (bytes - children) - lines.tt_metal_logs -
                            lines.tt_metal_cache);
                    compiled = std::max<std::int64_t>(0, children - compiler_outputs_ - lines.all - unowned);
                }
                // Under a compile's least (a kernel's ~1 MiB): a warm device open's child writes a page (4 KiB).
                compiled = compiled > (std::int64_t{64} << 10) ? compiled : 0;
            }
            append(writes_path_, std::to_string(std::max<std::int64_t>(0, bytes - rewritten - compiled - logged)));
            if (compiled > 0) {
                append(writes_path_, std::to_string(compiled), " (kernel compile)");
            }
            if (rewritten > 0) {
                append(writes_path_, std::to_string(rewritten), " (tt-metal cache)");
            }
            if (logged > 0) {
                append(writes_path_, std::to_string(logged), " (tt-metal logs)");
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

    // A device entry's process: the guard named tt-metal's cache or logs.
    bool device() const { return !tt_metal_cache_.empty() || !tt_metal_logs_.empty(); }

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

    // write_bytes of the children this process reaped (and of theirs), in ru_oublock's 512-byte units.
    static std::int64_t children_written() {
        struct rusage usage{};
        return ::getrusage(RUSAGE_CHILDREN, &usage) == 0 ? std::int64_t{usage.ru_oublock} * 512 : 0;
    }

    // The sizes of the files under tt_metal_cache_ changed since the case started, after doctest has timed the case,
    // with those of the compilers' outputs among them added to compiler_outputs_: the guard's rule
    // (cmake/ttiom-test-guard.sh, tt_metal_rewritten), the files of the cache's top directory and of each directory
    // whose own mtime moved (tt-metal renames every output into place, and writes nothing on a warm open). Only the
    // directories are stat'ed (~23,000, ~0.02 s), not every file (~150,000). Any other rewrite shows as the case's own
    // bytes.
    std::int64_t tt_metal_rewritten() { return walk(AT_FDCWD, tt_metal_cache_.c_str(), true, true); }

    // The sizes of the changed regular files of at/dir if count, and of each directory below it whose mtime moved.
    std::int64_t walk(int at, const char* dir, bool count, bool follow = false) {
        std::int64_t bytes = 0;
        entries(at, dir, follow, [&](int fd, const char* name, unsigned char type) {
            if (type != DT_DIR && type != DT_UNKNOWN && !(count && type == DT_REG)) {
                return;
            }
            struct stat st{};
            if (::fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                return;
            }
            if (S_ISDIR(st.st_mode)) {
                bytes += walk(fd, name, changed(st));
            } else if (S_ISREG(st.st_mode) && count) {
                bytes += size(name, st);
            }
        });
        return bytes;
    }

    // The size of the regular file name if it changed since the case started, else 0; added to compiler_outputs_
    // too when it is what a compiler process writes into the cache (k.o, <risc>.elf, *.log, pch/<hash>/pch.h.gch;
    // tt-metal's process itself writes *.elf.xip.elf and the generated sources).
    std::int64_t size(const char* name, const struct stat& st) {
        if (!changed(st)) {
            return 0;
        }
        const auto ends_with = [name, n = std::strlen(name)](const char* suffix) {
            const std::size_t m = std::strlen(suffix);
            return n >= m && std::strcmp(name + n - m, suffix) == 0;
        };
        if (ends_with(".o") || ends_with(".log") || ends_with(".gch") ||
            (ends_with(".elf") && !ends_with(".xip.elf"))) {
            compiler_outputs_ += st.st_size;
        }
        return st.st_size;
    }

    // What the case wrote into tt-metal's logs: of each file there changed since it started, the whole size if it is
    // new, was last changed before this process started (its first open here truncated it) or shrank (a re-init
    // truncated it again), else its growth. ~10 files. Several truncations in one case count only the last one's.
    std::int64_t tt_metal_logged() {
        std::int64_t bytes = 0;
        files(AT_FDCWD, tt_metal_logs_.c_str(), "", [&](const std::string& path, const struct stat& st) {
            if (!changed(st)) {
                return;
            }
            const auto at_start = logs_at_start_.find(path);
            const bool truncated = at_start == logs_at_start_.end() ||
                                   before(at_start->second.mtime, process_started_) ||
                                   st.st_size < at_start->second.size;
            bytes += truncated ? st.st_size : st.st_size - at_start->second.size;
        });
        return bytes;
    }

    bool changed(const struct stat& st) const { return !before(st.st_mtim, started_); }

    static bool before(const timespec& a, const timespec& b) {
        return a.tv_sec < b.tv_sec || (a.tv_sec == b.tv_sec && a.tv_nsec < b.tv_nsec);
    }

    // Calls f(path below at/dir, lstat) for each regular file under the directory at/dir (followed if a symlink).
    template <class F>
    static void files(int at, const char* dir, const std::string& prefix, F&& f, bool follow = true) {
        entries(at, dir, follow, [&](int fd, const char* name, unsigned char type) {
            if (type != DT_DIR && type != DT_REG && type != DT_UNKNOWN) {
                return;
            }
            struct stat st{};
            if (::fstatat(fd, name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                return;
            }
            if (S_ISDIR(st.st_mode)) {
                files(fd, name, prefix + name + "/", f, false);
            } else if (S_ISREG(st.st_mode)) {
                f(prefix + name, st);
            }
        });
    }

    // Calls f(fd of dir, name, d_type) for each entry of the directory at/dir but . and ..; a symlink as dir only if
    // follow.
    template <class F>
    static void entries(int at, const char* dir, bool follow, F&& f) {
        const int fd = ::openat(at, dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC | (follow ? 0 : O_NOFOLLOW));
        if (fd < 0) {
            return;
        }
        DIR* stream = ::fdopendir(fd);
        if (stream == nullptr) {
            ::close(fd);
            return;
        }
        while (const dirent* entry = ::readdir(stream)) {
            if (std::strcmp(entry->d_name, ".") != 0 && std::strcmp(entry->d_name, "..") != 0) {
                f(fd, entry->d_name, entry->d_type);
            }
        }
        ::closedir(stream);
    }

    struct ChildLines {
        std::int64_t tt_metal_cache = 0;  // their "<case> (tt-metal cache)" lines
        std::int64_t tt_metal_logs = 0;   // their "<case> (tt-metal logs)" lines
        std::int64_t all = 0;             // all their lines: what they wrote, which they account for themselves
    };

    // The sums of the lines of this ctest name appended since the case started: those of the child test executables
    // it ran (its own come after it ends).
    ChildLines children_lines() const {
        ChildLines bytes;
        if (std::FILE* file = std::fopen(writes_path_.c_str(), "r")) {
            std::fseek(file, static_cast<long>(lines_at_start_), SEEK_SET);
            const std::string prefix = "\t" + name_ + "\t";
            const auto ends_with = [](const char* line, std::size_t n, const char* suffix) {
                const std::size_t m = std::strlen(suffix);
                return n > m && std::strcmp(line + n - m, suffix) == 0;
            };
            char line[4096];
            while (std::fgets(line, sizeof line, file) != nullptr) {
                if (std::strstr(line, prefix.c_str()) == nullptr) {
                    continue;
                }
                const std::int64_t value = std::strtoll(line, nullptr, 10);
                const std::size_t n = std::strlen(line);
                bytes.all += value;
                if (ends_with(line, n, " (tt-metal cache)\n")) {
                    bytes.tt_metal_cache += value;
                } else if (ends_with(line, n, " (tt-metal logs)\n")) {
                    bytes.tt_metal_logs += value;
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
    std::string tt_metal_logs_ = env("TTIOM_TEST_TT_METAL_LOGS");
    const doctest::TestCaseData* current_ = nullptr;
    std::int64_t written_at_start_ = 0;
    timespec started_{};
    std::int64_t lines_at_start_ = 0;
    std::int64_t children_at_start_ = 0;
    std::int64_t compiler_outputs_ = 0;  // of the last tt_metal_rewritten()
    struct LogFile {
        std::int64_t size;
        timespec mtime;
    };
    std::map<std::string, LogFile> logs_at_start_;  // the files under tt_metal_logs_ at the case's start, by path
    timespec process_started_{};
};

}  // namespace ttiom::test

REGISTER_LISTENER("ttiom_test_times", 1, ttiom::test::TestTimes);
