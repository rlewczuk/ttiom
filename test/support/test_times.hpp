// SPDX-License-Identifier: Apache-2.0
#pragma once

// Per-case times (docs/TESTING_MANUAL.md § Measuring): while TTIOM_TEST_TIMES names a
// file, every test case that runs appends "<seconds>\t<ctest name>\t<case>" to it, the
// ctest name coming from TTIOM_TEST_NAME (set by cmake/ttiom-test-guard.sh). Per-case
// writes (§ Test disk writes), the same way: while TTIOM_TEST_WRITES names a file, every
// case appends "<bytes>\t<ctest name>\t<case>", the write_bytes of this process (its
// threads and the children it reaped) from the case's start to its end. In a device entry,
// where the guard names tt-metal's kernel cache in TTIOM_TEST_TT_METAL_CACHE, a case that wrote
// over 1 MiB has the sizes of the files changed there during it (in the top directories it
// touched, tt_metal_rewritten()) left out of its line, and written on a line
// "<case> (tt-metal cache)": tt-metal rewrites them at every device open, outside the temp
// directory, and its budget is not the case thresholds'. Child processes that rewrite the
// same files count once in the sizes but each time in write_bytes, so the case takes the
// larger of those sizes and its children's own such lines. Such a case also has what the
// processes it reaped wrote (RUSAGE_CHILDREN), less the compiler outputs among those files
// (*.o, *.elf, *.log, *.gch) and the lines its child test executables appended, left out of its
// line when over 64 KiB, and written on a line "<case> (kernel compile)": GCC's temporaries of a cold kernel
// compile, written and removed in $TMPDIR by the compilers tt-metal spawns and reaps, are
// once-per-kernel bytes, not the test's own. Include this once per executable, in the file
// that implements doctest's main.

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
#include <set>
#include <string>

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
                children_at_start_ = children_written();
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
            if (!tt_metal_cache_.empty() && bytes > (std::int64_t{1} << 20)) {
                compiler_outputs_ = 0;
                const std::int64_t walked = tt_metal_rewritten();
                const ChildLines lines = children_lines();
                rewritten = std::max(walked, lines.tt_metal_cache);
                compiled =
                    std::max<std::int64_t>(0, children_written() - children_at_start_ - compiler_outputs_ - lines.all);
                // Under a compile's least (a kernel's ~1 MiB): a warm device open's child writes a page (4 KiB).
                compiled = compiled > (std::int64_t{64} << 10) ? compiled : 0;
            }
            append(writes_path_, std::to_string(std::max<std::int64_t>(0, bytes - rewritten - compiled)));
            if (compiled > 0) {
                append(writes_path_, std::to_string(compiled), " (kernel compile)");
            }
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

    // write_bytes of the children this process reaped (and of theirs), in ru_oublock's 512-byte units.
    static std::int64_t children_written() {
        struct rusage usage{};
        return ::getrusage(RUSAGE_CHILDREN, &usage) == 0 ? std::int64_t{usage.ru_oublock} * 512 : 0;
    }

    // The sizes of the files under tt_metal_cache_ changed since the case started, after doctest has timed the case,
    // with those of the compilers' outputs among them added to compiler_outputs_.
    // Not a walk of the whole cache (~150,000 files, ~0.2 s), nor of a whole build key (~20,000 files, ~0.05 s): the
    // guard's rule (cmake/ttiom-test-guard.sh, tt_metal_rewritten), ~0.02 s. A top directory whose own mtime moved
    // (a new key, a new pch/<hash>) in full; in a key whose kernels/cq_*/<hash>/ directories' mtime moved (a device
    // open), or one where an earlier case of this process found changes (a later case may compile into the opened
    // device's key with no new open), the kernels/<kernel>/<hash>/ directories whose mtime moved (tt-metal recreates
    // the generated headers of each kernel it compiles there, and rewrites its big files in place) and the key's other
    // directories in full. Any other rewrite shows as the case's own bytes.
    std::int64_t tt_metal_rewritten() {
        std::int64_t bytes = 0;
        entries(AT_FDCWD, tt_metal_cache_.c_str(), true, [&](int cache, const char* name, const struct stat& st) {
            if (S_ISREG(st.st_mode)) {
                bytes += size(name, st);
            } else if (S_ISDIR(st.st_mode)) {
                std::int64_t in_top = 0;
                if (changed(st)) {
                    in_top = walk(cache, name);
                } else if (tt_metal_tops_.count(name) != 0 || dispatch_recompiled(cache, name)) {
                    entries(cache, name, false, [&](int top, const char* child, const struct stat& child_st) {
                        if (std::strcmp(child, "kernels") != 0) {
                            in_top += S_ISDIR(child_st.st_mode)   ? walk(top, child)
                                      : S_ISREG(child_st.st_mode) ? size(child, child_st)
                                                                  : 0;
                            return;
                        }
                        entries(top, child, false, [&](int kernels, const char* kernel, const struct stat&) {
                            entries(kernels, kernel, false, [&](int hashes, const char* hash, const struct stat& h) {
                                if (S_ISDIR(h.st_mode) && changed(h)) {
                                    in_top += walk(hashes, hash);
                                }
                            });
                        });
                    });
                }
                if (in_top > 0) {
                    tt_metal_tops_.insert(name);
                }
                bytes += in_top;
            }
        });
        return bytes;
    }

    // Whether a kernels/cq_*/<hash>/ directory of the key at/top has changed: a device open recompiled it.
    bool dispatch_recompiled(int at, const char* top) const {
        bool found = false;
        const std::string kernels = std::string(top) + "/kernels";
        entries(at, kernels.c_str(), false, [&](int dir, const char* kernel, const struct stat& st) {
            if (!found && S_ISDIR(st.st_mode) && std::strncmp(kernel, "cq_", 3) == 0) {
                entries(dir, kernel, false, [&](int, const char*, const struct stat& hash) {
                    found = found || (S_ISDIR(hash.st_mode) && changed(hash));
                });
            }
        });
        return found;
    }

    // The sizes of the regular files under at/dir changed since the case started.
    std::int64_t walk(int at, const char* dir) {
        std::int64_t bytes = 0;
        entries(at, dir, false, [&](int fd, const char* name, const struct stat& st) {
            bytes += S_ISDIR(st.st_mode) ? walk(fd, name) : S_ISREG(st.st_mode) ? size(name, st) : 0;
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

    bool changed(const struct stat& st) const {
        return st.st_mtim.tv_sec > started_.tv_sec ||
               (st.st_mtim.tv_sec == started_.tv_sec && st.st_mtim.tv_nsec >= started_.tv_nsec);
    }

    // Calls f(fd of dir, name, lstat) for each entry of the directory at/dir but . and ..; a symlink as dir only if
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
            if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0) {
                continue;
            }
            struct stat st{};
            if (::fstatat(fd, entry->d_name, &st, AT_SYMLINK_NOFOLLOW) == 0) {
                f(fd, entry->d_name, st);
            }
        }
        ::closedir(stream);
    }

    struct ChildLines {
        std::int64_t tt_metal_cache = 0;  // their "<case> (tt-metal cache)" lines
        std::int64_t all = 0;             // all their lines: what they wrote, which they account for themselves
    };

    // The sums of the lines of this ctest name appended since the case started: those of the child test executables
    // it ran (its own come after it ends).
    ChildLines children_lines() const {
        ChildLines bytes;
        if (std::FILE* file = std::fopen(writes_path_.c_str(), "r")) {
            std::fseek(file, static_cast<long>(lines_at_start_), SEEK_SET);
            const std::string prefix = "\t" + name_ + "\t";
            const char* suffix = " (tt-metal cache)\n";
            char line[4096];
            while (std::fgets(line, sizeof line, file) != nullptr) {
                if (std::strstr(line, prefix.c_str()) == nullptr) {
                    continue;
                }
                const std::int64_t value = std::strtoll(line, nullptr, 10);
                const std::size_t n = std::strlen(line);
                bytes.all += value;
                if (n > std::strlen(suffix) && std::strcmp(line + n - std::strlen(suffix), suffix) == 0) {
                    bytes.tt_metal_cache += value;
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
    std::set<std::string> tt_metal_tops_;  // the names of the keys where cases found changes
    const doctest::TestCaseData* current_ = nullptr;
    std::int64_t written_at_start_ = 0;
    timespec started_{};
    std::int64_t lines_at_start_ = 0;
    std::int64_t children_at_start_ = 0;
    std::int64_t compiler_outputs_ = 0;  // of the last tt_metal_rewritten()
};

}  // namespace ttiom::test

REGISTER_LISTENER("ttiom_test_times", 1, ttiom::test::TestTimes);
