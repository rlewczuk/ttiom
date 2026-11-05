// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/io.hpp"

using ttiom::io::AlignedBuffer;
using ttiom::io::DirectReader;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

namespace {

// Set to make the next aligned operator new throw: AlignedBuffer's failed allocation
// without a real huge request, which ASan, TSan and valgrind abort on instead of throwing.
// Under valgrind the case is skipped (can_fail_aligned_new).
thread_local bool fail_next_aligned_new = false;

}  // namespace

// This executable's aligned new and delete: posix_memalign and free, which the
// sanitizers and valgrind intercept, plus the failure above. Both deletes are
// replaced, so no aligned block reaches a delete that did not come from here.
void* operator new(std::size_t size, std::align_val_t alignment) {
    void* p = nullptr;
    const auto a = std::max(static_cast<std::size_t>(alignment), sizeof(void*));
    if (std::exchange(fail_next_aligned_new, false) || ::posix_memalign(&p, a, std::max<std::size_t>(size, 1)) != 0) {
        throw std::bad_alloc();
    }
    return p;
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {

// Whether the aligned new above is the one in use: valgrind replaces it with its own.
// Probed through AlignedBuffer, whose calls valgrind redirects as a pair; a direct
// call here could pair valgrind's new with an inlined copy of the delete above.
bool can_fail_aligned_new() {
    fail_next_aligned_new = true;
    try {
        AlignedBuffer probe(1);
    } catch (const std::bad_alloc&) {
        return true;
    }
    fail_next_aligned_new = false;
    return false;
}

bool aligned(const void* p, std::size_t a) { return reinterpret_cast<std::uintptr_t>(p) % a == 0; }

std::filesystem::path data_path() { return fixture(record()["gguf"]["data"]["file"].get<std::string>()); }

// data.bin as a plain buffered read gives it: what every DirectReader read must equal.
const std::vector<std::byte>& data_bytes() {
    static const std::vector<std::byte> bytes = [] {
        std::ifstream f(data_path(), std::ios::binary);
        std::vector<std::byte> v(record()["gguf"]["data"]["size"].get<std::size_t>());
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size()));
        REQUIRE(f.gcount() == static_cast<std::streamsize>(v.size()));
        return v;
    }();
    return bytes;
}

bool equals_file(std::uint64_t offset, std::span<const std::byte> got) {
    return std::memcmp(data_bytes().data() + offset, got.data(), got.size()) == 0;
}

// Every offset x length of acceptance criterion 13, through read (into plain and
// into 4096-aligned memory) and read_into.
void check_grid(const DirectReader& reader) {
    const std::uint64_t size = data_bytes().size();
    REQUIRE(reader.size() == size);
    for (std::uint64_t offset : {0UL, 1UL, 4095UL, 4096UL, 4097UL, size - 264}) {
        for (std::size_t length : {1UL, 264UL, 4096UL, (3UL << 20) + 7}) {
            CAPTURE(offset);
            CAPTURE(length);
            std::vector<std::byte> dst(length);
            AlignedBuffer aligned_dst(length);
            AlignedBuffer buf;
            if (offset + length > size) {
                CHECK_THROWS_AS(reader.read(offset, dst), std::out_of_range);
                CHECK_THROWS_AS(reader.read(offset, aligned_dst.span()), std::out_of_range);
                CHECK_THROWS_AS(reader.read_into(offset, length, buf), std::out_of_range);
                continue;
            }
            reader.read(offset, dst);
            CHECK(equals_file(offset, dst));
            reader.read(offset, aligned_dst.span());
            CHECK(equals_file(offset, aligned_dst.span()));
            const auto got = reader.read_into(offset, length, buf);
            CHECK(got.size() == length);
            CHECK(got.data() == buf.data() + offset % reader.alignment());
            CHECK(equals_file(offset, got));
        }
    }
}

// A copy of data.bin in /dev/shm, removed with the object.
struct ShmCopy {
    std::filesystem::path path = "/dev/shm/ttiom-loader-" + std::to_string(::getpid()) + "-data.bin";
    ShmCopy() { std::filesystem::copy_file(data_path(), path, std::filesystem::copy_options::overwrite_existing); }
    ~ShmCopy() { std::filesystem::remove(path); }
    ShmCopy(const ShmCopy&) = delete;
    ShmCopy& operator=(const ShmCopy&) = delete;
};

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("io: aligned buffer data is 4096-aligned after construction and every resize") {
        AlignedBuffer buf(1);
        CHECK(buf.size() == 1);
        REQUIRE(buf.data() != nullptr);
        CHECK(aligned(buf.data(), 4096));
        for (std::size_t size : {0UL, 4096UL, 4097UL, 100UL, 3UL << 20, 7UL}) {
            buf.resize(size);
            CHECK(buf.size() == size);
            CHECK(buf.span().size() == size);
            CHECK(aligned(buf.data(), 4096));
        }
        AlignedBuffer empty;
        CHECK(empty.size() == 0);
        CHECK(empty.data() == nullptr);
        empty.resize(10);
        CHECK(aligned(empty.data(), 4096));
    }

    TEST_CASE("io: aligned buffer reallocates only to grow past its capacity") {
        AlignedBuffer buf(10000);
        const std::byte* first = buf.data();
        buf.resize(5);
        CHECK(buf.data() == first);
        buf.resize(10000);
        CHECK(buf.data() == first);
        buf.resize(1 << 20);
        CHECK(aligned(buf.data(), 4096));
    }

    TEST_CASE("io: a resize past the largest buffer throws and changes nothing") {
        // SIZE_MAX - 100 would wrap the rounded-up capacity to 0.
        for (std::size_t huge : {SIZE_MAX - 100, SIZE_MAX / 2, SIZE_MAX}) {
            CAPTURE(huge);
            AlignedBuffer buf(100);
            const std::byte* storage = buf.data();
            CHECK_THROWS_AS(buf.resize(huge), std::bad_alloc);
            CHECK(buf.data() == storage);
            CHECK(buf.size() == 100);
            buf.resize(4096);
            CHECK(buf.data() == storage);
        }
    }

    TEST_CASE("io: a resize whose allocation fails leaves an empty buffer" * doctest::skip(!can_fail_aligned_new())) {
        AlignedBuffer buf(100);
        fail_next_aligned_new = true;
        CHECK_THROWS_AS(buf.resize(8192), std::bad_alloc);
        CHECK_FALSE(fail_next_aligned_new);
        CHECK(buf.data() == nullptr);
        CHECK(buf.size() == 0);
        buf.resize(10);
        CHECK(buf.size() == 10);
        CHECK(aligned(buf.data(), 4096));
    }

    TEST_CASE("io: a moved-from aligned buffer is empty") {
        AlignedBuffer a(5000);
        const std::byte* storage = a.data();
        AlignedBuffer b(std::move(a));
        CHECK(b.data() == storage);
        CHECK(b.size() == 5000);
        CHECK(a.size() == 0);  // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move): under test
        CHECK(a.data() == nullptr);
        AlignedBuffer c(10);
        c = std::move(b);
        CHECK(c.data() == storage);
        CHECK(b.size() == 0);  // NOLINT(bugprone-use-after-move,clang-analyzer-cplusplus.Move): under test
        CHECK(b.data() == nullptr);
    }

    TEST_CASE("io: read and read_into equal the file over the offset and length grid with direct I/O") {
        DirectReader reader(data_path());
        CHECK(reader.path() == data_path());
        REQUIRE_MESSAGE(reader.direct(), "the build tree's file system refuses O_DIRECT");
        CHECK(reader.alignment() >= 512);
        check_grid(reader);
        CHECK(reader.direct());
    }

    TEST_CASE("io: read and read_into equal the file over the offset and length grid with buffered I/O") {
        DirectReader reader(data_path(), false);
        CHECK_FALSE(reader.direct());
        CHECK(reader.alignment() == 4096);
        check_grid(reader);
    }

    TEST_CASE("io: read and read_into equal the file over the offset and length grid on a copy in /dev/shm") {
        ShmCopy copy;
        DirectReader reader(copy.path);
        MESSAGE("/dev/shm: direct() = " << reader.direct() << ", alignment() = " << reader.alignment());
        check_grid(reader);
    }

    TEST_CASE("io: read_into returns the bytes at offset mod alignment and keeps a large enough buffer") {
        DirectReader reader(data_path());
        const std::size_t a = reader.alignment();
        AlignedBuffer buf;
        auto got = reader.read_into(a + 5, 100, buf);
        CHECK(aligned(buf.data(), 4096));
        CHECK(buf.size() == a);
        CHECK(got.data() == buf.data() + 5);
        CHECK(equals_file(a + 5, got));

        buf.resize(1 << 20);
        const std::byte* storage = buf.data();
        for (std::uint64_t offset : {0UL, 7UL, 3 * a - 1, 5000UL}) {
            got = reader.read_into(offset, 70000, buf);
            CHECK(buf.data() == storage);
            CHECK(buf.size() == std::size_t{1} << 20);  // never shrunk
            CHECK(got.data() == buf.data() + offset % a);
            CHECK(equals_file(offset, got));
        }
    }

    TEST_CASE("io: empty reads at the file end succeed and reads past it throw out_of_range") {
        DirectReader reader(data_path());
        const std::uint64_t size = reader.size();
        AlignedBuffer buf;
        CHECK(reader.read_into(size, 0, buf).empty());
        reader.read(size, {});
        std::vector<std::byte> one(1);
        CHECK_THROWS_AS(reader.read(size, one), std::out_of_range);
        CHECK_THROWS_AS(reader.read_into(size + 1, 0, buf), std::out_of_range);
        CHECK_THROWS_AS(reader.read_into(~std::uint64_t{0}, 2, buf), std::out_of_range);
    }

    TEST_CASE("io: a missing file throws LoadError naming the path") {
        const auto missing = fixture("gguf/no-such-file.bin");
        CHECK_THROWS_WITH_AS(DirectReader{missing}, doctest::Contains(missing.string().c_str()), ttiom::LoadError);
        CHECK_THROWS_WITH_AS(
            DirectReader{fixture("gguf")}, doctest::Contains(fixture("gguf").string().c_str()), ttiom::LoadError);
    }

    TEST_CASE("io: a moved reader keeps reading") {
        DirectReader a(data_path());
        DirectReader b(std::move(a));
        std::vector<std::byte> dst(300);
        b.read(4000, dst);
        CHECK(equals_file(4000, dst));
        DirectReader c(data_path(), false);
        c = std::move(b);
        CHECK(c.direct());
        c.read(1, dst);
        CHECK(equals_file(1, dst));
    }

    // 2,000 random reads per thread: what a shared reader can get wrong is state that concurrent calls share (a file
    // offset, a buffer, the fallback to buffered reads), which shows as soon as calls from the 16 threads overlap, so
    // the count only has to keep all 16 reading at once, through read() and read_into() and on and off the alignment.
    // A shared offset (lseek and read for pread) fails it. ~1.4 s quiet (load 5), ~1.8 s at load ~33, with the
    // fixtures in $TTIOM_TMP_DIR's machine-wide cache, a QLC disk here, whose O_DIRECT reads are slow; more reads
    // check nothing more and cost ~0.5 s per 1,000 per thread there (docs/TESTING_MANUAL.md § Test duration).
    TEST_CASE("io: 16 threads sharing one direct reader all read the right bytes") {
        const DirectReader reader(data_path());
        REQUIRE(reader.direct());
        const std::uint64_t size = reader.size();
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        threads.reserve(16);
        for (int t = 0; t < 16; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937_64 rng(1000 + t);
                std::uniform_int_distribution<std::size_t> length_of(1, 65536);
                std::vector<std::byte> dst;
                AlignedBuffer buf;
                for (int i = 0; i < 2000; ++i) {
                    const std::size_t length = length_of(rng);
                    const std::uint64_t offset = std::uniform_int_distribution<std::uint64_t>(0, size - length)(rng);
                    std::span<const std::byte> got;
                    if (i % 2 == 0) {
                        dst.resize(length);
                        reader.read(offset, dst);
                        got = dst;
                    } else {
                        got = reader.read_into(offset, length, buf);
                    }
                    if (!equals_file(offset, got)) {
                        wrong.fetch_add(1);
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        CHECK(wrong.load() == 0);
        CHECK(reader.direct());
    }
}
