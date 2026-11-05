// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "ref_dump.hpp"

using ttiom::test::RefDump;

namespace {

const std::filesystem::path sample = TTIOM_REF_DUMP_SAMPLE;

// The flat index formulas of python/tests/ref/ref_dump_sample.py.
float bf16_value(std::int64_t i) { return static_cast<float>(i - 12) / 8.0f; }
float f32_value(std::int64_t i) { return static_cast<float>(i * 7 - 50) / 64.0f; }
std::int64_t i64_value(std::int64_t i) { return (i - 3) * (std::int64_t{1} << 33) + i; }
std::int32_t i32_value(std::int64_t i) { return i % 4 == 3 ? -1 : static_cast<std::int32_t>(i * 1000 - 5000); }
std::uint8_t u8_value(std::int64_t i) { return static_cast<std::uint8_t>((i * 37) % 256); }
std::uint8_t bool_value(std::int64_t i) { return i % 3 == 0 ? 1 : 0; }

// A fresh directory for crafted files, removed with the object.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "ttiom_ref_dump_XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        path = tmpl;
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

// A safetensors file: the header's little-endian u64 length, the header, then `data`.
std::filesystem::path write_file(
    const std::filesystem::path& path, const std::string& header, const std::vector<char>& data) {
    std::ofstream f(path, std::ios::binary);
    std::uint64_t n = header.size();
    for (int b = 0; b < 8; ++b) {
        f.put(static_cast<char>((n >> (8 * b)) & 0xff));
    }
    f << header;
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    return path;
}

// The bytes this process has read from block devices (/proc/self/io), page faults on mappings included.
std::uint64_t read_bytes() {
    std::ifstream io("/proc/self/io");
    std::string key;
    std::uint64_t value = 0;
    while (io >> key >> value) {
        if (key == "read_bytes:") {
            return value;
        }
    }
    FAIL("no read_bytes in /proc/self/io");
    return 0;
}

// Throws std::runtime_error whose message names the file.
void check_refused(const std::filesystem::path& path, auto&& action) {
    try {
        action();
        FAIL("no exception for " << path);
    } catch (const std::runtime_error& e) {
        CHECK_MESSAGE(std::string(e.what()).find(path.string()) != std::string::npos, e.what());
    }
}

}  // namespace

TEST_CASE("the reader finds the sample's names, dtypes, shapes and metadata") {
    const auto dump = RefDump::open(sample);
    CHECK(dump.names() == std::vector<std::string>{"bf16", "bool", "empty", "f32", "i32", "i64", "u8"});

    const std::map<std::string, std::pair<std::string, std::vector<std::int64_t>>> expected{
        {"bf16", {"BF16", {2, 3, 4}}},
        {"f32", {"F32", {3, 5}}},
        {"i64", {"I64", {2, 3}}},
        {"i32", {"I32", {4, 3}}},
        {"u8", {"U8", {2, 5}}},
        {"bool", {"BOOL", {3, 4}}},
        {"empty", {"BF16", {0, 8}}},
    };
    for (const auto& [name, dtype_shape] : expected) {
        CAPTURE(name);
        CHECK(dump.dtype(name) == dtype_shape.first);
        CHECK(dump.shape(name) == dtype_shape.second);
    }

    const std::map<std::string, std::string> metadata{
        {"fixture", "sample"},
        {"prompt", "p0"},
        {"phase", "decode"},
        {"step", "1"},
        {"start_pos", "17"},
        {"first_pos", "17"},
        {"layer", "3"},
        {"rounding", "linear+indexer"},
        {"commit", "0123456789abcdef0123456789abcdef01234567-dirty"},
    };
    for (const auto& [key, value] : metadata) {
        CHECK(dump.metadata(key) == value);
    }
}

TEST_CASE("the reader gives every value of the sample bitwise") {
    const auto dump = RefDump::open(sample);

    const auto bf16 = dump.data<std::uint16_t>("bf16");
    REQUIRE(bf16.size() == 24);
    for (std::size_t i = 0; i < bf16.size(); ++i) {
        CHECK(
            std::bit_cast<std::uint32_t>(ttiom::test::bf16_to_float(bf16[i])) ==
            std::bit_cast<std::uint32_t>(bf16_value(i)));
    }
    const auto f32 = dump.data<float>("f32");
    REQUIRE(f32.size() == 15);
    for (std::size_t i = 0; i < f32.size(); ++i) {
        CHECK(std::bit_cast<std::uint32_t>(f32[i]) == std::bit_cast<std::uint32_t>(f32_value(i)));
    }
    const auto i64 = dump.data<std::int64_t>("i64");
    REQUIRE(i64.size() == 6);
    for (std::size_t i = 0; i < i64.size(); ++i) {
        CHECK(i64[i] == i64_value(i));
    }
    const auto i32 = dump.data<std::int32_t>("i32");
    REQUIRE(i32.size() == 12);
    for (std::size_t i = 0; i < i32.size(); ++i) {
        CHECK(i32[i] == i32_value(i));
    }
    const auto u8 = dump.data<std::uint8_t>("u8");
    REQUIRE(u8.size() == 10);
    for (std::size_t i = 0; i < u8.size(); ++i) {
        CHECK(u8[i] == u8_value(i));
    }
    const auto flags = dump.data<std::uint8_t>("bool");
    REQUIRE(flags.size() == 12);
    for (std::size_t i = 0; i < flags.size(); ++i) {
        CHECK(flags[i] == bool_value(i));
    }
    CHECK(dump.data<std::uint16_t>("empty").empty());
}

TEST_CASE("bf16_to_float widens the bits") {
    CHECK(ttiom::test::bf16_to_float(0x3f80) == 1.0f);
    CHECK(ttiom::test::bf16_to_float(0xc0a0) == -5.0f);
    CHECK(ttiom::test::bf16_to_float(0x3e00) == 0.125f);
}

TEST_CASE("the reader refuses a wrong type, unknown names and a missing file") {
    const auto dump = RefDump::open(sample);
    try {
        (void)dump.data<float>("bf16");
        FAIL("no exception");
    } catch (const std::runtime_error& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find("bf16") != std::string::npos, what);
        CHECK_MESSAGE(what.find("BF16") != std::string::npos, what);
        CHECK_MESSAGE(what.find("float") != std::string::npos, what);
    }
    CHECK_THROWS_AS((void)dump.data<std::int32_t>("i64"), std::runtime_error);
    CHECK_THROWS_AS((void)dump.data<float>("attn.nope"), std::out_of_range);
    CHECK_THROWS_AS((void)dump.dtype("attn.nope"), std::out_of_range);
    CHECK_THROWS_WITH_AS((void)dump.metadata("nope"), doctest::Contains("nope"), std::out_of_range);

    TempDir dir;
    check_refused(dir.path / "missing.safetensors", [&] { (void)RefDump::open(dir.path / "missing.safetensors"); });
}

TEST_CASE("the reader refuses corrupt files, naming the path") {
    TempDir dir;
    const std::vector<char> data(16, 0);
    auto header = [](const std::string& tensor) { return R"({"__metadata__":{"k":"v"},"t":)" + tensor + "}"; };

    SUBCASE("a header length past the end of the file") {
        auto path = dir.path / "long.safetensors";
        std::ofstream(path, std::ios::binary) << std::string("\xff\x00\x00\x00\x00\x00\x00\x00{}", 10);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("a file shorter than the header length field") {
        auto path = dir.path / "short.safetensors";
        std::ofstream(path, std::ios::binary) << "abc";
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("a header that is not JSON") {
        auto path = write_file(dir.path / "json.safetensors", "{nope", data);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("data offsets out of range") {
        auto path = write_file(
            dir.path / "range.safetensors", header(R"({"dtype":"F32","shape":[8],"data_offsets":[0,32]})"), data);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("a size that does not match the shape") {
        auto path = write_file(
            dir.path / "size.safetensors", header(R"({"dtype":"F32","shape":[3],"data_offsets":[0,8]})"), data);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("an unknown dtype") {
        auto path = write_file(
            dir.path / "dtype.safetensors", header(R"({"dtype":"F16","shape":[2],"data_offsets":[0,4]})"), data);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("a negative dimension") {
        auto path = write_file(
            dir.path / "dim.safetensors", header(R"({"dtype":"U8","shape":[-1],"data_offsets":[0,0]})"), data);
        check_refused(path, [&] { (void)RefDump::open(path); });
    }
    SUBCASE("misaligned F32 data") {
        std::string h = header(R"({"dtype":"F32","shape":[2],"data_offsets":[1,9]})");
        h.resize((h.size() + 7) / 8 * 8, ' ');  // the data section starts 8-aligned, so offset 1 is misaligned
        auto path = write_file(dir.path / "align.safetensors", h, data);
        const auto dump = RefDump::open(path);
        check_refused(path, [&] { (void)dump.data<float>("t"); });
    }
}

TEST_CASE("RefDump moves") {
    auto a = RefDump::open(sample);
    RefDump b = std::move(a);
    CHECK(b.dtype("f32") == "F32");
    a = std::move(b);
    CHECK(a.data<float>("f32").size() == 15);
}

TEST_CASE("the reader gives F8_E4M3 and F8_E8M0 tensors as raw bytes") {
    TempDir dir;
    const std::vector<char> data{'\x01', '\x7e', '\x80', '\xff', '\x05', '\x7f'};
    auto path = write_file(
        dir.path / "f8.safetensors",
        R"({"e":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},)"
        R"("s":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[4,6]}})",
        data);
    const auto dump = RefDump::open(path);
    CHECK(dump.dtype("e") == "F8_E4M3");
    CHECK(dump.dtype("s") == "F8_E8M0");
    const auto e = dump.data<std::uint8_t>("e");
    const auto s = dump.data<std::uint8_t>("s");
    CHECK(std::vector<std::uint8_t>(e.begin(), e.end()) == std::vector<std::uint8_t>{0x01, 0x7e, 0x80, 0xff});
    CHECK(std::vector<std::uint8_t>(s.begin(), s.end()) == std::vector<std::uint8_t>{0x05, 0x7f});
}

// Opening a dump reads only its header from disk: s2's sample walk opens ~3150 call records for their metadata,
// and a mapping's readahead around the header page would read ~50 KiB of tensor data per file.
TEST_CASE("open reads the header, not the readahead around it") {
    TempDir dir;
    const std::vector<char> data(std::size_t{1} << 20, '\x5a');
    const auto path = write_file(
        dir.path / "big.safetensors",
        R"({"__metadata__":{"module":"m"},"t":{"dtype":"U8","shape":[1048576],"data_offsets":[0,1048576]}})",
        data);
    {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        REQUIRE(fd >= 0);
        REQUIRE(::fdatasync(fd) == 0);
        REQUIRE(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0);  // cold, as on a first run
        ::close(fd);
    }
    const std::uint64_t before = read_bytes();
    const auto dump = RefDump::open(path);
    const std::uint64_t header = read_bytes() - before;
    CHECK(dump.metadata("module") == "m");
    CHECK_MESSAGE(header <= 16 * 1024, header, " bytes read by open");  // no-op on tmpfs: nothing to evict
    const auto t = dump.data<std::uint8_t>("t");
    CHECK(t.size() == data.size());
    CHECK(t.back() == 0x5a);
}

TEST_CASE("open_all opens every file in parallel, in path order, and names the first bad one") {
    TempDir dir;
    const std::vector<char> data(4, 0);
    std::vector<std::filesystem::path> paths;
    constexpr int kFiles = 40;
    paths.reserve(kFiles);
    for (int i = 0; i < kFiles; ++i) {
        paths.push_back(write_file(
            dir.path / ("d" + std::to_string(i) + ".safetensors"),
            R"({"__metadata__":{"i":")" + std::to_string(i) +
                R"("},"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})",
            data));
    }
    const auto dumps = RefDump::open_all(paths, 8);
    REQUIRE(dumps.size() == paths.size());
    for (std::size_t i = 0; i < paths.size(); ++i) {
        CHECK(dumps[i].path() == paths[i]);
        CHECK(dumps[i].metadata("i") == std::to_string(i));
    }
    CHECK(RefDump::open_all({}, 8).empty());

    auto bad = paths;
    bad[31] = dir.path / "missing31.safetensors";
    bad[7] = write_file(dir.path / "bad7.safetensors", "{nope", data);
    check_refused(bad[7], [&] { (void)RefDump::open_all(bad, 8); });
}
