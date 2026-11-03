// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "loader_test.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/ista.hpp"

using ttiom::FileRange;
using ttiom::IstaExperts;
using ttiom::IstaGguf;
using ttiom::LoadError;
using ttiom::MapMode;
using ttiom::Matrix;
using ttiom::gguf::Type;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using ttiom::test::loader::scratch_dir;
using json = nlohmann::json;

namespace {

const std::map<std::string, Matrix> matrices{{"gate", Matrix::gate}, {"up", Matrix::up}, {"down", Matrix::down}};
const std::map<std::string, Type> ista_types{
    {"IQ2_XXS", Type::IQ2_XXS}, {"IQ2_XS", Type::IQ2_XS}, {"IQ2_S", Type::IQ2_S}, {"IQ3_XXS", Type::IQ3_XXS}};

const json& ista() { return record()["ista"]; }

std::filesystem::path model_dir() { return fixture("model"); }

std::filesystem::path shard_path(std::uint32_t file) {
    return fixture(ista()["shards"][file]["file"].get<std::string>());
}

// Bytes [offset, offset + size) of a file, read with plain ifstream.
std::vector<std::byte> file_bytes(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t size) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    f.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::byte> bytes(size);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    REQUIRE(f.gcount() == static_cast<std::streamsize>(size));
    return bytes;
}

std::vector<std::byte> to_vector(std::span<const std::byte> bytes) { return {bytes.begin(), bytes.end()}; }

// A scratch directory of symlinks to the synthetic shards: link name -> shard index.
std::filesystem::path link_dir(const std::string& name, const std::map<std::uint32_t, std::uint32_t>& links) {
    const auto dir = scratch_dir() / name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (const auto& [as, file] : links) {
        std::filesystem::create_symlink(shard_path(file), dir / IstaGguf::shard_name(as));
    }
    return dir;
}

// VmLck of /proc/self/status, in bytes.
std::uint64_t vm_lck() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.starts_with("VmLck:")) {
            return std::stoull(line.substr(6)) * 1024;  // "VmLck:     123 kB"
        }
    }
    FAIL("no VmLck in /proc/self/status");
    return 0;
}

// Whether mlock reaches the kernel: the sanitizers' interceptors (ASan, TSan) make
// mlock and munlock no-ops, so VmLck cannot show what lock() did.
bool mlock_counts() {
    static const bool counts = [] {
        const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        void* p = ::operator new(page, std::align_val_t{page});
        const std::uint64_t before = vm_lck();
        const bool locked = ::mlock(p, page) == 0 && vm_lck() >= before + page;
        ::munlock(p, page);
        ::operator delete(p, std::align_val_t{page});
        return locked;
    }();
    if (!counts) {
        MESSAGE("mlock is a no-op in this build (sanitizer interceptors): the VmLck checks are skipped");
    }
    return counts;
}

// Sets RLIMIT_MEMLOCK's soft limit for the scope; restores it after.
class SoftLimit {
public:
    explicit SoftLimit(rlim_t soft) {
        REQUIRE(::getrlimit(RLIMIT_MEMLOCK, &saved_) == 0);
        rlimit changed = saved_;
        changed.rlim_cur = soft;
        REQUIRE(::setrlimit(RLIMIT_MEMLOCK, &changed) == 0);
    }
    SoftLimit(const SoftLimit&) = delete;
    SoftLimit& operator=(const SoftLimit&) = delete;
    ~SoftLimit() { ::setrlimit(RLIMIT_MEMLOCK, &saved_); }
    const rlimit& saved() const { return saved_; }

private:
    rlimit saved_{};
};

rlimit memlock_limit() {
    rlimit limit{};
    REQUIRE(::getrlimit(RLIMIT_MEMLOCK, &limit) == 0);
    return limit;
}

int layer_count(const IstaGguf& ista_gguf) {
    return static_cast<int>(ista_gguf.metadata().get<std::uint32_t>("deepseek41.block_count"));
}

// The sum of the expert tensors' sizes, and of their page-rounded ranges (lock()'s bytes needed).
std::pair<std::uint64_t, std::uint64_t> expert_bytes(const IstaGguf& ista_gguf) {
    const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    std::uint64_t sizes = 0;
    std::uint64_t needed = 0;
    for (int layer = 0; layer < layer_count(ista_gguf); ++layer) {
        for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
            const FileRange& bytes = ista_gguf.experts(layer, m).bytes;
            sizes += bytes.size;
            needed += (bytes.offset + bytes.size + page - 1) / page * page - bytes.offset / page * page;
        }
    }
    return {sizes, needed};
}

// Whether lock() of `needed` bytes can succeed under the current soft limit.
bool limit_allows(std::uint64_t needed) {
    const rlim_t soft = memlock_limit().rlim_cur;
    return soft == RLIM_INFINITY || soft >= needed + vm_lck();
}

std::filesystem::path real_dir() { return ttiom::test::require_path("TTIOM_ISTA_DIR"); }

// The allocation file's expert types: lines "<name>: <TYPE>" whose name contains _exps.
std::map<std::string, std::string> allocated_types() {
    const auto path = real_dir() / "tensor-allocation" / "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS.rco-allocation.txt";
    std::ifstream f(path);
    REQUIRE_MESSAGE(f, path.string());
    std::map<std::string, std::string> types;
    for (std::string line; std::getline(f, line);) {
        const auto colon = line.find(": ");
        if (line.starts_with("#") || colon == std::string::npos || line.find("_exps") >= colon) {
            continue;
        }
        types[line.substr(0, colon)] = line.substr(colon + 2);
    }
    return types;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("ista: shard names are the real IQ2_XS names of the record") {
        for (std::uint32_t file = 0; file < IstaGguf::shard_count; ++file) {
            CHECK(shard_path(file).filename() == IstaGguf::shard_name(file));
        }
        CHECK(IstaGguf::shard_name(3) == "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00004.gguf");
    }

    TEST_CASE("ista: the synthetic shards hold only the split keys after shard 1") {
        const IstaGguf ista_gguf(model_dir());
        std::vector<std::string> split{"split.no", "split.count", "split.tensors.count"};
        for (std::uint32_t file = 1; file < IstaGguf::shard_count; ++file) {
            const ttiom::gguf::Reader header(shard_path(file));
            const auto keys = header.keys();
            CHECK(std::vector<std::string>(keys.begin(), keys.end()) == split);
        }
    }

    TEST_CASE("ista: the synthetic shards have all four types and layer 1 split across shards 2 and 3") {
        const IstaGguf ista_gguf(model_dir());
        std::set<Type> types;
        for (int layer = 0; layer < layer_count(ista_gguf); ++layer) {
            for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
                types.insert(ista_gguf.experts(layer, m).type);
            }
        }
        CHECK(types == std::set<Type>{Type::IQ2_XXS, Type::IQ2_XS, Type::IQ2_S, Type::IQ3_XXS});
        CHECK(ista_gguf.experts(1, Matrix::gate).bytes.file == 1);
        CHECK(ista_gguf.experts(1, Matrix::down).bytes.file == 1);
        CHECK(ista_gguf.experts(1, Matrix::up).bytes.file == 2);
        for (std::uint32_t file = 0; file < IstaGguf::shard_count; ++file) {
            CHECK_FALSE(ista().at("shards")[file]["tensors"].empty());
        }
    }

    TEST_CASE("ista: experts equal the record's types shapes and byte ranges") {
        const IstaGguf ista_gguf(model_dir());
        CHECK(ista().at("experts").size() == 3 * ista()["shape"]["layers"].get<std::size_t>());
        for (const auto& e : ista()["experts"]) {
            CAPTURE(e["name"].get<std::string>());
            const IstaExperts& t = ista_gguf.experts(e["layer"].get<int>(), matrices.at(e["matrix"]));
            CHECK(t.type == ista_types.at(e["type"]));
            CHECK(std::vector<std::uint64_t>(t.ne.begin(), t.ne.end()) == e["ne"].get<std::vector<std::uint64_t>>());
            CHECK(t.bytes == FileRange{e["shard"].get<std::uint32_t>(), e["offset"], e["size"]});
            CHECK(t.slice_size == e["slice_bytes"].get<std::uint64_t>());
            CHECK(t.data == nullptr);
        }
    }

    TEST_CASE("ista: expert slices follow the slice formula") {
        const IstaGguf ista_gguf(model_dir());
        const std::map<Type, std::uint64_t> block_bytes{
            {Type::IQ2_XXS, 66}, {Type::IQ2_XS, 74}, {Type::IQ2_S, 82}, {Type::IQ3_XXS, 98}};
        const int experts = ista()["shape"]["experts"].get<int>();
        for (const auto& e : ista()["experts"]) {
            CAPTURE(e["name"].get<std::string>());
            const int layer = e["layer"].get<int>();
            const Matrix m = matrices.at(e["matrix"]);
            const auto ne = e["ne"].get<std::vector<std::uint64_t>>();
            const std::uint64_t slice = ne[0] * ne[1] / 256 * block_bytes.at(ista_types.at(e["type"]));
            for (int expert = 0; expert < experts; ++expert) {
                const auto offset = e["offset"].get<std::uint64_t>() + static_cast<std::uint64_t>(expert) * slice;
                CHECK(ista_gguf.expert_slice(layer, m, expert) == FileRange{e["shard"], offset, slice});
            }
        }
    }

    TEST_CASE("ista: read returns the file bytes of experts 0 X/2 and X-1") {
        const IstaGguf ista_gguf(model_dir());
        ttiom::io::AlignedBuffer buf;
        const int x = ista()["shape"]["experts"].get<int>();
        for (const auto& e : ista()["experts"]) {
            const auto file = e["shard"].get<std::uint32_t>();
            for (const int expert : {0, x / 2, x - 1}) {
                CAPTURE(e["name"].get<std::string>());
                CAPTURE(expert);
                const FileRange range = ista_gguf.expert_slice(e["layer"].get<int>(), matrices.at(e["matrix"]), expert);
                const auto slice = e["slice_bytes"].get<std::uint64_t>();
                const auto offset = e["offset"].get<std::uint64_t>() + static_cast<std::uint64_t>(expert) * slice;
                CHECK(to_vector(ista_gguf.read(range, buf)) == file_bytes(shard_path(file), offset, slice));
            }
        }
    }

    TEST_CASE("ista: metadata is shard 1") {
        const IstaGguf ista_gguf(model_dir());
        const auto& metadata = ista_gguf.metadata();
        CHECK(metadata.path() == model_dir() / IstaGguf::shard_name(0));
        CHECK(metadata.get<std::string>("general.architecture") == "deepseek41");
        const auto layers = ista()["shape"]["layers"].get<std::size_t>();
        CHECK(metadata.get_array<float>("deepseek41.swiglu_clamp_exp") == std::vector<float>(layers, 10.0F));
        CHECK(metadata.get<std::int32_t>("split.tensors.count") == ista()["shape"]["tensors"].get<std::int32_t>());
    }

    TEST_CASE("ista: reader gives the shards in file order") {
        const IstaGguf ista_gguf(model_dir());
        for (std::uint32_t file = 0; file < IstaGguf::shard_count; ++file) {
            CHECK(ista_gguf.reader(file).path() == model_dir() / IstaGguf::shard_name(file));
            CHECK(ista_gguf.reader(file).size() == ista()["shards"][file]["size"].get<std::uint64_t>());
        }
    }

    TEST_CASE("ista: a layer matrix expert or file index out of range throws out_of_range") {
        const IstaGguf ista_gguf(model_dir());
        const int layers = ista()["shape"]["layers"].get<int>();
        const int experts = ista()["shape"]["experts"].get<int>();
        CHECK_THROWS_AS(ista_gguf.experts(-1, Matrix::gate), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.experts(layers, Matrix::up), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.experts(0, static_cast<Matrix>(3)), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.expert_slice(layers, Matrix::down, 0), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.expert_slice(0, Matrix::down, -1), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.expert_slice(0, Matrix::down, experts), std::out_of_range);
        CHECK_THROWS_AS(ista_gguf.reader(IstaGguf::shard_count), std::out_of_range);
        ttiom::io::AlignedBuffer buf;
        CHECK_THROWS_AS(ista_gguf.read(FileRange{IstaGguf::shard_count, 0, 1}, buf), std::out_of_range);
        CHECK_NOTHROW(ista_gguf.expert_slice(layers - 1, Matrix::down, experts - 1));
    }

    TEST_CASE("ista: a missing shard throws LoadError naming it") {
        const auto dir = link_dir("missing", {{0, 0}, {1, 1}, {3, 3}});
        const auto missing = (dir / IstaGguf::shard_name(2)).string();
        CHECK_THROWS_WITH_AS(IstaGguf{dir}, doctest::Contains(missing.c_str()), LoadError);
    }

    TEST_CASE("ista: swapped shards 2 and 3 throw LoadError naming the shard and split.no") {
        const auto dir = link_dir("swapped", {{0, 0}, {1, 2}, {2, 1}, {3, 3}});
        const auto first = (dir / IstaGguf::shard_name(1)).string();
        CHECK_THROWS_WITH_AS(IstaGguf{dir}, doctest::Contains((first + ": split.no").c_str()), LoadError);
    }

    TEST_CASE("ista: a block_count beyond the shards' tensors throws LoadError naming shard 1") {
        // Shard 1 copied with deepseek41.block_count = 2^32 - 1, shards 2-4 linked.
        const auto dir = link_dir("block_count", {{1, 1}, {2, 2}, {3, 3}});
        const auto copy = dir / IstaGguf::shard_name(0);
        auto bytes = file_bytes(shard_path(0), 0, std::filesystem::file_size(shard_path(0)));
        const std::string key = "deepseek41.block_count";
        const auto* begin = reinterpret_cast<const char*>(bytes.data());
        const std::string_view text(begin, bytes.size());
        const auto at = text.find(key);
        REQUIRE(at != std::string_view::npos);
        const std::size_t value = at + key.size() + 4;               // after the u32 value type
        REQUIRE(std::to_integer<int>(bytes[at + key.size()]) == 4);  // GGUF UINT32
        std::fill_n(bytes.begin() + static_cast<std::ptrdiff_t>(value), 4, std::byte{0xff});
        std::ofstream(copy, std::ios::binary)
            .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        CHECK_THROWS_WITH_AS(
            IstaGguf{dir}, doctest::Contains((copy.string() + ": deepseek41.block_count").c_str()), LoadError);
    }

    TEST_CASE("ista: the symlinked shards open as the originals") {
        const auto dir = link_dir("all", {{0, 0}, {1, 1}, {2, 2}, {3, 3}});
        const IstaGguf ista_gguf(dir);
        CHECK(ista_gguf.experts(1, Matrix::up).bytes.file == 2);
    }

    TEST_CASE("ista: with MapMode::map the bytes behind data equal the file") {
        IstaGguf opened(model_dir(), MapMode::map);
        const IstaGguf ista_gguf(std::move(opened));  // data survives a move
        for (const auto& e : ista()["experts"]) {
            CAPTURE(e["name"].get<std::string>());
            const IstaExperts& t = ista_gguf.experts(e["layer"].get<int>(), matrices.at(e["matrix"]));
            REQUIRE(t.data != nullptr);
            const auto size = e["size"].get<std::uint64_t>();
            CHECK(
                std::vector<std::byte>(t.data, t.data + size) ==
                file_bytes(shard_path(e["shard"]), e["offset"].get<std::uint64_t>(), size));
        }
    }

    TEST_CASE("ista: lock with MapMode::none throws logic_error") {
        const IstaGguf ista_gguf(model_dir());
        CHECK_THROWS_AS(ista_gguf.lock(), std::logic_error);
    }

    TEST_CASE("ista: map_locked under a 64 KiB RLIMIT_MEMLOCK throws LoadError and locks nothing") {
        const auto [sizes, needed] = expert_bytes(IstaGguf(model_dir()));
        const rlimit before = memlock_limit();
        {
            const SoftLimit soft(rlim_t{64} * 1024);
            const std::uint64_t locked = vm_lck();
            const std::string what = [&] {
                try {
                    IstaGguf ista_gguf(model_dir(), MapMode::map_locked);
                } catch (const LoadError& e) {
                    return std::string(e.what());
                }
                return std::string("no LoadError");
            }();
            CHECK(what.find("RLIMIT_MEMLOCK") != std::string::npos);
            CHECK(what.find(std::to_string(64 * 1024)) != std::string::npos);
            CHECK(what.find(std::to_string(needed)) != std::string::npos);
            CHECK(vm_lck() == locked);
        }
        CHECK(memlock_limit().rlim_cur == before.rlim_cur);
        CHECK(memlock_limit().rlim_max == before.rlim_max);
    }

    TEST_CASE("ista: map_locked and map then lock raise VmLck by the expert tensors") {
        const SoftLimit soft(memlock_limit().rlim_max);
        const auto [sizes, needed] = expert_bytes(IstaGguf(model_dir()));
        const std::uint64_t before = vm_lck();
        if (!limit_allows(needed)) {
            MESSAGE("RLIMIT_MEMLOCK's hard limit is below the bytes needed: checking the LoadError instead");
            CHECK_THROWS_AS(IstaGguf(model_dir(), MapMode::map_locked), LoadError);
            CHECK(vm_lck() == before);
            return;
        }
        const bool counts = mlock_counts();
        {
            const IstaGguf locked(model_dir(), MapMode::map_locked);
            CHECK((!counts || vm_lck() >= before + sizes));
            CHECK_NOTHROW(locked.lock());
        }
        CHECK(vm_lck() == before);
        {
            const IstaGguf mapped(model_dir(), MapMode::map);
            CHECK(vm_lck() == before);
            mapped.lock();
            CHECK((!counts || vm_lck() >= before + sizes));
            CHECK_NOTHROW(mapped.lock());
        }
        CHECK(vm_lck() == before);
    }

    TEST_CASE("ista: an mlock failing midway unlocks what lock locked") {
        if (::geteuid() == 0) {
            MESSAGE("skipped: as root (CAP_IPC_LOCK) the kernel ignores RLIMIT_MEMLOCK, so no mlock fails");
            return;
        }
        if (!mlock_counts()) {
            return;  // no mlock can fail
        }
        const IstaGguf mapped(model_dir(), MapMode::map);
        const auto [sizes, needed] = expert_bytes(mapped);
        // 1 MiB locked beforehand: the pre-check (limit = bytes needed) passes, and the kernel's
        // cumulative count passes the limit at a later tensor. The double-counted neighbour pages
        // of the bytes needed are far fewer than 1 MiB.
        constexpr std::size_t held_size = 1 << 20;
        struct Held {
            std::byte* p = static_cast<std::byte*>(::operator new(held_size, std::align_val_t{4096}));
            ~Held() {
                ::munlock(p, held_size);
                ::operator delete(p, std::align_val_t{4096});
            }
        } held;
        const std::uint64_t before = vm_lck();
        REQUIRE(::mlock(held.p, held_size) == 0);
        const std::uint64_t holding = vm_lck();
        REQUIRE(holding == before + held_size);
        {
            const SoftLimit soft(needed);
            CHECK_THROWS_WITH_AS(mapped.lock(), doctest::Contains("_exps.weight: mlock: "), LoadError);
            CHECK(vm_lck() == holding);
        }
    }

    TEST_CASE("ista: concurrent lock calls both return, race-free") {
        const SoftLimit soft(memlock_limit().rlim_max);
        const IstaGguf mapped(model_dir(), MapMode::map);
        const auto [sizes, needed] = expert_bytes(mapped);
        const std::uint64_t before = vm_lck();
        const bool allowed = limit_allows(needed);
        std::array<int, 2> errors{};
        {
            std::array<std::jthread, 2> threads;
            for (std::size_t i = 0; i < threads.size(); ++i) {
                threads[i] = std::jthread([&mapped, &errors, i] {
                    try {
                        mapped.lock();
                    } catch (const LoadError&) {
                        errors[i] = 1;
                    }
                });
            }
        }
        if (allowed) {
            CHECK(errors == std::array<int, 2>{0, 0});
            if (mlock_counts()) {
                CHECK(vm_lck() >= before + sizes);
            }
        } else {
            CHECK(errors == std::array<int, 2>{1, 1});
            CHECK(vm_lck() == before);
        }
    }
}

// On the real shards: headers and 64 slices only, never whole payloads (except the [ram] case).
TEST_SUITE("model") {
    TEST_CASE("ista: real shards hold 120 expert tensors of the allocation file's types") {
        const IstaGguf ista_gguf(real_dir());
        const auto allocated = allocated_types();
        REQUIRE(allocated.size() == 120);
        REQUIRE(layer_count(ista_gguf) == 40);
        for (const auto& [name, type] : allocated) {
            CAPTURE(name);
            const auto dot = name.find('.', 4);
            const int layer = std::stoi(name.substr(4, dot - 4));
            const Matrix m =
                matrices.at(name.substr(name.find("ffn_") + 4, name.find("_exps") - name.find("ffn_") - 4));
            CHECK(std::string(ttiom::gguf::type_name(ista_gguf.experts(layer, m).type)) == type);
        }
    }

    TEST_CASE("ista: real shards have the four slice sizes and expert 383 ends each tensor") {
        const IstaGguf ista_gguf(real_dir());
        const std::map<Type, std::uint64_t> slices{
            {Type::IQ2_XXS, 3'041'280},
            {Type::IQ2_XS, 3'409'920},
            {Type::IQ2_S, 3'778'560},
            {Type::IQ3_XXS, 4'515'840}};
        for (int layer = 0; layer < 40; ++layer) {
            for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
                CAPTURE(layer);
                CAPTURE(static_cast<int>(m));
                const IstaExperts& t = ista_gguf.experts(layer, m);
                CHECK(t.slice_size == slices.at(t.type));
                const FileRange last = ista_gguf.expert_slice(layer, m, 383);
                CHECK(last.offset + last.size == t.bytes.offset + t.bytes.size);
                CHECK(last.file == t.bytes.file);
            }
        }
    }

    TEST_CASE("ista: real shards give example 2's down slice of layer 39 expert 383") {
        const IstaGguf ista_gguf(real_dir());
        CHECK(
            ista_gguf.expert_slice(39, Matrix::down, 383) ==
            FileRange{3, 29'440'291'904, 29'444'070'464 - 29'440'291'904});
    }

    TEST_CASE("ista: real shards read 64 random slices directly as buffered and as mapped") {
        const IstaGguf ista_gguf(real_dir(), MapMode::map);
        std::vector<ttiom::io::DirectReader> buffered;
        for (std::uint32_t file = 0; file < IstaGguf::shard_count; ++file) {
            CHECK(ista_gguf.reader(file).direct());
            buffered.emplace_back(ista_gguf.reader(file).path(), false);
        }
        std::mt19937_64 rng(0x157A);
        std::uniform_int_distribution<int> layer_of(0, 39), matrix_of(0, 2), expert_of(0, 383);
        ttiom::io::AlignedBuffer buf;
        std::vector<std::byte> expected;
        for (int i = 0; i < 64; ++i) {
            const int layer = layer_of(rng);
            const auto m = static_cast<Matrix>(matrix_of(rng));
            const int expert = expert_of(rng);
            CAPTURE(layer);
            CAPTURE(static_cast<int>(m));
            CAPTURE(expert);
            const FileRange range = ista_gguf.expert_slice(layer, m, expert);
            const auto direct = ista_gguf.read(range, buf);
            expected.resize(range.size);
            buffered[range.file].read(range.offset, expected);
            CHECK(std::equal(direct.begin(), direct.end(), expected.begin(), expected.end()));
            const IstaExperts& t = ista_gguf.experts(layer, m);
            const std::byte* mapped = t.data + (range.offset - t.bytes.offset);
            CHECK(std::equal(mapped, mapped + range.size, expected.begin(), expected.end()));
        }
    }

    TEST_CASE("ista: real shards metadata holds the tokenizer") {
        const IstaGguf ista_gguf(real_dir());
        const auto& metadata = ista_gguf.metadata();
        CHECK(metadata.get<std::string>("tokenizer.ggml.pre") == "joyai-llm");
        // NOLINTBEGIN(bugprone-unchecked-optional-access): value() throws on a missing key, failing the test
        CHECK(metadata.value_info("tokenizer.ggml.tokens").value().count == 129'280);
        CHECK(metadata.value_info("tokenizer.ggml.merges").value().count == 127'741);
        // NOLINTEND(bugprone-unchecked-optional-access)
    }

    TEST_CASE("ista: real shards open a second time within 2 s") {
        {
            const IstaGguf warm(real_dir());
        }
        const auto start = std::chrono::steady_clock::now();
        const IstaGguf ista_gguf(real_dir());
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start;
        MESSAGE("second open: " << took.count() << " s");
        CHECK(took.count() <= 2.0);
    }

    TEST_CASE("ista: real shards lock under map_locked or throw LoadError for RLIMIT_MEMLOCK [ram]") {
        const auto [sizes, needed] = expert_bytes(IstaGguf(real_dir()));
        const rlimit limit = memlock_limit();
        const std::uint64_t before = vm_lck();
        MESSAGE("expert tensors " << sizes << " B, bytes needed " << needed << " B, VmLck " << before << " B");
        try {
            const IstaGguf locked(real_dir(), MapMode::map_locked);
            CHECK(vm_lck() >= before + sizes);
        } catch (const LoadError& e) {
            const std::string what = e.what();
            MESSAGE(what);
            REQUIRE(limit.rlim_cur != RLIM_INFINITY);
            CHECK(limit.rlim_cur < needed);
            CHECK(what.find("RLIMIT_MEMLOCK") != std::string::npos);
            CHECK(what.find(std::to_string(limit.rlim_cur)) != std::string::npos);
            CHECK(what.find(std::to_string(needed)) != std::string::npos);
            CHECK(vm_lck() == before);
        }
    }
}
