// SPDX-License-Identifier: Apache-2.0

// engram_lookup_host (LOOKUP spec § Tests): the host half of Engram. Hashing against golden engram.hash with ISTA
// shard 1's tables; row reads and Lookup on the loader's synthetic Engram File (TTIOM_LOADER_FIXTURES); the
// dequantization against an ldexp decode.

#include <doctest/doctest.h>
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "golden.hpp"
#include "selection.hpp"
#include "test_paths.hpp"
#include "engram/testing_lookup.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/ista.hpp"

using namespace ttiom::engram;
using ttiom::dense::Mode;
using ttiom::dense::Step;
namespace golden = ttiom::test::dense;

namespace {

std::uint16_t bits(bfloat16 v) { return std::bit_cast<std::uint16_t>(v); }

// E4M3fn code c (not NaN) by its fields: (-1)^s · (e ? 1 + m/8 : m/8) · 2^(e ? e - 7 : -6).
double e4m3(unsigned c) {
    const unsigned s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = std::ldexp(e ? 1.0 + m / 8.0 : m / 8.0, e ? static_cast<int>(e) - 7 : -6);
    return s ? -v : v;
}

std::filesystem::path fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / relative;
}

// The loader fixtures' record.json (as test/loader/loader_test.hpp reads it).
const nlohmann::json& record() {
    static const nlohmann::json parsed = [] {
        std::ifstream f(fixture("record.json"));
        if (!f) {
            throw std::runtime_error(fixture("record.json").string() + ": cannot open; run the loader_fixtures test");
        }
        return nlohmann::json::parse(f);
    }();
    return parsed;
}

const HashTables& ista_tables() {
    static const HashTables tables = HashTables::from(
        ttiom::gguf::Reader(ttiom::test::require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0)));
    return tables;
}

// The golden sets of dense_fast(), each once: s2 and c1.
std::vector<std::string> golden_sets() {
    std::vector<std::string> sets;
    for (const auto& run : golden::dense_fast().runs) {
        if (std::find(sets.begin(), sets.end(), run.set) == sets.end()) {
            sets.push_back(run.set);
        }
    }
    return sets;
}

// Golden engram.hash of a whole set as [end, kTables, kColumns].
std::vector<std::uint32_t> golden_ids(const golden::Golden& g) {
    const std::int64_t n = g.end();
    std::vector<std::uint32_t> ids(static_cast<std::size_t>(n) * kTables * kColumns);
    for (int t = 0; t < kTables; ++t) {
        const auto rows = g.index_rows(t == 0 ? 1 : 14, "engram.hash", 0, n);
        REQUIRE(rows.row_size() == kColumns);
        for (std::int64_t p = 0; p < n; ++p) {
            for (int c = 0; c < kColumns; ++c) {
                ids[(p * kTables + t) * kColumns + c] = static_cast<std::uint32_t>(rows.row(p)[c]);
            }
        }
    }
    return ids;
}

// The ids of tokens [0, n) hashed in steps of `rows` (the last one shorter), Decode for 1 row, Score for `score`.
std::vector<std::uint32_t> hash_in_steps(
    Hasher& hasher, std::span<const std::int32_t> tokens, std::size_t rows, bool score = false) {
    std::vector<std::uint32_t> ids;
    for (std::size_t start = 0; start < tokens.size(); start += rows) {
        const auto n = std::min(rows, tokens.size() - start);
        const Mode mode = score ? Mode::Score : n == 1 && rows == 1 ? Mode::Decode : Mode::Prefill;
        const auto step_ids = hasher.hash(
            Step{mode, tokens.subspan(start, n), static_cast<std::int64_t>(start), ttiom::dense::Logits::None});
        ids.insert(ids.end(), step_ids.begin(), step_ids.end());
    }
    return ids;
}

// The synthetic Engram File, opened once.
const ttiom::EngramFile& synthetic() {
    static const auto file = ttiom::EngramFile::open(fixture("model/engram.gguf"));
    return file;
}

std::vector<std::byte> slurp(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    std::vector<char> chars((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::byte> bytes(chars.size());
    std::memcpy(bytes.data(), chars.data(), chars.size());
    return bytes;
}

// A table's rows at a 264-B stride, by one plain pread per row at row_offset, after checking them against the
// fixture's row oracle engram-rows/layer-{id}.bin.
const std::vector<std::byte>& table_rows(int layer) {
    static std::map<int, std::vector<std::byte>> tables;
    auto it = tables.find(layer);
    if (it == tables.end()) {
        const auto& file = synthetic();
        const auto rows = file.rows(layer);
        std::vector<std::byte> read(rows * ttiom::engram_row_bytes);
        const int fd = ::open(file.path().c_str(), O_RDONLY | O_CLOEXEC);
        REQUIRE(fd >= 0);
        for (std::uint64_t r = 0; r < rows; ++r) {
            REQUIRE(
                ::pread(
                    fd,
                    read.data() + r * ttiom::engram_row_bytes,
                    ttiom::engram_row_bytes,
                    static_cast<off_t>(file.row_offset(layer, r))) == static_cast<ssize_t>(ttiom::engram_row_bytes));
        }
        ::close(fd);
        const auto oracle = slurp(fixture(record()["engram"]["rows"][std::to_string(layer)].get<std::string>()));
        REQUIRE(oracle == read);
        it = tables.emplace(layer, std::move(read)).first;
    }
    return it->second;
}

// n row ids of a layer, fixed-seed uniform over the table: with duplicates from n = 48 on.
std::vector<std::uint32_t> random_ids(int layer, std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::uint32_t> pick(0, static_cast<std::uint32_t>(synthetic().rows(layer) - 1));
    std::vector<std::uint32_t> ids(n);
    for (auto& id : ids) {
        id = pick(rng);
    }
    return ids;
}

std::size_t distinct(std::span<const std::uint32_t> ids) { return std::set(ids.begin(), ids.end()).size(); }

// n token ids below the synthetic file's vocabulary (300), fixed seed.
std::vector<std::int32_t> random_tokens(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::int32_t> pick(0, static_cast<std::int32_t>(synthetic().token_map().size() - 1));
    std::vector<std::int32_t> tokens(n);
    for (auto& t : tokens) {
        t = pick(rng);
    }
    return tokens;
}

// Layer index t's ids of a Hasher output [rows, kTables, kColumns], in token order.
std::vector<std::uint32_t> layer_ids(std::span<const std::uint32_t> ids, int t) {
    std::vector<std::uint32_t> out;
    for (std::size_t r = 0; r < ids.size() / (std::size_t{kTables} * kColumns); ++r) {
        const auto row = ids.subspan((r * kTables + t) * kColumns, kColumns);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

// The expected wait() output of a layer: dequantize_row of the plain-pread rows at the ids, [rows, kTokenValues].
std::vector<bfloat16> expected_rows(int layer, std::span<const std::uint32_t> ids) {
    const auto& table = table_rows(layer);
    std::vector<bfloat16> out(ids.size() * kRowValues);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        dequantize_row(
            std::span<const std::byte, ttiom::engram_row_bytes>(
                table.data() + std::size_t{ids[i]} * ttiom::engram_row_bytes, ttiom::engram_row_bytes),
            std::span<bfloat16, kRowValues>(out.data() + i * kRowValues, kRowValues));
    }
    return out;
}

// Bitwise: the synthetic rows hold NaN codes and scales, so float == would fail on equal bits.
bool same_bits(std::span<const bfloat16> a, std::span<const bfloat16> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

}  // namespace

TEST_CASE("LOOKUP: hash golden ids in any step shape") {
    for (const auto& set : golden_sets()) {
        const auto g = golden::Golden::open(set);
        const auto expected = golden_ids(g);
        const std::span<const std::int32_t> tokens = g.tokens();
        for (const auto& [rows, score] : std::vector<std::pair<std::size_t, bool>>{
                 {tokens.size(), false}, {32, false}, {7, false}, {1, false}, {16, true}}) {
            INFO(set << ", steps of " << rows << (score ? " (score)" : ""));
            Hasher hasher(ista_tables());
            CHECK(hash_in_steps(hasher, tokens, rows, score) == expected);
        }
    }
}

TEST_CASE("LOOKUP: hash start_pos 0 starts over") {
    const auto sets = golden_sets();
    REQUIRE(sets.size() >= 2);
    Hasher hasher(ista_tables());
    for (const auto& set : sets) {
        INFO(set);
        const auto g = golden::Golden::open(set);
        CHECK(hash_in_steps(hasher, g.tokens(), 64) == golden_ids(g));
    }
}

TEST_CASE("LOOKUP: hash refuses a gap and an unknown token") {
    Hasher hasher(ista_tables());
    const std::vector<std::int32_t> tokens{0, 1, 2};
    CHECK(hasher.hash(Step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None}).size() == 3 * kTables * kColumns);
    CHECK_THROWS_AS(
        hasher.hash(Step{Mode::Decode, std::span(tokens).first(1), 4, ttiom::dense::Logits::None}),
        std::invalid_argument);
    CHECK_THROWS_AS(
        hasher.hash(Step{Mode::Decode, std::span(tokens).first(1), 2, ttiom::dense::Logits::None}),
        std::invalid_argument);
    const std::vector<std::int32_t> bad{static_cast<std::int32_t>(ista_tables().token_map.size())};
    CHECK_THROWS_AS(hasher.hash(Step{Mode::Decode, bad, 3, ttiom::dense::Logits::None}), std::out_of_range);
    // Neither refusal changed the history: position 3 hashes as after the first step.
    const std::vector<std::int32_t> next{5};
    Hasher fresh(ista_tables());
    const std::vector<std::int32_t> all{0, 1, 2, 5};
    const auto whole = fresh.hash(Step{Mode::Prefill, all, 0, ttiom::dense::Logits::None});
    const auto last = hasher.hash(Step{Mode::Decode, next, 3, ttiom::dense::Logits::None});
    CHECK(std::vector(whole.end() - (std::ptrdiff_t{kTables} * kColumns), whole.end()) == last);
}

TEST_CASE("LOOKUP: hash tables from the Engram File") {
    const auto file = ttiom::EngramFile::open(fixture("model/engram.gguf"));
    const auto tables = HashTables::from(file);
    const auto& e = record()["engram"];
    CHECK(tables.token_map == e["token_map"].get<std::vector<std::int32_t>>());
    CHECK(tables.pad_id == file.pad_id());
    for (int t = 0; t < kTables; ++t) {
        CHECK(tables.tables[t].layer == file.layers()[t]);
        CHECK(tables.tables[t].rows == file.rows(file.layers()[t]));
        CHECK(
            std::vector(tables.tables[t].primes.begin(), tables.tables[t].primes.end()) ==
            e["primes"][t].get<std::vector<std::int64_t>>());
        CHECK(
            std::vector(tables.tables[t].offsets.begin(), tables.tables[t].offsets.end()) ==
            e["offsets"][t].get<std::vector<std::int64_t>>());
        CHECK(
            std::vector(tables.tables[t].multipliers.begin(), tables.tables[t].multipliers.end()) ==
            e["multipliers"][t].get<std::vector<std::int64_t>>());
    }
}

TEST_CASE("LOOKUP: reads rows on both paths") {
    RowReader reader(synthetic(), Config{});
    for (const int layer : synthetic().layers()) {
        const auto& rows = table_rows(layer);
        for (const std::size_t n : {std::size_t{1}, std::size_t{48}, std::size_t{98304}}) {
            const auto ids = random_ids(layer, n, 17 + static_cast<unsigned>(n));
            for (const Path path : {Path::Decode, Path::Batch}) {
                INFO("layer " << layer << ", " << n << " ids, " << (path == Path::Decode ? "decode" : "batch"));
                std::vector<std::byte> out(n * ttiom::engram_row_bytes);
                CHECK(reader.read(layer, ids, path, out) == distinct(ids));
                for (std::size_t i = 0; i < n; ++i) {
                    if (std::memcmp(
                            out.data() + i * ttiom::engram_row_bytes,
                            rows.data() + std::size_t{ids[i]} * ttiom::engram_row_bytes,
                            ttiom::engram_row_bytes) != 0) {
                        FAIL("slot " << i << " (row " << ids[i] << ") differs");
                    }
                }
            }
        }
    }
}

TEST_CASE("LOOKUP: reads refuse an id outside the table") {
    RowReader reader(synthetic(), Config{});
    const std::vector<std::uint32_t> ids{0, static_cast<std::uint32_t>(synthetic().rows(14))};
    std::vector<std::byte> out(ids.size() * ttiom::engram_row_bytes);
    CHECK_THROWS_AS(reader.read(14, ids, Path::Batch, out), std::out_of_range);
    CHECK(reader.read(14, std::span(ids).first(1), Path::Batch, std::span(out).first(ttiom::engram_row_bytes)) == 1);
}

TEST_CASE("LOOKUP: rows by mode") {
    const auto& file = synthetic();
    Lookup lookup(file, Config{});
    const auto tables = HashTables::from(file);
    Hasher hasher(tables);
    const auto tokens = random_tokens(1 + 2048 + 16 + 1 + 2049 + 1, 7);
    const std::span<const std::int32_t> all(tokens);
    // A step left unwaited is drained by the next begin (before its buffers grow past kChunkRows rows) or by
    // ~Lookup: ASan and TSan runs of this case check those lifetimes.
    struct Checked {
        Step step;
        bool waited;
    };
    const std::vector<Checked> steps{
        {{Mode::Decode, all.subspan(0, 1), 0, ttiom::dense::Logits::None}, true},
        {{Mode::Prefill, all.subspan(1, 2048), 1, ttiom::dense::Logits::None}, true},
        {{Mode::Score, all.subspan(2049, 16), 2049, ttiom::dense::Logits::None}, true},
        {{Mode::Decode, all.subspan(2065, 1), 2065, ttiom::dense::Logits::None}, false},
        {{Mode::Prefill, all.subspan(2066, 2049), 2066, ttiom::dense::Logits::None}, true},
        {{Mode::Decode, all.subspan(4115, 1), 4115, ttiom::dense::Logits::None}, false},
    };
    for (const auto& [step, waited] : steps) {
        INFO("step of " << step.tokens.size() << " rows at " << step.start_pos);
        const auto ids = hasher.hash(step);
        lookup.begin(step);
        if (!waited) {
            continue;
        }
        std::size_t unique = 0;
        for (int t = 0; t < kTables; ++t) {
            const int layer = file.layers()[t];
            const auto layer_row_ids = layer_ids(ids, t);
            const auto rows = lookup.wait(layer);
            CHECK(rows.size() == step.tokens.size() * kTokenValues);
            CHECK(same_bits(rows, expected_rows(layer, layer_row_ids)));
            unique += distinct(layer_row_ids);
        }
        CHECK(lookup.timings().rows == step.tokens.size() * kTables * kColumns);
        CHECK(lookup.timings().unique_rows == unique);
    }
}

TEST_CASE("LOOKUP: both layers issued at begin") {
    const auto& file = synthetic();
    Lookup lookup(file, Config{});
    const auto tables = HashTables::from(file);
    Hasher hasher(tables);
    const auto tokens = random_tokens(1 + 2048, 11);
    // A first step, so that a stamp left from it fails the lower bound below.
    const Step first{Mode::Decode, std::span(tokens).first(1), 0, ttiom::dense::Logits::None};
    (void)hasher.hash(first);
    lookup.begin(first);
    lookup.wait(1);
    lookup.wait(14);
    const Step step{Mode::Prefill, std::span(tokens).subspan(1), 1, ttiom::dense::Logits::None};
    const auto ids = hasher.hash(step);
    const auto t0 = std::chrono::steady_clock::now();
    lookup.begin(step);
    const auto t = std::chrono::steady_clock::now();
    // Both layers' reads were queued inside begin, before either wait.
    const auto issued = ttiom::engram::testing::issued(lookup);
    for (int i = 0; i < kTables; ++i) {
        INFO("layer index " << i);
        CHECK(t0 <= issued[i]);
        CHECK(issued[i] <= t);
    }
    CHECK(same_bits(lookup.wait(14), expected_rows(14, layer_ids(ids, 1))));
    CHECK(same_bits(lookup.wait(1), expected_rows(1, layer_ids(ids, 0))));
}

TEST_CASE("LOOKUP: truncated file") {
    const auto copy = std::filesystem::temp_directory_path() / ("ttiom-engram-lookup-" + std::to_string(::getpid()));
    std::filesystem::copy_file(fixture("model/engram.gguf"), copy, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::permissions(copy, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    const auto original = std::filesystem::file_size(copy);
    struct Remove {
        std::filesystem::path path;
        ~Remove() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    } remove{copy};
    {
        const auto file = ttiom::EngramFile::open(copy);  // checks the size, so truncate after
        Lookup lookup(file, Config{});
        const auto tables = HashTables::from(file);
        Hasher hasher(tables);
        const auto tokens = random_tokens(64, 13);
        const Step step{Mode::Prefill, tokens, 0, ttiom::dense::Logits::None};
        const auto ids = hasher.hash(step);
        // Cut layer 14's table at the start of the block of its highest id in the step: its last blocks.
        const auto l14 = layer_ids(ids, 1);
        const std::uint32_t top = *std::max_element(l14.begin(), l14.end());
        const auto cut = file.row_offset(14, top - top % ttiom::engram_rows_per_block);
        REQUIRE(original - cut <= 1 << 20);
        std::filesystem::resize_file(copy, cut);
        lookup.begin(step);
        try {
            lookup.wait(14);
            FAIL("wait(14) did not throw");
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            INFO(what);
            CHECK(what.find(copy.string()) != std::string::npos);
            CHECK(what.find("layer 14") != std::string::npos);
            // The row named is one of the step's layer 14 ids in the cut blocks.
            const std::string key = "layer 14 row ";
            const auto at = what.find(key);
            REQUIRE(at != std::string::npos);
            const auto row = std::stoul(what.substr(at + key.size()));
            CHECK(row >= top - top % ttiom::engram_rows_per_block);
            CHECK(std::find(l14.begin(), l14.end(), row) != l14.end());
        }
        std::filesystem::copy_file(
            fixture("model/engram.gguf"), copy, std::filesystem::copy_options::overwrite_existing);
        REQUIRE(std::filesystem::file_size(copy) == original);
        lookup.begin(step);  // start_pos 0 again
        CHECK(same_bits(lookup.wait(1), expected_rows(1, layer_ids(ids, 0))));
        CHECK(same_bits(lookup.wait(14), expected_rows(14, l14)));
    }
}

TEST_CASE("LOOKUP: reader threads pinned") {
    cpu_set_t process;
    REQUIRE(sched_getaffinity(0, sizeof(process), &process) == 0);
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE && cpus.size() < 2; ++c) {
        if (CPU_ISSET(c, &process)) {
            cpus.push_back(c);
        }
    }
    cpu_set_t pinned;
    CPU_ZERO(&pinned);
    for (const int c : cpus) {
        CPU_SET(c, &pinned);
    }
    {
        const Lookup lookup(synthetic(), Config{2, 3, cpus});
        const auto masks = ttiom::engram::testing::reader_masks(lookup);
        CHECK(masks.size() == 5);
        for (const auto& mask : masks) {
            CHECK(CPU_EQUAL(&mask, &pinned));
        }
    }
    const Lookup lookup(synthetic(), Config{2, 3, {}});
    for (const auto& mask : ttiom::engram::testing::reader_masks(lookup)) {
        CHECK(CPU_EQUAL(&mask, &process));
    }
}

TEST_CASE("LOOKUP: dequantize") {
    std::array<std::byte, ttiom::engram_row_bytes> row{};
    std::array<bfloat16, kRowValues> out{};
    for (unsigned e = 107; e <= 147; ++e) {
        for (int block = 0; block < 8; ++block) {
            // Every code in every value of the block, 32 at a time; the other blocks get scale 2^0.
            for (unsigned first = 0; first < 256; first += 32) {
                for (int i = 0; i < kRowValues; ++i) {
                    row[i] = std::byte(static_cast<unsigned char>(first + i % 32));
                }
                for (int b = 0; b < 8; ++b) {
                    row[kRowValues + b] = std::byte(static_cast<unsigned char>(b == block ? e : 127));
                }
                dequantize_row(row, out);
                for (int i = block * 32; i < block * 32 + 32; ++i) {
                    const unsigned code = first + i % 32;
                    if ((code & 0x7F) == 0x7F) {
                        CHECK(std::isnan(static_cast<float>(out[i])));
                        continue;
                    }
                    const auto expected = static_cast<float>(e4m3(code) * std::ldexp(1.0, static_cast<int>(e) - 127));
                    INFO("code " << code << " scale 2^" << static_cast<int>(e) - 127);
                    REQUIRE(bits(out[i]) == fp32_to_bf16_bits_round_to_nearest_even(expected));
                }
            }
        }
    }
    // The extreme scales: 2^-127 (a subnormal fp32) and NaN.
    for (int i = 0; i < kRowValues; ++i) {
        row[i] = std::byte(0x38);  // 1.0
    }
    for (int b = 0; b < 8; ++b) {
        row[kRowValues + b] = std::byte(b % 2 ? 0xFF : 0x00);
    }
    dequantize_row(row, out);
    CHECK(bits(out[0]) == fp32_to_bf16_bits_round_to_nearest_even(std::ldexp(1.0f, -127)));
    CHECK(std::isnan(static_cast<float>(out[32])));
}
