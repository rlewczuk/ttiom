// SPDX-License-Identifier: Apache-2.0

// Expected values: the test vectors of docs/formats.md § Checksum, and the plain
// XXH3-128 of one zero byte from python-xxhash (the second piece of 2^28 + 1 zeros); the
// streaming form against the one-shot checksum() over memory.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/io.hpp"

using ttiom::Checksum;
using ttiom::checksum_piece_bytes;
using ttiom::test::loader::scratch_dir;

namespace {

constexpr const char* empty_hex = "99aa06d3014798d86001c324468d497f";
constexpr const char* ttiom_hex = "cd64e49d26e81f0e365ce8d3160d61be";
constexpr const char* one_piece_hex = "e7e6e2cfd0fb193c998e510addb2da2d";
constexpr const char* two_pieces_hex = "ab48184653c398f724ecb9e333a6902c";
constexpr const char* plain_two_pieces_hex = "a7a8d73162281c201956d5596cbab075";
constexpr const char* one_zero_byte_hex = "a6cd5e9392000f6ac44bdff4074eecdb";

std::span<const std::byte> as_bytes(const std::string& s) { return std::as_bytes(std::span(s.data(), s.size())); }

// 2^28 + 1 zero bytes, made once.
const std::vector<std::byte>& zeros() {
    static const std::vector<std::byte> bytes(checksum_piece_bytes + 1);
    return bytes;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("checksum: hex gives hi then lo as 32 lowercase digits") {
        CHECK(Checksum{.lo = 0x6001c324468d497f, .hi = 0x99aa06d3014798d8}.hex() == empty_hex);
        CHECK(Checksum{.lo = 0xa, .hi = 0}.hex() == "0000000000000000000000000000000a");
    }

    TEST_CASE("checksum: from_hex round-trips and accepts upper case") {
        const Checksum c{.lo = 0x6001c324468d497f, .hi = 0x99aa06d3014798d8};
        CHECK(Checksum::from_hex(c.hex()) == c);
        CHECK(Checksum::from_hex("99AA06D3014798D86001C324468D497F") == c);
        CHECK(Checksum::from_hex(two_pieces_hex).hex() == two_pieces_hex);
    }

    TEST_CASE("checksum: from_hex refuses anything but 32 hex digits") {
        const std::string good = empty_hex;
        CHECK_THROWS_AS(Checksum::from_hex(good.substr(1)), std::invalid_argument);
        CHECK_THROWS_AS(Checksum::from_hex(good + "0"), std::invalid_argument);
        CHECK_THROWS_AS(Checksum::from_hex(""), std::invalid_argument);
        for (const std::string bad :
             {"g9aa06d3014798d86001c324468d497f",
              "99aa06d3014798d86001c324468d497x",
              "99aa06d3014798d8-001c324468d497f",
              "+9aa06d3014798d86001c324468d497f",
              "0x99aa06d3014798d86001c324468d49",
              "99aa06d3014798d8 001c324468d497f"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(Checksum::from_hex(bad), std::invalid_argument);
        }
    }

    TEST_CASE("checksum: xxh3_128 is the plain hash of one piece") {
        CHECK(ttiom::xxh3_128({}).hex() == empty_hex);
        CHECK(ttiom::xxh3_128(as_bytes("ttiom")).hex() == ttiom_hex);
        CHECK(ttiom::xxh3_128(std::span(zeros()).first(checksum_piece_bytes)).hex() == one_piece_hex);
        CHECK(ttiom::xxh3_128(zeros()).hex() == plain_two_pieces_hex);
    }

    TEST_CASE("checksum: combine_pieces") {
        const std::vector<Checksum> two{Checksum::from_hex(one_piece_hex), Checksum::from_hex(one_zero_byte_hex)};
        CHECK(ttiom::combine_pieces(two).hex() == two_pieces_hex);
        CHECK(ttiom::combine_pieces(std::span(two).first(1)) == two[0]);
        CHECK_THROWS_AS(ttiom::combine_pieces({}), std::invalid_argument);
    }

    TEST_CASE("checksum: over memory gives the test vectors") {
        CHECK(ttiom::checksum(std::span<const std::byte>{}).hex() == empty_hex);
        CHECK(ttiom::checksum(as_bytes("ttiom")).hex() == ttiom_hex);
        CHECK(ttiom::checksum(std::span(zeros()).first(checksum_piece_bytes)).hex() == one_piece_hex);
        CHECK(ttiom::checksum(zeros()).hex() == two_pieces_hex);
    }

    TEST_CASE("checksum: streamed over a sparse zero file gives the test vectors") {
        const auto path = scratch_dir() / "checksum-zeros.bin";
        std::ofstream(path).close();
        std::filesystem::resize_file(path, checksum_piece_bytes + 8192);
        const ttiom::io::DirectReader reader(path);
        ttiom::io::AlignedBuffer buf;
        CHECK(ttiom::checksum(reader, 0, 0, buf).hex() == empty_hex);
        CHECK(ttiom::checksum(reader, 4096, 0, buf).hex() == empty_hex);
        CHECK(ttiom::checksum(reader, 0, checksum_piece_bytes, buf).hex() == one_piece_hex);
        CHECK(ttiom::checksum(reader, 0, checksum_piece_bytes + 1, buf).hex() == two_pieces_hex);
        CHECK(ttiom::checksum(reader, 8191, checksum_piece_bytes + 1, buf).hex() == two_pieces_hex);
        CHECK(buf.size() <= (16u << 20) + 2 * reader.alignment());
        CHECK_THROWS_AS(ttiom::checksum(reader, 8192, checksum_piece_bytes + 1, buf), std::out_of_range);
    }

    TEST_CASE("checksum: streamed equals over memory at an odd offset and length") {
        constexpr std::size_t size = (3u << 20) + 7;
        std::vector<char> bytes(size + 1);
        std::mt19937_64 rng(7);
        for (auto& b : bytes) {
            b = static_cast<char>(rng());
        }
        const auto path = scratch_dir() / "checksum-random.bin";
        std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        const ttiom::io::DirectReader reader(path);
        ttiom::io::AlignedBuffer buf;
        const auto memory = ttiom::checksum(std::as_bytes(std::span(bytes)).subspan(1));
        CHECK(ttiom::checksum(reader, 1, size, buf) == memory);
        CHECK(memory != ttiom::checksum(std::as_bytes(std::span(bytes)).first(size)));
    }

    TEST_CASE("checksum: streaming equals checksum() under random splits") {
        std::mt19937_64 rng(11);
        for (const std::size_t size : {0u, 1u, 4095u, 4096u, 69'632u, 1'000'003u, 3u << 20}) {
            std::vector<std::byte> bytes(size);
            for (auto& b : bytes) {
                b = static_cast<std::byte>(rng());
            }
            const Checksum expected = ttiom::checksum(bytes);
            for (int split = 0; split < 20; ++split) {
                CAPTURE(size);
                CAPTURE(split);
                ttiom::ChecksumStream stream;
                std::size_t at = 0;
                while (at < size) {
                    // Empty spans too: a cut may repeat.
                    const std::size_t n = std::min<std::size_t>(rng() % (size / 4 + 2), size - at);
                    stream.update(std::span(bytes).subspan(at, n));
                    at += n;
                }
                stream.update({});
                CHECK(stream.digest() == expected);
            }
        }
    }

    TEST_CASE("checksum: streaming across the 256 MiB piece boundary") {
        // 257 MiB of RAM, no disk.
        std::vector<std::byte> bytes(checksum_piece_bytes + (1u << 20));
        std::mt19937_64 rng(13);
        for (std::size_t i = 0; i < bytes.size(); i += 4096) {
            bytes[i] = static_cast<std::byte>(rng());
        }
        const Checksum expected = ttiom::checksum(bytes);
        for (const std::uint64_t cut : {checksum_piece_bytes - 1, checksum_piece_bytes, checksum_piece_bytes + 1}) {
            CAPTURE(cut);
            ttiom::ChecksumStream stream;
            stream.update(std::span(bytes).first(cut));
            stream.update(std::span(bytes).subspan(cut));
            CHECK(stream.digest() == expected);
        }
        ttiom::ChecksumStream piece;
        piece.update(std::span(bytes).first(checksum_piece_bytes));
        CHECK(piece.digest() == ttiom::checksum(std::span(bytes).first(checksum_piece_bytes)));
        CHECK(ttiom::ChecksumStream{}.digest().hex() == empty_hex);
    }
}
