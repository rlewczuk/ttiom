// SPDX-License-Identifier: Apache-2.0

// LineSplitter against § Lines and versions and the line limit of § Requests: lines without '\n', `\r` kept, a line
// over the limit kept to its first max bytes and counted to its newline.

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/line_splitter.hpp"

namespace {

using ttiom::protocol::Line;
using ttiom::protocol::LineSplitter;

Line whole(const std::string& text) { return Line{.text = text, .truncated = false, .bytes = text.size()}; }

std::vector<Line> split(std::string_view input, std::size_t max, std::size_t piece) {
    LineSplitter s(max);
    std::vector<Line> out;
    for (std::size_t i = 0; i < input.size(); i += piece) {
        s.push(input.substr(i, piece), out);
    }
    if (auto last = s.finish()) {
        out.push_back(*last);
    }
    return out;
}

}  // namespace

TEST_CASE("lines split the same at every byte offset of a sample") {
    const std::string sample = "{\"a\":1}\nsecond line\n\nthird\r\nlast without newline";
    const std::vector<Line> expected{
        whole("{\"a\":1}"), whole("second line"), whole(""), whole("third\r"), whole("last without newline")};
    for (std::size_t cut = 0; cut <= sample.size(); ++cut) {
        LineSplitter s(1024);
        std::vector<Line> out;
        s.push(std::string_view(sample).substr(0, cut), out);
        s.push(std::string_view(sample).substr(cut), out);
        if (auto last = s.finish()) {
            out.push_back(*last);
        }
        CHECK_MESSAGE(out == expected, cut);
    }
    CHECK(split(sample, 1024, 1) == expected);
}

TEST_CASE("a line of exactly max bytes is whole, one of max + 1 is truncated") {
    const std::size_t max = 16;
    const std::string at(max, 'a'), over(max + 1, 'b');
    const auto out = split(at + "\n" + over + "\nnext\n", max, 5);
    REQUIRE(out.size() == 3);
    CHECK(out[0] == whole(at));
    CHECK(out[1] == Line{.text = std::string(max, 'b'), .truncated = true, .bytes = max + 1});
    CHECK(out[2] == whole("next"));
}

TEST_CASE("a truncated last line without a newline comes from finish()") {
    const auto out = split("abcdefgh", 4, 3);
    REQUIRE(out.size() == 1);
    CHECK(out[0] == Line{.text = "abcd", .truncated = true, .bytes = 8});
}

TEST_CASE("CRLF keeps the \\r; empty lines are lines") {
    CHECK(split("a\r\n\r\n\n", 64, 64) == std::vector<Line>{whole("a\r"), whole("\r"), whole("")});
}

TEST_CASE("finish() gives a last line only when bytes follow the last newline") {
    LineSplitter s(64);
    std::vector<Line> out;
    CHECK(s.finish() == std::nullopt);
    s.push("x\n", out);
    CHECK(s.finish() == std::nullopt);
    s.push("y", out);
    CHECK(s.finish() == whole("y"));
    CHECK(s.finish() == std::nullopt);
    CHECK(out == std::vector<Line>{whole("x")});
}

TEST_CASE("a 64 MiB line fed in 64 KiB pieces holds at most max + 64 KiB") {
    const std::size_t max = 8u << 20, piece_size = 64u << 10, total = 64u << 20;
    const std::string piece(piece_size, 'z');
    LineSplitter s(max);
    std::vector<Line> out;
    std::size_t most = 0;
    for (std::size_t fed = 0; fed < total; fed += piece_size) {
        s.push(piece, out);
        most = std::max(most, s.capacity());
    }
    s.push("\nok\n", out);
    most = std::max(most, s.capacity());
    CHECK(most <= max + piece_size);
    REQUIRE(out.size() == 2);
    CHECK(out[0].truncated);
    CHECK(out[0].bytes == total);
    CHECK(out[0].text == std::string(max, 'z'));
    CHECK(out[1] == whole("ok"));
}
