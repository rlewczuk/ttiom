// SPDX-License-Identifier: Apache-2.0

// The JoyAI splitter against HF's pre_tokenize_str (cases.jsonl): every case's
// pieces and the codepoint sweep.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cases.hpp"
#include "tokenizer/unicode.h"

namespace {

using ttiom::test::tokenizer::cases;
using ttiom::test::tokenizer::escape;
using ttiom::tokenizer_detail::split_joyai;

std::string show(const std::vector<std::size_t>& v) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < v.size(); ++i) {
        out << (i ? "," : "") << v[i];
    }
    out << ']';
    return out.str();
}

// The codepoint length of each piece of `text` cut at the byte lengths `bytes`.
std::vector<std::size_t> codepoint_lengths(const std::string& text, const std::vector<std::size_t>& bytes) {
    std::vector<std::size_t> out;
    std::size_t start = 0;
    for (const std::size_t n : bytes) {
        std::size_t count = 0;
        for (std::size_t i = start; i < start + n; ++i) {
            count += (static_cast<unsigned char>(text[i]) & 0xc0) != 0x80 ? 1 : 0;
        }
        out.push_back(count);
        start += n;
    }
    return out;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("split: every case's pieces equal HF's") {
        const auto& all = cases().encode;
        REQUIRE(all.size() > 6000);
        int failed = 0;
        for (const auto& c : all) {
            const auto got = split_joyai(c.text);
            if (got == c.pieces) {
                continue;
            }
            std::size_t i = 0;
            std::size_t offset = 0;
            while (i < got.size() && i < c.pieces.size() && got[i] == c.pieces[i]) {
                offset += got[i++];
            }
            FAIL_CHECK(
                c.name << ": piece " << i << " at byte " << offset << " is "
                       << (i < got.size() ? std::to_string(got[i]) : "missing") << " bytes, HF has "
                       << (i < c.pieces.size() ? std::to_string(c.pieces[i]) : "none") << ": \""
                       << escape(std::string_view(c.text).substr(offset), 40) << '"');
            if (++failed == 20) {
                break;
            }
        }
    }

    TEST_CASE("split: the codepoint sweep matches HF for every scalar value") {
        const auto& probes = cases().probes;
        const auto& ranges = cases().sweep;
        REQUIRE(probes.size() == 4);
        std::uint64_t covered = 0;
        int failed = 0;
        for (const auto& r : ranges) {
            covered += r.last - r.first + 1;
            for (std::uint32_t cpt = r.first; cpt <= r.last; ++cpt) {
                const std::string c = ttiom::tokenizer_detail::unicode_cpt_to_utf8(cpt);
                for (std::size_t p = 0; p < probes.size(); ++p) {
                    std::string text = probes[p].prefix;
                    for (int k = 0; k < probes[p].copies; ++k) {
                        text += c;
                    }
                    text += probes[p].suffix;
                    const auto got = codepoint_lengths(text, split_joyai(text));
                    if (got != r.lengths[p] && failed++ < 40) {
                        std::ostringstream where;
                        where << "U+" << std::hex << std::uppercase << cpt << " probe " << std::dec << p;
                        FAIL_CHECK(where.str() << ": " << show(got) << ", HF " << show(r.lengths[p]));
                    }
                }
            }
        }
        CHECK(failed == 0);
        CHECK(covered == 1'112'064);
    }

    TEST_CASE("split: invalid UTF-8 throws") {
        for (const std::string bad : {"\x80", "a\xc3", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xff"}) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(split_joyai(bad), std::invalid_argument);
        }
    }

    TEST_CASE("split: a regex list other than JoyAI's throws") {
        CHECK_THROWS_AS(ttiom::tokenizer_detail::unicode_regex_split("abc", {"\\p{N}+"}), std::invalid_argument);
        CHECK(
            ttiom::tokenizer_detail::unicode_regex_split("ab 12", ttiom::tokenizer_detail::joyai_regex_exprs()) ==
            std::vector<std::size_t>{2, 1, 2});
    }
}
