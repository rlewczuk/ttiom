// SPDX-License-Identifier: Apache-2.0

// ttiom::Tokenizer: construction, encode and decode, on a tiny vocabulary
// (suite host) and on the ISTA shard against HF's ids and text (suite vocab).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "cases.hpp"
#include "tiny_gguf.hpp"
#include "tokenizer/unicode.h"
#include "ttiom/tokenizer.hpp"

namespace {

using ttiom::TokenId;
using ttiom::test::tokenizer::cases;
using ttiom::test::tokenizer::escape;
using ttiom::test::tokenizer::ista_tokenizer;
using ttiom::test::tokenizer::tiny_vocab;
namespace tiny = ttiom::test::tokenizer::tiny;

const std::vector<std::string> invalid_utf8 = {
    "\x80",              // a lone continuation byte
    "abc\xc3",           // truncated
    "\xc0\xaf",          // overlong
    "\xe0\x80\xaf",      // overlong
    "\xed\xa0\x80",      // a surrogate
    "\xf4\x90\x80\x80",  // past U+10FFFF
    "\xf8\x88\x80\x80\x80",
    "ok \xff ok",
};

bool valid_utf8(std::string_view s) {
    try {
        for (std::size_t offset = 0; offset < s.size();) {
            ttiom::tokenizer_detail::unicode_cpt_from_utf8(s, offset);
        }
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Decodes `ids` one at a time with a Decoder. Checks that each piece is valid
// UTF-8 and that what is held back is at most one incomplete character (so at
// most 3 bytes): flushing a copy then gives "" or a single U+FFFD.
std::string stream(const ttiom::Tokenizer& t, const std::vector<TokenId>& ids, bool& ok) {
    ttiom::Tokenizer::Decoder d(t);
    std::string out;
    ok = true;
    for (const TokenId id : ids) {
        const std::string piece = d.push(id);
        auto copy = d;
        const std::string rest = copy.flush();
        ok = ok && valid_utf8(piece) && (rest.empty() || rest == "\xEF\xBF\xBD");
        out += piece;
    }
    const std::string rest = d.flush();
    ok = ok && valid_utf8(rest);
    return out + rest;
}

std::vector<TokenId> bytes(std::string_view s) {
    std::vector<TokenId> ids;
    for (const char c : s) {
        ids.push_back(tiny::byte(static_cast<unsigned char>(c)));
    }
    return ids;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("tokenizer: only gpt2 with the joyai-llm pre-tokenizer is accepted") {
        auto g = tiny_vocab();
        CHECK_NOTHROW(g.tokenizer());
        g.values["tokenizer.ggml.pre"] = std::string("deepseek-v3");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        g.values["tokenizer.ggml.model"] = std::string("llama");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        g = tiny_vocab();
        g.values.erase("tokenizer.ggml.merges");
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: inconsistent tables are refused") {
        auto types = std::get<std::vector<std::int32_t>>(tiny_vocab().values["tokenizer.ggml.token_type"]);
        auto g = tiny_vocab();
        types.pop_back();
        g.values["tokenizer.ggml.token_type"] = types;
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        for (const char* merge : {"ab", "a  b", "x y", "a b"}) {  // no space, two spaces, not a token, a repeat
            CAPTURE(merge);
            g = tiny_vocab();
            auto merges = std::get<std::vector<std::string>>(g.values["tokenizer.ggml.merges"]);
            merges.emplace_back(merge);
            g.values["tokenizer.ggml.merges"] = merges;
            CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
        }
        g = tiny_vocab();
        g.values["tokenizer.ggml.eos_token_id"] = std::uint32_t{tiny::size};
        CHECK_THROWS_AS(g.tokenizer(), std::runtime_error);
    }

    TEST_CASE("tokenizer: a tiny vocabulary encodes by hand") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.vocab_size() == tiny::size);
        CHECK(t.bos() == tiny::bos);
        CHECK(t.eos() == tiny::eos);
        CHECK(t.is_added(tiny::think));
        CHECK(t.is_added(tiny::bos));
        CHECK_FALSE(t.is_added(tiny::abc));
        CHECK(t.find("Ġthe") == tiny::space_the);
        CHECK_FALSE(t.find("the").has_value());
        CHECK(t.token_text(tiny::byte(' ')) == "Ġ");
        CHECK_THROWS_AS(t.token_text(tiny::size), std::out_of_range);

        // Pieces "abc", " ab", "<think>", " the", "x</s>": "abc" merges a+b then ab+c;
        // " ab" keeps Ġ apart (no "Ġ ab" merge); " the" is Ġt + he, then Ġt + he.
        CHECK(
            t.encode("abc ab<think> the x</s>") == std::vector<TokenId>{
                                                       tiny::abc,
                                                       tiny::byte(' '),
                                                       tiny::ab,
                                                       tiny::think,
                                                       tiny::space_the,
                                                       tiny::byte(' '),
                                                       tiny::byte('x'),
                                                       tiny::eos});
        CHECK(t.encode("<s><s>") == std::vector<TokenId>{tiny::bos, tiny::bos});
        CHECK(t.encode("<s") == std::vector<TokenId>{tiny::byte('<'), tiny::byte('s')});
        CHECK(t.encode("").empty());
        CHECK(t.encode("\xc3\xa9") == std::vector<TokenId>{0xc3, 0xa9});
    }

    TEST_CASE("tokenizer: invalid UTF-8 makes encode and encode_plain throw") {
        const auto t = tiny_vocab().tokenizer();
        for (const auto& bad : invalid_utf8) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(t.encode(bad), std::invalid_argument);
            CHECK_THROWS_AS(t.encode_plain(bad), std::invalid_argument);
        }
    }

    TEST_CASE("tokenizer: token types of a tiny vocabulary") {
        using Type = ttiom::Tokenizer::TokenType;
        const auto t = tiny_vocab().tokenizer();
        for (TokenId id = 0; id <= tiny::space_the; ++id) {
            CAPTURE(id);
            CHECK(t.token_type(id) == Type::normal);
            CHECK_FALSE(t.is_added(id));
        }
        CHECK(t.token_type(tiny::bos) == Type::control);
        CHECK(t.token_type(tiny::eos) == Type::control);
        CHECK(t.token_type(tiny::think) == Type::user_defined);
        for (const TokenId id : {tiny::bos, tiny::eos, tiny::think}) {
            CHECK(t.is_added(id));
        }
        CHECK_THROWS_AS(t.token_type(tiny::size), std::out_of_range);
        CHECK_THROWS_AS(t.token_type(-1), std::out_of_range);
    }

    TEST_CASE("tokenizer: encode_plain matches no added token") {
        const auto t = tiny_vocab().tokenizer();
        // "abc" merges to abc, " the" to Ġthe; "<think>" and "</s>" stay their bytes
        // (no merge touches them).
        CHECK(
            t.encode_plain("abc<think> the</s>") == std::vector<TokenId>{
                                                        tiny::abc,
                                                        tiny::byte('<'),
                                                        tiny::byte('t'),
                                                        tiny::byte('h'),
                                                        tiny::byte('i'),
                                                        tiny::byte('n'),
                                                        tiny::byte('k'),
                                                        tiny::byte('>'),
                                                        tiny::space_the,
                                                        tiny::byte('<'),
                                                        tiny::byte('/'),
                                                        tiny::byte('s'),
                                                        tiny::byte('>')});
        CHECK(t.encode_plain("<s>") == bytes("<s>"));
        for (const char* text : {"abc ab the x", "", "\xc3\xa9 he", "<s"}) {
            CAPTURE(text);
            CHECK(t.encode_plain(text) == t.encode(text));
        }
    }

    TEST_CASE("decode: byte tokens decode lossily as Python's bytes.decode('utf-8', 'replace')") {
        const auto t = tiny_vocab().tokenizer();
        const std::string fffd = "\xEF\xBF\xBD";
        // Expected values from Python 3.12, which replaces maximal ill-formed subparts as Rust does.
        const std::vector<std::pair<std::string, std::string>> cases = {
            {"a\xe2\x82\xac"
             "b",
             "a\xe2\x82\xac"
             "b"},
            {"\xe2\x82"
             "a",
             fffd + "a"},
            {"\xf0\x9f\x98", fffd},
            {"\xed\xa0\x80", fffd + fffd + fffd},
            {"\xed\x9f\xbf", "\xed\x9f\xbf"},
            {"\xc0\xaf", fffd + fffd},
            {"\xc2", fffd},
            {"\xf4\x90\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf4\x8f\xbf\xbf", "\xf4\x8f\xbf\xbf"},
            {"\x80\x80", fffd + fffd},
            {"\xe0\x80\x80", fffd + fffd + fffd},
            {"\xe0\xa0\x80", "\xe0\xa0\x80"},
            {"\xf0\x80\x80\x80", fffd + fffd + fffd + fffd},
            {"\xf0\x9f\x98\x80", "\xf0\x9f\x98\x80"},
            {"\xf1\x80"
             "x",
             fffd + "x"},
            {"\xff\xfe", fffd + fffd},
            {"\xf5\x80", fffd + fffd},
            {"\xe2\x82\xe2\x82\xac", fffd + "\xe2\x82\xac"},
        };
        for (const auto& [in, expected] : cases) {
            CAPTURE(escape(in));
            CHECK(t.decode(bytes(in)) == expected);
            bool ok = false;
            CHECK(stream(t, bytes(in), ok) == expected);
            CHECK(ok);
        }
    }

    TEST_CASE("decode: added tokens are their text, normal tokens their bytes") {
        const auto t = tiny_vocab().tokenizer();
        CHECK(t.token_bytes(tiny::byte(' ')) == " ");
        CHECK(t.token_bytes(tiny::space_the) == " the");
        CHECK(t.token_bytes(tiny::think) == "<think>");
        const std::vector<TokenId> ids = {tiny::bos, tiny::abc, tiny::space_the, tiny::think, tiny::eos};
        CHECK(t.decode(ids) == "<s>abc the<think></s>");
        CHECK(t.decode(t.encode("x <think>abc the")) == "x <think>abc the");
        CHECK(t.decode(std::vector<TokenId>{}).empty());
    }

    TEST_CASE("decode: the Decoder holds back an incomplete character only") {
        const auto t = tiny_vocab().tokenizer();
        ttiom::Tokenizer::Decoder d(t);
        CHECK(d.push(tiny::byte('a')) == "a");
        CHECK(d.push(0xf0).empty());
        CHECK(d.push(0x9f).empty());
        CHECK(d.push(0x98).empty());
        CHECK(d.push(0x80) == "\xf0\x9f\x98\x80");
        CHECK(d.push(0xe2).empty());
        CHECK(
            d.push(tiny::byte('b')) ==
            "\xEF\xBF\xBD"
            "b");  // the 0xE2 can no longer complete
        CHECK(d.push(0xe2).empty());
        CHECK(d.flush() == "\xEF\xBF\xBD");
        CHECK(d.flush().empty());
    }

    TEST_CASE("decode: an ID outside the vocabulary throws") {
        const auto t = tiny_vocab().tokenizer();
        ttiom::Tokenizer::Decoder d(t);
        for (const TokenId bad : {-1, tiny::size}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(t.decode(std::vector<TokenId>{tiny::abc, bad}), std::out_of_range);
            CHECK_THROWS_AS(d.push(bad), std::out_of_range);
            CHECK_THROWS_AS(t.token_bytes(bad), std::out_of_range);
            CHECK_THROWS_AS(t.is_added(bad), std::out_of_range);
        }
    }
}

TEST_SUITE("vocab") {
    TEST_CASE("load: the IQ2_XS shard's vocabulary") {
        const auto& [t, seconds] = ista_tokenizer();
        MESSAGE("construction took " << seconds << " s");
        if (ttiom::test::tokenizer::timing_enforced()) {
            CHECK(seconds <= 1.0);
        }
        CHECK(t.vocab_size() == 129'280);
        CHECK(t.bos() == 0);
        CHECK(t.eos() == 1);
        std::size_t added = 0;
        std::size_t found = 0;
        for (TokenId id = 0; id < static_cast<TokenId>(t.vocab_size()); ++id) {
            added += t.is_added(id) ? 1 : 0;
            found += t.find(t.token_text(id)) == id ? 1 : 0;
        }
        CHECK(added == 1'283);
        CHECK(found == t.vocab_size());
        CHECK(t.token_text(0) == "<｜begin▁of▁sentence｜>");

        using Type = ttiom::Tokenizer::TokenType;
        std::size_t normal = 0;
        std::size_t control = 0;
        std::vector<TokenId> user_defined;
        for (TokenId id = 0; id < static_cast<TokenId>(t.vocab_size()); ++id) {
            switch (t.token_type(id)) {
                case Type::normal: ++normal; break;
                case Type::control: ++control; break;
                case Type::user_defined: user_defined.push_back(id); break;
            }
        }
        CHECK(normal == 127'997);
        CHECK(control == 1'278);
        CHECK(user_defined == std::vector<TokenId>{128'821, 128'822, 128'825, 128'840, 128'841});
        for (const TokenId id : {0, 1, 128'803}) {
            CAPTURE(id);
            CHECK(t.token_type(id) == Type::control);
        }
    }

    TEST_CASE("encode: every case equals HF's ids") {
        const auto& t = ista_tokenizer().tokenizer;
        int failed = 0;
        for (const auto& c : cases().encode) {
            const auto got = t.encode(c.text);
            if (got == c.ids) {
                continue;
            }
            std::size_t i = 0;
            while (i < got.size() && i < c.ids.size() && got[i] == c.ids[i]) {
                ++i;
            }
            FAIL_CHECK(
                c.name << ": " << got.size() << " ids, HF " << c.ids.size() << "; first difference at " << i << ": "
                       << (i < got.size() ? std::to_string(got[i]) : "none") << " vs HF "
                       << (i < c.ids.size() ? std::to_string(c.ids[i]) : "none"));
            if (++failed == 20) {
                break;
            }
        }
    }

    // A case whose HF ids hold no added id holds no added token's text (the partition
    // turns every one into its id), and the encode case pins those ids equal to encode.
    TEST_CASE("encode_plain: equals encode on every case without an added token's text") {
        const auto& t = ista_tokenizer().tokenizer;
        int compared = 0;
        int failed = 0;
        for (const auto& c : cases().encode) {
            if (std::any_of(c.ids.begin(), c.ids.end(), [&](TokenId id) { return t.is_added(id); })) {
                continue;
            }
            ++compared;
            if (t.encode_plain(c.text) != c.ids) {
                FAIL_CHECK(c.name);
                if (++failed == 20) {
                    break;
                }
            }
        }
        MESSAGE(compared << " cases compared");
        CHECK(compared > 0);
    }

    TEST_CASE("encode_plain: special texts stay plain and decode back") {
        const auto& t = ista_tokenizer().tokenizer;
        const std::string text = "x<｜User｜>y</think>z<｜end▁of▁sentence｜>";
        const auto ids = t.encode_plain(text);
        for (const TokenId id : ids) {
            CAPTURE(id);
            CHECK_FALSE(t.is_added(id));
        }
        CHECK(t.decode(ids) == text);
        CHECK(t.encode(text).size() < ids.size());  // encode does match them
    }

    TEST_CASE("encode: invalid UTF-8 throws") {
        const auto& t = ista_tokenizer().tokenizer;
        for (const auto& bad : invalid_utf8) {
            CAPTURE(escape(bad));
            CHECK_THROWS_AS(t.encode(bad), std::invalid_argument);
        }
    }

    TEST_CASE("decode: every case and decode-only sequence equals HF's text, streamed too") {
        const auto& t = ista_tokenizer().tokenizer;
        int failed = 0;
        auto check_one = [&](const std::string& name, const std::vector<TokenId>& ids, const std::string& expected) {
            const auto whole = t.decode(ids);
            bool ok = false;
            const auto streamed = stream(t, ids, ok);
            if (whole == expected && streamed == expected && ok) {
                return;
            }
            FAIL_CHECK(
                name << ": decode " << (whole == expected ? "matches" : "differs: \"" + escape(whole) + '"')
                     << ", streamed " << (streamed == expected ? "matches" : "differs") << ", pieces "
                     << (ok ? "valid" : "invalid or held back too long") << "; HF \"" << escape(expected) << '"');
            ++failed;
        };
        for (const auto& c : cases().encode) {
            if (failed < 20) {
                check_one(c.name, c.ids, c.decoded);
            }
        }
        REQUIRE(cases().decode.size() >= 2000);
        for (const auto& c : cases().decode) {
            if (failed < 20) {
                check_one(c.name, c.ids, c.decoded);
            }
        }
    }

    TEST_CASE("decode: an ID outside the vocabulary throws") {
        const auto& t = ista_tokenizer().tokenizer;
        ttiom::Tokenizer::Decoder d(t);
        for (const TokenId bad : {-1, 129'280}) {
            CAPTURE(bad);
            CHECK_THROWS_AS(t.decode(std::vector<TokenId>{0, bad}), std::out_of_range);
            CHECK_THROWS_AS(d.push(bad), std::out_of_range);
        }
        CHECK_NOTHROW(d.push(129'279));
    }

    TEST_CASE("concurrency: 8 threads share one Tokenizer and agree with one thread") {
        const auto& t = ista_tokenizer().tokenizer;
        const auto& all = cases().encode;
        std::vector<std::vector<TokenId>> single;
        single.reserve(all.size());
        for (const auto& c : all) {
            single.push_back(t.encode(c.text));
        }
        std::vector<std::size_t> mismatches(8);
        std::vector<std::thread> threads;
        threads.reserve(mismatches.size());
        for (std::size_t k = 0; k < mismatches.size(); ++k) {
            threads.emplace_back([&, k] {
                for (std::size_t i = 0; i < all.size(); ++i) {
                    mismatches[k] += t.encode(all[i].text) == single[i] ? 0 : 1;
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(mismatches == std::vector<std::size_t>(8, 0));
    }
}
