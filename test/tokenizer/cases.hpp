// SPDX-License-Identifier: Apache-2.0

#pragma once

// The expected values of test/data/tokenizer/cases.jsonl (gen_cases.py), read
// once; the Tokenizer of the ISTA shard, built once; the timing gate.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "test_paths.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::test::tokenizer {

struct EncodeCase {
    std::string name;
    std::string text;
    std::vector<std::int32_t> ids;
    std::vector<std::size_t> pieces;  // UTF-8 byte lengths
    std::string decoded;
};

struct DecodeCase {
    std::string name;
    std::vector<std::int32_t> ids;
    std::string decoded;
};

// prefix + c * copies + suffix
struct Probe {
    std::string prefix;
    std::string suffix;
    int copies;
};

// Every codepoint in first..last splits each probe into these codepoint lengths.
struct SweepRange {
    std::uint32_t first;
    std::uint32_t last;
    std::vector<std::vector<std::size_t>> lengths;  // per probe
};

struct Cases {
    std::vector<EncodeCase> encode;
    std::vector<DecodeCase> decode;
    std::vector<Probe> probes;
    std::vector<SweepRange> sweep;
};

inline Cases read_cases(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    Cases cases;
    std::string line;
    while (std::getline(in, line)) {
        const auto j = nlohmann::json::parse(line);
        if (j.contains("sweep")) {
            for (const auto& p : j["sweep"]["probes"]) {
                cases.probes.push_back({p[0].get<std::string>(), p[1].get<std::string>(), p[2].get<int>()});
            }
            for (const auto& r : j["sweep"]["ranges"]) {
                cases.sweep.push_back(
                    {r[0].get<std::uint32_t>(),
                     r[1].get<std::uint32_t>(),
                     r[2].get<std::vector<std::vector<std::size_t>>>()});
            }
        } else if (j.contains("text")) {
            cases.encode.push_back(
                {j["name"].get<std::string>(),
                 j["text"].get<std::string>(),
                 j["ids"].get<std::vector<std::int32_t>>(),
                 j["pieces"].get<std::vector<std::size_t>>(),
                 j["decoded"].get<std::string>()});
        } else if (j.contains("ids")) {
            cases.decode.push_back(
                {j["name"].get<std::string>(),
                 j["ids"].get<std::vector<std::int32_t>>(),
                 j["decoded"].get<std::string>()});
        }
    }
    return cases;
}

inline const Cases& cases() {
    static const Cases all = read_cases(TTIOM_TOKENIZER_CASES);
    return all;
}

// The Tokenizer of $TTIOM_ISTA_DIR's IQ2_XS shard 1, and how long its
// construction took (the header read not included).
struct IstaTokenizer {
    ttiom::Tokenizer tokenizer;
    double seconds;
};

inline const IstaTokenizer& ista_tokenizer() {
    static const IstaTokenizer loaded = [] {
        const ttiom::gguf::Reader shard(require_path("TTIOM_ISTA_DIR") / ttiom::IstaGguf::shard_name(0));
        const auto t0 = std::chrono::steady_clock::now();
        ttiom::Tokenizer tokenizer(shard);
        const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
        return IstaTokenizer{std::move(tokenizer), dt.count()};
    }();
    return loaded;
}

// Time limits hold only in an optimised build without sanitizers or a test
// wrapper (valgrind); elsewhere the tests only print the times.
inline bool timing_enforced() {
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define TTIOM_TOKENIZER_SANITIZED 1
#endif
#endif
#if defined(__OPTIMIZE__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
    !defined(TTIOM_TOKENIZER_SANITIZED)
    const char* wrapper = std::getenv("TTIOM_TEST_WRAPPER");
    return wrapper == nullptr || *wrapper == '\0';
#else
    return false;
#endif
}

// `text` with non-printable ASCII and every non-ASCII byte escaped, cut to `limit` bytes.
inline std::string escape(std::string_view text, std::size_t limit = 80) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (std::size_t i = 0; i < text.size() && i < limit; ++i) {
        const auto b = static_cast<unsigned char>(text[i]);
        if (b >= 0x20 && b < 0x7f && b != '\\') {
            out += static_cast<char>(b);
        } else {
            out += "\\x";
            out += hex[b >> 4];
            out += hex[b & 15];
        }
    }
    return text.size() > limit ? out + "..." : out;
}

}  // namespace ttiom::test::tokenizer
