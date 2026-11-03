// SPDX-License-Identifier: Apache-2.0

#pragma once

// A GGUF v3 writer for tokenizer headers (no tensors), and a tiny byte-level
// vocabulary written with it, for the tests that need no model file.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <variant>
#include <vector>

#include "tokenizer/unicode.h"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::test::tokenizer {

class TinyGguf {
public:
    using Value = std::variant<std::string, std::uint32_t, std::vector<std::string>, std::vector<std::int32_t>>;

    std::map<std::string, Value> values;

    // Writes the header to a temporary file, reads it back and removes the file.
    ttiom::gguf::Reader read() const {
        static std::atomic<int> serial{0};
        const auto path = std::filesystem::temp_directory_path() /
                          ("ttiom-tokenizer-" + std::to_string(::getpid()) + "-" + std::to_string(serial++) + ".gguf");
        write(path);
        try {
            ttiom::gguf::Reader reader(path);
            std::filesystem::remove(path);
            return reader;
        } catch (...) {
            std::filesystem::remove(path);
            throw;
        }
    }

    ttiom::Tokenizer tokenizer() const { return ttiom::Tokenizer(read()); }

private:
    // GGUF value type ids.
    static constexpr std::uint32_t UINT32 = 4;
    static constexpr std::uint32_t INT32 = 5;
    static constexpr std::uint32_t STRING = 8;
    static constexpr std::uint32_t ARRAY = 9;

    template <class T>
    static void put(std::string& out, T v) {
        out.append(reinterpret_cast<const char*>(&v), sizeof v);  // little-endian host
    }
    static void put_string(std::string& out, const std::string& s) {
        put<std::uint64_t>(out, s.size());
        out += s;
    }

    void write(const std::filesystem::path& path) const {
        std::string out = "GGUF";
        put<std::uint32_t>(out, 3);
        put<std::uint64_t>(out, 0);  // tensors
        put<std::uint64_t>(out, values.size());
        for (const auto& [key, value] : values) {
            put_string(out, key);
            if (const auto* s = std::get_if<std::string>(&value)) {
                put<std::uint32_t>(out, STRING);
                put_string(out, *s);
            } else if (const auto* u = std::get_if<std::uint32_t>(&value)) {
                put<std::uint32_t>(out, UINT32);
                put<std::uint32_t>(out, *u);
            } else if (const auto* ss = std::get_if<std::vector<std::string>>(&value)) {
                put<std::uint32_t>(out, ARRAY);
                put<std::uint32_t>(out, STRING);
                put<std::uint64_t>(out, ss->size());
                for (const auto& s2 : *ss) {
                    put_string(out, s2);
                }
            } else {
                const auto& is = std::get<std::vector<std::int32_t>>(value);
                put<std::uint32_t>(out, ARRAY);
                put<std::uint32_t>(out, INT32);
                put<std::uint64_t>(out, is.size());
                for (const auto i : is) {
                    put<std::int32_t>(out, i);
                }
            }
        }
        out.resize((out.size() + 31) / 32 * 32, '\0');
        std::ofstream(path, std::ios::binary).write(out.data(), static_cast<std::streamsize>(out.size()));
    }
};

// IDs 0-255: the GPT-2 byte tokens in byte order. Then "ab", "abc", "Ġt",
// "he", "Ġthe"; then the added tokens <s> (BOS, CONTROL), </s> (EOS, CONTROL) and
// <think> (USER_DEFINED).
namespace tiny {
inline constexpr TokenId ab = 256;
inline constexpr TokenId abc = 257;
inline constexpr TokenId space_t = 258;
inline constexpr TokenId he = 259;
inline constexpr TokenId space_the = 260;
inline constexpr TokenId bos = 261;
inline constexpr TokenId eos = 262;
inline constexpr TokenId think = 263;
inline constexpr TokenId size = 264;
inline TokenId byte(unsigned char b) { return b; }
}  // namespace tiny

inline TinyGguf tiny_vocab() {
    std::vector<std::string> tokens;
    std::vector<std::int32_t> types;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(ttiom::tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"ab", "abc", "Ġt", "he", "Ġthe"}) {
        tokens.emplace_back(t);
        types.push_back(1);
    }
    for (const auto& [t, type] : {std::pair{"<s>", 3}, {"</s>", 3}, {"<think>", 4}}) {
        tokens.emplace_back(t);
        types.push_back(type);
    }
    TinyGguf g;
    g.values["tokenizer.ggml.model"] = std::string("gpt2");
    g.values["tokenizer.ggml.pre"] = std::string("joyai-llm");
    g.values["tokenizer.ggml.tokens"] = tokens;
    g.values["tokenizer.ggml.token_type"] = types;
    g.values["tokenizer.ggml.merges"] = std::vector<std::string>{"a b", "ab c", "Ġ t", "h e", "Ġt he"};
    g.values["tokenizer.ggml.bos_token_id"] = std::uint32_t{tiny::bos};
    g.values["tokenizer.ggml.eos_token_id"] = std::uint32_t{tiny::eos};
    return g;
}

}  // namespace ttiom::test::tokenizer
