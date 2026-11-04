// SPDX-License-Identifier: Apache-2.0

#pragma once

// A GGUF v3 header (no tensors) with the metadata ColdExpertFfn reads, modeled on
// test/tokenizer/tiny_gguf.hpp.

#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <variant>
#include <vector>

#include "ttiom/loader/gguf.hpp"

namespace ttiom::test::host {

class MetaGguf {
public:
    using Value = std::variant<std::uint32_t, std::vector<float>>;
    std::map<std::string, Value> values;

    // Writes the header to a temporary file, reads it back and removes the file.
    ttiom::gguf::Reader read() const {
        static std::atomic<int> serial{0};
        const auto path = std::filesystem::temp_directory_path() /
                          ("ttiom-hostexp-" + std::to_string(::getpid()) + "-" + std::to_string(serial++) + ".gguf");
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

private:
    static constexpr std::uint32_t UINT32 = 4;
    static constexpr std::uint32_t FLOAT32 = 6;
    static constexpr std::uint32_t ARRAY = 9;

    template <class T>
    static void put(std::string& out, T v) {
        out.append(reinterpret_cast<const char*>(&v), sizeof v);  // little-endian host
    }

    void write(const std::filesystem::path& path) const {
        std::string out = "GGUF";
        put<std::uint32_t>(out, 3);
        put<std::uint64_t>(out, 0);  // tensors
        put<std::uint64_t>(out, values.size());
        for (const auto& [key, value] : values) {
            put<std::uint64_t>(out, key.size());
            out += key;
            if (const auto* u = std::get_if<std::uint32_t>(&value)) {
                put<std::uint32_t>(out, UINT32);
                put<std::uint32_t>(out, *u);
            } else {
                const auto& fs = std::get<std::vector<float>>(value);
                put<std::uint32_t>(out, ARRAY);
                put<std::uint32_t>(out, FLOAT32);
                put<std::uint64_t>(out, fs.size());
                for (const float f : fs) {
                    put<float>(out, f);
                }
            }
        }
        out.resize((out.size() + 31) / 32 * 32, '\0');
        std::ofstream(path, std::ios::binary).write(out.data(), static_cast<std::streamsize>(out.size()));
    }
};

// The metadata of a model with n_layers layers, 6 experts per token and clamp 10.
inline MetaGguf ffn_metadata(std::uint32_t n_layers, bool with_clamp = true) {
    MetaGguf g;
    g.values["deepseek41.block_count"] = n_layers;
    g.values["deepseek41.expert_used_count"] = std::uint32_t{6};
    if (with_clamp) {
        g.values["deepseek41.swiglu_clamp_exp"] = std::vector<float>(n_layers, 10.0F);
    }
    return g;
}

}  // namespace ttiom::test::host
