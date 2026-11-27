// SPDX-License-Identifier: Apache-2.0

#include "ttiom/prompt_cache/key.hpp"

#include "prompt_cache/key_detail.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

// The only translation unit of ttiom_prompt_cache that compiles xxHash (third_party/xxhash).
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace ttiom::prompt_cache {
namespace {

Key from_hash(XXH128_hash_t h) { return {.lo = h.low64, .hi = h.high64}; }

void put_u32(std::string& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
    }
}

void put_string(std::string& out, std::string_view s) {
    put_u32(out, static_cast<std::uint32_t>(s.size()));
    out.append(s);
}

// H128(canonical(prev) ‖ ids as i32 LE): at most two ids.
Key xxh3_step(Key prev, std::span<const std::int32_t> ids) {
    std::array<unsigned char, 16 + 8> buf{};
    XXH128_canonical_t c;
    XXH128_canonicalFromHash(&c, XXH128_hash_t{.low64 = prev.lo, .high64 = prev.hi});
    std::memcpy(buf.data(), c.digest, 16);
    std::size_t n = 16;
    for (const std::int32_t id : ids) {
        const auto u = static_cast<std::uint32_t>(id);
        for (int i = 0; i < 4; ++i) {
            buf[n++] = static_cast<unsigned char>((u >> (8 * i)) & 0xff);
        }
    }
    return from_hash(XXH3_128bits(buf.data(), n));
}

}  // namespace

std::string Key::hex() const {
    std::array<char, 33> s{};
    std::snprintf(
        s.data(), s.size(), "%016llx%016llx", static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
    return {s.data(), 32};
}

Key namespace_key(const NamespaceInputs& in) {
    std::string d("ttiom-prompt-cache", 18);
    d.push_back('\0');
    put_u32(d, in.kv_format);
    put_u32(d, static_cast<std::uint32_t>(in.block_tokens));
    put_string(d, in.host_form);
    put_string(d, in.salt);
    auto files = in.files;
    std::sort(files.begin(), files.end());
    put_u32(d, static_cast<std::uint32_t>(files.size()));
    for (auto& [name, checksum] : files) {
        std::transform(checksum.begin(), checksum.end(), checksum.begin(), [](unsigned char ch) {
            return static_cast<char>(ch >= 'A' && ch <= 'Z' ? ch - 'A' + 'a' : ch);
        });
        put_string(d, name);
        put_string(d, checksum);
    }
    return from_hash(XXH3_128bits(d.data(), d.size()));
}

Key derive_key(Key base, std::string_view tag, std::uint32_t n) {
    XXH128_canonical_t c;
    XXH128_canonicalFromHash(&c, XXH128_hash_t{.low64 = base.lo, .high64 = base.hi});
    std::string d(reinterpret_cast<const char*>(c.digest), sizeof c.digest);
    put_string(d, tag);
    put_u32(d, n);
    return from_hash(XXH3_128bits(d.data(), d.size()));
}

Chain::Chain(Key ns, std::span<const std::int32_t> tokens, Hasher hasher) : hasher_(hasher ? hasher : xxh3_step) {
    even_.push_back(ns);
    append(tokens);
}

void Chain::append(std::span<const std::int32_t> tokens) {
    tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    even_.reserve(tokens_.size() / 2 + 1);
    for (std::size_t r = 2 * even_.size(); r <= tokens_.size(); r += 2) {
        even_.push_back(hasher_(even_.back(), std::span(tokens_).subspan(r - 2, 2)));
    }
}

Key Chain::at(std::int32_t r) const {
    if (r < 0 || r > size()) {
        throw std::out_of_range(
            "prompt_cache: chain position " + std::to_string(r) + " outside [0, " + std::to_string(size()) + "]");
    }
    const auto i = static_cast<std::size_t>(r / 2);
    return r % 2 == 0 ? even_[i] : hasher_(even_[i], std::span(tokens_).subspan(static_cast<std::size_t>(r - 1), 1));
}

}  // namespace ttiom::prompt_cache
