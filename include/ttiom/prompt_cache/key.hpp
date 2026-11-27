// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <compare>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ttiom::prompt_cache {

// An H128 digest: XXH3-128, seed 0.
struct Key {
    std::uint64_t lo = 0, hi = 0;  // XXH128_hash_t's low64, high64
    // The canonical digest as 32 lowercase hex digits: hi, then lo.
    std::string hex() const;
    auto operator<=>(const Key&) const = default;
};

struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
        return static_cast<std::size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull));
    }
};

// What makes KV of one model and format comparable: a different namespace never shares an object.
struct NamespaceInputs {
    std::vector<std::pair<std::string, std::string>> files;  // (name, checksum hex), any order
    std::string host_form;
    std::uint32_t kv_format = 0;
    std::int32_t block_tokens = 512;
    std::string salt;
};
Key namespace_key(const NamespaceInputs&);

// The hash of one chain step: H128(canonical(prev) ‖ ids as i32 LE). A test seam; null is XXH3-128.
using Hasher = Key (*)(Key prev, std::span<const std::int32_t> ids);

// The position hashes of one token sequence: at(0) is the namespace; an even r hashes at(r − 2) with
// two tokens, an odd r hashes at(r − 1) with one. Only the even keys are kept.
class Chain {
public:
    Chain(Key ns, std::span<const std::int32_t> tokens, Hasher = nullptr);
    void append(std::span<const std::int32_t> tokens);  // decoded tokens
    Key ns() const { return even_.front(); }
    std::span<const std::int32_t> tokens() const { return tokens_; }
    std::int32_t size() const { return static_cast<std::int32_t>(tokens_.size()); }
    Key at(std::int32_t r) const;  // r in [0, size()], else std::out_of_range
    Hasher hasher() const { return hasher_; }

private:
    Hasher hasher_;
    std::vector<std::int32_t> tokens_;
    std::vector<Key> even_;  // even_[i] = at(2i)
};

}  // namespace ttiom::prompt_cache
