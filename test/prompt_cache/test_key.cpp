// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ttiom/prompt_cache/key.hpp"

using namespace ttiom::prompt_cache;

namespace {

// clang-format off
// The goldens below come from this independent script (python/ uv project, xxhash 4.0.2):
//
//   import struct, xxhash
//   def s(x): b = x.encode(); return struct.pack('<I', len(b)) + b
//   def ns_key(files, host_form, kv_format, block_tokens, salt):
//       d = b'ttiom-prompt-cache\0' + struct.pack('<I', kv_format) + struct.pack('<i', block_tokens)
//       d += s(host_form) + s(salt) + struct.pack('<I', len(files))
//       for name, ck in sorted(files): d += s(name) + s(ck.lower())
//       return xxhash.xxh3_128(d).digest()
//   def chain(ns, toks):
//       keys = [ns]
//       for r in range(1, len(toks) + 1):
//           if r % 2 == 0:
//               keys.append(xxhash.xxh3_128(keys[r - 2] + struct.pack('<ii', toks[r - 2], toks[r - 1])).digest())
//           else:
//               keys.append(xxhash.xxh3_128(keys[r - 1] + struct.pack('<i', toks[r - 1])).digest())
//       return keys
//   ns = ns_key([("model.ista", "00112233445566778899AABBCCDDEEFF"),
//                ("tokenizer.json", "ffeeddccbbaa99887766554433221100")], "mxfp4-186", 3, 8, "s")
//   keys = chain(ns, [1, 2, 3, -4, 100000, 6, 7, 8, 9])
//   print(ns.hex(), [keys[r].hex() for r in (0, 1, 2, 3, 8, 9)])
// clang-format on
NamespaceInputs inputs() {
    return {
        .files =
            {{"tokenizer.json", "ffeeddccbbaa99887766554433221100"},
             {"model.ista", "00112233445566778899AABBCCDDEEFF"}},
        .host_form = "mxfp4-186",
        .kv_format = 3,
        .block_tokens = 8,
        .salt = "s",
    };
}

const std::vector<std::int32_t> nine{1, 2, 3, -4, 100000, 6, 7, 8, 9};

}  // namespace

TEST_CASE("keys: namespace_key equals the independent golden") {
    CHECK(namespace_key(inputs()).hex() == "7096020d16ecd965ba043329e23217e0");
}

TEST_CASE("keys: every namespace input changes the key, the file order does not") {
    const Key base = namespace_key(inputs());
    auto changed = [&](auto edit) {
        NamespaceInputs in = inputs();
        edit(in);
        return namespace_key(in);
    };
    CHECK(changed([](NamespaceInputs& in) { in.files[0].second[0] = 'e'; }) != base);
    CHECK(changed([](NamespaceInputs& in) { in.host_form = "mxfp4-173"; }) != base);
    CHECK(changed([](NamespaceInputs& in) { in.kv_format = 4; }) != base);
    CHECK(changed([](NamespaceInputs& in) { in.block_tokens = 16; }) != base);
    CHECK(changed([](NamespaceInputs& in) { in.salt = "t"; }) != base);
    CHECK(changed([](NamespaceInputs& in) { std::swap(in.files[0], in.files[1]); }) == base);
    CHECK(changed([](NamespaceInputs& in) {
              for (auto& c : in.files[1].second) {
                  c = static_cast<char>(std::tolower(c));
              }
          }) == base);
}

TEST_CASE("keys: Chain::at equals the independent goldens") {
    const Chain chain(namespace_key(inputs()), nine);
    CHECK(chain.size() == 9);
    CHECK(chain.at(0).hex() == "7096020d16ecd965ba043329e23217e0");
    CHECK(chain.at(1).hex() == "863965662470021538e4c89117a5afe2");
    CHECK(chain.at(2).hex() == "32ce027001d8c930b523596d88a50307");
    CHECK(chain.at(3).hex() == "2ee7d0f1c5efbbf762218d63ff5faec4");
    CHECK(chain.at(8).hex() == "21f839071081386352b24db4cbc71cc3");
    CHECK(chain.at(9).hex() == "f04af00338611cab730b96482e9bf78d");
    CHECK_THROWS_AS((void)chain.at(10), std::out_of_range);
    CHECK_THROWS_AS((void)chain.at(-1), std::out_of_range);
}

TEST_CASE("keys: append equals building over the concatenation") {
    const Key ns = namespace_key(inputs());
    const Chain whole(ns, nine);
    for (std::size_t split = 0; split <= nine.size(); ++split) {
        Chain parts(ns, std::span(nine).first(split));
        parts.append(std::span(nine).subspan(split));
        REQUIRE(parts.size() == whole.size());
        for (std::int32_t r = 0; r <= whole.size(); ++r) {
            CHECK(parts.at(r) == whole.at(r));
        }
    }
    Chain one_by_one(ns, {});
    for (const std::int32_t t : nine) {
        one_by_one.append(std::span(&t, 1));
    }
    for (std::int32_t r = 0; r <= whole.size(); ++r) {
        CHECK(one_by_one.at(r) == whole.at(r));
    }
}
