// SPDX-License-Identifier: Apache-2.0

// One Replica copy against its manifest entry (005-SSD-STREAMING/HOST-TIER/REPLICAS spec § Check). Internal; the host
// tests include it.

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

#include "ttiom/loader/checksum.hpp"

namespace ttiom::reader::detail {

struct CopyEntry {
    std::string name;
    std::uint64_t size = 0;
    Checksum checksum;
    std::uint64_t header_bytes = 0;  // the checksum covers [0, header_bytes)
};

// The file's size, then the checksum of [0, header_bytes); throws std::runtime_error "replica <file>: cannot open: …",
// "replica <file>: size <n> B, manifest <m> B" or "replica <file>: header [0, <D>) checksum <hex> does not match the
// manifest's <hex>".
void check_copy(const std::filesystem::path& file, const CopyEntry&);

}  // namespace ttiom::reader::detail
