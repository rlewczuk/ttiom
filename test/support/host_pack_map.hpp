// SPDX-License-Identifier: Apache-2.0

// A Model Directory's host-pack.gguf mapped read-only, for the tests and tools that compute from Host Pack records
// in place (through the page cache) instead of reading them into a Host Cache.

#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace ttiom::test {

class HostPackMap {
public:
    // <dir>/host-pack.gguf; std::runtime_error naming the file when it cannot be opened or mapped.
    explicit HostPackMap(const std::filesystem::path& dir) : path_(dir / "host-pack.gguf") {
        const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            fail("open");
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int e = errno;
            ::close(fd);
            errno = e;
            fail("fstat");
        }
        bytes_ = static_cast<std::size_t>(st.st_size);
        void* p = ::mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, fd, 0);
        const int e = errno;
        ::close(fd);
        if (p == MAP_FAILED) {
            errno = e;
            fail("mmap");
        }
        base_ = static_cast<std::byte*>(p);
    }
    HostPackMap(const HostPackMap&) = delete;
    HostPackMap& operator=(const HostPackMap&) = delete;
    ~HostPackMap() { ::munmap(base_, bytes_); }

    // The byte at a file offset (HostForm::locate's, HostPack::off's); std::out_of_range past the end.
    const std::byte* at(std::uint64_t offset) const {
        if (offset >= bytes_) {
            throw std::out_of_range(path_.string() + ": offset " + std::to_string(offset) + " past the end");
        }
        return base_ + offset;
    }
    std::size_t size() const { return bytes_; }

private:
    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error(path_.string() + ": " + what + ": " + std::strerror(errno));
    }

    std::filesystem::path path_;
    std::byte* base_ = nullptr;  // PROT_READ: never written through
    std::size_t bytes_ = 0;
};

}  // namespace ttiom::test
