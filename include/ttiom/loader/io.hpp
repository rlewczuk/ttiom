// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ttiom {

// A byte range of one of the files of the reader that hands it out.
struct FileRange {
    std::uint32_t file;    // index into the owning reader's files
    std::uint64_t offset;  // absolute
    std::uint64_t size;
    bool operator==(const FileRange&) const = default;
};

}  // namespace ttiom

namespace ttiom::io {

// An owning byte buffer whose storage is 4096-aligned, as O_DIRECT reads need.
// Move-only; a moved-from buffer is empty.
class AlignedBuffer {
public:
    static constexpr std::size_t alignment = 4096;

    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t size);
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    ~AlignedBuffer() = default;

    std::byte* data() { return storage_.get(); }  // null while nothing was ever allocated
    const std::byte* data() const { return storage_.get(); }
    std::size_t size() const { return size_; }
    // Reallocates only to grow past the capacity, and then keeps no contents.
    // Throws std::bad_alloc: past PTRDIFF_MAX with nothing changed, or when the
    // allocation fails, leaving the buffer empty.
    void resize(std::size_t size);
    std::span<std::byte> span() { return {data(), size_}; }
    std::span<const std::byte> span() const { return {data(), size_}; }

private:
    struct Free {
        void operator()(std::byte* p) const;
    };
    std::unique_ptr<std::byte, Free> storage_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

// Reads ranges of one file with pread, through O_DIRECT when the file system
// allows it, falling back to buffered reads for good when it refuses. Every
// const member may run concurrently. Move-only; a moved-from reader may only
// be destroyed or assigned to.
class DirectReader {
public:
    explicit DirectReader(const std::filesystem::path& path, bool try_direct = true);  // throws LoadError
    DirectReader(DirectReader&&) noexcept;
    DirectReader& operator=(DirectReader&&) noexcept;
    ~DirectReader();

    const std::filesystem::path& path() const;
    std::uint64_t size() const;
    bool direct() const;            // O_DIRECT in use
    std::size_t alignment() const;  // max(st_blksize, 512) when direct at open, else 4096

    // Reads [offset, offset + dst.size()) into dst. Throws std::out_of_range past
    // the file end, LoadError on an I/O error.
    void read(std::uint64_t offset, std::span<std::byte> dst) const;
    // Reads the enclosing alignment()-aligned range into buf, growing buf only if
    // it is smaller, and returns the requested bytes inside it (they start at
    // buf.data() + offset % alignment()). Errors as read().
    std::span<const std::byte> read_into(std::uint64_t offset, std::size_t size, AlignedBuffer& buf) const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom::io
