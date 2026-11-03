// SPDX-License-Identifier: Apache-2.0
//
// DirectReader follows ds4's aligned model reads with fallback: the O_DIRECT
// fd opened through /proc/self/fd (ds4_cuda.cu L4675-4700) and
// cuda_pread_full / cuda_model_stage_read_from (ds4_cuda.cu L2265-2290), at
// ds4 commit ee7e8405232c8971000cc7ba2b945b00bf6d20d3, MIT, Copyright (c) 2026
// The ds4.c authors. Changed: C++ with exceptions; the fallback leaves the direct fd
// open (concurrent readers never see a reused fd); reads go into a caller's
// AlignedBuffer instead of a CUDA staging buffer. See THIRD_PARTY_NOTICES.md.

#include "ttiom/loader/io.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "ttiom/loader/error.hpp"

namespace ttiom::io {

AlignedBuffer::AlignedBuffer(std::size_t size) { resize(size); }

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept :
    storage_(std::move(other.storage_)),
    size_(std::exchange(other.size_, 0)),
    capacity_(std::exchange(other.capacity_, 0)) {}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    storage_ = std::move(other.storage_);
    size_ = std::exchange(other.size_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    return *this;
}

void AlignedBuffer::resize(std::size_t size) {
    if (size <= capacity_) {
        size_ = size;
        return;
    }
    // No object may span more than PTRDIFF_MAX bytes; this also keeps the
    // rounded-up capacity from wrapping. Checked before anything changes.
    if (size > static_cast<std::size_t>(PTRDIFF_MAX) / alignment * alignment) {
        throw std::bad_alloc();
    }
    const std::size_t capacity = (size + alignment - 1) / alignment * alignment;
    storage_.reset();  // empty, not half-updated, if the allocation throws
    size_ = 0;
    capacity_ = 0;
    storage_.reset(static_cast<std::byte*>(::operator new(capacity, std::align_val_t{alignment})));
    size_ = size;
    capacity_ = capacity;
}

void AlignedBuffer::Free::operator()(std::byte* p) const { ::operator delete(p, std::align_val_t{alignment}); }

namespace {

constexpr std::uint64_t chunk_size = 8 << 20;  // read() through a buffer, per step

std::uint64_t round_up(std::uint64_t x, std::uint64_t a) { return (x + a - 1) / a * a; }

bool refuses_direct(int err) { return err == EINVAL || err == EFAULT || err == ENOTSUP || err == EOPNOTSUPP; }

}  // namespace

struct DirectReader::State {
    std::filesystem::path path;
    int fd = -1;
    int direct_fd = -1;
    std::uint64_t size = 0;
    std::size_t alignment = AlignedBuffer::alignment;
    // Cleared for good by the first direct read the file system refuses; the
    // direct fd stays open until the destructor, so no reader sees a reused fd.
    mutable std::atomic<bool> direct{false};

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (direct_fd >= 0) {
            ::close(direct_fd);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }

    // Reads exactly size bytes; returns 0 or the errno of the failed pread.
    // Throws LoadError when the file ends first.
    int pread_full(int from, std::byte* dst, std::uint64_t size, std::uint64_t offset) const {
        std::uint64_t done = 0;
        while (done < size) {
            const auto request = static_cast<std::size_t>(std::min<std::uint64_t>(size - done, 1UL << 30));
            const ssize_t n = ::pread(from, dst + done, request, static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return errno;
            }
            if (n == 0) {
                throw LoadError(
                    path,
                    "unexpected end of file at offset " + std::to_string(offset + done) + " reading " +
                        std::to_string(size) + " bytes at offset " + std::to_string(offset));
            }
            done += static_cast<std::uint64_t>(n);
        }
        return 0;
    }

    [[noreturn]] void fail(int err, std::uint64_t offset, std::uint64_t size) const {
        throw LoadError(
            path,
            "read of " + std::to_string(size) + " bytes at offset " + std::to_string(offset) +
                " failed: " + std::strerror(err));
    }

    void read_buffered(std::byte* dst, std::uint64_t size, std::uint64_t offset) const {
        if (const int err = pread_full(fd, dst, size, offset)) {
            fail(err, offset, size);
        }
    }

    // A direct read of [direct_offset, + direct_size) into direct_dst; when the
    // file system refuses it, the buffered read of [offset, + size) into dst
    // instead, and buffered reads from then on.
    void read_direct(
        std::byte* direct_dst,
        std::uint64_t direct_size,
        std::uint64_t direct_offset,
        std::byte* dst,
        std::uint64_t size,
        std::uint64_t offset) const {
        const int err = pread_full(direct_fd, direct_dst, direct_size, direct_offset);
        if (err == 0) {
            return;
        }
        if (!refuses_direct(err)) {
            fail(err, direct_offset, direct_size);
        }
        read_buffered(dst, size, offset);
        direct.store(false, std::memory_order_relaxed);
    }

    void check_range(std::uint64_t offset, std::uint64_t length) const {
        if (offset > size || length > size - offset) {
            throw std::out_of_range(
                path.string() + ": range of " + std::to_string(length) + " bytes at offset " + std::to_string(offset) +
                " ends past the file end (" + std::to_string(size) + " bytes)");
        }
    }
};

DirectReader::DirectReader(const std::filesystem::path& path, bool try_direct) : state_(std::make_unique<State>()) {
    State& s = *state_;
    s.path = path;
    s.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (s.fd < 0) {
        throw LoadError(path, std::string("cannot open: ") + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(s.fd, &st) != 0) {
        throw LoadError(path, std::string("cannot stat: ") + std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        throw LoadError(path, "not a regular file");
    }
    s.size = static_cast<std::uint64_t>(st.st_size);
    if (try_direct) {
        const std::string self = "/proc/self/fd/" + std::to_string(s.fd);
        s.direct_fd = ::open(self.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (s.direct_fd >= 0) {
            s.direct.store(true, std::memory_order_relaxed);
            s.alignment = std::max<std::size_t>(static_cast<std::size_t>(st.st_blksize), 512);
        }
    }
}

DirectReader::DirectReader(DirectReader&&) noexcept = default;
DirectReader& DirectReader::operator=(DirectReader&&) noexcept = default;
DirectReader::~DirectReader() = default;

const std::filesystem::path& DirectReader::path() const { return state_->path; }
std::uint64_t DirectReader::size() const { return state_->size; }
bool DirectReader::direct() const { return state_->direct.load(std::memory_order_relaxed); }
std::size_t DirectReader::alignment() const { return state_->alignment; }

std::span<const std::byte> DirectReader::read_into(std::uint64_t offset, std::size_t size, AlignedBuffer& buf) const {
    const State& s = *state_;
    s.check_range(offset, size);
    const std::uint64_t a = s.alignment;
    const std::uint64_t begin = offset / a * a;
    const std::uint64_t end = round_up(offset + size, a);
    if (buf.size() < end - begin) {
        buf.resize(end - begin);
    }
    std::byte* const dst = buf.data() + (offset - begin);
    if (size == 0) {
        return {dst, 0};
    }
    // As ds4: a range reaching past the file end is read buffered.
    if (direct() && end <= s.size) {
        s.read_direct(buf.data(), end - begin, begin, dst, size, offset);
    } else {
        s.read_buffered(dst, size, offset);
    }
    return {dst, size};
}

void DirectReader::read(std::uint64_t offset, std::span<std::byte> dst) const {
    const State& s = *state_;
    s.check_range(offset, dst.size());
    if (dst.empty()) {
        return;
    }
    const std::uint64_t a = s.alignment;
    if (direct() && reinterpret_cast<std::uintptr_t>(dst.data()) % a == 0 && offset % a == 0 && dst.size() % a == 0) {
        s.read_direct(dst.data(), dst.size(), offset, dst.data(), dst.size(), offset);
        return;
    }
    AlignedBuffer buf;
    for (std::uint64_t done = 0; done < dst.size();) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(chunk_size, dst.size() - done));
        const auto got = read_into(offset + done, n, buf);
        std::memcpy(dst.data() + done, got.data(), n);
        done += n;
    }
}

}  // namespace ttiom::io
