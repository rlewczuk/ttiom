// SPDX-License-Identifier: Apache-2.0

// CACHE's default ExpertReader: Promotion parts through READER's Reader (docs/architecture.md § 5.3 step 3,
// § 10.4 decision 8). done may run before submit returns, on a pool thread; wait picks the result up.

#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "ttiom/cache/slot_writer.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom::cache {

namespace {

class ReaderExpertReader final : public ExpertReader {
public:
    explicit ReaderExpertReader(reader::Reader& r) : reader_(r) {}

    Ticket submit(std::uint64_t offset, std::span<std::byte> dst) override {
        return reader_.submit(
            {.range = {static_cast<std::uint32_t>(reader::Pack::coded), offset, dst.size()},
             .dst = dst,
             .priority = reader::Priority::promotion,
             .cls = reader::ByteClass::promotion,
             .done = [this, offset](const reader::ReadResult& r) {
                 // Notified under the lock: once wait() has the result, done touches nothing of this, which may go.
                 const std::lock_guard lock(mu_);
                 settled_.emplace(r.ticket, Settled{r, offset});
                 cv_.notify_all();
             }});
    }

    PartRead wait(Ticket t) override {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return settled_.count(t) != 0; });
        const auto node = settled_.extract(t);
        lock.unlock();
        const reader::ReadResult& r = node.mapped().result;
        if (r.status == reader::ReadResult::Status::failed) {
            throw std::runtime_error("the reader failed the part at offset " + std::to_string(node.mapped().offset));
        }
        return {r.bytes, r.read_ms};
    }

    void cancel(Ticket t) override { reader_.cancel(t); }

private:
    struct Settled {
        reader::ReadResult result;
        std::uint64_t offset;
    };

    reader::Reader& reader_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::unordered_map<Ticket, Settled> settled_;
};

}  // namespace

std::unique_ptr<ExpertReader> make_reader_expert_reader(reader::Reader& r) {
    return std::make_unique<ReaderExpertReader>(r);
}

}  // namespace ttiom::cache
