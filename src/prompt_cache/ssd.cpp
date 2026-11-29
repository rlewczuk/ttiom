// SPDX-License-Identifier: Apache-2.0

#include "ttiom/prompt_cache/ssd.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>

#include "prompt_cache/ssd_format.hpp"
#include "prompt_cache/thread_detail.hpp"
#include "ttiom/prompt_cache/retention.hpp"

namespace ttiom::prompt_cache {

namespace fs = std::filesystem;
using namespace ssd;

namespace {

constexpr double warn_interval_s = 60;
constexpr Tiers host_bit = tier_bit(Tier::host);

struct RecKey {
    ObjectKind kind;
    Key key;
    bool operator==(const RecKey&) const = default;
};

struct RecKeyHash {
    std::size_t operator()(const RecKey& k) const noexcept {
        return KeyHash{}(k.key) ^ static_cast<std::size_t>(k.kind == ObjectKind::point ? 0x5bd1e995u : 0u);
    }
};

double system_now() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

double steady_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// As src/loader/io.cpp: the errnos of a file system that refuses O_DIRECT.
bool refuses_direct(int err) { return err == EINVAL || err == EFAULT || err == ENOTSUP || err == EOPNOTSUPP; }

void clear_direct(int fd) { ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) & ~O_DIRECT); }

// Writes all of src at offset; 0 or the errno. A refused O_DIRECT write clears O_DIRECT and is retried buffered.
int pwrite_all(int fd, std::span<const std::byte> src, std::uint64_t offset) {
    std::size_t done = 0;
    while (done < src.size()) {
        const ssize_t n = ::pwrite(fd, src.data() + done, src.size() - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (refuses_direct(errno) && (::fcntl(fd, F_GETFL) & O_DIRECT) != 0) {
                clear_direct(fd);
                continue;
            }
            return errno;
        }
        done += static_cast<std::size_t>(n);
    }
    return 0;
}

struct AlignedFree {
    void operator()(std::byte* p) const { std::free(p); }
};
using Aligned = std::unique_ptr<std::byte, AlignedFree>;

Aligned aligned(std::uint64_t bytes) {
    auto* p = static_cast<std::byte*>(std::aligned_alloc(page, std::max<std::uint64_t>(round_up(bytes), page)));
    if (!p) {
        throw std::bad_alloc();
    }
    std::memset(p, 0, bytes);
    return Aligned(p);
}

double mtime_of(const struct stat& st) {
    return static_cast<double>(st.st_mtim.tv_sec) + static_cast<double>(st.st_mtim.tv_nsec) * 1e-9;
}

std::vector<std::byte> read_file(const fs::path& p) {
    std::vector<std::byte> out;
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return out;
    }
    struct stat st{};
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
        out.resize(static_cast<std::size_t>(st.st_size));
        std::size_t got = 0;
        while (got < out.size()) {
            const ssize_t n = ::pread(fd, out.data() + got, out.size() - got, static_cast<off_t>(got));
            if (n <= 0) {
                if (n < 0 && errno == EINTR) {
                    continue;
                }
                out.resize(got);
                break;
            }
            got += static_cast<std::size_t>(n);
        }
    }
    ::close(fd);
    return out;
}

}  // namespace

// ---- PreadReader ----

std::uint64_t PreadReader::read(
    const fs::path& file, std::uint64_t offset, std::span<std::byte> dst, std::function<void(bool ok)> done) {
    int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0 && refuses_direct(errno)) {
        fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    }
    bool ok = fd >= 0;
    std::size_t got = 0;
    while (ok && got < dst.size()) {
        const ssize_t n = ::pread(fd, dst.data() + got, dst.size() - got, static_cast<off_t>(offset + got));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 && refuses_direct(errno) && (::fcntl(fd, F_GETFL) & O_DIRECT) != 0) {
            clear_direct(fd);
            continue;
        }
        if (n <= 0) {
            ok = false;  // an error or a short file
            break;
        }
        got += static_cast<std::size_t>(n);
    }
    if (fd >= 0) {
        ::close(fd);
    }
    const std::uint64_t ticket = next_++;
    done(ok);
    return ticket;
}

// ---- SsdTier ----

struct SsdTier::Impl final : TierHooks {
    struct Foreign {
        double mtime;
        fs::path path;
        std::uint64_t bytes;
    };
    struct Dir {
        fs::path root, base;  // base = root/<ns>
        std::uint64_t max_bytes = 0, limit = 0, used = 0, foreign = 0;
        std::int64_t objects = 0;
        bool usable = false;
        double refresh_at = 0;           // steady time
        std::deque<Foreign> foreigners;  // oldest mtime first
    };
    struct File {
        std::size_t dir;
        std::int32_t position;
        std::uint64_t payload, bytes;
    };
    struct Job {
        ObjectKind kind = ObjectKind::block;
        Key key;
        std::int32_t position = 0;
        Payload payload;
        std::vector<std::int32_t> ids;
        bool behind = false;  // a write-behind point: the rank check runs before writing
    };
    struct Pending {
        Job job;
        std::vector<std::string> entries;
        double stored_at = 0;
    };
    struct Delete {
        bool entry = false;
        RecKey rk{};
        std::string id;
    };
    struct Waiter {
        std::uint64_t fetch;
        std::size_t index;
    };
    struct Read {
        RecKey rk{};
        fs::path file;
        std::int32_t position = 0, first = 0;
        std::uint64_t payload = 0;
        std::optional<Buffer> buf;
        Aligned header;
        int left = 2;
        bool ok = true, completing = false;
        bool cancelled = false;  // its last waiter cancelled it: never joined, and its !ok forgets nothing
        std::vector<Waiter> waiters;
        std::vector<std::uint64_t> tickets;
    };
    struct Fetch {
        Hold* hold = nullptr;
        std::function<void(const FetchResult&)> done;
        FetchResult result;
        int left = 1;  // fetch()'s own guard while it issues the reads
    };
    using Done = std::pair<std::function<void(const FetchResult&)>, FetchResult>;

    Store& store;
    SsdConfig cfg;
    ObjectReader& reader;
    Key ns;
    std::string ns_hex;
    std::int32_t B;
    std::uint64_t H;

    mutable std::mutex mu;
    std::condition_variable cv, idle_cv, read_cv;
    bool stop = false;
    int flushing = 0;
    std::vector<Dir> dirs;
    std::size_t rotation = 0;
    // The writer's own: per directory, its own objects in eviction order from one Store::objects(Tier::ssd) list,
    // walked across make_room calls and rebuilt when used up or after limit_refresh_s (steady time).
    std::vector<std::deque<RecKey>> evict_order;
    double evict_order_at = -1;
    std::unordered_map<RecKey, File, RecKeyHash> files;
    std::unordered_map<std::string, std::size_t> entry_files;  // id → dir
    std::deque<Job> now_q;
    std::unordered_map<RecKey, Pending, RecKeyHash> pending;
    std::map<std::string, Entry, std::less<>> entry_q;
    std::unordered_map<std::string, double> entry_used;  // Entry::last_used at its latest entry_changed
    std::deque<Delete> deletes;
    std::optional<RecKey> current;
    bool busy = false;
    double next_start = 0;
    std::uint64_t seq = 0;
    std::map<std::pair<std::string, std::size_t>, double> warned;
    SsdStats counters;
    std::int64_t flush_objects = 0;
    std::uint64_t flush_bytes = 0;

    std::unordered_map<RecKey, std::shared_ptr<Read>, RecKeyHash> reads;
    std::int64_t live_reads = 0;  // started and not ended, including cancelled ones a later read replaced in `reads`
    std::unordered_map<std::uint64_t, Fetch> fetches;
    std::unordered_map<std::uint64_t, std::thread::id> delivering;  // a part_done calling the fetch's done
    std::uint64_t next_fetch = 1;

    std::thread writer;

    Impl(Store& s, SsdConfig c, ObjectReader& r) :
        store(s), cfg(std::move(c)), reader(r), ns(s.ns()), ns_hex(ns.hex()), B(s.block_tokens()), H(header_bytes(B)) {}

    double clock() const { return cfg.now ? cfg.now() : system_now(); }

    void warn(std::string_view code, std::string message) const {
        if (cfg.warn) {
            cfg.warn(code, message);
        }
    }

    // Under mu: at most one warning per code and directory per 60 s (Store time).
    bool may_warn(std::string_view code, std::size_t dir) {
        const double t = clock();
        const auto [it, fresh] = warned.try_emplace({std::string(code), dir}, t);
        if (!fresh) {
            if (t - it->second < warn_interval_s) {
                return false;
            }
            it->second = t;
        }
        return true;
    }

    bool any_usable() const {
        return std::any_of(dirs.begin(), dirs.end(), [](const Dir& d) { return d.usable; });
    }

    fs::path object_path(std::size_t d, ObjectKind kind, Key key, std::int32_t position, std::uint64_t payload) const {
        return dirs[d].base / kind_dir(kind) /
               object_name({.kind = kind, .key = key, .position = position, .payload_bytes = payload});
    }

    // ---- startup ----

    void prepare() {
        for (const SsdDir& sd : cfg.dirs) {
            Dir d;
            d.root = sd.path;
            d.base = sd.path / ns_hex;
            d.max_bytes = sd.max_bytes;
            std::error_code ec;
            if (!cfg.persist) {
                fs::remove_all(d.base, ec);
            }
            d.usable = true;
            for (const char* sub : {"", "blocks", "points", "entries", "tmp"}) {
                const fs::path p = *sub ? d.base / sub : d.base;
                fs::create_directories(p, ec);
                if (ec || ::chmod(p.c_str(), 0700) != 0) {
                    d.usable = false;
                    break;
                }
            }
            if (!d.usable) {
                warn("prompt_cache_dir_unusable", "prompt cache directory " + d.base.string() + " is unusable");
            } else {
                for (const auto& f : fs::directory_iterator(d.base / "tmp", ec)) {
                    std::error_code rm;
                    fs::remove_all(f.path(), rm);
                }
            }
            dirs.push_back(std::move(d));
        }
        if (cfg.persist) {
            scan_entries();
            scan_objects();
        }
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            if (dirs[i].usable) {
                walk_foreign(i);
            }
        }
        refresh_limits(true);
    }

    void scan_entries() {
        std::map<std::string, std::pair<Entry, std::size_t>> found;
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            if (!dirs[i].usable) {
                continue;
            }
            std::error_code ec;
            for (const auto& f : fs::directory_iterator(dirs[i].base / "entries", ec)) {
                const fs::path p = f.path();
                std::error_code rm;
                if (p.extension() != ".ent") {
                    fs::remove(p, rm);
                    continue;
                }
                auto e = decode_entry(read_file(p));
                if (!e || entry_name(e->id) != p.filename().string()) {
                    fs::remove(p, rm);
                    warn("prompt_cache_entry_corrupt", "deleted corrupt prompt cache Entry file " + p.string());
                    continue;
                }
                const std::string id = e->id;
                const auto it = found.find(id);
                if (it == found.end()) {
                    found.emplace(id, std::pair{std::move(*e), i});
                } else if (e->last_used > it->second.first.last_used) {
                    fs::remove(dirs[it->second.second].base / "entries" / p.filename(), rm);
                    it->second = {std::move(*e), i};
                } else {
                    fs::remove(p, rm);
                }
            }
        }
        for (auto& [id, ed] : found) {
            entry_files[id] = ed.second;
            store.restore_entry(std::move(ed.first));
        }
    }

    void scan_objects() {
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            if (!dirs[i].usable) {
                continue;
            }
            for (const ObjectKind kind : {ObjectKind::block, ObjectKind::point}) {
                const fs::path dir = dirs[i].base / kind_dir(kind);
                std::error_code ec;
                for (const auto& f : fs::directory_iterator(dir, ec)) {
                    const fs::path p = f.path();
                    const auto n = parse_object_name(p.filename().string());
                    struct stat st{};
                    const RecKey rk{kind, n ? n->key : Key{}};
                    if (!n || n->kind != kind || files.contains(rk) || ::stat(p.c_str(), &st) != 0 ||
                        !S_ISREG(st.st_mode)) {
                        std::error_code rm;
                        fs::remove_all(p, rm);  // a bad name, or the same object in another directory
                        continue;
                    }
                    const std::uint64_t bytes = file_bytes(B, n->payload_bytes);
                    files.emplace(
                        rk, File{.dir = i, .position = n->position, .payload = n->payload_bytes, .bytes = bytes});
                    dirs[i].used += bytes;
                    ++dirs[i].objects;
                    store.insert_lower(Tier::ssd, kind, n->key, n->position, n->payload_bytes, mtime_of(st));
                }
            }
        }
    }

    // Other namespaces' object files under the directory: counted in its used bytes and deleted first.
    void walk_foreign(std::size_t i) {
        std::vector<Foreign> found;
        std::error_code ec;
        for (const auto& nsd : fs::directory_iterator(dirs[i].root, ec)) {
            const std::string name = nsd.path().filename().string();
            if (!is_hex32(name) || name == ns_hex || !nsd.is_directory(ec)) {
                continue;
            }
            for (const char* sub : {"blocks", "points"}) {
                std::error_code ec2;
                for (const auto& f : fs::directory_iterator(nsd.path() / sub, ec2)) {
                    struct stat st{};
                    if (::lstat(f.path().c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                        found.push_back({mtime_of(st), f.path(), static_cast<std::uint64_t>(st.st_size)});
                    }
                }
            }
        }
        std::sort(found.begin(), found.end(), [](const Foreign& a, const Foreign& b) { return a.mtime < b.mtime; });
        std::uint64_t bytes = 0;
        for (const Foreign& f : found) {
            bytes += f.bytes;
        }
        const std::lock_guard lock(mu);
        dirs[i].foreigners.assign(found.begin(), found.end());
        dirs[i].foreign = bytes;
    }

    FsSpace space_of(const fs::path& p) const {
        if (cfg.space) {
            return cfg.space(p);
        }
        struct statvfs vs{};
        if (::statvfs(p.c_str(), &vs) != 0) {
            return {};
        }
        return {
            .avail = static_cast<std::uint64_t>(vs.f_bavail) * vs.f_frsize,
            .total = static_cast<std::uint64_t>(vs.f_blocks) * vs.f_frsize};
    }

    // limit = min(max_bytes, used + avail − 5% of total), used counting every namespace's object files.
    void refresh_limits(bool force, std::optional<std::size_t> only = std::nullopt) {
        const double t = steady_now();
        for (std::size_t i = 0; i < dirs.size(); ++i) {
            if (only && *only != i) {
                continue;
            }
            {
                const std::lock_guard lock(mu);
                if (!dirs[i].usable || (!force && t < dirs[i].refresh_at)) {
                    continue;
                }
            }
            const FsSpace s = space_of(dirs[i].root);
            const std::lock_guard lock(mu);
            Dir& d = dirs[i];
            const std::uint64_t margin = s.total / 20;
            const std::uint64_t room = d.used + d.foreign + s.avail;
            d.limit = std::min(d.max_bytes, room > margin ? room - margin : 0);
            d.refresh_at = t + cfg.limit_refresh_s;
        }
    }

    // ---- hooks (under the Store's lock: only queue) ----

    std::optional<std::vector<std::int32_t>> ids_of(const ObjectFacts& f) const {
        const std::int32_t p = f.object.position;
        const std::int32_t first = f.object.kind == ObjectKind::block ? p - B : p / B * B;
        for (const Ref& r : f.refs) {
            const auto& tok = r.entry->tokens;
            if (first >= 0 && static_cast<std::size_t>(p) <= tok.size()) {
                return std::vector<std::int32_t>(tok.begin() + first, tok.begin() + p);
            }
        }
        return std::nullopt;
    }

    void stored(const ObjectFacts& f, const Payload& p) override {
        if (!p) {
            return;
        }
        auto ids = ids_of(f);
        if (!ids) {
            return;  // named by no Entry: nothing to check a load against
        }
        Job j{
            .kind = f.object.kind,
            .key = f.object.key,
            .position = f.object.position,
            .payload = p,
            .ids = std::move(*ids)};
        const bool at_once = j.kind == ObjectKind::block || std::any_of(f.refs.begin(), f.refs.end(), [](const Ref& r) {
                                 return r.point && r.point->kind == PointKind::mark;
                             });
        std::vector<std::string> owners;
        for (const Ref& r : f.refs) {
            if (std::find(owners.begin(), owners.end(), r.entry->id) == owners.end()) {
                owners.push_back(r.entry->id);
            }
        }
        const double t = clock();
        {
            const std::lock_guard lock(mu);
            if (!any_usable()) {
                return;
            }
            const RecKey rk{j.kind, j.key};
            if (at_once) {
                now_q.push_back(std::move(j));
            } else {
                pending[rk] = Pending{.job = std::move(j), .entries = std::move(owners), .stored_at = t};
            }
        }
        cv.notify_all();
    }

    bool evicting_host(const ObjectFacts& f, const Payload&) override {
        const RecKey rk{f.object.kind, f.object.key};
        {
            const std::lock_guard lock(mu);
            if (const auto it = pending.find(rk); it != pending.end()) {
                Job j = std::move(it->second.job);
                j.behind = true;
                pending.erase(it);
                now_q.push_back(std::move(j));
            } else if (current != rk && std::none_of(now_q.begin(), now_q.end(), [&](const Job& j) {
                           return j.kind == rk.kind && j.key == rk.key;
                       })) {
                return false;
            }
        }
        cv.notify_all();
        return true;
    }

    void dropped(const ObjectRef& o) override {
        const RecKey rk{o.kind, o.key};
        {
            const std::lock_guard lock(mu);
            pending.erase(rk);
            std::erase_if(now_q, [&](const Job& j) { return j.kind == rk.kind && j.key == rk.key; });
            if (!files.contains(rk) && current != rk) {
                return;
            }
            deletes.push_back({.rk = rk});
        }
        cv.notify_all();
    }

    void entry_changed(const Entry& e) override {
        {
            const std::lock_guard lock(mu);
            if (!any_usable()) {
                return;
            }
            entry_used[e.id] = e.last_used;
            entry_q.insert_or_assign(e.id, e);
        }
        cv.notify_all();
    }

    void entry_removed(std::string_view id) override {
        {
            const std::lock_guard lock(mu);
            entry_q.erase(std::string(id));
            entry_used.erase(std::string(id));
            deletes.push_back({.entry = true, .id = std::string(id)});
        }
        cv.notify_all();
    }

    // ---- writer ----

    double due_at(const Pending& p) const {
        double last = p.stored_at;
        for (const std::string& id : p.entries) {
            if (const auto it = entry_used.find(id); it != entry_used.end()) {
                last = std::max(last, it->second);
            }
        }
        return last + cfg.flush_idle_s;
    }

    // Under mu: moves the due write-behind points (all of them while flushing) to the at-once queue.
    void promote_due() {
        if (pending.empty()) {
            return;
        }
        const double t = clock();
        for (auto it = pending.begin(); it != pending.end();) {
            if (flushing > 0 || t >= due_at(it->second)) {
                it->second.job.behind = true;
                now_q.push_back(std::move(it->second.job));
                it = pending.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool idle_locked() const {
        if (!deletes.empty() || !now_q.empty() || !entry_q.empty() || busy) {
            return false;
        }
        if (flushing > 0) {
            return pending.empty();
        }
        const double t = clock();
        return std::none_of(pending.begin(), pending.end(), [&](const auto& p) { return t >= due_at(p.second); });
    }

    void run() {
        std::unique_lock lock(mu);
        while (!stop) {
            if (!deletes.empty()) {
                std::deque<Delete> batch;
                batch.swap(deletes);
                busy = true;
                lock.unlock();
                for (const Delete& d : batch) {
                    delete_file(d);
                }
                lock.lock();
                busy = false;
                continue;
            }
            promote_due();
            if (now_q.empty() && entry_q.empty()) {
                idle_cv.notify_all();
                cv.wait_for(lock, std::chrono::duration<double>(cfg.tick_s));
                continue;
            }
            if (flushing == 0) {
                const double t = steady_now();
                if (t < next_start) {
                    cv.wait_for(lock, std::chrono::duration<double>(std::min(next_start - t, cfg.tick_s)));
                    continue;
                }
            }
            std::optional<Job> job;
            std::optional<Entry> entry;
            if (!now_q.empty()) {
                job = std::move(now_q.front());
                now_q.pop_front();
                current = RecKey{job->kind, job->key};
            } else {
                entry = std::move(entry_q.begin()->second);
                entry_q.erase(entry_q.begin());
            }
            busy = true;
            lock.unlock();
            const double start = steady_now();
            const std::uint64_t bytes = job ? write_object(std::move(*job)) : write_entry(*entry);
            job.reset();
            lock.lock();
            busy = false;
            current.reset();
            if (bytes > 0 && cfg.write_bytes_per_s > 0) {
                next_start = start + static_cast<double>(bytes) / cfg.write_bytes_per_s;
            }
        }
        idle_cv.notify_all();
    }

    void delete_file(const Delete& d) {
        fs::path p;
        {
            const std::lock_guard lock(mu);
            if (d.entry) {
                const auto it = entry_files.find(d.id);
                if (it == entry_files.end()) {
                    return;
                }
                p = dirs[it->second].base / "entries" / entry_name(d.id);
                entry_files.erase(it);
            } else {
                const auto it = files.find(d.rk);
                if (it == files.end()) {
                    return;
                }
                p = untrack(it);
            }
        }
        ::unlink(p.c_str());
    }

    // Under mu: forgets a tracked object file; returns its path.
    fs::path untrack(std::unordered_map<RecKey, File, RecKeyHash>::iterator it) {
        const File& f = it->second;
        Dir& d = dirs[f.dir];
        d.used -= f.bytes;
        --d.objects;
        fs::path p = object_path(f.dir, it->first.kind, it->first.key, f.position, f.payload);
        files.erase(it);
        return p;
    }

    // Writes tmp, then renames it to final; with fsync the file before and the directory after. 0 or the errno.
    int write_file(
        const fs::path& tmp,
        const fs::path& final,
        std::initializer_list<std::span<const std::byte>> parts,
        bool direct,
        std::int64_t& fsyncs) {
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | (direct ? O_DIRECT : 0), 0600);
        if (fd < 0 && direct && refuses_direct(errno)) {
            fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        }
        if (fd < 0) {
            return errno;
        }
        int err = 0;
        std::uint64_t at = 0;
        for (const auto part : parts) {
            if (!err) {
                err = pwrite_all(fd, part, at);
            }
            at += part.size();
        }
        if (!err && cfg.fsync) {
            err = ::fsync(fd) == 0 ? 0 : errno;
            fsyncs += err == 0;
        }
        if (::close(fd) != 0 && !err) {
            err = errno;
        }
        if (!err && ::rename(tmp.c_str(), final.c_str()) != 0) {
            err = errno;
        }
        if (err) {
            ::unlink(tmp.c_str());
            return err;
        }
        if (cfg.fsync) {
            const int dfd = ::open(final.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (dfd >= 0) {
                fsyncs += ::fsync(dfd) == 0;
                ::close(dfd);
            }
        }
        return 0;
    }

    // A failed write: counted, warned (rate-limited), and for ENOSPC the directory's limit recomputed.
    void write_failed(int err, std::size_t d, const fs::path& file) {
        const bool full = err == ENOSPC;
        const std::string_view code = full ? "prompt_cache_ssd_full" : "prompt_cache_write_failed";
        bool say = false;
        {
            const std::lock_guard lock(mu);
            ++counters.write_errors;
            say = may_warn(code, d);
        }
        if (say) {
            warn(code, "cannot write prompt cache file " + file.string() + ": " + std::strerror(err));
        }
        if (full) {
            walk_foreign(d);
            refresh_limits(true, d);
        }
    }

    std::optional<std::size_t> pick_dir(std::uint64_t bytes) {
        const std::size_t n = dirs.size();
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t d = (rotation + k) % n;
            const Dir& x = dirs[d];
            if (x.usable && x.used + x.foreign + bytes <= x.limit) {
                rotation = d + 1;
                return d;
            }
        }
        return std::nullopt;
    }

    bool fits(std::size_t d, std::uint64_t bytes) const {
        const Dir& x = dirs[d];
        return x.used + x.foreign + bytes <= x.limit;
    }

    // Deletes in directory d, other namespaces' files (oldest first), then own objects in eviction order, until
    // bytes fit; pinned objects stay.
    bool make_room(std::size_t d, std::uint64_t bytes) {
        for (;;) {
            Foreign f;
            {
                const std::lock_guard lock(mu);
                if (fits(d, bytes)) {
                    return true;
                }
                if (dirs[d].foreigners.empty()) {
                    break;
                }
                f = std::move(dirs[d].foreigners.front());
                dirs[d].foreigners.pop_front();
                dirs[d].foreign -= std::min(dirs[d].foreign, f.bytes);
            }
            ::unlink(f.path.c_str());
        }
        if (dirs[d].max_bytes < bytes) {
            return false;
        }
        // The Store ranks and sorts every record for objects(): once per list, not once per write to a full dir.
        bool fresh = false;
        if (steady_now() >= evict_order_at || evict_order.size() != dirs.size() || evict_order[d].empty()) {
            rebuild_evict_order();
            fresh = true;
        }
        for (;;) {
            std::deque<RecKey>& q = evict_order[d];
            while (!q.empty()) {
                const RecKey rk = q.front();
                q.pop_front();
                // The list may be stale: an object pinned since is passed over until the next list.
                const auto o = store.object(rk.kind, rk.key);
                if (!o || o->pinned) {
                    continue;
                }
                fs::path p;
                {
                    const std::lock_guard lock(mu);
                    const auto it = files.find(rk);
                    if (it == files.end() || it->second.dir != d) {
                        continue;
                    }
                    p = untrack(it);
                }
                ::unlink(p.c_str());
                store.mark(Tier::ssd, rk.kind, rk.key, false);
                const std::lock_guard lock(mu);
                if (fits(d, bytes)) {
                    return true;
                }
            }
            if (fresh) {
                break;
            }
            rebuild_evict_order();  // used up: objects written since the last list may be next
            fresh = true;
        }
        const std::lock_guard lock(mu);
        return fits(d, bytes);
    }

    void rebuild_evict_order() {
        const auto all = store.objects(Tier::ssd);
        evict_order.assign(dirs.size(), {});
        {
            const std::lock_guard lock(mu);
            for (const ObjectSummary& o : all) {
                const RecKey rk{o.object.kind, o.object.key};
                if (const auto it = files.find(rk); it != files.end()) {
                    evict_order[it->second.dir].push_back(rk);
                }
            }
        }
        evict_order_at = steady_now() + cfg.limit_refresh_s;
    }

    // Writes one object; returns the file's bytes, 0 when it was not written.
    std::uint64_t write_object(Job j) {
        const RecKey rk{j.kind, j.key};
        if (j.behind) {
            const auto o = store.object(j.kind, j.key);
            if (!o) {
                return 0;
            }
            if (o->rank <= Rank::old_segment) {  // superseded, old segment or unreferenced: never written
                if ((o->object.tiers & host_bit) == 0) {
                    store.mark(Tier::ssd, j.kind, j.key, false);
                }
                return 0;
            }
        }
        const std::uint64_t payload = j.payload->size();
        const std::uint64_t bytes = file_bytes(B, payload);
        refresh_limits(false);
        std::optional<std::size_t> dir;
        std::size_t next = 0;
        bool on_disk = false;
        {
            const std::lock_guard lock(mu);
            on_disk = files.contains(rk);
            if (!on_disk) {
                dir = pick_dir(bytes);
                if (!dir) {
                    const std::size_t n = dirs.size();
                    for (std::size_t k = 0; k < n; ++k) {
                        next = (rotation + k) % n;
                        if (dirs[next].usable) {
                            break;
                        }
                    }
                    rotation = next + 1;
                }
            }
        }
        if (on_disk) {
            store.mark(Tier::ssd, j.kind, j.key, true);
            return 0;
        }
        if (!dir) {
            if (!make_room(next, bytes)) {
                bool say = false;
                {
                    const std::lock_guard lock(mu);
                    ++counters.skipped_full;
                    say = may_warn("prompt_cache_ssd_full", next);
                }
                if (say) {
                    warn(
                        "prompt_cache_ssd_full",
                        "prompt cache directory " + dirs[next].base.string() + " is full: object not written");
                }
                store.mark(Tier::ssd, j.kind, j.key, false);
                return 0;
            }
            dir = next;
        }
        const std::size_t d = *dir;
        const fs::path final = object_path(d, j.kind, j.key, j.position, payload);
        if (cfg.fail_write) {
            if (const int err = cfg.fail_write(final)) {
                write_failed(err, d, final);
                store.mark(Tier::ssd, j.kind, j.key, false);
                return 0;
            }
        }
        ObjectHeader h{
            .kind = j.kind,
            .header_bytes = static_cast<std::uint32_t>(H),
            .ns = ns,
            .key = j.key,
            .position = j.position,
            .first = j.kind == ObjectKind::block ? j.position - B : j.position / B * B,
            .payload_bytes = payload,
            .ids = std::move(j.ids),
        };
        const auto body = std::span<const std::byte>(j.payload->padded()).first(round_up(payload));
        const Aligned header = aligned(H);
        encode_header(h, body, {header.get(), H});
        std::uint64_t n;
        {
            const std::lock_guard lock(mu);
            n = seq++;
        }
        const fs::path tmp = dirs[d].base / "tmp" / (final.filename().string() + "." + std::to_string(n) + ".tmp");
        std::int64_t fsyncs = 0;
        const int err = write_file(tmp, final, {std::span<const std::byte>(header.get(), H), body}, true, fsyncs);
        {
            const std::lock_guard lock(mu);
            counters.fsyncs += fsyncs;
        }
        if (err) {
            write_failed(err, d, final);
            store.mark(Tier::ssd, j.kind, j.key, false);
            return 0;
        }
        {
            const std::lock_guard lock(mu);
            files[rk] = File{.dir = d, .position = j.position, .payload = payload, .bytes = bytes};
            dirs[d].used += bytes;
            ++dirs[d].objects;
            ++counters.writes;
            counters.written_bytes += bytes;
            if (flushing > 0) {
                ++flush_objects;
                flush_bytes += bytes;
            }
        }
        if (store.mark(Tier::ssd, j.kind, j.key, true) == Status::not_found) {  // dropped meanwhile
            fs::path p;
            {
                const std::lock_guard lock(mu);
                const auto it = files.find(rk);
                if (it == files.end()) {
                    return bytes;
                }
                p = untrack(it);
            }
            ::unlink(p.c_str());
        }
        return bytes;
    }

    std::uint64_t write_entry(const Entry& e) {
        std::optional<std::size_t> dir;
        {
            const std::lock_guard lock(mu);
            if (const auto it = entry_files.find(e.id); it != entry_files.end() && dirs[it->second].usable) {
                dir = it->second;
            } else {
                for (std::size_t i = 0; i < dirs.size() && !dir; ++i) {
                    if (dirs[i].usable) {
                        dir = i;
                    }
                }
            }
        }
        if (!dir) {
            return 0;
        }
        const std::size_t d = *dir;
        const fs::path final = dirs[d].base / "entries" / entry_name(e.id);
        if (cfg.fail_write) {
            if (const int err = cfg.fail_write(final)) {
                write_failed(err, d, final);
                return 0;
            }
        }
        const std::vector<std::byte> bytes = encode_entry(e);
        std::uint64_t n;
        {
            const std::lock_guard lock(mu);
            n = seq++;
        }
        const fs::path tmp = dirs[d].base / "tmp" / (final.filename().string() + "." + std::to_string(n) + ".tmp");
        std::int64_t fsyncs = 0;
        const int err = write_file(tmp, final, {std::span<const std::byte>(bytes)}, false, fsyncs);
        {
            const std::lock_guard lock(mu);
            counters.fsyncs += fsyncs;
            if (!err) {
                entry_files[e.id] = d;
                ++counters.writes;
                counters.written_bytes += bytes.size();
            }
        }
        if (err) {
            write_failed(err, d, final);
            return 0;
        }
        return bytes.size();
    }

    // ---- fetch ----

    // Under mu: records object i's outcome for the fetch; returns its done call when that was its last.
    std::optional<Done> settle(std::uint64_t id, std::size_t i, int outcome, FetchFailure cause, const fs::path& file) {
        const auto it = fetches.find(id);
        if (it == fetches.end()) {
            return std::nullopt;
        }
        record(it->second.result, i, outcome, cause, file);
        return release(it);
    }

    static void record(FetchResult& r, std::size_t i, int outcome, FetchFailure cause, const fs::path& file) {
        if (outcome == 0) {
            r.loaded.push_back(i);
        } else if (outcome == 1) {
            r.skipped.push_back(i);
        } else {
            if (r.failed.empty()) {
                r.first_failed_file = file;
            }
            r.failed.emplace_back(i, cause);
        }
    }

    std::optional<Done> release(std::unordered_map<std::uint64_t, Fetch>::iterator it) {
        if (--it->second.left > 0) {
            return std::nullopt;
        }
        Done d{std::move(it->second.done), std::move(it->second.result)};
        fetches.erase(it);
        return d;
    }

    static void call(std::optional<Done>& d) {
        if (d && d->first) {
            d->first(d->second);
        }
    }

    // A failed, missing or corrupt object: its file is deleted and its ssd copy forgotten.
    void forget(const RecKey& rk, FetchFailure cause) {
        fs::path p;
        {
            const std::lock_guard lock(mu);
            if (cause == FetchFailure::missing) {
                ++counters.missing;
            } else if (cause == FetchFailure::corrupt) {
                ++counters.corrupt;
            }  // a read error is neither
            if (const auto it = files.find(rk); it != files.end()) {
                p = untrack(it);
            }
        }
        if (!p.empty()) {
            ::unlink(p.c_str());
        }
        store.mark(Tier::ssd, rk.kind, rk.key, false);
    }

    std::uint64_t fetch(Hold& hold, std::function<void(const FetchResult&)> done) {
        std::uint64_t id;
        {
            const std::lock_guard lock(mu);
            id = next_fetch++;
            fetches.emplace(id, Fetch{.hold = &hold, .done = std::move(done)});
        }
        const auto objs = hold.objects();
        for (std::size_t i = 0; i < objs.size(); ++i) {
            if (objs[i].host) {
                continue;  // listed nowhere
            }
            fetch_one(id, hold, i);
        }
        std::optional<Done> d;
        {
            const std::lock_guard lock(mu);
            d = release(fetches.find(id));
        }
        call(d);
        return id;
    }

    // Joins a read in flight, under mu; false when there is none.
    bool join(std::uint64_t id, std::size_t i, const RecKey& rk) {
        const auto it = reads.find(rk);
        if (it == reads.end() || it->second->completing || it->second->cancelled) {
            return false;
        }
        it->second->waiters.push_back({id, i});
        ++fetches.at(id).left;
        return true;
    }

    void fetch_one(std::uint64_t id, Hold& hold, std::size_t i) {
        while (!try_fetch_one(id, hold, i)) {
        }
    }

    // false: another fetch's read of the object began attaching while this one prepared its own; start over.
    bool try_fetch_one(std::uint64_t id, Hold& hold, std::size_t i) {
        const ObjectRef& o = hold.objects()[i];
        const RecKey rk{o.kind, o.key};
        {
            std::unique_lock lock(mu);
            // A read that is attaching now: wait, then take what it attached.
            read_cv.wait(lock, [&] {
                const auto it = reads.find(rk);
                return it == reads.end() || !it->second->completing;
            });
            if (join(id, i, rk)) {
                return true;
            }
        }
        // fetch()'s guard keeps the fetch open: an outcome decided here is only recorded.
        const auto outcome = [&](int what, FetchFailure cause = FetchFailure::failed, const fs::path& f = {}) {
            const std::lock_guard lock(mu);
            record(fetches.at(id).result, i, what, cause, f);
        };
        if (store.attach(hold, i) == Status::ok) {
            outcome(0);
            return true;
        }
        fs::path path;
        std::uint64_t expect = 0;
        {
            const std::lock_guard lock(mu);
            const auto it = files.find(rk);
            if (it != files.end()) {
                path = object_path(it->second.dir, rk.kind, rk.key, it->second.position, it->second.payload);
                expect = it->second.bytes;
            }
        }
        struct stat st{};
        if (path.empty() || ::stat(path.c_str(), &st) != 0) {
            forget(rk, FetchFailure::missing);
            outcome(2, FetchFailure::missing, path);
            return true;
        }
        if (static_cast<std::uint64_t>(st.st_size) != expect || o.bytes != files_payload(rk)) {
            forget(rk, FetchFailure::corrupt);
            outcome(2, FetchFailure::corrupt, path);
            return true;
        }
        std::optional<Buffer> buf = store.allocate(o.bytes);
        if (!buf) {
            outcome(1);
            return true;
        }
        auto r = std::make_shared<Read>();
        r->rk = rk;
        r->file = path;
        r->position = o.position;
        r->first = o.kind == ObjectKind::block ? o.position - B : o.position / B * B;
        r->payload = o.bytes;
        r->buf = std::move(buf);
        r->header = aligned(H);
        r->waiters.push_back({id, i});
        const std::uint64_t body = round_up(o.bytes);
        r->left = body > 0 ? 2 : 1;
        {
            const std::lock_guard lock(mu);
            if (join(id, i, rk)) {
                return true;  // raced with another fetch: its read serves both
            }
            if (const auto it = reads.find(rk); it != reads.end() && it->second->completing) {
                return false;  // never replaced: cancel finds its waiters only in `reads`
            }
            reads[rk] = r;  // absent, or a cancelled read, which ends unjoined
            ++live_reads;
            ++fetches.at(id).left;
        }
        std::vector<std::uint64_t> tickets;
        int unissued = r->left;
        try {
            tickets.push_back(reader.read(path, 0, {r->header.get(), H}, [this, r](bool ok) { part_done(r, ok); }));
            --unissued;
            if (body > 0) {
                tickets.push_back(
                    reader.read(path, H, r->buf->padded().first(body), [this, r](bool ok) { part_done(r, ok); }));
                --unissued;
            }
        } catch (...) {
            // A part the reader did not take ends as a failed read, so the read and its waiters still end.
        }
        {
            const std::lock_guard lock(mu);
            r->tickets = std::move(tickets);
        }
        for (; unissued > 0; --unissued) {
            part_done(r, false);
        }
        return true;
    }

    std::uint64_t files_payload(const RecKey& rk) const {
        const std::lock_guard lock(mu);
        const auto it = files.find(rk);
        return it == files.end() ? 0 : it->second.payload;
    }

    void part_done(const std::shared_ptr<Read>& r, bool ok) {
        std::vector<std::pair<Hold*, std::size_t>> holds;
        {
            const std::lock_guard lock(mu);
            r->ok = r->ok && ok;
            if (--r->left > 0) {
                return;
            }
            r->completing = true;
            for (const Waiter& w : r->waiters) {
                holds.emplace_back(fetches.at(w.fetch).hold, w.index);
            }
        }
        // 0 loaded, 1 skipped, 2 failed with cause, per waiter.
        std::vector<int> outcome(holds.size(), 1);
        FetchFailure cause = FetchFailure::failed;
        if (!holds.empty()) {
            if (!r->ok) {
                std::fill(outcome.begin(), outcome.end(), 2);
            } else if (!valid(*r, *holds.front().first, holds.front().second)) {
                cause = FetchFailure::corrupt;
                std::fill(outcome.begin(), outcome.end(), 2);
            } else {
                for (std::size_t k = 0; k < holds.size(); ++k) {
                    const Status s = k == 0 ? store.attach(*holds[k].first, holds[k].second, std::move(*r->buf))
                                            : store.attach(*holds[k].first, holds[k].second);
                    outcome[k] = s == Status::ok || s == Status::exists ? 0 : 1;
                }
            }
            if (outcome.front() == 2) {
                forget(r->rk, cause);
            }
        }
        r->buf.reset();
        std::vector<std::pair<std::uint64_t, Done>> dones;
        {
            const std::lock_guard lock(mu);
            if (const auto it = reads.find(r->rk); it != reads.end() && it->second == r) {
                reads.erase(it);
            }
            for (std::size_t k = 0; k < r->waiters.size(); ++k) {
                const std::uint64_t id = r->waiters[k].fetch;
                if (auto d = settle(id, r->waiters[k].index, outcome[k], cause, r->file)) {
                    delivering.emplace(id, std::this_thread::get_id());
                    dones.emplace_back(id, std::move(*d));
                }
            }
            r->waiters.clear();
            r->completing = false;
            read_cv.notify_all();
        }
        for (auto& [id, d] : dones) {
            std::optional<Done> o = std::move(d);
            call(o);
            const std::lock_guard lock(mu);
            delivering.erase(id);
            read_cv.notify_all();
        }
        const std::lock_guard lock(mu);
        --live_reads;
        read_cv.notify_all();  // under mu: the destructor may return once it sees live_reads 0
    }

    bool valid(const Read& r, const Hold& hold, std::size_t i) const {
        const auto h = decode_header({r.header.get(), H});
        if (!h || h->header_bytes != H || h->ns != ns || h->kind != r.rk.kind || h->key != r.rk.key ||
            h->position != r.position || h->first != r.first || h->payload_bytes != r.payload) {
            return false;
        }
        const auto want = hold.tokens(i);
        if (!std::equal(h->ids.begin(), h->ids.end(), want.begin(), want.end())) {
            return false;
        }
        const auto body = std::span<const std::byte>(r.buf->padded()).first(round_up(r.payload));
        return object_checksum({r.header.get(), H}, body) == h->checksum;
    }

    void cancel(std::uint64_t id) {
        std::vector<std::uint64_t> tickets;
        std::optional<Done> d;
        {
            std::unique_lock lock(mu);
            // A read attaching into its Hold, or its done being called on another thread (on this one: a done
            // that cancels a fetch the same read serves, which then gets its done after this returns).
            read_cv.wait(lock, [&] {
                if (const auto d = delivering.find(id);
                    d != delivering.end() && d->second != std::this_thread::get_id()) {
                    return false;
                }
                return std::none_of(reads.begin(), reads.end(), [&](const auto& kv) {
                    return kv.second->completing &&
                           std::any_of(kv.second->waiters.begin(), kv.second->waiters.end(), [&](const Waiter& w) {
                               return w.fetch == id;
                           });
                });
            });
            const auto it = fetches.find(id);
            if (it == fetches.end()) {
                return;
            }
            for (auto& [rk, r] : reads) {
                const auto n = r->waiters.size();
                for (std::size_t k = 0; k < r->waiters.size();) {
                    if (r->waiters[k].fetch == id) {
                        it->second.result.skipped.push_back(r->waiters[k].index);
                        --it->second.left;
                        r->waiters.erase(r->waiters.begin() + static_cast<std::ptrdiff_t>(k));
                    } else {
                        ++k;
                    }
                }
                if (n > 0 && r->waiters.empty()) {
                    r->cancelled = true;
                    tickets.insert(tickets.end(), r->tickets.begin(), r->tickets.end());
                }
            }
            ++it->second.left;
            d = release(it);
        }
        for (const std::uint64_t t : tickets) {
            reader.cancel(t);
        }
        call(d);
    }

    // ---- public ----

    FlushResult flush() {
        const double t0 = steady_now();
        std::unique_lock lock(mu);
        if (flushing++ == 0) {
            flush_objects = 0;
            flush_bytes = 0;
        }
        cv.notify_all();
        idle_cv.wait(lock, [&] { return stop || idle_locked(); });
        FlushResult out{.objects = flush_objects, .bytes = flush_bytes, .ms = (steady_now() - t0) * 1e3};
        --flushing;
        return out;
    }

    void wait_idle() {
        std::unique_lock lock(mu);
        cv.notify_all();
        while (!stop && !idle_locked()) {
            idle_cv.wait_for(lock, std::chrono::duration<double>(cfg.tick_s));
        }
    }

    SsdStats stats() const {
        const std::lock_guard lock(mu);
        SsdStats s = counters;
        for (const Dir& d : dirs) {
            s.dirs.push_back(
                {.path = d.root,
                 .limit = d.usable ? d.limit : 0,
                 .used = d.used,
                 .foreign = d.foreign,
                 .objects = d.objects});
        }
        s.pending = static_cast<std::int64_t>(pending.size());
        for (const auto& [rk, p] : pending) {
            s.queued_bytes += p.job.payload->size();
        }
        for (const Job& j : now_q) {
            s.queued_bytes += j.payload->size();
        }
        return s;
    }

    void shutdown() {
        store.set_hooks(nullptr);
        {
            const std::lock_guard lock(mu);
            stop = true;
        }
        cv.notify_all();
        idle_cv.notify_all();
        if (writer.joinable()) {
            writer.join();
        }
        std::vector<std::uint64_t> ids;
        {
            const std::lock_guard lock(mu);
            for (const auto& [id, f] : fetches) {
                ids.push_back(id);
            }
        }
        for (const std::uint64_t id : ids) {
            cancel(id);
        }
        std::unique_lock lock(mu);
        read_cv.wait(lock, [&] { return live_reads == 0; });
    }
};

SsdTier::SsdTier(Store& store, SsdConfig cfg, ObjectReader& reader) :
    impl_(std::make_unique<Impl>(store, std::move(cfg), reader)) {
    impl_->prepare();
    store.set_hooks(impl_.get());
    impl_->writer = std::thread([impl = impl_.get()] { impl->run(); });
    detail::name_and_pin(impl_->writer, "pc_ssd_writer", impl_->cfg.writer_cpus);
}

SsdTier::~SsdTier() { impl_->shutdown(); }

std::uint64_t SsdTier::fetch(Hold& hold, std::function<void(const FetchResult&)> done) {
    return impl_->fetch(hold, std::move(done));
}
void SsdTier::cancel(std::uint64_t fetch) { impl_->cancel(fetch); }
FlushResult SsdTier::flush() { return impl_->flush(); }
void SsdTier::wait_idle() { impl_->wait_idle(); }
SsdStats SsdTier::stats() const { return impl_->stats(); }

}  // namespace ttiom::prompt_cache
