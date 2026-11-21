// SPDX-License-Identifier: Apache-2.0

#include "reader/calibration.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "reader/disks.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::reader::calibration {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::uint64_t kPage = 4096;

double nearest_rank(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        return 0;
    }
    const auto rank = static_cast<std::size_t>(std::ceil(q * static_cast<double>(sorted.size())));
    return sorted[std::clamp<std::size_t>(rank, 1, sorted.size()) - 1];
}

// One point: `depth` threads released together, each reading into its own buffer until the window ends.
Point measure(const io::DirectReader& file, std::uint64_t bytes, int depth, double seconds) {
    const std::uint64_t pages = (file.size() - bytes) / kPage + 1;  // offsets 0 … (size − bytes), whole pages
    std::vector<std::vector<double>> latencies(static_cast<std::size_t>(depth));
    std::mutex mu;
    std::condition_variable cv;
    int ready = 0;
    std::optional<Clock::time_point> t0;
    const auto window = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    std::atomic<bool> failed{false};
    std::string error;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(depth));
    for (int k = 0; k < depth; ++k) {
        threads.emplace_back([&, k] {
            io::AlignedBuffer buf(bytes);
            std::mt19937_64 rng(std::random_device{}() ^ (static_cast<std::uint64_t>(k) << 32U));
            std::uniform_int_distribution<std::uint64_t> page(0, pages - 1);
            Clock::time_point start;
            {
                std::unique_lock lk(mu);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] { return t0.has_value(); });
                start = *t0;
            }
            const Clock::time_point end = start + window;
            auto& mine = latencies[static_cast<std::size_t>(k)];
            try {
                for (Clock::time_point s = Clock::now(); s < end; s = Clock::now()) {
                    file.read(page(rng) * kPage, buf.span());
                    const Clock::time_point e = Clock::now();
                    if (e <= end) {
                        mine.push_back(std::chrono::duration<double, std::milli>(e - s).count());
                    }
                }
            } catch (const std::exception& ex) {
                const std::lock_guard lk(mu);
                if (!failed.exchange(true)) {
                    error = ex.what();
                }
            }
        });
    }
    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return ready == depth; });
        t0 = Clock::now();
        cv.notify_all();
    }
    for (auto& t : threads) {
        t.join();
    }
    if (failed) {
        throw std::runtime_error(file.path().string() + ": " + error);
    }
    std::vector<double> all;
    for (const auto& l : latencies) {
        all.insert(all.end(), l.begin(), l.end());
    }
    std::sort(all.begin(), all.end());
    return {
        .bytes = bytes,
        .depth = depth,
        .rate_bps = static_cast<double>(all.size()) * static_cast<double>(bytes) / seconds,
        .p50_ms = nearest_rank(all, 0.50),
        .p99_ms = nearest_rank(all, 0.99)};
}

std::string trimmed_file(const fs::path& p) {
    std::ifstream in(p);
    if (!in) {
        return {};
    }
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

fs::path file_of(const fs::path& dir) { return dir / kFileName; }

Entry from_json(const json& j) {
    Entry e{
        .model = j.at("model").get<std::string>(),
        .serial = j.at("serial").get<std::string>(),
        .disk = j.at("disk").get<std::string>(),
        .depth = j.at("depth").get<int>(),
        .rate_bps = j.at("rate_bps").get<double>(),
        .latency = {},
        .points = {},
        .seconds = j.at("seconds").get<double>(),
        .time = j.at("time").get<std::string>(),
        .ttiom = j.at("ttiom").get<std::string>()};
    if (e.depth < 1) {
        throw std::invalid_argument("depth " + std::to_string(e.depth) + " < 1");
    }
    for (const auto& l : j.at("latency_ms")) {
        e.latency.push_back({l.at("bytes").get<std::uint64_t>(), l.at("p50").get<double>()});
    }
    for (const auto& p : j.at("points")) {
        e.points.push_back(
            {.bytes = p.at("bytes").get<std::uint64_t>(),
             .depth = p.at("depth").get<int>(),
             .rate_bps = p.at("rate_bps").get<double>(),
             .p50_ms = p.at("p50_ms").get<double>(),
             .p99_ms = p.at("p99_ms").get<double>()});
    }
    std::sort(e.latency.begin(), e.latency.end(), [](const Latency& a, const Latency& b) { return a.bytes < b.bytes; });
    return e;
}

[[noreturn]] void fail(const fs::path& p, const std::string& what) {
    throw std::runtime_error(p.string() + ": " + what);
}

void write_all(int fd, const std::string& text, const fs::path& p) {
    std::size_t at = 0;
    while (at < text.size()) {
        const ssize_t n = ::write(fd, text.data() + at, text.size() - at);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            fail(p, std::string("cannot write: ") + std::strerror(errno));
        }
        at += static_cast<std::size_t>(n);
    }
}

std::string utc_now() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    gmtime_r(&t, &tm);
    std::array<char, 32> buf{};
    (void)std::strftime(buf.data(), buf.size(), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf.data();
}

}  // namespace

nlohmann::json to_json(const Entry& e) {
    json latency = json::array();
    for (const auto& l : e.latency) {
        latency.push_back({{"bytes", l.bytes}, {"p50", l.p50_ms}});
    }
    json points = json::array();
    for (const auto& p : e.points) {
        points.push_back(
            {{"bytes", p.bytes},
             {"depth", p.depth},
             {"rate_bps", p.rate_bps},
             {"p50_ms", p.p50_ms},
             {"p99_ms", p.p99_ms}});
    }
    return {
        {"model", e.model},
        {"serial", e.serial},
        {"disk", e.disk},
        {"depth", e.depth},
        {"rate_bps", e.rate_bps},
        {"latency_ms", std::move(latency)},
        {"points", std::move(points)},
        {"seconds", e.seconds},
        {"time", e.time},
        {"ttiom", e.ttiom}};
}

std::vector<Point> sweep(
    const io::DirectReader& file,
    std::span<const std::uint64_t> sizes,
    std::span<const int> depths,
    double seconds,
    const std::function<void(const Point&)>& on_point) {
    std::vector<Point> out;
    for (const std::uint64_t bytes : sizes) {
        if (bytes > file.size() || bytes == 0 || bytes % kPage != 0) {
            continue;
        }
        for (const int depth : depths) {
            out.push_back(measure(file, bytes, depth, seconds));
            if (on_point) {
                on_point(out.back());
            }
        }
    }
    return out;
}

Choice choose(std::span<const Point> points, std::uint64_t key_bytes) {
    Choice c;
    if (points.empty()) {
        return c;
    }
    const bool has_key =
        std::any_of(points.begin(), points.end(), [&](const Point& p) { return p.bytes == key_bytes; });
    if (!has_key) {
        key_bytes = std::max_element(points.begin(), points.end(), [](const Point& a, const Point& b) {
                        return a.bytes < b.bytes;
                    })->bytes;
    }
    double peak = 0;
    for (const auto& p : points) {
        if (p.bytes == key_bytes) {
            peak = std::max(peak, p.rate_bps);
        }
    }
    for (const auto& p : points) {
        if (p.bytes == key_bytes && p.rate_bps >= 0.9 * peak && (c.depth == 0 || p.depth < c.depth)) {
            c.depth = p.depth;
            c.rate_bps = p.rate_bps;
        }
    }
    std::map<std::uint64_t, Point> shallowest;
    for (const auto& p : points) {
        const auto it = shallowest.find(p.bytes);
        if (it == shallowest.end() || p.depth < it->second.depth) {
            shallowest[p.bytes] = p;
        }
    }
    for (const auto& [bytes, p] : shallowest) {
        c.latency.push_back({bytes, p.p50_ms});
    }
    return c;
}

double interpolate(std::span<const Latency> table, std::uint64_t bytes) {
    if (table.empty()) {
        return 0;
    }
    if (table.size() == 1) {
        return table[0].p50_ms;
    }
    std::size_t hi = 1;
    while (hi + 1 < table.size() && table[hi].bytes < bytes) {
        ++hi;
    }
    const Latency& a = table[hi - 1];
    const Latency& b = table[hi];
    if (bytes == b.bytes) {
        return b.p50_ms;
    }
    const double x = static_cast<double>(bytes);
    const double xa = static_cast<double>(a.bytes);
    const double xb = static_cast<double>(b.bytes);
    return a.p50_ms + (b.p50_ms - a.p50_ms) * (x - xa) / (xb - xa);
}

std::optional<Key> drive_key(const fs::path& disk_sysfs_dir) {
    if (disk_sysfs_dir.empty()) {
        return std::nullopt;
    }
    Key k{trimmed_file(disk_sysfs_dir / "device/model"), trimmed_file(disk_sysfs_dir / "device/serial")};
    if (k.model.empty() && k.serial.empty()) {
        return std::nullopt;
    }
    return k;
}

const Entry* find(std::span<const Entry> entries, const Key& k) {
    for (const auto& e : entries) {
        if (e.model == k.model && e.serial == k.serial) {
            // cppcheck-suppress returnDanglingLifetime // entries is a view of the caller's vector, which outlives it
            return &e;
        }
    }
    return nullptr;
}

std::vector<Entry> read_file(const fs::path& dir) {
    const fs::path p = file_of(dir);
    std::error_code ec;
    if (!fs::exists(p, ec)) {
        return {};
    }
    std::ifstream in(p);
    if (!in) {
        fail(p, "cannot open");
    }
    const json j = json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        fail(p, "not a JSON object");
    }
    try {
        const int version = j.at("version").get<int>();
        if (version != 1) {
            fail(p, "version " + std::to_string(version) + ", this ttiom reads version 1");
        }
        std::vector<Entry> out;
        for (const auto& d : j.at("drives")) {
            out.push_back(from_json(d));
        }
        return out;
    } catch (const json::exception& e) {
        fail(p, e.what());
    } catch (const std::invalid_argument& e) {
        fail(p, e.what());
    }
}

void write_entry(const fs::path& dir, const Entry& entry) {
    std::vector<Entry> entries = read_file(dir);
    bool replaced = false;
    for (auto& e : entries) {
        if (e.model == entry.model && e.serial == entry.serial) {
            e = entry;
            replaced = true;
        }
    }
    if (!replaced) {
        entries.push_back(entry);
    }
    json drives = json::array();
    for (const auto& e : entries) {
        drives.push_back(to_json(e));
    }
    json doc = {{"version", 1}};
    doc["drives"] = std::move(drives);
    const std::string text = doc.dump(2) + "\n";

    const fs::path p = file_of(dir);
    fs::path tmp = p;
    tmp += ".tmp";
    const int fd = ::open(tmp.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        fail(p, "cannot create " + tmp.string() + ": " + std::strerror(errno));
    }
    try {
        write_all(fd, text, p);
        if (::fsync(fd) != 0) {
            fail(p, std::string("cannot sync: ") + std::strerror(errno));
        }
    } catch (...) {
        ::close(fd);
        ::unlink(tmp.c_str());
        throw;
    }
    ::close(fd);
    if (::rename(tmp.c_str(), p.c_str()) != 0) {
        const int err = errno;
        ::unlink(tmp.c_str());
        fail(p, std::string("cannot rename the .tmp: ") + std::strerror(err));
    }
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

ReaderFiles model_files(const ModelDir& dir) {
    ReaderFiles f;
    f.coded = {dir.coded_pack().reader(0).path()};
    if (dir.has_host_pack()) {
        f.host = {dir.host_pack().reader(0).path()};
    }
    f.engram = dir.engram().path();
    return f;
}

std::vector<DriveRun> run(
    const ReaderFiles& files,
    double seconds,
    const std::string& version,
    const std::function<void(const std::string& disk, const Point&)>& on_point) {
    struct Group {
        detail::WholeDisk disk;
        std::vector<fs::path> copies, dirs;
    };
    std::vector<Group> groups;
    for (const auto* paths : {&files.coded, &files.host}) {
        for (const auto& path : *paths) {
            detail::WholeDisk d = detail::whole_disk(detail::device_of(path), files.sysfs);
            auto g = std::find_if(groups.begin(), groups.end(), [&](const Group& x) { return x.disk.name == d.name; });
            if (g == groups.end()) {
                groups.push_back({std::move(d), {}, {}});
                g = groups.end() - 1;
            }
            g->copies.push_back(path);
            const fs::path dir = path.parent_path();
            if (std::find(g->dirs.begin(), g->dirs.end(), dir) == g->dirs.end()) {
                g->dirs.push_back(dir);
            }
        }
    }
    for (const auto& g : groups) {
        for (const auto& dir : g.dirs) {
            (void)read_file(dir);  // a malformed file fails before any sweep
        }
    }
    std::vector<DriveRun> out;
    for (const auto& g : groups) {
        DriveRun r{.disk = g.disk.name, .entry = std::nullopt, .files = {}};
        const std::optional<Key> key = drive_key(g.disk.sysfs_dir);
        if (!key) {
            out.push_back(std::move(r));
            continue;
        }
        fs::path largest = g.copies[0];
        std::uint64_t largest_size = 0;
        for (const auto& c : g.copies) {
            const std::uint64_t n = fs::file_size(c);
            if (n > largest_size) {
                largest = c;
                largest_size = n;
            }
        }
        const io::DirectReader reader(largest);
        const std::vector<Point> points = sweep(reader, kSizes, kDepths, seconds, [&](const Point& p) {
            if (p.rate_bps == 0) {  // rate 0 and p50 0 would read as a valid but useless calibration
                throw std::runtime_error(
                    g.disk.name + ": no read of " + std::to_string(p.bytes) + " B at depth " + std::to_string(p.depth) +
                    " ended within " + std::to_string(seconds) + " s; give a longer --calibrate-seconds");
            }
            if (on_point) {
                on_point(g.disk.name, p);
            }
        });
        if (points.empty()) {
            fail(largest, "smaller than every calibration read size");
        }
        const Choice c = choose(points);
        Entry e{
            .model = key->model,
            .serial = key->serial,
            .disk = g.disk.name,
            .depth = c.depth,
            .rate_bps = c.rate_bps,
            .latency = c.latency,
            .points = points,
            .seconds = seconds,
            .time = utc_now(),
            .ttiom = version};
        for (const auto& dir : g.dirs) {
            write_entry(dir, e);
            r.files.push_back(file_of(dir));
        }
        r.entry = std::move(e);
        out.push_back(std::move(r));
    }
    return out;
}

}  // namespace ttiom::reader::calibration
