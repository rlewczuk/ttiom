// SPDX-License-Identifier: Apache-2.0

#include "ttiom/placement/trace.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ttiom::placement {

namespace {

constexpr std::size_t kHeaderBytes = 128;
constexpr std::size_t kFlushBytes = std::size_t{1} << 20;
constexpr std::size_t kFixed = 40;  // the fixed part of a step or tick record
constexpr std::uint16_t kStep = 1;
constexpr std::uint16_t kTick = 2;
constexpr std::uint16_t kHostTick = 3;
constexpr std::size_t kHostFixed = 48;  // the fixed part of a Host tick record
constexpr std::uint16_t kMajor = 2, kMinor = 1;
constexpr std::uint8_t kOnDevice = 1, kTimings = 2, kRows = 4, kTiers = 8;  // step record flags

std::size_t round8(std::size_t n) { return (n + 7) / 8 * 8; }

template <typename T>
void put(std::vector<std::uint8_t>& b, T v) {
    std::uint8_t raw[sizeof(T)];
    std::memcpy(raw, &v, sizeof(T));
    b.insert(b.end(), raw, raw + sizeof(T));
}

void put_text(std::vector<std::uint8_t>& b, const std::string& s, std::size_t width) {
    const std::size_t n = std::min(s.size(), width - 1);
    b.insert(b.end(), s.begin(), s.begin() + static_cast<std::ptrdiff_t>(n));
    b.insert(b.end(), width - n, 0);
}

void zeros(std::vector<std::uint8_t>& b, std::size_t n) { b.insert(b.end(), n, 0); }

void pad8(std::vector<std::uint8_t>& b) { zeros(b, (8 - b.size() % 8) % 8); }

template <typename T>
T get(const std::uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

std::string text(const std::uint8_t* p, std::size_t width) {
    std::string s(reinterpret_cast<const char*>(p), width);
    return s.substr(0, s.find('\0'));
}

void warn(const std::string& what, const std::filesystem::path& path, const std::string& reason) {
    std::cerr << "ttiom placement: warning: " << what << ": " << path.string() << ": " << reason << '\n';
}

}  // namespace

TraceClock TraceClock::real() {
    return TraceClock{
        [] {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::system_clock::now().time_since_epoch())
                                                  .count());
        },
        [] {
            return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now().time_since_epoch())
                                                  .count());
        }};
}

std::unique_ptr<TraceRecorder> open_trace(const Config& config, TraceDims dims, TraceClock clock) {
    if (config.trace.empty()) {
        return nullptr;
    }
    const int fd = ::open(config.trace.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        warn("cannot open the routing trace", config.trace, std::strerror(errno));
        return nullptr;
    }
    std::unique_ptr<TraceRecorder> rec(new TraceRecorder(fd, config.trace, dims, std::move(clock)));
    rec->start_ns_ = rec->clock_.steady_ns();
    std::vector<std::uint8_t> h;
    const std::string magic = "TTIOM-RT";
    h.insert(h.end(), magic.begin(), magic.end());
    put<std::uint16_t>(h, kMajor);
    put<std::uint16_t>(h, kMinor);
    put<std::uint32_t>(h, kHeaderBytes);
    put<std::uint64_t>(h, rec->clock_.unix_ns());
    put<std::uint16_t>(h, dims.layers);
    put<std::uint16_t>(h, dims.experts);
    put<std::uint32_t>(h, 0);
    put_text(h, "DeepSeek-V4.1-Flash-1017", 32);
    put_text(h, "ttiom " TTIOM_PROJECT_VERSION " placement.policy=" + config.policy, 64);
    rec->append(h);
    return rec;
}

TraceRecorder::TraceRecorder(int fd, std::filesystem::path path, TraceDims dims, TraceClock clock) :
    fd_(fd), path_(std::move(path)), dims_(dims), clock_(std::move(clock)) {
    buffer_.reserve(kFlushBytes + std::size_t{64} * 1024);
}

TraceRecorder::~TraceRecorder() {
    flush();
    ::close(fd_);
}

void TraceRecorder::append(const std::vector<std::uint8_t>& record) {
    buffer_.insert(buffer_.end(), record.begin(), record.end());
    if (buffer_.size() >= kFlushBytes) {
        flush();
    }
}

void TraceRecorder::flush() {
    std::size_t done = 0;
    while (!failed_ && done < buffer_.size()) {
        const ssize_t n = ::write(fd_, buffer_.data() + done, buffer_.size() - done);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            warn(
                "routing trace write failed, the rest is dropped", path_, n < 0 ? std::strerror(errno) : "no progress");
            failed_ = true;
        } else {
            done += static_cast<std::size_t>(n);
        }
    }
    buffer_.clear();
}

void TraceRecorder::step(const LayerStep& s, const LayerTiming& t) {
    const std::size_t n = std::size_t{s.tokens} * dims_.picks;
    if (s.experts.size() != n || s.weights.size() != n || (!s.on_device.empty() && s.on_device.size() != n) ||
        (!s.tiers.empty() && s.tiers.size() != n)) {
        throw std::invalid_argument(
            "routing trace: a step of " + std::to_string(s.tokens) + " tokens needs " + std::to_string(n) +
            " picks, weights, on_device flags and tiers");
    }
    const bool rows = !s.sessions.empty() || !s.positions.empty() || !s.phases.empty();
    if (rows && (s.sessions.size() != s.tokens || s.positions.size() != s.tokens || s.phases.size() != s.tokens)) {
        throw std::invalid_argument(
            "routing trace: a step of " + std::to_string(s.tokens) + " tokens needs as many sessions, positions and " +
            "phases, or none");
    }
    const std::size_t arrays = round8(kFixed + 6 * n + s.on_device.size());
    const std::size_t rows_end = rows ? round8(arrays + 13 * std::size_t{s.tokens}) : arrays;
    const std::size_t size = s.tiers.empty() ? rows_end : round8(rows_end + n);
    std::vector<std::uint8_t> r;
    r.reserve(size);
    put<std::uint32_t>(r, static_cast<std::uint32_t>(size));
    put<std::uint16_t>(r, kStep);
    put<std::uint8_t>(r, static_cast<std::uint8_t>(s.phase));
    put<std::uint8_t>(
        r, kTimings | (s.on_device.empty() ? 0 : kOnDevice) | (rows ? kRows : 0) | (s.tiers.empty() ? 0 : kTiers));
    put<std::uint64_t>(r, s.pos);
    put<std::uint32_t>(r, s.session);
    put<std::uint32_t>(r, s.tokens);
    put<std::uint16_t>(r, s.layer);
    put<std::uint16_t>(r, dims_.picks);
    put<float>(r, t.cpu_ms);
    put<float>(r, t.device_ms);
    put<float>(r, t.layer_ms);
    for (const float w : s.weights) {
        put<float>(r, w);
    }
    for (const Expert e : s.experts) {
        put<std::int16_t>(r, e);
    }
    r.insert(r.end(), s.on_device.begin(), s.on_device.end());
    pad8(r);
    if (rows) {
        for (const std::uint64_t p : s.positions) {
            put<std::uint64_t>(r, p);
        }
        for (const std::uint32_t x : s.sessions) {
            put<std::uint32_t>(r, x);
        }
        for (const Phase ph : s.phases) {
            put<std::uint8_t>(r, static_cast<std::uint8_t>(ph));
        }
        pad8(r);
    }
    for (const Tier t : s.tiers) {
        put<std::uint8_t>(r, static_cast<std::uint8_t>(t));
    }
    pad8(r);
    append(r);
}

void TraceRecorder::tick(const Tick& t, const Decisions& d, std::uint32_t session) {
    std::vector<std::uint8_t> r;
    put<std::uint32_t>(r, 0);  // size, set below
    put<std::uint16_t>(r, kTick);
    put<std::uint8_t>(r, static_cast<std::uint8_t>(t.phase));
    put<std::uint8_t>(r, 0);
    put<std::uint64_t>(r, clock_.steady_ns() - start_ns_);
    put<std::uint32_t>(r, session);
    put<std::uint32_t>(r, t.tokens);
    for (const std::size_t n :
         {t.results.size(), d.promote.size(), d.evict.size(), d.prefetch.size(), d.cancel.size(), t.hints.size()}) {
        if (n > 0xffff) {
            throw std::invalid_argument("routing trace: more than 65,535 entries in one tick");
        }
        put<std::uint16_t>(r, static_cast<std::uint16_t>(n));
    }
    put<std::uint32_t>(r, 0);
    for (const Result& x : t.results) {
        put<std::uint64_t>(r, x.bytes);
        put<std::uint32_t>(r, x.id);
        put<float>(r, x.queue_ms);
        put<float>(r, x.read_ms);
        put<float>(r, x.upload_ms);
        put<std::uint8_t>(r, static_cast<std::uint8_t>(x.status));
        zeros(r, 7);
    }
    for (const Hint& h : t.hints) {
        put<std::uint64_t>(r, h.use_pos);
        put<float>(r, h.confidence);
        put<std::uint16_t>(r, h.layer);
        put<std::int16_t>(r, h.expert);
        put<std::uint8_t>(r, h.origin);
        zeros(r, 7);
    }
    for (const Promotion& p : d.promote) {
        put<std::uint32_t>(r, p.id);
        put<std::uint16_t>(r, p.layer);
        put<std::int16_t>(r, p.expert);
        put<std::int16_t>(r, p.replaces);
        put<std::uint8_t>(r, p.card);
        zeros(r, 1);
    }
    for (const Eviction& e : d.evict) {
        put<std::uint16_t>(r, e.layer);
        put<std::int16_t>(r, e.expert);
    }
    for (const Prefetch& p : d.prefetch) {
        put<std::uint16_t>(r, p.layer);
        put<std::int16_t>(r, p.expert);
    }
    for (const std::uint32_t id : d.cancel) {
        put<std::uint32_t>(r, id);
    }
    pad8(r);
    const auto size = static_cast<std::uint32_t>(r.size());
    std::memcpy(r.data(), &size, 4);
    append(r);
    host_tick(t, d);
}

void TraceRecorder::host_tick(const Tick& t, const Decisions& d) {
    std::vector<std::uint8_t> r;
    const auto count = [](std::size_t n) {
        if (n > 0xffff) {
            throw std::invalid_argument("routing trace: more than 65,535 entries in one tick");
        }
        return static_cast<std::uint16_t>(n);
    };
    put<std::uint32_t>(r, 0);  // size, set below
    put<std::uint16_t>(r, kHostTick);
    put<std::uint16_t>(r, count(t.io.drive_rate_bps.size()));
    for (const std::uint64_t q : t.io.queued) {
        put<std::uint64_t>(r, q);
    }
    for (const std::size_t n :
         {t.transients.size(),
          d.admit.size(),
          d.host_evict.size(),
          d.release.size(),
          d.prefetch.size(),
          d.tail_set.size(),
          d.tail_clear.size()}) {
        put<std::uint16_t>(r, count(n));
    }
    put<std::uint16_t>(r, 0);
    for (const double rate : t.io.drive_rate_bps) {
        put<double>(r, rate);
    }
    for (const Prefetch& p : d.prefetch) {
        put<std::uint32_t>(r, p.id);
    }
    const auto refs = [&r](std::span<const ExpertRef> list) {
        for (const ExpertRef& x : list) {
            put<std::uint16_t>(r, x.layer);
            put<std::int16_t>(r, x.expert);
        }
    };
    refs(t.transients);
    refs(d.admit);
    refs(d.host_evict);
    refs(d.release);
    refs(d.tail_set);
    refs(d.tail_clear);
    pad8(r);
    const auto size = static_cast<std::uint32_t>(r.size());
    std::memcpy(r.data(), &size, 4);
    append(r);
}

LayerStep StepRecord::view() const {
    return {session, phase, pos, tokens, layer, experts, weights, on_device, sessions, positions, phases, tiers};
}

Tick TickRecord::view() const {
    return {
        .phase = phase,
        .tokens = tokens,
        .results = results,
        .hints = hints,
        .transients = transients,
        .io = {.queued = queued, .drive_rate_bps = drive_rate_bps}};
}

bool TraceReader::merge_host(TickRecord& t) {
    std::uint8_t frame[8];
    if (offset_ == size_) {
        return true;
    }
    if (size_ - offset_ < 8 || !in_.read(reinterpret_cast<char*>(frame), 8)) {
        return false;
    }
    const std::uint32_t size = get<std::uint32_t>(frame);
    if (get<std::uint16_t>(frame + 4) != kHostTick) {
        in_.seekg(static_cast<std::streamoff>(offset_));  // not ours: the next call reads it
        return true;
    }
    if (size < kHostFixed || size % 8 != 0 || size > size_ - offset_) {
        return false;
    }
    std::vector<std::uint8_t> r(size);
    std::memcpy(r.data(), frame, 8);
    if (!in_.read(reinterpret_cast<char*>(r.data() + 8), size - 8)) {
        return false;
    }
    offset_ += size;
    const std::uint8_t* p = r.data();
    const std::size_t n_drives = get<std::uint16_t>(p + 6);
    std::array<std::size_t, 7> n{};  // transients, admit, host_evict, release, prefetch, tail_set, tail_clear
    for (std::size_t i = 0; i < n.size(); ++i) {
        n[i] = get<std::uint16_t>(p + 32 + 2 * i);
    }
    const std::size_t refs = n[0] + n[1] + n[2] + n[3] + n[5] + n[6];
    if (size < kHostFixed + 8 * n_drives + 4 * (n[4] + refs) || n[4] != t.decisions.prefetch.size()) {
        return false;
    }
    t.host = true;
    for (std::size_t i = 0; i < 3; ++i) {
        t.queued[i] = get<std::uint64_t>(p + 8 + 8 * i);
    }
    const std::uint8_t* q = p + kHostFixed;
    for (std::size_t i = 0; i < n_drives; ++i, q += 8) {
        t.drive_rate_bps.push_back(get<double>(q));
    }
    for (Prefetch& x : t.decisions.prefetch) {
        x.id = get<std::uint32_t>(q);
        q += 4;
    }
    const auto read_refs = [&q](std::size_t count, std::vector<ExpertRef>& out) {
        for (std::size_t i = 0; i < count; ++i, q += 4) {
            out.push_back({get<std::uint16_t>(q), get<std::int16_t>(q + 2)});
        }
    };
    read_refs(n[0], t.transients);
    read_refs(n[1], t.decisions.admit);
    read_refs(n[2], t.decisions.host_evict);
    read_refs(n[3], t.decisions.release);
    read_refs(n[5], t.decisions.tail_set);
    read_refs(n[6], t.decisions.tail_clear);
    return true;
}

TraceReader::TraceReader(const std::filesystem::path& path) : path_(path), in_(path, std::ios::binary) {
    const auto fail = [&](const std::string& reason) {
        throw std::runtime_error("routing trace: " + path_.string() + ": " + reason);
    };
    if (!in_) {
        fail("cannot open");
    }
    std::error_code ec;
    size_ = std::filesystem::file_size(path_, ec);
    if (ec) {
        fail(ec.message());
    }
    std::uint8_t h[kHeaderBytes];
    if (size_ < kHeaderBytes || !in_.read(reinterpret_cast<char*>(h), kHeaderBytes)) {
        fail("shorter than the 128-byte header");
    }
    if (std::memcmp(h, "TTIOM-RT", 8) != 0) {
        fail("not a routing trace (magic)");
    }
    header_.major = get<std::uint16_t>(h + 8);
    header_.minor = get<std::uint16_t>(h + 10);
    header_.header_bytes = get<std::uint32_t>(h + 12);
    header_.start_unix_ns = get<std::uint64_t>(h + 16);
    header_.layers = get<std::uint16_t>(h + 24);
    header_.experts = get<std::uint16_t>(h + 26);
    header_.model = text(h + 32, 32);
    header_.writer = text(h + 64, 64);
    if (header_.major != 1 && header_.major != kMajor) {  // a 1.x file reads as 2.0 without flag bit 2
        fail("unknown major version " + std::to_string(header_.major));
    }
    if (header_.header_bytes < kHeaderBytes || header_.header_bytes % 8 != 0 || header_.header_bytes > size_) {
        fail("header_bytes " + std::to_string(header_.header_bytes));
    }
    offset_ = header_.header_bytes;
    in_.seekg(static_cast<std::streamoff>(offset_));
}

std::optional<TraceRecord> TraceReader::next() {
    std::vector<std::uint8_t> r;
    while (!done_) {
        if (offset_ == size_) {
            done_ = true;
            break;
        }
        std::uint8_t frame[8];
        if (size_ - offset_ < 8 || !in_.read(reinterpret_cast<char*>(frame), 8)) {
            break;
        }
        const std::uint32_t size = get<std::uint32_t>(frame);
        const std::uint16_t type = get<std::uint16_t>(frame + 4);
        if (size < 8 || size % 8 != 0 || size > size_ - offset_) {
            break;
        }
        r.resize(size);
        std::memcpy(r.data(), frame, 8);
        if (!in_.read(reinterpret_cast<char*>(r.data() + 8), size - 8)) {
            break;
        }
        offset_ += size;
        const std::uint8_t* p = r.data();
        if (type == kStep && size >= kFixed) {
            StepRecord s;
            s.phase = static_cast<Phase>(p[6]);
            s.flags = p[7];
            s.pos = get<std::uint64_t>(p + 8);
            s.session = get<std::uint32_t>(p + 16);
            s.tokens = get<std::uint32_t>(p + 20);
            s.layer = get<std::uint16_t>(p + 24);
            s.k = get<std::uint16_t>(p + 26);
            s.timing = {get<float>(p + 28), get<float>(p + 32), get<float>(p + 36)};
            const std::uint64_t n = std::uint64_t{s.tokens} * s.k;
            const std::uint64_t arrays_end = kFixed + 6 * n + ((s.flags & kOnDevice) != 0 ? n : 0);
            const std::uint64_t rows_at = (arrays_end + 7) / 8 * 8;
            const bool rows = header_.major >= 2 && (s.flags & kRows) != 0;
            const bool tiers = header_.major >= 2 && (s.flags & kTiers) != 0;
            const std::uint64_t tiers_at = rows ? (rows_at + 13 * std::uint64_t{s.tokens} + 7) / 8 * 8 : rows_at;
            if (size < arrays_end || (rows && size < rows_at + 13 * std::uint64_t{s.tokens}) ||
                (tiers && size < tiers_at + n)) {
                break;  // the arrays run past the record
            }
            s.weights.resize(n);
            std::memcpy(s.weights.data(), p + kFixed, 4 * n);
            s.experts.resize(n);
            std::memcpy(s.experts.data(), p + kFixed + 4 * n, 2 * n);
            if ((s.flags & 1) != 0) {
                s.on_device.assign(p + kFixed + 6 * n, p + kFixed + 7 * n);
            }
            if (rows) {
                const std::uint8_t* q = p + rows_at;
                s.positions.resize(s.tokens);
                std::memcpy(s.positions.data(), q, 8 * std::size_t{s.tokens});
                s.sessions.resize(s.tokens);
                std::memcpy(s.sessions.data(), q + 8 * std::size_t{s.tokens}, 4 * std::size_t{s.tokens});
                s.phases.resize(s.tokens);
                for (std::size_t i = 0; i < s.tokens; ++i) {
                    s.phases[i] = static_cast<Phase>(q[12 * std::size_t{s.tokens} + i]);
                }
            }
            if (tiers) {
                s.tiers.resize(n);
                for (std::size_t i = 0; i < n; ++i) {
                    s.tiers[i] = static_cast<Tier>(p[tiers_at + i]);
                }
            }
            return s;
        }
        if (type == kTick && size >= kFixed) {
            TickRecord t;
            t.phase = static_cast<Phase>(p[6]);
            t.t_ns = get<std::uint64_t>(p + 8);
            t.session = get<std::uint32_t>(p + 16);
            t.tokens = get<std::uint32_t>(p + 20);
            const std::size_t n_results = get<std::uint16_t>(p + 24);
            const std::size_t n_promote = get<std::uint16_t>(p + 26);
            const std::size_t n_evict = get<std::uint16_t>(p + 28);
            const std::size_t n_prefetch = get<std::uint16_t>(p + 30);
            const std::size_t n_cancel = get<std::uint16_t>(p + 32);
            const std::size_t n_hints = get<std::uint16_t>(p + 34);
            if (size <
                kFixed + 32 * n_results + 24 * n_hints + 12 * n_promote + 4 * (n_evict + n_prefetch + n_cancel)) {
                break;
            }
            const std::uint8_t* q = p + kFixed;
            for (std::size_t i = 0; i < n_results; ++i, q += 32) {
                t.results.push_back(
                    {get<std::uint32_t>(q + 8),
                     static_cast<Result::Status>(q[24]),
                     get<std::uint64_t>(q),
                     get<float>(q + 12),
                     get<float>(q + 16),
                     get<float>(q + 20)});
            }
            for (std::size_t i = 0; i < n_hints; ++i, q += 24) {
                t.hints.push_back(
                    {get<std::uint16_t>(q + 12),
                     get<std::int16_t>(q + 14),
                     get<float>(q + 8),
                     q[16],
                     get<std::uint64_t>(q)});
            }
            for (std::size_t i = 0; i < n_promote; ++i, q += 12) {
                t.decisions.promote.push_back(
                    {get<std::uint32_t>(q),
                     get<std::uint16_t>(q + 4),
                     get<std::int16_t>(q + 6),
                     get<std::int16_t>(q + 8),
                     q[10]});
            }
            for (std::size_t i = 0; i < n_evict; ++i, q += 4) {
                t.decisions.evict.push_back({get<std::uint16_t>(q), get<std::int16_t>(q + 2)});
            }
            for (std::size_t i = 0; i < n_prefetch; ++i, q += 4) {
                t.decisions.prefetch.push_back({0, get<std::uint16_t>(q), get<std::int16_t>(q + 2)});  // 2.0 has no id
            }
            for (std::size_t i = 0; i < n_cancel; ++i, q += 4) {
                t.decisions.cancel.push_back(get<std::uint32_t>(q));
            }
            if (!merge_host(t)) {
                done_ = true;
                truncated_ = true;
            }
            return t;
        }
        if (type == kStep || type == kTick) {
            break;  // smaller than its fixed part
        }
        // An unknown type, or a Host tick record after no tick record: skipped by its size.
    }
    if (!done_) {
        done_ = true;
        truncated_ = true;
    }
    return std::nullopt;
}

}  // namespace ttiom::placement
