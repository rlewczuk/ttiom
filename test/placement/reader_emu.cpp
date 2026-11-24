// SPDX-License-Identifier: Apache-2.0

#include "reader_emu.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ttiom::placement::sweep {

namespace {

std::uint8_t prio_of(ByteClass c) { return c == ByteClass::demand ? 0 : c == ByteClass::promotion ? 1 : 2; }

}  // namespace

ReaderEmu::ReaderEmu(std::span<const DriveModel> drives) {
    if (drives.empty() || drives.size() > 32) {
        throw std::invalid_argument("reader_emu: 1 to 32 drives");
    }
    for (const DriveModel& m : drives) {
        drives_.push_back({m, -1, {}, {}});
    }
}

double ReaderEmu::service(const Drive& d, std::uint64_t bytes) const {
    return d.m.latency_ms + static_cast<double>(bytes) / d.m.rate_bps * 1e3;
}

double ReaderEmu::busy_until(const Drive& d) const {
    return d.running >= 0 ? parts_[static_cast<std::size_t>(d.running)].end : now_;
}

// To the drive with the lowest expected completion: the end of its part in service, the queued parts at this
// priority or higher, then this part; ties to the lower drive.
void ReaderEmu::place(std::uint32_t pi) {
    Part& p = parts_[pi];
    std::uint32_t best = 0;
    double best_end = std::numeric_limits<double>::infinity();
    for (std::uint32_t d = 0; d < drives_.size(); ++d) {
        const Drive& dr = drives_[d];
        double end = busy_until(dr) + service(dr, p.bytes);
        for (std::size_t q = 0; q <= p.prio; ++q) {
            end += dr.queued_ms[q];
        }
        if (end < best_end) {
            best_end = end;
            best = d;
        }
    }
    Drive& dr = drives_[best];
    p.drive = static_cast<std::uint8_t>(best);
    p.service = service(dr, p.bytes);
    if (p.prio == 0) {
        p.end = best_end;  // nothing passes a queued demand read
    }
    dr.q[p.prio].push_back(pi);
    dr.queued_ms[p.prio] += p.service;
    queued_bytes_[p.prio] += p.bytes;
    if (dr.running < 0) {
        start_next(best, now_);
    }
}

void ReaderEmu::start_next(std::uint32_t d, double t) {
    Drive& dr = drives_[d];
    for (std::uint8_t q = 0; q < 3; ++q) {
        while (!dr.q[q].empty()) {
            const std::uint32_t pi = dr.q[q].front();
            dr.q[q].pop_front();
            Part& p = parts_[pi];
            if (p.state != PartState::queued || p.prio != q) {
                continue;  // dropped, or raised to demand priority
            }
            dr.queued_ms[q] = std::max(0.0, dr.queued_ms[q] - p.service);
            if (dr.q[q].empty()) {
                dr.queued_ms[q] = 0;  // no drift
            }
            queued_bytes_[q] -= p.bytes;
            p.state = PartState::running;
            p.end = t + p.service;
            dr.running = static_cast<std::int32_t>(pi);
            Read& r = reads_[p.read];
            r.start = r.start < 0 ? t : r.start;
            ++r.running;
            r.drives |= 1u << d;
            return;
        }
    }
    dr.running = -1;
}

void ReaderEmu::end_read(std::uint32_t ri, double t) {
    Read& r = reads_[ri];
    r.ended = true;
    r.end = t;
    ended_.push_back({ri, r.tag, r.cls, r.submit, r.start < 0 ? t : r.start, t, r.bytes, r.drives, r.cancelled});
    if (r.tag != kNoTag) {
        by_tag_.erase(r.tag);
    }
    if (r.from_fill) {
        --fill_inflight_;
        feed(t);
    }
}

void ReaderEmu::run_to(double t) {
    while (true) {
        std::int32_t next = -1;
        for (std::uint32_t d = 0; d < drives_.size(); ++d) {
            const std::int32_t pi = drives_[d].running;
            if (pi >= 0 && parts_[static_cast<std::size_t>(pi)].end <= t &&
                (next < 0 || parts_[static_cast<std::size_t>(pi)].end <
                                 parts_[static_cast<std::size_t>(drives_[next].running)].end)) {
                next = static_cast<std::int32_t>(d);
            }
        }
        if (next < 0) {
            break;
        }
        const auto d = static_cast<std::uint32_t>(next);
        Part& p = parts_[static_cast<std::size_t>(drives_[d].running)];
        const double end = p.end;
        p.state = PartState::done;
        drives_[d].running = -1;
        now_ = std::max(now_, end);
        Read& r = reads_[p.read];
        r.bytes += p.bytes;
        class_bytes_[static_cast<std::size_t>(r.cls)] += p.bytes;
        --r.running;
        if (--r.left == 0) {
            end_read(p.read, end);  // may feed the fill, which may start a part on d
        }
        if (drives_[d].running < 0) {
            start_next(d, end);
        }
    }
    now_ = std::max(now_, t);
}

std::uint32_t ReaderEmu::submit_now(std::uint64_t bytes, ByteClass cls, std::uint64_t part_bytes, std::uint32_t tag) {
    const auto ri = static_cast<std::uint32_t>(reads_.size());
    const std::uint64_t step =
        cls == ByteClass::demand || part_bytes == 0 ? std::max<std::uint64_t>(bytes, 1) : part_bytes;
    const auto n = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, (bytes + step - 1) / step));
    reads_.push_back({tag, cls, now_, -1, static_cast<std::uint32_t>(parts_.size()), n, n});
    if (tag != kNoTag) {
        by_tag_[tag] = ri;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint64_t b = i + 1 < n ? step : bytes - step * (n - 1);
        parts_.push_back({ri, b, prio_of(cls), 0});
    }
    for (std::uint32_t i = 0; i < n; ++i) {
        place(reads_[ri].first_part + i);
    }
    return ri;
}

std::uint32_t ReaderEmu::submit(
    double t, std::uint64_t bytes, ByteClass cls, std::uint64_t part_bytes, std::uint32_t tag) {
    run_to(t);
    return submit_now(bytes, cls, part_bytes, tag);
}

void ReaderEmu::raise(std::uint32_t ticket, double t) {
    run_to(t);
    const Read& r = reads_.at(ticket);
    for (std::uint32_t i = r.first_part; i < r.first_part + r.n_parts; ++i) {
        Part& p = parts_[i];
        if (p.state != PartState::queued || p.prio == 0) {
            continue;
        }
        Drive& dr = drives_[p.drive];
        dr.queued_ms[p.prio] = std::max(0.0, dr.queued_ms[p.prio] - p.service);
        queued_bytes_[p.prio] -= p.bytes;
        p.prio = 0;
        p.end = busy_until(dr) + dr.queued_ms[0] + p.service;
        dr.q[0].push_back(i);
        dr.queued_ms[0] += p.service;
        queued_bytes_[0] += p.bytes;
    }
}

void ReaderEmu::cancel(std::uint32_t ticket, double t) {
    run_to(t);
    Read& r = reads_.at(ticket);
    if (r.ended) {
        return;
    }
    r.cancelled = true;
    for (std::uint32_t i = r.first_part; i < r.first_part + r.n_parts; ++i) {
        Part& p = parts_[i];
        if (p.state != PartState::queued || p.prio == 0) {
            continue;
        }
        Drive& dr = drives_[p.drive];
        dr.queued_ms[p.prio] = std::max(0.0, dr.queued_ms[p.prio] - p.service);
        queued_bytes_[p.prio] -= p.bytes;
        p.state = PartState::dropped;
        --r.left;
    }
    if (r.left == 0) {
        end_read(ticket, now_);
    }
}

double ReaderEmu::demand_end(std::uint32_t ticket) const {
    const Read& r = reads_.at(ticket);
    if (r.ended) {
        return r.end;
    }
    double end = now_;
    for (std::uint32_t i = r.first_part; i < r.first_part + r.n_parts; ++i) {
        const Part& p = parts_[i];
        if (p.state == PartState::queued && p.prio != 0) {
            throw std::logic_error("reader_emu: demand_end of a read with parts below demand priority");
        }
        if (p.state != PartState::dropped) {
            end = std::max(end, p.end);
        }
    }
    return end;
}

std::optional<std::uint32_t> ReaderEmu::ticket_of(std::uint32_t tag) const {
    const auto it = by_tag_.find(tag);
    return it == by_tag_.end() ? std::nullopt : std::optional<std::uint32_t>(it->second);
}

void ReaderEmu::start_fill(
    double t,
    std::span<const std::pair<std::uint32_t, std::uint64_t>> reads,
    std::size_t window,
    std::uint64_t part_bytes) {
    run_to(t);
    for (const auto& [tag, bytes] : reads) {
        fill_at_[tag] = fill_.size();
        fill_.push_back({tag, bytes});
    }
    fill_window_ = window;
    fill_part_bytes_ = part_bytes;
    feed(now_);
}

void ReaderEmu::feed(double t) {
    const double was = now_;
    now_ = t;  // the next fill read starts when the last ended
    while (fill_inflight_ < fill_window_ && fill_next_ < fill_.size()) {
        FillItem& f = fill_[fill_next_++];
        fill_at_.erase(f.tag);
        if (f.gone) {
            continue;
        }
        f.gone = true;
        ++fill_inflight_;
        const std::uint32_t ri = submit_now(f.bytes, ByteClass::fill, fill_part_bytes_, f.tag);
        reads_[ri].from_fill = true;
    }
    now_ = std::max(was, t);
}

std::optional<std::uint32_t> ReaderEmu::claim(std::uint32_t tag, double t) {
    run_to(t);
    if (const auto it = fill_at_.find(tag); it != fill_at_.end()) {
        FillItem& f = fill_[it->second];
        fill_at_.erase(it);
        f.gone = true;
        return submit_now(f.bytes, ByteClass::demand, 0, tag);
    }
    if (const auto ticket = ticket_of(tag)) {
        raise(*ticket, t);
        return ticket;
    }
    return std::nullopt;
}

void ReaderEmu::cancel_tag(std::uint32_t tag, double t) {
    run_to(t);
    if (const auto it = fill_at_.find(tag); it != fill_at_.end()) {
        FillItem& f = fill_[it->second];
        fill_at_.erase(it);
        f.gone = true;
        ended_.push_back({kNoTag, tag, ByteClass::fill, now_, now_, now_, 0, 0, true});
        return;
    }
    if (const auto ticket = ticket_of(tag)) {
        cancel(*ticket, t);
    }
}

std::vector<ReadEnd> ReaderEmu::advance(double t) {
    run_to(t);
    std::vector<ReadEnd> out;
    std::vector<ReadEnd> later;
    for (const ReadEnd& e : ended_) {
        (e.end_ms <= t ? out : later).push_back(e);
    }
    ended_ = std::move(later);
    std::stable_sort(out.begin(), out.end(), [](const ReadEnd& a, const ReadEnd& b) { return a.end_ms < b.end_ms; });
    return out;
}

}  // namespace ttiom::placement::sweep
