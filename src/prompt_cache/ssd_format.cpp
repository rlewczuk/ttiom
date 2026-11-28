// SPDX-License-Identifier: Apache-2.0

#include "prompt_cache/ssd_format.hpp"

#include <charconv>
#include <cstring>

#define XXH_INLINE_ALL
#include <xxhash.h>

namespace ttiom::prompt_cache::ssd {

namespace {

constexpr char object_magic[8] = {'t', 't', 'i', 'o', 'm', 'p', 'c', '1'};
constexpr char entry_magic[8] = {'t', 't', 'i', 'o', 'm', 'p', 'e', '1'};
constexpr std::size_t checksum_offset = 72;

template <class T>
void put(std::span<std::byte> out, std::size_t at, T v) {
    std::memcpy(out.data() + at, &v, sizeof v);  // little-endian host (x86-64)
}

template <class T>
T get(std::span<const std::byte> in, std::size_t at) {
    T v;
    std::memcpy(&v, in.data() + at, sizeof v);
    return v;
}

void put_key(std::span<std::byte> out, std::size_t at, Key k) {
    XXH128_canonical_t c;
    XXH128_canonicalFromHash(&c, XXH128_hash_t{.low64 = k.lo, .high64 = k.hi});
    std::memcpy(out.data() + at, c.digest, sizeof c.digest);
}

Key get_key(std::span<const std::byte> in, std::size_t at) {
    XXH128_canonical_t c;
    std::memcpy(c.digest, in.data() + at, sizeof c.digest);
    const XXH128_hash_t h = XXH128_hashFromCanonical(&c);
    return {.lo = h.low64, .hi = h.high64};
}

Key from_hash(XXH128_hash_t h) { return {.lo = h.low64, .hi = h.high64}; }

// The Entry file's little-endian writer and bounds-checked reader.
struct Writer {
    std::vector<std::byte> out;
    template <class T>
    void num(T v) {
        const auto at = out.size();
        out.resize(at + sizeof v);
        std::memcpy(out.data() + at, &v, sizeof v);
    }
    void str(std::string_view s) {
        num(static_cast<std::uint32_t>(s.size()));
        out.insert(
            out.end(),
            reinterpret_cast<const std::byte*>(s.data()),
            reinterpret_cast<const std::byte*>(s.data()) + s.size());
    }
    void ints(const std::vector<std::int32_t>& v) {
        num(static_cast<std::uint32_t>(v.size()));
        for (const std::int32_t x : v) {
            num(x);
        }
    }
};

struct Reader {
    std::span<const std::byte> in;
    std::size_t at = 0;
    bool ok = true;
    template <class T>
    T num() {
        T v{};
        if (!ok || in.size() - at < sizeof v) {
            ok = false;
            return v;
        }
        std::memcpy(&v, in.data() + at, sizeof v);
        at += sizeof v;
        return v;
    }
    std::uint32_t count(std::size_t item_bytes) {
        const auto n = num<std::uint32_t>();
        if (ok && (in.size() - at) / item_bytes < n) {
            ok = false;  // a length past the end
        }
        return ok ? n : 0;
    }
    std::string str() {
        const std::uint32_t n = count(1);
        std::string s(reinterpret_cast<const char*>(in.data() + at), n);
        at += n;
        return s;
    }
    std::vector<std::int32_t> ints() {
        const std::uint32_t n = count(4);
        std::vector<std::int32_t> v(n);
        for (auto& x : v) {
            x = num<std::int32_t>();
        }
        return v;
    }
};

}  // namespace

Key object_checksum(std::span<const std::byte> header, std::span<const std::byte> padded_payload) {
    XXH3_state_t st;
    XXH3_128bits_reset(&st);
    XXH3_128bits_update(&st, header.data(), checksum_offset);
    const std::byte zeros[16]{};
    XXH3_128bits_update(&st, zeros, sizeof zeros);
    XXH3_128bits_update(&st, header.data() + checksum_offset + 16, header.size() - checksum_offset - 16);
    XXH3_128bits_update(&st, padded_payload.data(), padded_payload.size());
    return from_hash(XXH3_128bits_digest(&st));
}

void encode_header(const ObjectHeader& h, std::span<const std::byte> padded_payload, std::span<std::byte> out) {
    std::memset(out.data(), 0, out.size());
    std::memcpy(out.data(), object_magic, sizeof object_magic);
    put(out, 8, format_version);
    put(out, 12, static_cast<std::uint8_t>(h.kind == ObjectKind::block ? 0 : 1));
    put(out, 16, h.header_bytes);
    put_key(out, 20, h.ns);
    put_key(out, 36, h.key);
    put(out, 52, h.position);
    put(out, 56, h.first);
    put(out, 60, static_cast<std::int32_t>(h.ids.size()));
    put(out, 64, h.payload_bytes);
    if (!h.ids.empty()) {  // a point at a Block boundary holds no ids
        std::memcpy(out.data() + ids_offset, h.ids.data(), h.ids.size() * 4);
    }
    put_key(out, checksum_offset, object_checksum(out, padded_payload));
}

std::optional<ObjectHeader> decode_header(std::span<const std::byte> in) {
    if (in.size() < ids_offset || std::memcmp(in.data(), object_magic, sizeof object_magic) != 0 ||
        get<std::uint32_t>(in, 8) != format_version) {
        return std::nullopt;
    }
    ObjectHeader h;
    const auto kind = get<std::uint8_t>(in, 12);
    if (kind > 1) {
        return std::nullopt;
    }
    h.kind = kind == 0 ? ObjectKind::block : ObjectKind::point;
    h.header_bytes = get<std::uint32_t>(in, 16);
    h.ns = get_key(in, 20);
    h.key = get_key(in, 36);
    h.position = get<std::int32_t>(in, 52);
    h.first = get<std::int32_t>(in, 56);
    const auto count = get<std::int32_t>(in, 60);
    h.payload_bytes = get<std::uint64_t>(in, 64);
    h.checksum = get_key(in, checksum_offset);
    if (h.header_bytes != in.size() || count < 0 || static_cast<std::uint64_t>(count) > (in.size() - ids_offset) / 4) {
        return std::nullopt;
    }
    h.ids.resize(static_cast<std::size_t>(count));
    if (!h.ids.empty()) {
        std::memcpy(h.ids.data(), in.data() + ids_offset, h.ids.size() * 4);
    }
    return h;
}

const char* kind_dir(ObjectKind k) { return k == ObjectKind::block ? "blocks" : "points"; }

bool is_hex32(std::string_view s) {
    return s.size() == 32 && s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

std::optional<Key> parse_key(std::string_view s) {
    if (!is_hex32(s)) {
        return std::nullopt;
    }
    Key k;
    std::from_chars(s.data(), s.data() + 16, k.hi, 16);
    std::from_chars(s.data() + 16, s.data() + 32, k.lo, 16);
    return k;
}

std::string object_name(const ObjectName& n) {
    return n.key.hex() + "-" + std::to_string(n.position) + "-" + std::to_string(n.payload_bytes) +
           (n.kind == ObjectKind::block ? ".blk" : ".pt");
}

std::optional<ObjectName> parse_object_name(std::string_view name) {
    ObjectName n;
    std::string_view rest;
    if (name.ends_with(".blk")) {
        n.kind = ObjectKind::block;
        rest = name.substr(0, name.size() - 4);
    } else if (name.ends_with(".pt")) {
        n.kind = ObjectKind::point;
        rest = name.substr(0, name.size() - 3);
    } else {
        return std::nullopt;
    }
    if (rest.size() < 36 || rest[32] != '-') {
        return std::nullopt;
    }
    const auto key = parse_key(rest.substr(0, 32));
    if (!key) {
        return std::nullopt;
    }
    n.key = *key;
    const char* p = rest.data() + 33;
    const char* end = rest.data() + rest.size();
    auto r = std::from_chars(p, end, n.position);
    if (r.ec != std::errc{} || r.ptr == p || r.ptr == end || *r.ptr != '-' || n.position < 1) {
        return std::nullopt;
    }
    p = r.ptr + 1;
    r = std::from_chars(p, end, n.payload_bytes);
    if (r.ec != std::errc{} || r.ptr == p || r.ptr != end) {
        return std::nullopt;
    }
    if (object_name(n) != name) {
        return std::nullopt;  // the one spelling only: no signs, no leading zeros
    }
    return n;
}

std::string entry_name(std::string_view id) { return from_hash(XXH3_128bits(id.data(), id.size())).hex() + ".ent"; }

std::vector<std::byte> encode_entry(const Entry& e) {
    Writer w;
    w.out.resize(sizeof entry_magic);
    std::memcpy(w.out.data(), entry_magic, sizeof entry_magic);
    w.num(format_version);
    w.str(e.id);
    w.str(e.group);
    w.str(e.parent);
    w.ints(e.tokens);
    w.num(e.prompt_tokens);
    w.num(e.kv_tokens);
    w.num(static_cast<std::uint32_t>(e.segments.size()));
    for (const Segment& s : e.segments) {
        w.num(s.begin);
        w.num(s.end);
        w.num(s.message);
        w.str(s.kind);
        w.str(s.tool);
    }
    w.ints(e.marks);
    w.num(static_cast<std::uint8_t>(e.ttl.mode));
    w.num(e.ttl.seconds);
    w.num(e.created);
    w.num(e.last_used);
    w.num(static_cast<std::uint32_t>(e.turns.size()));
    for (const TurnRecord& t : e.turns) {
        w.num(t.prompt_end);
        w.num(t.prompt_tokens);
        w.num(t.generation_end);
        w.num(t.matched);
    }
    w.num(static_cast<std::uint32_t>(e.points.size()));
    for (const PointRef& p : e.points) {
        w.num(p.position);
        w.num(static_cast<std::uint8_t>(p.kind));
        w.num(p.turn);
    }
    const Key cs = from_hash(XXH3_128bits(w.out.data(), w.out.size()));
    const auto at = w.out.size();
    w.out.resize(at + 16);
    put_key(w.out, at, cs);
    return std::move(w.out);
}

std::optional<Entry> decode_entry(std::span<const std::byte> in) {
    if (in.size() < sizeof entry_magic + 4 + 16 || std::memcmp(in.data(), entry_magic, sizeof entry_magic) != 0) {
        return std::nullopt;
    }
    const auto body = in.first(in.size() - 16);
    if (from_hash(XXH3_128bits(body.data(), body.size())) != get_key(in, body.size())) {
        return std::nullopt;
    }
    Reader r{.in = body, .at = sizeof entry_magic};
    if (r.num<std::uint32_t>() != format_version) {
        return std::nullopt;
    }
    Entry e;
    e.id = r.str();
    e.group = r.str();
    e.parent = r.str();
    e.tokens = r.ints();
    e.prompt_tokens = r.num<std::int32_t>();
    e.kv_tokens = r.num<std::int32_t>();
    e.segments.resize(r.count(20));
    for (Segment& s : e.segments) {
        s.begin = r.num<std::int32_t>();
        s.end = r.num<std::int32_t>();
        s.message = r.num<std::int32_t>();
        s.kind = r.str();
        s.tool = r.str();
    }
    e.marks = r.ints();
    const auto mode = r.num<std::uint8_t>();
    if (mode > Ttl::never) {
        return std::nullopt;
    }
    e.ttl.mode = static_cast<Ttl::Mode>(mode);
    e.ttl.seconds = r.num<double>();
    e.created = r.num<double>();
    e.last_used = r.num<double>();
    e.turns.resize(r.count(16));
    for (TurnRecord& t : e.turns) {
        t.prompt_end = r.num<std::int32_t>();
        t.prompt_tokens = r.num<std::int32_t>();
        t.generation_end = r.num<std::int32_t>();
        t.matched = r.num<std::int32_t>();
    }
    e.points.resize(r.count(9));
    for (PointRef& p : e.points) {
        p.position = r.num<std::int32_t>();
        const auto kind = r.num<std::uint8_t>();
        if (kind > static_cast<std::uint8_t>(PointKind::render)) {
            r.ok = false;
        }
        p.kind = static_cast<PointKind>(kind);
        p.turn = r.num<std::int32_t>();
    }
    if (!r.ok || r.at != body.size() || e.id.empty()) {
        return std::nullopt;
    }
    return e;
}

}  // namespace ttiom::prompt_cache::ssd
