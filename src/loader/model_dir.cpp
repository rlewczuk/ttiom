// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/model_dir.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "loader/ttiom_gguf.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

namespace {

using json = nlohmann::json;
using loader::detail::nk_text;

constexpr std::string_view manifest_name = "manifest.json";
constexpr std::string_view profile_name = "usage-profile.shipped";
constexpr std::string_view learned_name = "usage-profile.learned";
constexpr std::string_view host_name = "host-pack.gguf";
constexpr std::uint64_t pack_d = std::uint64_t{16} * 1024 * 1024;  // docs/formats.md § Byte order and GGUF rules

// One files[] entry of the manifest; unknown fields and sources are not read.
struct Entry {
    std::string name, role, format;
    std::uint64_t major = 0;
    std::uint64_t size = 0;
    Checksum checksum;
    bool covers_header = false;
    std::uint64_t header_bytes = 0;  // covers_header only
};

// The files every Model Directory lists (docs/formats.md § Model Directory), and the optional Host Pack.
struct Fixed {
    std::string name, role, format;
    std::uint64_t major;
    std::uint64_t header_bytes;  // 0: covers the file
    bool optional = false;       // a directory may lack it
};

const std::vector<Fixed>& fixed_files() {
    static const std::vector<Fixed> fixed = [] {
        std::vector<Fixed> f{
            {"device-pack.gguf", "device-pack", "ttiom-pack", 2, pack_d},
            {"engram.gguf", "engram", "ttiom-engram", 1, engram_data_offset},
        };
        for (std::uint32_t i = 0; i < IstaGguf::shard_count; ++i) {
            f.push_back({IstaGguf::shard_name(i).string(), "ista-shard", "gguf", 3, 0});
        }
        f.push_back({std::string(profile_name), "usage-profile", "ttiom-usage-profile", 1, 0});
        f.push_back({"coded-pack.gguf", "coded-pack", "ttiom-coded", 1, pack_d});
        f.push_back({std::string(host_name), "host-pack", "ttiom-host", 1, pack_d, true});
        return f;
    }();
    return fixed;
}

// Indices of fixed_files().
constexpr std::size_t fixed_pack = 0, fixed_engram = 1, fixed_profile = 2 + IstaGguf::shard_count,
                      fixed_coded = 3 + IstaGguf::shard_count, fixed_host = 4 + IstaGguf::shard_count;

std::string in_quotes(std::string_view s) { return "\"" + std::string(s) + "\""; }

// Reads manifest.json's fields; every failure is a LoadError naming the manifest,
// the entry and the key.
class ManifestReader {
public:
    explicit ManifestReader(std::filesystem::path path) : path_(std::move(path)) {}

    [[noreturn]] void fail(const std::string& where, const std::string& reason) const {
        throw LoadError(path_, where.empty() ? reason : where + ": " + reason);
    }

    const json& field(const json& obj, const std::string& key, const std::string& where) const {
        if (!obj.is_object()) {
            fail(where, std::string("expected an object, found ") + obj.type_name());
        }
        const auto it = obj.find(key);
        if (it == obj.end()) {
            fail(where, "key " + key + " is missing");
        }
        return *it;
    }

    std::string string(const json& obj, const std::string& key, const std::string& where) const {
        const json& v = field(obj, key, where);
        if (!v.is_string()) {
            fail(where, "key " + key + ": expected a string, found " + v.type_name() + " " + v.dump());
        }
        return v.get<std::string>();
    }

    std::uint64_t unsigned_number(const json& obj, const std::string& key, const std::string& where) const {
        const json& v = field(obj, key, where);
        if (!v.is_number_unsigned()) {
            fail(where, "key " + key + ": expected an unsigned integer, found " + v.type_name() + " " + v.dump());
        }
        return v.get<std::uint64_t>();
    }

    // [major, minor]
    std::array<std::uint64_t, 2> version(const json& obj, const std::string& where) const {
        const json& v = field(obj, "version", where);
        if (!v.is_array() || v.size() != 2 || !v[0].is_number_unsigned() || !v[1].is_number_unsigned()) {
            fail(where, "key version: expected [major, minor], found " + v.dump());
        }
        return {v[0].get<std::uint64_t>(), v[1].get<std::uint64_t>()};
    }

private:
    std::filesystem::path path_;
};

json read_manifest(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw LoadError(path, "missing or not a regular file; the Model Directory is incomplete");
    }
    std::ifstream f(path);
    if (!f) {
        throw LoadError(path, "cannot open");
    }
    try {
        return json::parse(f);
    } catch (const json::exception& e) {
        throw LoadError(path, e.what());
    }
}

// Quick check step 1: the manifest's magic, version and checksum scheme.
void check_manifest_header(const ManifestReader& r, const json& manifest) {
    if (const auto format = r.string(manifest, "format", ""); format != "ttiom-manifest") {
        r.fail("", "format " + in_quotes(format) + ", expected \"ttiom-manifest\"");
    }
    if (const auto v = r.version(manifest, ""); v[0] != 1) {
        r.fail(
            "",
            "version [" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + "]: major " + std::to_string(v[0]) +
                ", this reader knows 1");
    }
    const json& cs = r.field(manifest, "checksum", "");
    if (const auto algorithm = r.string(cs, "algorithm", "checksum"); algorithm != "xxh3-128") {
        r.fail("checksum", "algorithm " + in_quotes(algorithm) + ", expected \"xxh3-128\"");
    }
    if (const auto piece = r.unsigned_number(cs, "piece_bytes", "checksum"); piece != checksum_piece_bytes) {
        r.fail(
            "checksum", "piece_bytes " + std::to_string(piece) + ", expected " + std::to_string(checksum_piece_bytes));
    }
}

// A plain file name the manifest may list: never a path, the manifest itself, the
// learned profile, its temporary or a tool's .ttiom- file.
std::string listable_name_problem(const std::string& name) {
    if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos ||
        name.find('\0') != std::string::npos) {
        return "is not a plain file name";
    }
    if (name == manifest_name || name == learned_name || name == std::string(learned_name) + ".tmp" ||
        name.starts_with(".ttiom-")) {
        return "is a file the manifest never lists";
    }
    return {};
}

Entry read_entry(const ManifestReader& r, const json& obj, std::size_t index) {
    std::string where = "files[" + std::to_string(index) + "]";
    Entry e;
    e.name = r.string(obj, "name", where);
    where += " (" + e.name + ")";
    if (const auto problem = listable_name_problem(e.name); !problem.empty()) {
        r.fail(where, "name " + in_quotes(e.name) + " " + problem);
    }
    e.role = r.string(obj, "role", where);
    e.format = r.string(obj, "format", where);
    e.major = r.version(obj, where)[0];
    e.size = r.unsigned_number(obj, "size", where);
    const auto hex = r.string(obj, "checksum", where);
    try {
        e.checksum = Checksum::from_hex(hex);
    } catch (const std::invalid_argument&) {
        r.fail(where, "key checksum: " + in_quotes(hex) + " is not 32 hex digits");
    }
    const auto covers = r.string(obj, "covers", where);
    if (covers == "header") {
        e.covers_header = true;
        e.header_bytes = r.unsigned_number(obj, "header_bytes", where);
    } else if (covers != "file") {
        r.fail(where, "key covers: " + in_quotes(covers) + ", expected \"file\" or \"header\"");
    }
    return e;
}

// Fixed files carry their role, format, known major and coverage.
void check_fixed_entry(const ManifestReader& r, const Entry& e, const Fixed& f, const std::string& where) {
    if (e.role != f.role) {
        r.fail(where, "role " + in_quotes(e.role) + ", expected " + in_quotes(f.role));
    }
    if (e.format != f.format) {
        r.fail(where, "format " + in_quotes(e.format) + ", expected " + in_quotes(f.format));
    }
    if (e.major != f.major) {
        r.fail(
            where,
            "version major " + std::to_string(e.major) + ", this reader knows " + std::to_string(f.major) + " for " +
                f.format);
    }
    const bool header = f.header_bytes != 0;
    if (e.covers_header != header) {
        r.fail(
            where,
            std::string("covers ") + (e.covers_header ? "\"header\"" : "\"file\"") + ", expected " +
                (header ? "\"header\"" : "\"file\""));
    }
    if (header && e.header_bytes != f.header_bytes) {
        r.fail(
            where, "header_bytes " + std::to_string(e.header_bytes) + ", expected " + std::to_string(f.header_bytes));
    }
}

// Quick check step 2: the entries, in manifest order; fixed[i] is the index of
// fixed_files()[i] among them, or the entry count for an optional file not listed.
std::vector<Entry> read_entries(const ManifestReader& r, const json& manifest, std::vector<std::size_t>& fixed) {
    const json& files = r.field(manifest, "files", "");
    if (!files.is_array()) {
        r.fail("", std::string("key files: expected an array, found ") + files.type_name());
    }
    const auto& known = fixed_files();
    fixed.assign(known.size(), files.size());
    std::vector<Entry> entries;
    std::set<std::string> seen;
    for (std::size_t i = 0; i < files.size(); ++i) {
        Entry e = read_entry(r, files[i], i);
        const std::string where = "files[" + std::to_string(i) + "] (" + e.name + ")";
        if (!seen.insert(e.name).second) {
            r.fail(where, "the name is listed twice");
        }
        const auto it = std::find_if(known.begin(), known.end(), [&](const Fixed& f) { return f.name == e.name; });
        if (it != known.end()) {
            check_fixed_entry(r, e, *it, where);
            fixed[static_cast<std::size_t>(it - known.begin())] = i;
        }
        entries.push_back(std::move(e));
    }
    for (std::size_t k = 0; k < known.size(); ++k) {
        if (fixed[k] == files.size() && !known[k].optional) {
            r.fail("files", "no entry for " + known[k].name);
        }
    }
    return entries;
}

// The Coded Pack's same-model check, its manifest part (docs/formats.md § Coded Pack, Keys):
// every source (name, size) of its entry is among the Device Pack entry's sources.
void check_coded_sources(const ManifestReader& r, const json& manifest, std::size_t coded, std::size_t pack) {
    const json& files = manifest["files"];
    const auto sources = [&](std::size_t i) {
        const std::string where = "files[" + std::to_string(i) + "] (" + files[i]["name"].get<std::string>() + ")";
        const json& list = r.field(files[i], "sources", where);
        if (!list.is_array()) {
            r.fail(where, std::string("key sources: expected an array, found ") + list.type_name());
        }
        std::vector<std::pair<std::string, std::uint64_t>> found;
        for (std::size_t s = 0; s < list.size(); ++s) {
            const std::string at = where + " sources[" + std::to_string(s) + "]";
            found.emplace_back(r.string(list[s], "name", at), r.unsigned_number(list[s], "size", at));
        }
        return std::pair{where, found};
    };
    const auto [where, coded_sources] = sources(coded);
    const auto pack_sources = sources(pack).second;
    for (const auto& [name, size] : coded_sources) {
        if (std::find(pack_sources.begin(), pack_sources.end(), std::pair{name, size}) == pack_sources.end()) {
            r.fail(
                where,
                "source " + name + " of size " + std::to_string(size) +
                    " is not among the sources of device-pack.gguf; the Coded Pack belongs to another model");
        }
    }
}

// The Host Pack's same-model check, its manifest part (docs/formats.md § Host Pack, Keys): each
// (source.files[i], source.checksum[i]) is the name and checksum of ISTA shard i's entry.
void check_host_sources(
    const HostPack& host, const std::vector<Entry>& entries, const std::vector<std::size_t>& fixed) {
    const auto& path = host.metadata().path();
    for (std::uint32_t i = 0; i < IstaGguf::shard_count; ++i) {
        const Entry& shard = entries[fixed[2 + i]];
        if (host.source_files()[i] != shard.name) {
            throw LoadError(
                path,
                "ttiom-host.source.files[" + std::to_string(i) + "] " + host.source_files()[i] +
                    ", the manifest's ISTA shard " + std::to_string(i + 1) + " is " + shard.name);
        }
        if (host.source_checksums()[i] != shard.checksum) {
            throw LoadError(
                path,
                "ttiom-host.source.checksum[" + std::to_string(i) + "] " + host.source_checksums()[i].hex() +
                    ", the manifest's " + shard.name + " has " + shard.checksum.hex() +
                    "; the Host Pack was cut from other shards");
        }
    }
}

// Quick check step 3: every entry is a regular file of its size, at least its header long.
void check_files(const std::filesystem::path& dir, const std::vector<Entry>& entries) {
    for (const Entry& e : entries) {
        const auto path = dir / e.name;
        std::error_code ec;
        const auto status = std::filesystem::status(path, ec);
        if (!std::filesystem::exists(status)) {
            throw LoadError(path, "listed in manifest.json but missing");
        }
        if (!std::filesystem::is_regular_file(status)) {
            throw LoadError(path, "listed in manifest.json but not a regular file");
        }
        const auto size = std::filesystem::file_size(path, ec);
        if (ec) {
            throw LoadError(path, "cannot get its size: " + ec.message());
        }
        if (size != e.size) {
            throw LoadError(path, "size " + std::to_string(size) + ", manifest " + std::to_string(e.size));
        }
        if (e.covers_header && size < e.header_bytes) {
            throw LoadError(
                path,
                "size " + std::to_string(size) + " is less than the manifest's header_bytes " +
                    std::to_string(e.header_bytes));
        }
    }
}

// Quick check step 4's first part: [0, header_bytes) hashed before the header is parsed.
void check_header_checksum(const std::filesystem::path& path, const Entry& e) {
    const io::DirectReader reader(path);
    io::AlignedBuffer buf;
    if (const Checksum found = checksum(reader, 0, e.header_bytes, buf); found != e.checksum) {
        throw LoadError(
            path,
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
                " does not match the manifest's " + e.checksum.hex());
    }
}

void check_version_major(const gguf::Reader& metadata, const std::string& arch, const Entry& e) {
    const auto key = arch + ".version_major";
    if (const auto major = metadata.get<std::uint32_t>(key); major != e.major) {
        throw LoadError(metadata.path(), key + " " + std::to_string(major) + ", manifest " + std::to_string(e.major));
    }
}

void check_equal(
    const std::filesystem::path& path, const std::string& what, std::uint64_t found, std::uint64_t expected) {
    if (found != expected) {
        throw LoadError(path, what + " " + std::to_string(found) + ", expected " + std::to_string(expected));
    }
}

// Quick check step 6 for the Pack; returns its embed.weight.
const PackTensor& check_pack_shape(const DevicePack& pack, const ModelShape& shape) {
    const auto& path = pack.metadata().path();
    check_equal(
        path,
        "ttiom-pack.expert.layers",
        static_cast<std::uint64_t>(pack.layers()),
        static_cast<std::uint64_t>(shape.layers));
    check_equal(
        path,
        "ttiom-pack.expert.count",
        static_cast<std::uint64_t>(pack.experts()),
        static_cast<std::uint64_t>(shape.experts));
    const PackTensor* embedding = pack.find("embed.weight");
    if (embedding == nullptr) {
        throw LoadError(path, "no tensor embed.weight");
    }
    if (embedding->format != TensixFormat::bf16 || !embedding->layout.row_major()) {
        throw LoadError(path, "tensor embed.weight: not bf16 row-major");
    }
    check_equal(path, "tensor embed.weight: C", embedding->shape[2], shape.hidden);
    return *embedding;
}

// Quick check step 6 for the Coded Pack: each matrix's [N, K], gate and up [intermediate, hidden],
// down [hidden, intermediate].
void check_coded_shape(const CodedPack& coded, const ModelShape& shape) {
    for (int l = 0; l < shape.layers; ++l) {
        for (int x = 0; x < shape.experts; ++x) {
            for (std::size_t m = 0; m < 3; ++m) {
                const CodedMatrix& t = coded.expert(l, x).matrices[m];
                const bool down = m == 2;
                const std::uint64_t n = down ? shape.hidden : shape.intermediate;
                const std::uint64_t k = down ? shape.intermediate : shape.hidden;
                if (t.n != n || t.k != k) {
                    throw LoadError(
                        coded.metadata().path(),
                        "tensor " + t.name + ": shape [N, K] " + nk_text(t.n, t.k) + ", expected " + nk_text(n, k));
                }
            }
        }
    }
}

// Quick check step 6 for the ISTA shards: shard 1's keys and the stacked expert shapes.
void check_ista_shape(const IstaGguf& ista, const ModelShape& shape) {
    const gguf::Reader& m = ista.metadata();
    const auto& path = m.path();
    check_equal(
        path,
        "deepseek41.block_count",
        m.get<std::uint32_t>("deepseek41.block_count"),
        static_cast<std::uint64_t>(shape.layers));
    check_equal(
        path,
        "deepseek41.expert_count",
        m.get<std::uint32_t>("deepseek41.expert_count"),
        static_cast<std::uint64_t>(shape.experts));
    check_equal(path, "deepseek41.embedding_length", m.get<std::uint32_t>("deepseek41.embedding_length"), shape.hidden);
    check_equal(
        path,
        "deepseek41.expert_feed_forward_length",
        m.get<std::uint32_t>("deepseek41.expert_feed_forward_length"),
        shape.intermediate);
    const auto tensors = m.get<std::int32_t>("split.tensors.count");
    if (tensors < 0 || static_cast<std::uint64_t>(tensors) != shape.ista_tensors) {
        throw LoadError(
            path,
            "split.tensors.count " + std::to_string(tensors) + ", expected " + std::to_string(shape.ista_tensors));
    }
    const auto experts = static_cast<std::uint64_t>(shape.experts);
    for (int l = 0; l < shape.layers; ++l) {
        for (const Matrix matrix : {Matrix::gate, Matrix::up, Matrix::down}) {
            const auto& t = ista.experts(l, matrix);
            const std::array<std::uint64_t, 3> ne =
                matrix == Matrix::down ? std::array<std::uint64_t, 3>{shape.intermediate, shape.hidden, experts}
                                       : std::array<std::uint64_t, 3>{shape.hidden, shape.intermediate, experts};
            if (t.ne != ne) {
                throw LoadError(
                    ista.reader(t.bytes.file).path(),
                    "layer " + std::to_string(l) + " matrix " + std::to_string(static_cast<int>(matrix)) + ": ne [" +
                        std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + ", " + std::to_string(t.ne[2]) +
                        "], expected [" + std::to_string(ne[0]) + ", " + std::to_string(ne[1]) + ", " +
                        std::to_string(ne[2]) + "]");
            }
        }
    }
}

template <class T>
T load_le(const std::byte* p) {
    T v{};
    std::memcpy(&v, p, sizeof v);  // the host is little-endian, as the formats are
    return v;
}

// Quick check step 7: the Usage Profile's 128-byte header (docs/formats.md § Usage Profile).
void check_profile(const std::filesystem::path& path, const Entry& e, const ModelShape& shape) {
    constexpr std::size_t fixed_bytes = 128;
    const io::DirectReader reader(path);
    if (reader.size() < fixed_bytes) {
        throw LoadError(path, "size " + std::to_string(reader.size()) + ", less than the 128-byte header");
    }
    std::array<std::byte, fixed_bytes> h{};
    reader.read(0, h);
    const std::string magic(reinterpret_cast<const char*>(h.data()), 8);
    if (magic != "TTIOM-UP") {
        throw LoadError(path, "magic " + in_quotes(magic) + ", expected \"TTIOM-UP\"");
    }
    const auto major = load_le<std::uint16_t>(h.data() + 8);
    check_equal(path, "version major", major, 1);
    check_equal(path, "version major (manifest)", major, e.major);
    const auto header_bytes = load_le<std::uint32_t>(h.data() + 12);
    if (header_bytes < fixed_bytes) {
        throw LoadError(path, "header_bytes " + std::to_string(header_bytes) + ", less than 128");
    }
    const auto layers = load_le<std::uint32_t>(h.data() + 16);
    const auto experts = load_le<std::uint32_t>(h.data() + 20);
    check_equal(path, "layers", layers, static_cast<std::uint64_t>(shape.layers));
    check_equal(path, "experts", experts, static_cast<std::uint64_t>(shape.experts));
    check_equal(path, "count type", load_le<std::uint32_t>(h.data() + 24), 1);
    check_equal(path, "size", reader.size(), std::uint64_t{header_bytes} + 8ull * layers * experts);
}

}  // namespace

struct ModelDir::State {
    json manifest;
    std::filesystem::path dir;
    std::vector<Entry> entries;
    std::vector<std::size_t> fixed;  // index into entries of each fixed_files() entry
    // Set by open(), so never null in a ModelDir.
    std::unique_ptr<DevicePack> pack;
    std::unique_ptr<IstaGguf> ista;
    std::unique_ptr<EngramFile> engram;
    std::unique_ptr<CodedPack> coded_pack;
    std::unique_ptr<HostPack> host_pack;  // null when the manifest lists none
    const PackTensor* embedding = nullptr;

    const Entry& fixed_entry(std::size_t k) const { return entries[fixed[k]]; }
};

ModelDir::ModelDir(std::unique_ptr<State> state) : state_(std::move(state)) {}
ModelDir::ModelDir(ModelDir&&) noexcept = default;
ModelDir& ModelDir::operator=(ModelDir&&) noexcept = default;
ModelDir::~ModelDir() = default;

ModelDir ModelDir::open(const std::filesystem::path& dir, MapMode host_variants, const ModelShape& shape) {
    auto s = std::make_unique<State>();
    s->dir = dir;

    const auto manifest_path = dir / manifest_name;
    const ManifestReader r(manifest_path);
    s->manifest = read_manifest(manifest_path);
    check_manifest_header(r, s->manifest);
    s->entries = read_entries(r, s->manifest, s->fixed);

    check_files(dir, s->entries);

    const Entry& pack = s->fixed_entry(fixed_pack);
    check_header_checksum(dir / pack.name, pack);
    s->pack = std::make_unique<DevicePack>(DevicePack::open(dir / pack.name));
    check_version_major(s->pack->metadata(), "ttiom-pack", pack);
    const Entry& coded = s->fixed_entry(fixed_coded);
    check_header_checksum(dir / coded.name, coded);
    s->coded_pack = std::make_unique<CodedPack>(CodedPack::open(dir / coded.name, *s->pack));
    check_version_major(s->coded_pack->metadata(), "ttiom-coded", coded);
    check_coded_sources(r, s->manifest, s->fixed[fixed_coded], s->fixed[fixed_pack]);
    const Entry& engram = s->fixed_entry(fixed_engram);
    check_header_checksum(dir / engram.name, engram);
    s->engram = std::make_unique<EngramFile>(EngramFile::open(dir / engram.name));
    check_version_major(s->engram->metadata(), "ttiom-engram", engram);

    s->ista = std::make_unique<IstaGguf>(dir, host_variants);

    s->embedding = &check_pack_shape(*s->pack, shape);
    check_coded_shape(*s->coded_pack, shape);
    check_ista_shape(*s->ista, shape);

    check_profile(dir / profile_name, s->fixed_entry(fixed_profile), shape);

    // The Host Pack last, as verify.py checks it: its checks need the shape and the shards' entries checked first.
    if (s->fixed[fixed_host] < s->entries.size()) {
        const Entry& host = s->fixed_entry(fixed_host);
        check_header_checksum(dir / host.name, host);
        s->host_pack =
            std::make_unique<HostPack>(HostPack::open(dir / host.name, *s->pack, shape.hidden, shape.intermediate));
        check_version_major(s->host_pack->metadata(), "ttiom-host", host);
        check_host_sources(*s->host_pack, s->entries, s->fixed);
    }
    return ModelDir(std::move(s));
}

void ModelDir::verify_full(
    unsigned threads, const std::function<void(std::string_view file, double done)>& progress) const {
    const State& s = *state_;
    const std::size_t pack_file = s.fixed[fixed_pack], engram_file = s.fixed[fixed_engram],
                      coded_file = s.fixed[fixed_coded],
                      host_file = s.fixed[fixed_host];  // host: entries.size() if none
    std::vector<std::size_t> ttiom_files{pack_file, engram_file, coded_file};
    if (s.host_pack) {
        ttiom_files.push_back(host_file);
    }

    // One range to hash and compare: a tensor, a whole file or an extra entry's header.
    struct Item {
        std::size_t file;    // index into s.entries
        std::string tensor;  // empty: the manifest's checksum
        std::uint64_t offset, size;
        Checksum expected;
    };
    // One piece of an item.
    struct Task {
        std::size_t item, piece;
        std::uint64_t offset, size;
    };

    check_files(s.dir, s.entries);
    std::vector<std::uint64_t> total(s.entries.size(), 0), done(s.entries.size(), 0);
    std::vector<Item> items;
    for (const PackTensor& t : s.pack->tensors()) {
        items.push_back({pack_file, t.name, t.bytes.offset, t.bytes.size, t.checksum});
    }
    for (const CodedMatrix& t : s.coded_pack->tensors()) {
        items.push_back({coded_file, t.name, t.bytes.offset, t.bytes.size, t.checksum});
    }
    if (s.host_pack) {  // each record's rec(L) bytes, not its padding (§ Full check)
        const HostPack& h = *s.host_pack;
        for (int l = 0; l < h.layers(); ++l) {
            for (int e = 0; e < h.experts(); ++e) {
                const FileRange r = h.record(l, e);
                items.push_back({host_file, h.name(l, e), r.offset, r.size, h.checksum(l, e)});
            }
        }
    }
    const auto& engram_meta = s.engram->metadata();
    const auto engram_sums = engram_meta.get_array<std::uint64_t>("ttiom-engram.tensor.checksum");
    for (std::size_t i = 0; i < engram_meta.tensors().size() && 2 * i + 1 < engram_sums.size(); ++i) {
        const auto& t = engram_meta.tensors()[i];
        items.push_back({engram_file, t.name, t.offset, t.size, Checksum{engram_sums[2 * i], engram_sums[2 * i + 1]}});
    }
    for (std::size_t f = 0; f < s.entries.size(); ++f) {
        const Entry& e = s.entries[f];
        if (std::find(ttiom_files.begin(), ttiom_files.end(), f) != ttiom_files.end()) {
            total[f] += e.header_bytes;  // hashed below, before the items
        } else {
            items.push_back({f, {}, 0, e.covers_header ? e.header_bytes : e.size, e.checksum});
        }
    }
    std::vector<Task> tasks;
    std::vector<std::vector<Checksum>> digests(items.size());
    std::vector<std::size_t> remaining(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        const Item& item = items[i];
        total[item.file] += item.size;
        const std::uint64_t pieces =
            std::max<std::uint64_t>(1, (item.size + checksum_piece_bytes - 1) / checksum_piece_bytes);
        for (std::uint64_t p = 0; p < pieces; ++p) {
            const std::uint64_t offset = p * checksum_piece_bytes;
            tasks.push_back({i, p, item.offset + offset, std::min(checksum_piece_bytes, item.size - offset)});
        }
        digests[i].resize(pieces);
        remaining[i] = pieces;
    }

    const auto report = [&](std::size_t file) {
        if (progress) {
            const double fraction =
                total[file] == 0 ? 1.0 : static_cast<double>(done[file]) / static_cast<double>(total[file]);
            progress(s.entries[file].name, fraction);
        }
    };
    for (const std::size_t f : ttiom_files) {
        check_header_checksum(s.dir / s.entries[f].name, s.entries[f]);
        done[f] += s.entries[f].header_bytes;
        report(f);
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::mutex mutex;  // guards digests, remaining, done, error and the progress calls
    std::exception_ptr error;
    const auto work = [&] {
        std::vector<std::optional<io::DirectReader>> readers(s.entries.size());
        io::AlignedBuffer buf;
        try {
            while (!stop.load()) {
                const std::size_t index = next.fetch_add(1);
                if (index >= tasks.size()) {
                    break;
                }
                const Task& task = tasks[index];
                const Item& item = items[task.item];
                auto& reader = readers[item.file];
                if (!reader) {
                    reader.emplace(s.dir / s.entries[item.file].name);
                }
                const Checksum digest = checksum(*reader, task.offset, task.size, buf);

                const std::lock_guard lock(mutex);
                if (stop.load()) {
                    break;
                }
                digests[task.item][task.piece] = digest;
                done[item.file] += task.size;
                if (--remaining[task.item] == 0) {
                    const Checksum found = combine_pieces(digests[task.item]);
                    if (found != item.expected) {
                        const auto path = s.dir / s.entries[item.file].name;
                        if (!item.tensor.empty()) {
                            throw LoadError(
                                path,
                                "tensor " + item.tensor + ": checksum " + found.hex() + ", expected " +
                                    item.expected.hex());
                        }
                        if (s.entries[item.file].covers_header) {
                            throw LoadError(
                                path,
                                "header [0, " + std::to_string(item.size) + ") checksum " + found.hex() +
                                    " does not match the manifest's " + item.expected.hex());
                        }
                        throw LoadError(path, "checksum " + found.hex() + ", manifest " + item.expected.hex());
                    }
                }
                // A file's last bytes are those of an item's last piece, compared above.
                if (task.size > 0) {
                    report(item.file);
                }
            }
        } catch (...) {
            const std::lock_guard lock(mutex);
            if (!error) {
                error = std::current_exception();
            }
            stop.store(true);
        }
    };

    if (threads == 0) {
        threads = std::max(1u, std::thread::hardware_concurrency());
    }
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, std::max<std::size_t>(1, tasks.size())));
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) {
        workers.emplace_back(work);
    }
    for (auto& w : workers) {
        w.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }
    for (std::size_t f = 0; f < s.entries.size(); ++f) {
        if (total[f] == 0) {
            report(f);
        }
    }
}

const nlohmann::json& ModelDir::manifest() const { return state_->manifest; }
std::filesystem::path ModelDir::shipped_profile() const { return state_->dir / profile_name; }
std::filesystem::path ModelDir::learned_profile() const { return state_->dir / learned_name; }
const DevicePack& ModelDir::device_pack() const { return *state_->pack; }

const CodedPack& ModelDir::coded_pack() const { return *state_->coded_pack; }
bool ModelDir::has_host_pack() const { return state_->host_pack != nullptr; }
const HostPack& ModelDir::host_pack() const {
    if (!state_->host_pack) {
        throw LoadError(state_->dir / host_name, "not in manifest.json; run ttiom-convert host-pack");
    }
    return *state_->host_pack;
}
const IstaGguf& ModelDir::ista() const { return *state_->ista; }
const EngramFile& ModelDir::engram() const { return *state_->engram; }
const PackTensor& ModelDir::embedding() const { return *state_->embedding; }

}  // namespace ttiom
