// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's SSD Tier in the engine (006-CACHE/SSD-READS) through Engine with FakeBackend in process
// (support/engine_harness.hpp): real files under a per-case temp dir, read by FakeBackend's delayed pread reader
// (fake.cache_read_ms). A FakeBackend row depends only on (p, x, g), so a restored run's ids equal a cold run's exactly
// when R and the sample counts are right. Expected positions come from the object files' names (docs/formats.md
// § Prompt Cache files).

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp
#include <unistd.h>  // geteuid

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "../prompt_cache/ssd_support.hpp"
#include "engine/prompt_cache.hpp"
#include "support/engine_harness.hpp"

using nlohmann::json;
using ttiom::test::engine::EngineHarness;
namespace fs = std::filesystem;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        std::string tmpl = (fs::temp_directory_path() / "ttiom-cache-ssd-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        path = tmpl;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// n byte ids, the k-th byte 'a' + (k·7 + salt) mod 26: ids 3 + byte.
Ids prompt_of(std::size_t n, std::size_t salt = 0) {
    Ids ids(n);
    for (std::size_t k = 0; k < n; ++k) {
        ids[k] = 3 + 'a' + static_cast<std::int32_t>((k * 7 + salt) % 26);
    }
    return ids;
}

Ids cat(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

json gen(const std::string& id, const Ids& tokens, std::int64_t max_tokens) {
    return {{"type", "generate"}, {"id", id}, {"tokens", tokens}, {"max_tokens", max_tokens}, {"temperature", 0}};
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

json final_of(const Lines& out, const std::string& id) {
    const Lines f = of(out, "final", id);
    REQUIRE(f.size() == 1);
    return f[0];
}

json cache_of(const Lines& out, const std::string& id) {
    const Lines p = of(out, "progress", id);
    REQUIRE_FALSE(p.empty());
    REQUIRE(p[0].contains("cache"));
    return p[0].at("cache");
}

Ids token_ids(const Lines& out, const std::string& id) {
    Ids ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

Lines warnings(const Lines& err, std::string_view code) {
    Lines out;
    std::copy_if(err.begin(), err.end(), std::back_inserter(out), [&](const json& e) {
        return e.at("type") == "warning" && e.at("code") == code;
    });
    return out;
}

Lines diags(const Lines& err, std::string_view key) {
    Lines out;
    std::copy_if(err.begin(), err.end(), std::back_inserter(out), [&](const json& e) {
        return e.at("type") == "diag" && e.contains(key);
    });
    return out;
}

std::string dirs_set(const std::vector<fs::path>& dirs) {
    json a = json::array();
    for (const fs::path& d : dirs) {
        a.push_back({{"path", d.string()}, {"max_gib", 1}});
    }
    return "prompt_cache.ssd.dirs=" + a.dump();
}

std::vector<std::string> sets_for(const fs::path& dir, std::vector<std::string> extra = {}) {
    std::vector<std::string> out{"fake.eos_after=-1", "fake.step_ms=0", dirs_set({dir})};
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

// An engine serving requests one at a time, each sent after the previous final.
struct Live {
    std::unique_ptr<EngineHarness> h;
    explicit Live(const std::vector<std::string>& sets) : h(std::make_unique<EngineHarness>(sets)) { h->start(); }
    explicit Live(std::unique_ptr<EngineHarness> started) : h(std::move(started)) {}
    json run(const json& request) {
        const std::string id = request.at("id");
        h->send(request);
        REQUIRE(h->out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
        return final_of(h->out().lines(), id);
    }
    Ids ids(const std::string& id) { return token_ids(h->out().lines(), id); }
    int close() {
        h->close();
        return h->join();
    }
};

struct ObjectFile {
    fs::path path;
    bool point;
    std::int64_t position;
};

// The object files under dir, by kind then position.
std::vector<ObjectFile> objects(const fs::path& dir) {
    std::vector<ObjectFile> out;
    if (!fs::exists(dir)) {
        return out;
    }
    for (const auto& e : fs::recursive_directory_iterator(dir)) {
        const std::string ext = e.path().extension().string();
        if (ext != ".blk" && ext != ".pt") {
            continue;
        }
        const std::string name = e.path().stem().string();  // <key>-<position>-<bytes>
        const std::size_t a = name.find('-'), b = name.find('-', a + 1);
        out.push_back({e.path(), ext == ".pt", std::stoll(name.substr(a + 1, b - a - 1))});
    }
    std::sort(out.begin(), out.end(), [](const ObjectFile& x, const ObjectFile& y) {
        return x.point != y.point ? !x.point : x.position < y.position;
    });
    return out;
}

std::int64_t deepest_point(const fs::path& dir, std::int64_t below) {
    std::int64_t best = 0;
    for (const ObjectFile& o : objects(dir)) {
        if (o.point && o.position < below) {
            best = std::max(best, o.position);
        }
    }
    return best;
}

const Ids A = prompt_of(3000);
const Ids side = prompt_of(1200, 11);
const Ids more = prompt_of(40, 5);

// Engine 1 over dir: A (8 tokens), then EOF. Returns the follow-up prompt F = A + its ids + more.
Ids prime(const fs::path& dir) {
    Live e(sets_for(dir));
    e.run(gen("a", A, 8));
    const Ids f = cat(cat(A, e.ids("a")), more);
    CHECK(e.close() == 0);
    return f;
}

// The follow-up's host restore and ids in an engine of its own (its own dir): A, a side Request displacing its
// Session, then F.
struct Reference {
    std::int64_t cached;
    Ids ids;
    std::string finish;
};
Reference reference(const Ids& f) {
    TempDir own;
    Live e(sets_for(own.path / "pc"));
    e.run(gen("a", A, 8));
    e.run(gen("s", side, 4));
    const json fin = e.run(gen("f", f, 8));
    Reference r{
        .cached = fin.at("cached_tokens").get<std::int64_t>(), .ids = e.ids("f"), .finish = fin.at("finish_reason")};
    CHECK(e.close() == 0);
    return r;
}

// The follow-up's ids in a fresh engine with the Prompt Cache off.
Ids cold(const Ids& f) {
    Live e({"fake.eos_after=-1", "fake.step_ms=0", "prompt_cache.host.mib=0"});
    e.run(gen("f", f, 8));
    CHECK(e.close() == 0);
    return e.ids("f");
}

// A thread stopped in enter() until open(); wait_entered() is the test's sync point.
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false, opened = false;
    void enter() {
        std::unique_lock lock(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lock, [&] { return opened; });
    }
    bool wait_entered() {
        std::unique_lock lock(mu);
        return cv.wait_for(lock, std::chrono::seconds(10), [&] { return entered; });
    }
    void open() {
        const std::lock_guard lock(mu);
        opened = true;
        cv.notify_all();
    }
};

// Forwards to a reader the test owns, so it outlives the PromptCache's.
struct ForwardReader final : ttiom::prompt_cache::ObjectReader {
    ttiom::prompt_cache::ObjectReader& to;
    explicit ForwardReader(ttiom::prompt_cache::ObjectReader& r) : to(r) {}
    std::uint64_t read(
        const fs::path& file, std::uint64_t offset, std::span<std::byte> dst, std::function<void(bool)> done) override {
        return to.read(file, offset, dst, std::move(done));
    }
    void cancel(std::uint64_t ticket) override { to.cancel(ticket); }
};

}  // namespace

TEST_SUITE("cache_ssd") {
    TEST_CASE("cache_ssd: without dirs no read interface, no ssd in ready; cache bytes 0; the cache off creates none") {
        TempDir tmp;
        {  // dirs set, the Prompt Cache off (Reproducible Mode without prompt_cache.reproducible): nothing created
            Live off({"fake.eos_after=-1", "reproducible=true", dirs_set({tmp.path / "pc"})});
            off.run(gen("a", prompt_of(1500), 4));
            CHECK(off.close() == 0);
            CHECK_FALSE(off.h->engine().prompt_cache_reads().has_value());
            CHECK(fs::is_empty(tmp.path));
        }
        Live e({"fake.eos_after=-1"});
        const json f = e.run(gen("a", prompt_of(1500), 4));
        CHECK(e.close() == 0);
        CHECK_FALSE(e.h->engine().prompt_cache_reads().has_value());
        const Lines err = e.h->err().lines();
        const Lines ready = of(err, "ready");
        REQUIRE(ready.size() == 1);
        CHECK_FALSE(ready[0].at("prompt_cache").contains("ssd"));
        CHECK(diags(err, "prompt_cache_flush").empty());
        CHECK(f.at("stats").at("ssd_cache_bytes") == 0);
        for (const auto& [phase, p] : f.at("timings").at("breakdown").items()) {
            CAPTURE(phase);
            CHECK(p.at("ssd_cache_bytes") == 0);
        }
    }

    TEST_CASE(
        "cache_ssd: a dir that cannot be created warns prompt_cache_dir_unusable; the engine serves with the rest") {
        TempDir tmp;
        std::ofstream(tmp.path / "file") << "x";
        Live e({"fake.eos_after=-1", dirs_set({tmp.path / "file" / "pc", tmp.path / "good"})});
        e.run(gen("a", prompt_of(1500), 4));
        const json stats = e.run({{"type", "cache.stats"}, {"id", "s"}});
        CHECK(e.close() == 0);
        REQUIRE(stats.at("finish_reason") == "done");
        const json tier = stats.at("result").at("tiers").at("ssd");
        CHECK(tier.at("capacity_bytes") == 1073741824);
        REQUIRE(tier.at("dirs").size() == 1);
        CHECK(tier.at("dirs")[0].at("path") == fs::canonical(tmp.path / "good").string());
        CHECK(tier.at("dirs")[0].at("capacity_bytes") == 1073741824);
        const Lines err = e.h->err().lines();
        const Lines w = warnings(err, "prompt_cache_dir_unusable");
        REQUIRE(w.size() == 1);
        CHECK(w[0].at("message").get<std::string>().find((tmp.path / "file" / "pc").string()) != std::string::npos);
        const json ssd = of(err, "ready").at(0).at("prompt_cache").at("ssd");
        REQUIRE(ssd.at("dirs").size() == 1);
        CHECK(ssd.at("dirs")[0].at("path") == fs::canonical(tmp.path / "good").string());
        CHECK(ssd.at("bytes") == 1073741824);
        CHECK((fs::status(tmp.path / "good").permissions() & fs::perms::all) == fs::perms::owner_all);
    }

    TEST_CASE("cache_ssd: a restarted engine restores from SSD as the host restore did; the flush at EOF") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const auto t0 = std::chrono::steady_clock::now();
        Live e1(sets_for(dir));
        e1.run(gen("a", A, 8));
        const Ids f = cat(cat(A, e1.ids("a")), more);
        CHECK(e1.close() == 0);
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5));  // the flush, not the 30 s idle
        const Lines flush = diags(e1.h->err().lines(), "prompt_cache_flush");
        REQUIRE(flush.size() == 1);
        CHECK(flush[0].at("prompt_cache_flush").at("objects").get<std::int64_t>() > 0);
        const std::int64_t end_point = deepest_point(dir, 1 << 30);
        CHECK(end_point > static_cast<std::int64_t>(A.size()));  // the end-of-generation point is on disk

        const Reference ref = reference(f);
        Live e2(sets_for(dir));
        const json fin = e2.run(gen("f", f, 8));
        CHECK(e2.close() == 0);
        const json c = cache_of(e2.h->out().lines(), "f");
        CHECK(c.at("tier") == "ssd");
        CHECK(fin.at("cached_tokens") == ref.cached);
        CHECK(fin.at("cached_tokens") == end_point);
        CHECK(e2.ids("f") == ref.ids);
        CHECK(warnings(e2.h->err().lines(), "prompt_cache_read_failed").empty());
        const auto reads = e2.h->engine().prompt_cache_reads();
        REQUIRE(reads.has_value());
        CHECK_FALSE(reads->empty());
    }

    TEST_CASE("cache_ssd: a Request queued before ready restores from SSD at admission") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const Ids f = prime(dir);
        const Reference ref = reference(f);
        auto h = std::make_unique<EngineHarness>(sets_for(dir));
        REQUIRE(h->queue({gen("f", f, 8)}));
        h->start();
        Live e2(std::move(h));
        REQUIRE(e2.h->out().wait_for([&](const Lines& out) { return !of(out, "final", "f").empty(); }));
        CHECK(e2.close() == 0);
        const Lines out = e2.h->out().lines();
        CHECK(cache_of(out, "f").at("tier") == "ssd");
        CHECK(final_of(out, "f").at("cached_tokens") == ref.cached);
        CHECK(e2.ids("f") == ref.ids);
    }

    TEST_CASE("cache_ssd: a bad object is a miss: the restore from the deepest point before it, one warning") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const Ids f = prime(dir);
        const Ids want = cold(f);
        const std::vector<ObjectFile> files = objects(dir);
        const auto block_at = [&](std::int64_t p) {
            const auto it = std::find_if(
                files.begin(), files.end(), [&](const ObjectFile& o) { return !o.point && o.position == p; });
            REQUIRE(it != files.end());
            return *it;
        };
        const ObjectFile end_point = files.back();  // the deepest point
        REQUIRE(end_point.point);
        struct Case {
            const char* name;
            const char* cause;
            std::vector<std::string> extra;
        };
        for (const Case& k :
             {Case{"corrupt", "corrupt", {"fake.step_ms=50"}},
              Case{"truncated", "corrupt", {"fake.step_ms=50"}},  // the size check: st_size != expected
              Case{"deleted", "missing", {}},
              Case{"timeout", "timeout or no room", {"step_timeout_ms=1000", "fake.cache_read_ms=2000"}}}) {
            const std::string name = k.name;
            CAPTURE(name);
            TempDir copy;
            const fs::path d = copy.path / "pc";
            fs::copy(dir, d, fs::copy_options::recursive);
            const auto at = [&](const ObjectFile& o) { return d / fs::relative(o.path, dir); };
            std::optional<fs::path> gone;
            std::int64_t expected = 0;
            if (name == "corrupt") {
                const fs::path p = at(block_at(1024));
                std::fstream file(p, std::ios::in | std::ios::out | std::ios::binary);
                file.seekg(5000);
                char c = 0;
                file.read(&c, 1);
                file.seekp(5000);
                c = static_cast<char>(c ^ 0x40);
                file.write(&c, 1);
                gone = p;
                expected = deepest_point(dir, 1024);
            } else if (name == "truncated") {
                const fs::path p = at(end_point);
                fs::resize_file(p, fs::file_size(p) - 4096);
                gone = p;
                expected = deepest_point(dir, end_point.position);
            } else if (name == "deleted") {
                expected = deepest_point(dir, end_point.position);
            }
            Live e(sets_for(d, k.extra));
            if (name == "deleted") {  // after the startup scan, which builds the index from the names
                REQUIRE(e.h->err().wait_for([](const Lines& err) { return !of(err, "ready").empty(); }));
                fs::remove(at(end_point));
            }
            e.h->send(gen("f", f, 8));
            if (gone) {  // deleted while the Request runs (fake.step_ms), before its own save can write it again
                REQUIRE(e.h->err().wait_for(
                    [](const Lines& err) { return !warnings(err, "prompt_cache_read_failed").empty(); }));
                bool absent = false;
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!(absent = !fs::exists(*gone)) && std::chrono::steady_clock::now() < until &&
                       of(e.h->out().lines(), "final", "f").empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                CHECK(absent);
            }
            REQUIRE(e.h->out().wait_for([](const Lines& out) { return !of(out, "final", "f").empty(); }));
            const json fin = final_of(e.h->out().lines(), "f");
            CHECK(e.close() == 0);
            const Lines w = warnings(e.h->err().lines(), "prompt_cache_read_failed");
            REQUIRE(w.size() == 1);
            const std::string message = w[0].at("message");
            CAPTURE(message);
            CHECK(message.find(std::string("(") + k.cause + ")") != std::string::npos);
            CHECK(fin.at("cached_tokens") == expected);
            CHECK(fin.at("finish_reason") == "length");
            CHECK(e.ids("f") == want);
        }
    }

    TEST_CASE("cache_ssd: a failing exit flushes nothing; a restarted engine serves with what was written") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        prime(dir);
        Live e1(sets_for(dir, {"fake.throw_at_step=3"}));
        e1.h->send(gen("b", prompt_of(2000, 3), 8));
        e1.h->close();
        CHECK(e1.h->join() == 4);
        CHECK(diags(e1.h->err().lines(), "prompt_cache_flush").empty());
        Live e2(sets_for(dir));
        e2.run(gen("f", cat(A, more), 4));
        CHECK(e2.close() == 0);
        CHECK(of(e2.h->err().lines(), "error").empty());
    }

    TEST_CASE(
        "cache_ssd: arrival prefetch: at an idle engine the restore waits for the reads; behind a run it does not") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const Ids f = prime(dir);
        const std::int64_t end_point = deepest_point(dir, 1 << 30);
        {
            Live e(sets_for(dir, {"fake.cache_read_ms=100"}));
            const json fin = e.run(gen("f", f, 4));
            CHECK(e.close() == 0);
            const json c = cache_of(e.h->out().lines(), "f");
            CHECK(c.at("tier") == "ssd");
            CHECK(fin.at("cached_tokens") == end_point);
            CHECK(c.at("restore_ms").get<double>() >= 5 * 100);  // its reads waited for
        }
        Live e(sets_for(dir, {"fake.cache_read_ms=100", "fake.step_ms=100"}));
        e.h->send(gen("b", prompt_of(64, 9), 20));  // >= 2 s of steps: 21 at 100 ms
        REQUIRE(e.h->out().wait_for([](const Lines& out) { return !of(out, "progress", "b").empty(); }));
        const json fin = e.run(gen("f", f, 4));
        CHECK(e.close() == 0);
        const json c = cache_of(e.h->out().lines(), "f");
        CHECK(c.at("tier") == "ssd");
        CHECK(fin.at("cached_tokens") == end_point);
        CHECK(c.at("restore_ms").get<double>() < 100);
        CHECK(warnings(e.h->err().lines(), "prompt_cache_read_failed").empty());
    }

    TEST_CASE("cache_ssd: a queued Request's prefetched chain is held until its admission, each object read once") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const Ids f = prime(dir);
        const std::int64_t end_point = deepest_point(dir, 1 << 30);
        // 1 MiB of host pool: the chain (~0.4 MB) beside the running Request's own saves (~0.8 MB) does not fit.
        Live e(sets_for(dir, {"prompt_cache.host.mib=1", "fake.cache_read_ms=20", "fake.step_ms=50"}));
        e.h->send(gen("r", prompt_of(8000, 13), 8));
        REQUIRE(e.h->out().wait_for([](const Lines& out) { return !of(out, "progress", "r").empty(); }));
        const json fin = e.run(gen("f", f, 4));
        CHECK(e.close() == 0);
        const json c = cache_of(e.h->out().lines(), "f");
        CHECK(c.at("tier") == "ssd");
        CHECK(fin.at("cached_tokens") == end_point);
        const Ids want = cold(f);
        CHECK(e.ids("f") == Ids(want.begin(), want.begin() + 4));
        const auto reads = e.h->engine().prompt_cache_reads();
        REQUIRE(reads.has_value());
        std::vector<fs::path> headers;
        for (const auto& [file, offset] : *reads) {
            if (offset == 0) {
                headers.push_back(file);
            }
        }
        std::sort(headers.begin(), headers.end());
        CHECK(std::adjacent_find(headers.begin(), headers.end()) == headers.end());  // no object read twice
        CHECK_FALSE(headers.empty());
    }

    // SSD-STORE R2-1: a Hold is freed only after the fetch's cancel returned or its done ran (run under asan, tsan).
    TEST_CASE(
        "cache_ssd: a queued Request with reads in flight cancelled, or dropped by request_stop; the next serves") {
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        const Ids f = prime(dir);
        const std::int64_t end_point = deepest_point(dir, 1 << 30);
        Live e(sets_for(dir, {"fake.cache_read_ms=200", "fake.step_ms=50"}));
        e.h->send(gen("b", prompt_of(64, 9), 12));
        REQUIRE(e.h->out().wait_for([](const Lines& out) { return !of(out, "progress", "b").empty(); }));
        e.h->send(gen("f1", f, 4));
        e.h->send(json{{"type", "cancel"}, {"id", "f1"}});
        REQUIRE(e.h->out().wait_for([](const Lines& out) { return !of(out, "final", "f1").empty(); }));
        CHECK(final_of(e.h->out().lines(), "f1").at("finish_reason") == "cancel");
        const json fin = e.run(gen("f2", f, 4));
        CHECK(cache_of(e.h->out().lines(), "f2").at("tier") == "ssd");
        CHECK(fin.at("cached_tokens") == end_point);
        CHECK(e.close() == 0);
        CHECK(of(e.h->err().lines(), "error").empty());

        Live e3(sets_for(dir, {"fake.cache_read_ms=200", "fake.step_ms=50"}));
        e3.h->send(gen("b3", prompt_of(64, 2), 12));
        REQUIRE(e3.h->out().wait_for([](const Lines& out) { return !of(out, "progress", "b3").empty(); }));
        e3.h->send(gen("f3", f, 4));                               // a fresh engine: its chain is read from SSD
        e3.h->send(json{{"type", "cancel"}, {"id", "sentinel"}});  // its unknown_cancel: f3 has been queued
        REQUIRE(e3.h->err().wait_for([](const Lines& err) { return !warnings(err, "unknown_cancel").empty(); }));
        e3.h->engine().request_stop();
        CHECK(e3.h->join() == 0);
        CHECK(final_of(e3.h->out().lines(), "f3").at("finish_reason") == "cancel");
        CHECK(of(e3.h->err().lines(), "error").empty());
    }

    // SSD-STORE R2-1 at the PromptCache/Prefetch seam (SSD-READS R1-1): close_ssd's Tier destruction joins the writer
    // before it cancels the fetches, so a Prefetch destroyed on another thread meanwhile must wait for it; freeing
    // its Hold then would let a read completing in that window attach into freed memory. The writer is held in a
    // write failure's warning (the tmp dir made read-only) to keep the window open.
    TEST_CASE("cache_ssd: a Prefetch destroyed while close_ssd runs frees its Hold only after the Tier is gone") {
        namespace pc = ttiom::prompt_cache;
        using ttiom::engine::detail::Prefetch;
        using ttiom::engine::detail::PromptCache;
        if (::geteuid() == 0) {
            MESSAGE("skipped as root: a read-only dir does not stop root's writes");
            return;
        }
        TempDir tmp;
        const fs::path dir = tmp.path / "pc";
        fs::create_directories(dir);
        Gate writer;
        const auto options = [&] {
            return PromptCache::Options{
                .host_bytes = 64u << 20,
                .ns = pc::test::test_ns(),
                .retention = {.min_tokens = 0},
                .warn = [&](std::string_view code, std::string_view) {
                    if (code == "prompt_cache_write_failed") {
                        writer.enter();
                    }
                }};
        };
        const PromptCache::SsdSettings ssd{
            .dirs = {{.path = fs::canonical(dir), .max_bytes = 1u << 30}}, .write_bytes_per_s = 1e12};
        const auto commit = [](pc::Store& s, const Ids& ids) {
            const pc::Chain c(s.ns(), ids);
            const auto R = static_cast<std::int32_t>(ids.size());
            pc::Turn t{
                .id = "e" + std::to_string(ids[0]),
                .chain = &c,
                .history_end = R,
                .prompt_tokens = R,
                .kv_tokens = R,
                .points = {{.position = R, .kind = pc::PointKind::prompt_end}}};
            for (const pc::ObjectKind k : {pc::ObjectKind::block, pc::ObjectKind::point}) {
                auto b = s.allocate(4096);
                REQUIRE(b.has_value());
                t.objects.push_back({.kind = k, .position = R, .payload = std::move(*b)});
            }
            s.commit(std::move(t));
        };
        const Ids chain = prompt_of(512);
        {
            PromptCache first(options(), {});
            first.open_ssd(ssd, std::make_unique<pc::PreadReader>());
            REQUIRE(first.ssd_open());
            commit(*first.store(), chain);
            first.flush_ssd();
            first.close_ssd();
        }
        pc::test::DeferReader reads;
        reads.defer_cancel = true;
        PromptCache second(options(), {});
        second.open_ssd(ssd, std::make_unique<ForwardReader>(reads));
        REQUIRE(second.ssd_open());
        std::shared_ptr<Prefetch> p = second.prefetch(cat(chain, more));  // a prompt past the stored point
        REQUIRE(p != nullptr);
        {
            const std::lock_guard lock(reads.mu);
            REQUIRE_FALSE(reads.held.empty());  // started, held by the reader
        }
        const fs::path tmp_dir = dir / pc::test::test_ns().hex() / "tmp";
        fs::permissions(tmp_dir, fs::perms::owner_read | fs::perms::owner_exec);
        commit(*second.store(), prompt_of(512, 3));  // its Block is written at once: the write fails
        REQUIRE(writer.wait_entered());

        std::atomic<bool> closed{false}, destroyed{false}, closed_first{false};
        std::thread closer([&] {
            second.close_ssd();
            closed = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));  // close_ssd is in the writer's join
        std::thread destroyer([&] {
            p.reset();
            closed_first = closed.load();
            destroyed = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const bool early = destroyed.load();
        CHECK_FALSE(early);  // waits for the Tier's destruction
        if (!early) {
            reads.release();  // the reads complete into the Hold, which is still alive
            writer.open();
        } else {  // freed already: let the Tier cancel the fetch first, so the reads end without touching it
            writer.open();
            for (int i = 0; i < 10000; ++i) {
                {
                    const std::lock_guard lock(reads.mu);
                    if (!reads.cancelled.empty()) {
                        break;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            reads.release();
        }
        closer.join();
        destroyer.join();
        CHECK(closed_first.load());
        fs::permissions(tmp_dir, fs::perms::owner_all);
    }
}
