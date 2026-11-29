// SPDX-License-Identifier: Apache-2.0

// 006-CACHE/CACHE-API, suite cache_api_e2e: the Harness API end to end on build/ttiom --fake-backend (one token per
// byte), in chat mode on /v1/responses: the Epic's Subtask cut and fork-delete criteria, and the Entry's head and TTL.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <ctime>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "e2e_helpers.hpp"
#include "run_fixture.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::Clock;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::slack;
using ttiom::test::server::wait_healthy;

namespace {

const std::string cache_path = "/v1/ttiom/cache";

// The engine keys: a small min_tokens and orphan TTL, and an explicit host Tier (the fake backend has no ledger).
struct Engine : InProcess {
    Engine() :
        InProcess(
            {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.traffic=all"},
            {"prompt_cache.min_tokens=256", "prompt_cache.orphan_ttl=1", "prompt_cache.host.mib=256"},
            false) {
        wait_healthy(port());
    }
    ClientResponse send(const std::string& method, const std::string& path, const json& body = nullptr) {
        return roundtrip(port(), request(method, path, body.is_null() ? "" : body.dump()));
    }
    json ok(const std::string& method, const std::string& path, const json& body = nullptr) {
        const ClientResponse r = send(method, path, body);
        CAPTURE(r.raw);
        REQUIRE(r.status == 200);
        return json::parse(r.body);
    }
    // A bound turn returns once its render check is answered too: the check may save a Restore Point, which would
    // change the Entry under a GET that follows.
    json respond(const json& body) {
        json r = ok("POST", "/v1/responses", body);
        if (body.contains("ttiom:cache")) {
            wait_check();
        }
        return r;
    }
    // Until the last generate's id has two finals on the engine's stdout: its own and its check's.
    void wait_check() {
        const auto deadline = Clock::now() + slack(5s);
        for (;;) {
            std::string id;
            int finals = 0;
            for (const json& line : logs("engine_traffic")) {
                const json q = json::parse(line["line"].get<std::string>(), nullptr, false);
                if (!q.is_object()) {
                    continue;
                }
                if (line["dir"] == "in" && q.value("type", "") == "generate") {
                    id = q["id"];
                    finals = 0;
                } else if (line["dir"] == "out" && q.value("type", "") == "final" && q.value("id", "") == id) {
                    ++finals;
                }
            }
            if (finals >= 2) {
                return;
            }
            REQUIRE_MESSAGE(Clock::now() < deadline, "the render check of " << id << " was not answered");
            std::this_thread::sleep_for(2ms);
        }
    }
};

json user(const std::string& text) { return {{"role", "user"}, {"content", text}}; }
json system(const std::string& text) { return {{"role", "system"}, {"content", text}}; }
json assistant(const std::string& text) { return {{"type", "message"}, {"role", "assistant"}, {"content", text}}; }
json body(const json& input, const json& cache = nullptr) {
    json b{{"model", "deepseek-v4.1-flash"}, {"input", input}, {"reasoning", {{"effort", "none"}}}};
    if (!cache.is_null()) {
        b["ttiom:cache"] = cache;
    }
    return b;
}
std::string reply(const json& response) { return response.at("output").at(0).at("content").at(0).at("text"); }
std::int64_t cached(const json& response) { return response["usage"]["input_tokens_details"]["cached_tokens"]; }

// The host pool's charge of an object: round_up(bytes, 4096) (ttiom/prompt_cache/store.hpp).
std::int64_t charge(std::int64_t bytes) { return (bytes + 4095) / 4096 * 4096; }

}  // namespace

TEST_SUITE("cache_api_e2e") {
    TEST_CASE("Subtask cut: R3 restores the mark at U1, drops the subtask, and its orphans are swept") {
        Engine s;
        const std::string system_prompt(2000, 's'), u1 = "Do the task.";
        const json head = {system(system_prompt), user(u1)};
        const json mark = {{"entry", "e"}, {"marks", {1}}};  // item 1: U1

        const json r1 = s.respond(body(head, mark));
        json in2 = head;
        in2.push_back(assistant(reply(r1)));
        in2.push_back(user(std::string(3000, 't')));
        s.respond(body(in2, mark));
        // The mark's Restore Point as GET lists it after R2.
        std::int64_t mark_at = -1;
        const json e2 = s.ok("GET", cache_path + "/e");
        for (const json& point : e2["points"]) {
            if (point["kind"] == "mark") {
                CHECK(mark_at == -1);
                mark_at = point["position"];
            }
        }
        CHECK(mark_at > 2000);
        CHECK(e2["marks"] == json::array({mark_at}));  // marks and points agree

        json in3 = head;
        in3.push_back(assistant(std::string(200, 'y')));  // the subtask's summary
        const json b3 = body(in3, {{"entry", "e"}});
        const json dry = s.ok("POST", "/v1/responses/input_tokens", b3);
        CHECK(dry["input_tokens_details"]["cached_tokens"].get<std::int64_t>() >= mark_at);
        const json r3 = s.respond(b3);
        const auto answered = Clock::now();
        CHECK(cached(r3) >= mark_at);
        CHECK(r3["ttiom:cache"]["entry"] == "e");
        CHECK(r3["ttiom:cache"]["dropped_tokens"].get<std::int64_t>() > 0);

        // Only e's chain is left once the orphan sweep ran: its blocks and points, and their bytes.
        const json e = s.ok("GET", cache_path + "/e");
        std::int64_t blocks = 0, block_bytes = e["bytes"]["shared"].get<std::int64_t>() +
                                               e["bytes"]["exclusive"].get<std::int64_t>();
        std::int64_t used = 0;
        for (const json& run : e["blocks"]) {
            REQUIRE(run["tier"] == "host");
            blocks += (run["end"].get<std::int64_t>() - run["start"].get<std::int64_t>() + 511) / 512;
        }
        for (const json& point : e["points"]) {
            used += charge(point["bytes"]);
            block_bytes -= point["bytes"].get<std::int64_t>();
        }
        REQUIRE(blocks > 0);
        used += blocks * charge(block_bytes / blocks);  // Cache Blocks are of one size
        json host;
        for (;;) {
            host = s.ok("GET", cache_path)["tiers"]["host"];
            if ((host["used_bytes"] == used && host["blocks"] == blocks && host["points"] == e["points"].size()) ||
                Clock::now() - answered > slack(3s)) {  // orphan_ttl + 2 s
                break;
            }
            std::this_thread::sleep_for(50ms);
        }
        CAPTURE(e);
        CHECK(host["used_bytes"] == used);
        CHECK(host["blocks"] == blocks);
        CHECK(host["points"] == e["points"].size());
    }

    TEST_CASE("Fork delete: deleting a fork leaves its source as it was, and still restorable") {
        Engine s;
        const json head = {system(std::string(2000, 's')), user("Start.")};
        const json rp = s.respond(body(head, {{"entry", "p"}}));
        const json before = s.ok("GET", cache_path + "/p");

        const json forked = s.ok("PUT", cache_path + "/f", {{"from", "p"}});
        CHECK(forked["object"] == "ttiom.cache.entry");
        CHECK(forked["id"] == "f");
        CHECK(forked["tokens"] == before["tokens"]);
        json longer = head;
        longer.push_back(assistant(reply(rp)));
        longer.push_back(user(std::string(2000, 'f')));
        s.respond(body(longer, {{"entry", "f"}}));
        const json deleted = s.ok("DELETE", cache_path + "/f");
        CHECK(deleted["object"] == "ttiom.cache.entry.deleted");
        CHECK(deleted["deleted"] == true);

        check_error(s.send("GET", cache_path + "/f"), 404, "invalid_request_error", "cache_entry_not_found", "entry");
        const json after = s.ok("GET", cache_path + "/p");
        CHECK(after["tokens"] == before["tokens"]);
        CHECK(after["bytes"] == before["bytes"]);

        json next = head;
        next.push_back(assistant(reply(rp)));
        next.push_back(user("Go on."));
        const json r = s.respond(body(next, {{"entry", "p"}}));
        CHECK(
            cached(r) >=
            rp["usage"]["input_tokens"].get<std::int64_t>() + rp["usage"]["output_tokens"].get<std::int64_t>() - 1);
    }

    TEST_CASE("Heads and TTL: an identity-less Request leaves e alone; PUT ttl 2h; ttl null is no expiry") {
        Engine s;
        const json head = {system(std::string(1000, 's')), user("Hello.")};
        s.respond(body(head, {{"entry", "e"}}));
        const json e = s.ok("GET", cache_path + "/e");
        s.respond(body({system(std::string(1000, 's')), user("Other.")}));
        CHECK(s.ok("GET", cache_path + "/e")["tokens"] == e["tokens"]);

        const json put = s.ok("PUT", cache_path + "/e", {{"ttl", "2h"}});
        const std::int64_t want = std::time(nullptr) + 7200;
        CHECK(put["expires_at"].get<std::int64_t>() >= want - 5);
        CHECK(put["expires_at"].get<std::int64_t>() <= want + 5);

        const json r = s.respond(body(head, {{"entry", "e"}, {"ttl", nullptr}}));
        CHECK(r["ttiom:cache"]["entry"] == "e");
        CHECK(r["ttiom:cache"]["expires_at"].is_null());
        CHECK(s.ok("GET", cache_path + "/e")["expires_at"].is_null());
    }
}
