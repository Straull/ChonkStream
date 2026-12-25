// t_remote.cpp - the lock for visitors from other computers (src/server/remote.h), on this computer only: the server listens on
// 127.0.0.1 with Options::test_network, where a client that comes from 127.0.0.2 or 127.0.0.3 counts as another computer.
//
// ROUTES below is the list of all routes with their class. A route that is added to the server and not to the list fails here
// (t_server compares the sources with the table of guard.cpp, this test compares that table with the list).
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "load/json.h"
#include "runs/jobs.h"
#include "server/api.h"
#include "server/guard.h"
#include "server/hooks.h"
#include "server/remote.h"
#include "server/store.h"
#include "tools/settings.h"
#include "tools/tjson.h"
#include "tools/toolbox.h"

using namespace nc;
using remote::Visitor;

static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...) do { g_checks++; if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static const char kToken[] = "test-token-0123456789", kKey[] = "k7qm2-xvd9r-anhf4-tw3pe-b6sjz";

// ------------------------------------------------------------------------------------------------ the list
// class: public (no key), chat (the key), private (the key, the token of the page, and every option named)
struct Expect { const char* route; const char* cls; const char* options; };
static const Expect ROUTES[] = {
    {"/", "public", ""},
    {"/health", "public", ""},
    {"/metrics", "chat", ""},
    {"/v1/models", "chat", ""},
    {"/v1/models/{*}", "chat", ""},
    {"/v1/chat/completions", "chat", ""},
    {"/v1/tokenize", "chat", ""},
    {"/v1/detokenize", "chat", ""},
    {"/v1/requests", "chat", ""},
    {"/v1/requests/{id}/cancel", "chat", ""},
    {"/api/admin/vram", "private", "settings"},
    {"/api/admin/shutdown", "private", "never"},
    {"/api/sessions", "private", "snapshots"},
    {"/api/sessions/{name}", "private", "snapshots"},
    {"/api/sessions/{name}/load", "private", "snapshots"},
    {"/api/prompt-cache", "private", "snapshots"},
    {"/api/internals", "private", "never"},
    {"/api/internals/{id}", "private", "never"},
    {"/api/projects", "private", "chats"},
    {"/api/projects/{id}", "private", "chats"},
    {"/api/conversations", "private", "chats"},
    {"/api/conversations/{id}", "private", "chats"},
    {"/api/files", "private", "chats"},
    {"/api/files/{id}", "private", "chats"},
    {"/api/files/{id}/meta", "private", "chats"},
    {"/api/backup", "private", "backup"},
    {"/api/backup/restore", "private", "backup"},
    {"/api/backup/restore/{id}", "private", "backup"},
    {"/api/prompts", "private", "chats"},
    {"/api/prompts/{id}", "private", "chats"},
    {"/api/presets", "private", "chats"},
    {"/api/presets/{id}", "private", "chats"},
    {"/api/search", "private", "chats"},
    {"/api/books", "private", "chats"},
    {"/api/books/{id}", "private", "chats"},
    {"/api/books/{id}/text", "private", "chats"},
    {"/api/context/locate", "private", "folders"},
    {"/api/context/check", "private", "folders"},
    {"/api/context/read", "private", "folders"},
    {"/api/privacy/forget", "private", "chats jobs runs snapshots"},
    {"/api/privacy/release", "private", "any"},
    {"/api/privacy/retention", "private", "settings"},
    {"/api/privacy/retention/run", "private", "settings"},
    {"/api/tools", "private", "tools"},
    {"/api/tools/settings", "private", "settings"},
    {"/api/tools/call", "private", "tools"},
    {"/api/tools/untrusted/{conversation}", "private", "tools"},
    {"/api/tools/programs", "private", "never"},
    {"/api/tools/programs/{conversation}", "private", "never"},
    {"/api/tools/approvals", "private", "tools"},
    {"/api/tools/approvals/{id}", "private", "tools"},
    {"/api/tools/audit", "private", "tools"},
    {"/api/mcp/servers", "private", "mcp"},
    {"/api/mcp/approvals/{id}", "private", "mcp"},
    {"/api/retrieval/indexes", "private", "folders"},
    {"/api/retrieval/indexes/{name}", "private", "folders"},
    {"/api/retrieval/indexes/{name}/query", "private", "folders"},
    {"/api/pdf/render", "private", "tools"},
    {"/api/runs", "private", "runs"},
    {"/api/runs/{id}", "private", "runs"},
    {"/api/runs/{id}/steps/{n}", "private", "runs"},
    {"/api/runs/{id}/fork", "private", "runs jobs"},
    {"/api/replay", "private", "runs"},
    {"/api/jobs", "private", "jobs"},
    {"/api/jobs/{id}", "private", "jobs"},
    {"/api/jobs/{id}/{action}", "private", "jobs"},
    {"/api/agent", "private", "never"},
    {"/api/agent/preview", "private", "never"},
    {"/api/agent/tasks", "private", "never"},
    {"/api/agent/tasks/{id}", "private", "never"},
    {"/api/agent/tasks/{id}/{action}", "private", "never"},
};
static unsigned bits_of(const std::string& options) {
    if (options == "any") return guard::F_Any;
    if (options == "never") return guard::F_Never;
    unsigned b = 0;
    for (const remote::Family& f : remote::families()) if ((" " + options + " ").find(std::string(" ") + f.name + " ") != std::string::npos) b |= f.bit;
    return b;
}
static void test_list() {
    printf("the list of all routes\n");
    std::map<std::string, const Expect*> want;
    for (const Expect& e : ROUTES) CHECK(want.emplace(e.route, &e).second, "%s is twice in the list", e.route);
    for (const guard::RouteRule& r : guard::route_table()) {
        const auto it = want.find(r.pattern);
        CHECK(it != want.end(), "%s is a new route: give it a class in ROUTES of tests/t_remote.cpp (public, chat or private) after thinking about a visitor from another computer", r.pattern);
        if (it == want.end()) continue;
        const std::string cls = r.access == guard::Access::Private ? "private" : r.access == guard::Access::Program ? "chat" : "public";
        CHECK(cls == it->second->cls, "%s is %s, the list says %s", r.pattern, cls.c_str(), it->second->cls);
        CHECK(cls != "private" || r.family == bits_of(it->second->options), "%s needs %x, the list says %s", r.pattern, r.family, it->second->options);
        want.erase(it);
    }
    for (const auto& [p, e] : want) CHECK(false, "%s is in the list, but not in the server", p.c_str());
    const guard::RouteRule forgotten{"/api/x", "GET", guard::Access::Private, guard::Part::Hook};
    CHECK(forgotten.needs() == guard::F_Never, "a private route without a family is closed");
}

// ------------------------------------------------------------------------------------------------ the start
static void test_start() {
    printf("the start: a key is needed\n");
    remote::Options o;
    using KV = std::map<std::string, std::string>;
    CHECK(remote::configure({}, "127.0.0.1", "", o).empty() && !o.open && remote::notice({}, o).empty(), "this computer only: no key needed");
    CHECK(remote::configure({}, "::1", "short", o).empty() && !o.open, "a short key is fine on this computer");
    for (const char* h : {"0.0.0.0", "::", "192.168.1.5", "fe80::1", "127.0.0.1", "::1"}) {
        const std::string e = remote::configure(KV{{"allow-remote", "1"}, {"remote-tools", "1"}}, h, "", o);
        CHECK(e.find("no key is set") != std::string::npos && e.find("\" newkey ; $env:NC_API_KEY") != std::string::npos && e.find("t_remote.exe\" serve --allow-remote") != std::string::npos &&
                  e.find("--remote-tools") != std::string::npos && e.find("public internet") != std::string::npos, "%s without a key: %s", h, e.c_str());
        CHECK(remote::configure(KV{{"allow-remote", "1"}}, h, kKey, o).empty() && o.open && !o.opened && remote::notice({}, o).find("public internet") != std::string::npos, "%s with a key", h);
    }
    std::string e = remote::configure({}, "0.0.0.0", kKey, o);
    CHECK(e.find("--allow-remote --host 0.0.0.0") != std::string::npos && e.find(kKey) == std::string::npos, "--host alone does not open");
    CHECK(remote::configure(KV{{"remote-chats", "1"}}, "127.0.0.1", kKey, o).find("--remote-chats") != std::string::npos, "--remote-chats alone does not open");
    for (const char* k : {"", "k", "0123456789012345678", "your-api-key-goes-here-1234", "<your key goes in here>", "changeme-changeme-please", "my-password-is-long-enough", "aaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                          "abcd1234abcd1234abcd1234", "sk-1234567890abcdefghij", "a key with spaces in it 42", "cl\xC3\xA9-de-la-maison-2026-xyz", "example-key-of-the-manual-77"}) {
        CHECK(!remote::key_problem(k).empty(), "bad key accepted: %s", k);
        CHECK(strlen(k) < 2 || remote::configure(KV{{"allow-remote", "1"}}, "0.0.0.0", k, o).find(k) == std::string::npos, "the refusal shows the key %s", k);
    }
    std::set<std::string> seen;
    for (int i = 0; i < 200; i++) {
        const std::string k = remote::new_key();
        CHECK(k.size() == 29 && remote::key_problem(k).empty() && seen.insert(k).second, "new key %s: %s", k.c_str(), remote::key_problem(k).c_str());
    }
    CHECK(remote::key_problem(guard::random_secret()).empty(), "64 hexadecimal digits");
}

// ------------------------------------------------------------------------------------------------ who is it
static http::Request request(const std::string& peer, const std::string& host, std::vector<http::Header> more = {}) {
    http::Request r;
    r.method = "GET";
    r.path = "/";
    r.peer = peer;
    if (!host.empty()) r.headers.push_back({"host", host});
    for (auto& h : more) r.headers.push_back(h);
    return r;
}
static void test_who() {
    printf("this computer or another one\n");
    remote::Options shut, open;
    open.open = true;
    const std::string tok = kToken;
    struct F { const char* name; const char* value; bool other; };
    for (const F& f : {F{"x-forwarded-for", "203.0.113.9", true}, F{"x-forwarded-for", "127.0.0.1, 203.0.113.9", true}, F{"x-forwarded-for", "192.168.1.7:5000", true}, F{"x-forwarded-for", "unknown", true},
                       F{"x-forwarded-for", "127.0.0.1", false}, F{"x-forwarded-for", "::1", false}, F{"x-forwarded-for", "[::1]:80, 127.0.0.1:81", false}, F{"x-forwarded-for", "", false},
                       F{"x-real-ip", "10.0.0.4", true}, F{"cf-connecting-ip", "2001:db8::1", true}, F{"forwarded", "for=192.0.2.60;proto=http;by=127.0.0.1", true},
                       F{"forwarded", "proto=http; for=\"[2001:db8::17]:4711\"", true}, F{"forwarded", "for=127.0.0.1", false}, F{"forwarded", "for=127.0.0.1, for=198.51.100.2", true}, F{"via", "1.1 x", false}}) {
        const http::Request r = request("127.0.0.1:5000", "127.0.0.1:8080", {{f.name, f.value}});
        CHECK(remote::passed_on(r) == f.other, "%s: %s", f.name, f.value);
        CHECK(remote::visitor(r, "127.0.0.1", shut, tok) == (f.other ? Visitor::PassedOn : Visitor::Local), "not open, %s: %s", f.name, f.value);
        CHECK(remote::visitor(r, "0.0.0.0", open, tok) == (f.other ? Visitor::Remote : Visitor::Local), "open, %s: %s", f.name, f.value);
    }
    // listening on the network
    for (const char* bind : {"0.0.0.0", "::", "192.168.1.5"}) {
        CHECK(remote::visitor(request("192.168.1.7:5000", "192.168.1.5:8080"), bind, open, tok) == Visitor::Remote, "the network, %s", bind);
        CHECK(remote::visitor(request("192.168.1.7:5000", "localhost"), bind, open, tok) == Visitor::Remote, "the network, a Host that lies, %s", bind);
        CHECK(remote::visitor(request("192.168.1.7:5000", "localhost", {{"x-nc-token", tok}}), bind, open, tok) == Visitor::Remote, "the network with the token of this computer, %s", bind);
        CHECK(remote::visitor(request("::ffff:192.168.1.7:5000", "localhost"), bind, open, tok) == Visitor::Remote, "a mapped address, %s", bind);
        for (const char* h : {"localhost:8080", "127.0.0.1:8080", "[::1]:8080", "LOCALHOST", ""})
            CHECK(remote::visitor(request("127.0.0.1:5000", h), bind, open, tok) == Visitor::Local, "this computer, Host %s, %s", h, bind);
        for (const char* h : {"abc.tunnel.example", "192.168.1.5:8080", "localhost.evil.example", "127.0.0.1.evil.example"})
            CHECK(remote::visitor(request("127.0.0.1:5000", h), bind, open, tok) == Visitor::Remote, "through a tunnel, Host %s, %s", h, bind);
    }
    CHECK(remote::visitor(request("192.168.1.5:5000", "192.168.1.5"), "192.168.1.5", open, tok) == Visitor::Remote &&
              remote::visitor(request("192.168.1.5:5000", "192.168.1.5", {{"x-nc-token", tok}}), "192.168.1.5", open, tok) == Visitor::Local, "this computer through its own network address: only with the token of the file");
    // a proxy or a tunnel on this computer
    CHECK(remote::visitor(request("127.0.0.1:5000", "localhost"), "127.0.0.1", open, tok) == Visitor::Remote, "behind a proxy nobody is local");
    CHECK(remote::visitor(request("127.0.0.1:5000", "localhost", {{"x-nc-token", "test-token-0123456788"}}), "127.0.0.1", open, tok) == Visitor::Remote, "... with a wrong token");
    CHECK(remote::visitor(request("127.0.0.1:5000", "localhost", {{"x-nc-token", tok}}), "127.0.0.1", open, tok) == Visitor::Local, "... but a script with the token of the file");
    CHECK(remote::visitor(request("127.0.0.1:5000", "localhost", {{"x-nc-token", tok}, {"x-forwarded-for", "203.0.113.9"}}), "127.0.0.1", open, tok) == Visitor::Remote, "... not when it was passed on");
}

static void test_tries() {
    printf("wrong keys\n");
    remote::Tries t;
    remote::Tries::Clock::time_point now = remote::Tries::Clock::now();
    using std::chrono::seconds;
    for (int i = 1; i <= 5; i++) CHECK(t.wrong("192.0.2.1:1", "wrong" + std::to_string(i), now) == i && t.pause("192.0.2.1:2", now) == 0, "%d wrong keys are free", i);
    CHECK(t.wrong("192.0.2.1:3", "wrong5", now) == 0 && t.pause("192.0.2.1:3", now) == 0, "the same key again is not a new guess");
    int last = 0, sum = 0;
    for (int i = 6; i < 20; i++) {
        t.wrong("192.0.2.1:4", "wrong" + std::to_string(i), now);
        const int p = t.pause("192.0.2.1:5", now);
        CHECK(p >= last && p >= 1 && p <= 61, "pause %d after %d", p, i);
        last = p;
        sum += p;
        now += seconds(p);
        CHECK(t.pause("192.0.2.1:5", now) == 0, "the pause ends");
    }
    CHECK(last >= 60 && sum > 400, "up to a minute (%d, %d)", last, sum);
    CHECK(t.pause("192.0.2.2:5", now) == 0, "another address is not concerned");
    now += std::chrono::minutes(11);
    CHECK(t.wrong("192.0.2.1:4", "again", now) == 1, "forgotten after ten minutes");
    CHECK(remote::Tries::address("2001:db8:1:2:3:4:5:6:99") == remote::Tries::address("2001:db8:1:2::1:99") && remote::Tries::address("2001:db8:1:3::1:99") != remote::Tries::address("2001:db8:1:2::1:99") &&
              remote::Tries::address("::ffff:192.0.2.1:7") == "192.0.2.1", "one network of IPv6 is one address");
    CHECK(remote::Tries::address("2001:db8::5:6:7:8:1") == "2001:db8:0:0::/64" && remote::Tries::address("fe80::1:80") == "fe80:0:0:0::/64" && remote::Tries::address("::1:80") == "0:0:0:0::/64" &&
              remote::Tries::address("1::3:4:5:6:7:8:80") == "1:0:3:4::/64" && remote::Tries::address("192.0.2.1:80") == "192.0.2.1", "the first half of an address");
}

// ------------------------------------------------------------------------------------------------ real requests
struct Gen final : Generator {
    GeneratorInfo info() const override { GeneratorInfo i; i.model_id = "made-up"; return i; }
    void chat(const ChatRequest& r, TokenSink& s) override {
        const bool slow = r.messages.back().content == "slow";
        for (int i = 0; i < (slow ? 1000 : 3) && !s.cancelled(); i++) { s.content("word "); if (slow) Sleep(10); }
        Usage u;
        u.prompt_tokens = 3;
        u.completion_tokens = 3;
        s.finish(FinishReason::Stop, u);
    }
    bool can_sessions() const override { return true; }
    bool can_prompt_cache() const override { return true; }
    bool session_name_ok(const std::string&) const override { return true; }
    void sessions_list(ApiReply& a) override { a.body = "{\"data\":[]}"; }
};
struct Server {
    Gen gen;
    std::unique_ptr<ApiServer> srv;
    std::thread th;
    std::mutex mu;
    std::string logs;
    int port = 0;
    explicit Server(ApiOptions o) {
        o.http.port = 0;
        o.token = kToken;
        o.log = [this](const std::string& s) { std::lock_guard<std::mutex> g(mu); logs += s + "\n"; };
        srv.reset(new ApiServer(gen, o));
        if (const std::string e = srv->start(); !e.empty()) { printf("FATAL: %s\n", e.c_str()); exit(1); }
        port = srv->port();
        th = std::thread([this] { srv->run(); });
    }
    ~Server() { srv->stop(); th.join(); }
};
struct Answer { int status = 0; std::string head, body; double ms = 0; };
static Answer ask(int port, const char* from, const std::string& raw) {
    Answer a;
    const auto t0 = std::chrono::steady_clock::now();
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in me{}, srv{};
    me.sin_family = srv.sin_family = AF_INET;
    inet_pton(AF_INET, from, &me.sin_addr);
    inet_pton(AF_INET, "127.0.0.1", &srv.sin_addr);
    srv.sin_port = htons((u_short)port);
    DWORD tmo = 6000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&tmo, sizeof tmo);
    if (bind(s, (sockaddr*)&me, sizeof me) == 0 && connect(s, (sockaddr*)&srv, sizeof srv) == 0 && send(s, raw.data(), (int)raw.size(), 0) == (int)raw.size()) {
        std::string t;
        char b[65536];
        for (int n; (n = recv(s, b, sizeof b, 0)) > 0;) t.append(b, (size_t)n);
        const size_t e = t.find("\r\n\r\n");
        if (t.size() > 12) a.status = atoi(t.c_str() + 9);
        if (e != std::string::npos) { a.head = http::to_lower(t.substr(0, e)); a.body = t.substr(e + 4); }
    }
    closesocket(s);
    a.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return a;
}
static std::string raw(int port, const std::string& method, const std::string& path, const std::string& headers, const std::string& body = "") {
    const bool b = method == "POST" || method == "PUT";
    const std::string text = !b ? "" : body.empty() ? "{}" : body;
    return method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n" + headers +
           (b ? "Content-Type: application/json\r\nContent-Length: " + std::to_string(text.size()) + "\r\n" : "") + "\r\n" + text;
}
static const std::string KEY = std::string("Authorization: Bearer ") + kKey + "\r\n", TOK = std::string("X-NC-Token: ") + kToken + "\r\n";
static const char* const HERE = "127.0.0.1";
static const char* const THERE = "127.0.0.2";
static bool code(const Answer& a, const char* c) { return a.body.find(std::string("\"code\":\"") + c + "\"") != std::string::npos; }
static std::string field(const std::string& t, const std::string& before) {      // the text up to the next quotation mark
    const size_t p = t.find(before);
    return p == std::string::npos ? "" : t.substr(p + before.size(), t.find('"', p + before.size()) - p - before.size());
}
static std::string page_token(const Answer& a) { return field(a.body, "<meta name=\"nc-token\" content=\""); }
static std::string g_dir;
static ApiOptions options(bool open, unsigned opened = 0) {
    ApiOptions o;
    o.door.open = open;
    o.door.opened = opened;
    o.door.test_network = open;
    if (open) o.api_key = kKey;
    o.workspace_dir = g_dir + "\\workspace";
    o.page_html = "<html><head><meta name=\"nc-token\" content=\"__NC_TOKEN__\"></head></html>";
    return o;
}
static std::string method_of(const guard::RouteRule& r) {
    const std::string m = r.methods;
    return m.find("GET") != std::string::npos ? "GET" : m.find("POST") != std::string::npos ? "POST" : "PUT";
}
static std::string path_of(std::string p) {      // the segments in braces get a value
    for (size_t a; (a = p.find('{')) != std::string::npos;) p.replace(a, p.find('}') - a + 1, "x1");
    return p;
}

static void test_routes() {
    printf("every route, from here and from there, with and without the key\n");
    int n = 0;
    std::vector<unsigned> sets = {0u};
    unsigned all = 0;
    for (const remote::Family& f : remote::families()) { sets.push_back(f.bit); all |= f.bit; }
    sets.push_back(all);
    for (unsigned opened : sets) {
        Server s(options(true, opened));
        const int P = s.port;
        const std::string there = "X-NC-Token: " + page_token(ask(P, THERE, raw(P, "GET", "/", KEY))) + "\r\n";
        for (const guard::RouteRule& r : guard::route_table()) {
            const std::string m = method_of(r), p = path_of(r.pattern);
            const bool priv = r.access == guard::Access::Private, pub = r.access == guard::Access::Page || r.access == guard::Access::Status;
            const bool reachable = !priv || !(r.needs() & ~opened & ~guard::F_Any);
            const std::string body = p == "/v1/chat/completions" ? "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" : "";
            Answer a = ask(P, THERE, raw(P, m, p, there + TOK, body));
            CHECK(pub ? a.status == 200 : a.status == 401, "%s %s from there without the key: %d", m.c_str(), p.c_str(), a.status);
            a = ask(P, THERE, raw(P, m, p, KEY + there, body));
            if (reachable) CHECK(a.status && a.status != 401 && !code(a, "closed_to_remote") && !code(a, "invalid_token"), "%s %s from there, open (%x): %d %s", m.c_str(), p.c_str(), opened, a.status, a.body.substr(0, 200).c_str());
            else CHECK(a.status == 403 && code(a, "closed_to_remote"), "%s %s from there, closed (%x): %d %s", m.c_str(), p.c_str(), opened, a.status, a.body.substr(0, 200).c_str());
            if (priv && reachable) CHECK(code(ask(P, THERE, raw(P, m, p, KEY + TOK, body)), "invalid_token"), "%s from there with the token of this computer", p.c_str());
            n += 2;
            if (opened) continue;
            a = ask(P, HERE, raw(P, m, p, KEY + TOK, body));
            CHECK(a.status && a.status != 401 && a.status != 429 && !code(a, "closed_to_remote") && !code(a, "invalid_token") && !code(a, "not_open"), "%s %s from here: %d %s", m.c_str(), p.c_str(), a.status, a.body.substr(0, 200).c_str());
            a = ask(P, HERE, raw(P, m, p, TOK, body));
            CHECK(pub ? a.status == 200 : a.status == 401, "%s %s from here without the key: %d", m.c_str(), p.c_str(), a.status);
        }
    }
    printf("  %d requests from there\n", n);
}

static void test_door() {
    printf("the page, /health, wrong keys, the body of a request\n");
    Server s(options(true, guard::F_Snapshots));
    const int P = s.port;
    // the page
    Answer a = ask(P, THERE, raw(P, "GET", "/", ""));
    CHECK(a.status == 200 && page_token(a).empty() && a.body.find(kToken) == std::string::npos, "the page of a stranger has no token");
    a = ask(P, THERE, raw(P, "GET", "/", KEY));
    CHECK(a.status == 200 && page_token(a).size() == 64 && a.body.find(kToken) == std::string::npos, "with the key: a token of its own");
    CHECK(page_token(ask(P, HERE, raw(P, "GET", "/", ""))) == kToken, "this computer gets its token as before");
    CHECK(page_token(ask(P, HERE, raw(P, "GET", "/", "X-Forwarded-For: 203.0.113.9\r\n"))).empty(), "not when a proxy passed it on");
    // /health
    a = ask(P, THERE, raw(P, "GET", "/health", ""));
    CHECK(a.body == "{\"status\":\"ok\",\"access\":{\"remote\":true,\"key_needed\":true}}", "/health for a stranger: %s", a.body.c_str());
    a = ask(P, THERE, raw(P, "GET", "/health", KEY));
    auto has = [&](const char* t) { return a.body.find(t) != std::string::npos; };
    CHECK(has("\"access\":{\"remote\":true,\"opened\":[\"snapshots\"]}") && has("\"sessions\":true") && has("\"workspace\":false") && has("\"tools\":false") && has("\"backup\":false") && has("\"books\":false") &&
              has("\"privacy\":false") && has("\"agent\":false") && !has("\"agent\":{") && !has("\"config\""), "/health with the key: %s", a.body.c_str());
    a = ask(P, HERE, raw(P, "GET", "/health", ""));
    CHECK(has("\"access\":{\"remote\":false,\"opened\":[\"snapshots\"]}") && has("\"workspace\":true") && has("\"backup\":true") && has("\"agent\":{"), "/health from here: %s", a.body.c_str());
    // what a chat request may ask for
    auto chat = [&](const char* from, const std::string& more, const std::string& text = "hi") {
        return ask(P, from, raw(P, "POST", "/v1/chat/completions", KEY, "{\"messages\":[{\"role\":\"user\",\"content\":\"" + text + "\"}]" + more + "}"));
    };
    CHECK(chat(THERE, "").status == 200, "a chat with the key");
    CHECK(code(chat(THERE, ",\"internals\":{\"experts\":true}"), "local_only") && chat(HERE, ",\"internals\":{\"experts\":true}").status == 200, "internals only from here");
    CHECK(!code(chat(THERE, ",\"save_prompt_state\":true"), "closed_to_remote"), "snapshots are open here");
    // refused from the head, without waiting for a body that never comes
    a = ask(P, THERE, "POST /v1/chat/completions HTTP/1.1\r\nHost: x.example\r\nContent-Type: application/json\r\nContent-Length: 1000000\r\n\r\n");
    CHECK(a.status == 403 && code(a, "host_not_allowed"), "an unknown name: %d", a.status);
    a = ask(P, THERE, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 1000000\r\n\r\n");
    CHECK(a.status == 401 && a.ms < 1500, "no key, a body that never comes: %d after %.0f ms", a.status, a.ms);
    a = ask(P, THERE, raw(P, "GET", "/", KEY + "Origin: http://evil.example\r\n"));
    CHECK(code(a, "foreign_origin"), "a foreign page: %d", a.status);
    {   // a visitor cannot stop the answer of this computer
        std::thread slow([&] { chat(HERE, "", "slow"); });
        std::string id;
        for (int i = 0; i < 100 && id.empty(); i++) { Sleep(20); id = field(ask(P, THERE, raw(P, "GET", "/v1/requests", KEY)).body, "\"id\":\""); }
        CHECK(ask(P, THERE, raw(P, "POST", "/v1/requests/" + id + "/cancel", KEY)).status == 404, "a request of this computer is not cancelled from there");
        CHECK(ask(P, HERE, raw(P, "POST", "/v1/requests/" + id + "/cancel", KEY)).status == 200, "but from here");
        slow.join();
    }
    // wrong keys, on every route the same
    auto key = [](const std::string& k) { return "Authorization: Bearer " + k + "\r\n"; };
    const std::string wrong = "wrong-key-of-the-test-";
    for (int i = 0; i < 6; i++) {
        a = ask(P, "127.0.0.3", raw(P, "GET", i % 3 == 0 ? "/" : i % 3 == 1 ? "/health" : "/v1/models", key(wrong + std::to_string(i))));
        CHECK(a.status == 401 && code(a, "invalid_api_key"), "wrong key %d: %d", i, a.status);
    }
    a = ask(P, "127.0.0.3", raw(P, "GET", "/v1/models", KEY));
    CHECK(a.status == 429 && code(a, "too_many_wrong_keys") && a.head.find("retry-after: ") != std::string::npos, "during the pause no key is looked at: %d", a.status);
    CHECK(ask(P, THERE, raw(P, "GET", "/v1/models", KEY)).status == 200 && ask(P, HERE, raw(P, "GET", "/v1/models", KEY)).status == 200, "others are not concerned");
    for (int i = 0; i < 12; i++) CHECK(ask(P, HERE, raw(P, "GET", "/v1/models", key(wrong + std::to_string(i)))).status == 401, "this computer: 401 as before, no pause");
    Sleep(2100);
    CHECK(ask(P, "127.0.0.3", raw(P, "GET", "/v1/models", KEY)).status == 200, "the pause is over");
    std::lock_guard<std::mutex> g(s.mu);
    CHECK(s.logs.find("127.0.0.3: wrong API key") != std::string::npos && s.logs.find(kKey) == std::string::npos && s.logs.find(wrong) == std::string::npos && s.logs.find(kToken) == std::string::npos,
          "the log names the address, never a key: %s", s.logs.c_str());
}

static void test_tools() {
    printf("a family does not open another one\n");
    using guard::F_Folders; using guard::F_Jobs; using guard::F_Tools;
    tj::Value j;
    tools::Settings st;
    std::string err;
    const std::string notes = g_dir + "\\notes";
    std::filesystem::create_directories(notes);
    tj::parse("{\"version\":1,\"enabled\":true,\"folders\":[{\"name\":\"notes\",\"path\":" + tj::quoted(notes) + ",\"write\":true}],\"web\":{\"fetch\":true}}", j, err);
    // the tools refuse a folder that holds the data folder or lies in it: the notes get a folder of their own (g_dir is not the data folder)
    CHECK(tools::settings_put(j, st, err), "settings: %s", err.c_str());
    CHECK(tools::tool_reach("fs_read") == F_Folders && tools::tool_reach("fs_write") == F_Folders && !tools::tool_reach("calculator") && !tools::tool_reach("web_fetch") && !tools::tool_reach("nothing"), "what the tools reach");
    auto run = [&](unsigned opened, auto&& f) {
        Server s(options(true, opened));
        const std::string h = KEY + "X-NC-Token: " + page_token(ask(s.port, THERE, raw(s.port, "GET", "/", KEY))) + "\r\n";
        f([&](const std::string& m, const std::string& p, const std::string& b = "") { return ask(s.port, THERE, raw(s.port, m, p, h, b)); },
          [&](const std::string& m, const std::string& p, const std::string& b = "") { return ask(s.port, HERE, raw(s.port, m, p, KEY + TOK, b)); });
    };
    const std::string read = "{\"name\":\"fs_list\",\"arguments\":{\"path\":\"notes\"}}", sum = "{\"name\":\"calculator\",\"arguments\":{\"expression\":\"6*7\"}}";
    run(F_Tools, [&](auto there, auto here) {
        CHECK(here("GET", "/api/tools").body.find("fs_read") != std::string::npos && there("GET", "/api/tools").body.find("fs_") == std::string::npos &&
                  there("GET", "/api/tools").body.find("calculator") != std::string::npos, "the list has no folder tool");
        CHECK(there("POST", "/api/tools/call", sum).body.find("42") != std::string::npos, "the calculator works");
        CHECK(code(there("POST", "/api/tools/call", read), "closed_to_remote") && !code(here("POST", "/api/tools/call", read), "closed_to_remote"), "a folder tool is closed");
        CHECK(code(there("GET", "/api/tools/settings"), "closed_to_remote") && code(there("PUT", "/api/tools/settings", "{}"), "closed_to_remote"), "the settings are closed");
        // a question about a site: once yes, always no (it is a setting)
        const std::string q = there("POST", "/api/tools/call", "{\"name\":\"web_fetch\",\"arguments\":{\"url\":\"https://site.nc-test.net/\"}}").body, id = field(q, "\"approval_id\":\"");
        CHECK(!id.empty() && code(there("POST", "/api/tools/approvals/" + id, "{\"decision\":\"allow_always\"}"), "closed_to_remote"), "always allow: %s", q.c_str());
        CHECK(there("POST", "/api/tools/approvals/" + id, "{\"decision\":\"deny\"}").status == 200, "deny works");
        // a question of this computer about a folder is not answered from there
        const std::string w = here("POST", "/api/tools/call", "{\"name\":\"fs_write\",\"arguments\":{\"path\":\"notes/a.txt\",\"content\":\"x\"}}").body, wid = field(w, "\"approval_id\":\"");
        CHECK(!wid.empty() && code(there("POST", "/api/tools/approvals/" + wid, "{\"decision\":\"allow_once\"}"), "closed_to_remote") && !std::filesystem::exists(notes + "\\a.txt"), "a write asked here: %s", w.c_str());
    });
    run(F_Tools | F_Folders, [&](auto there, auto) {
        CHECK(there("GET", "/api/tools").body.find("fs_read") != std::string::npos && !code(there("POST", "/api/tools/call", read), "closed_to_remote"), "both open");
    });
    const std::string plain = "{\"prompt\":\"hi\"}", with = "{\"prompt\":\"hi\",\"tools\":[\"calculator\"]}", files = "{\"prompt\":\"hi\",\"allow\":[{\"tool\":\"fs_read\",\"path\":\"notes\"}]}";
    run(F_Jobs, [&](auto there, auto here) {
        CHECK(there("POST", "/api/jobs", plain).status == 201, "a job without tools");
        Answer a = there("POST", "/api/jobs", with);
        CHECK(a.status == 403 && code(a, "closed_to_remote"), "a job with a tool: %d %s", a.status, a.body.c_str());
        a = here("POST", "/api/jobs", files);
        CHECK(a.status == 201, "from here as before: %d %s", a.status, a.body.c_str());
    });
    run(F_Jobs | F_Tools, [&](auto there, auto) {
        CHECK(there("POST", "/api/jobs", with).status == 201 && code(there("POST", "/api/jobs", files), "closed_to_remote"), "tools are open, folders are not");
    });
    run(guard::F_Chats, [&](auto there, auto here) {      // a wrong type must not end the server
        for (const char* b : {"{\"title\":5}", "{\"messages\":[{\"role\":\"user\",\"content\":5}]}", "{\"messages\":[7]}", "{\"system_prompt\":[]}", "{\"untrusted\":[{\"kind\":1}]}", "[]"})
            CHECK(there("POST", "/api/conversations", b).status == 400 && here("POST", "/api/conversations", b).status == 400, "a conversation %s", b);
        CHECK(there("POST", "/api/projects", "{\"name\":1}").status == 400 && there("POST", "/api/files", "{\"name\":1,\"text\":\"x\"}").status == 400, "a project, a file");
        const Answer a = there("POST", "/api/conversations", "{\"title\":\"from there\",\"messages\":[{\"id\":\"n1\",\"role\":\"user\",\"content\":\"hi\"}]}");
        CHECK(a.status == 201 && there("GET", "/api/conversations").body.find("from there") != std::string::npos && there("GET", "/api/search?q=there").status == 200, "a good one: %d %s", a.status, a.body.c_str());
        CHECK(there("GET", "/api/backup").status == 403, "the backup is not open with them");
    });
    run(0, [&](auto there, auto) {
        const Answer a = there("POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"session\":\"thesis\"}");
        CHECK(a.status == 403 && code(a, "closed_to_remote"), "a chat on a snapshot: %d %s", a.status, a.body.c_str());
        CHECK(there("POST", "/api/privacy/release").status == 200, "the end of an incognito chat works");
    });
}

static void test_closed_server() {
    printf("a server for this computer only, and one behind a proxy\n");
    {
        Server s(options(false));
        const int P = s.port;
        CHECK(page_token(ask(P, HERE, raw(P, "GET", "/", ""))) == kToken && ask(P, HERE, raw(P, "GET", "/v1/models", "")).status == 200 && ask(P, HERE, raw(P, "GET", "/api/projects", TOK)).status == 200, "as before");
        CHECK(ask(P, HERE, raw(P, "GET", "/health", "")).body.find("\"access\"") == std::string::npos, "/health is as before");
        for (const char* p : {"/", "/health", "/v1/models", "/api/projects"}) {
            CHECK(ask(P, HERE, raw(P, "GET", p, TOK + "X-Forwarded-For: 127.0.0.1\r\n")).status == 200, "%s through a proxy of this computer, for this computer", p);
            const Answer a = ask(P, HERE, raw(P, "GET", p, TOK + "X-Forwarded-For: 203.0.113.9\r\n"));
            CHECK(a.status == 403 && code(a, "not_open"), "%s passed on for another computer: %d", p, a.status);
        }
    }
    ApiOptions o = options(true);
    o.door.test_network = false;             // --host 127.0.0.1 --allow-remote
    Server t(o);
    const int Q = t.port;
    CHECK(page_token(ask(Q, HERE, raw(Q, "GET", "/", ""))).empty() && ask(Q, HERE, raw(Q, "GET", "/v1/models", "")).status == 401, "behind a proxy: the key first, for everybody");
    CHECK(code(ask(Q, HERE, raw(Q, "GET", "/api/projects", KEY)), "closed_to_remote") && ask(Q, HERE, raw(Q, "GET", "/api/projects", KEY + TOK)).status == 200, "a script of this account has the token of the file");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    g_dir = std::string(tmp) + "nc_remote_" + std::to_string(GetCurrentProcessId());
    const std::string data = g_dir + "_data";
    std::filesystem::create_directories(g_dir);
    std::filesystem::create_directories(data);
    tools::set_data_dir(data);
    runs::open(data, true, 1);
    hooks::add_route("/api/internals", [](const hooks::HttpCall&, hooks::HttpReply& r) { r.body = "{}"; return true; });      // nc serve adds it itself
    test_list();
    test_start();
    test_who();
    test_tries();
    test_door();
    test_closed_server();
    test_tools();
    test_routes();
    std::error_code ec;
    std::filesystem::remove_all(g_dir, ec);
    std::filesystem::remove_all(data, ec);
    WSACleanup();
    printf("%d checks, %d failed\n", g_checks, g_fail);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}
