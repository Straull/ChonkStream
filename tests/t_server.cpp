// t_server.cpp — self-checking test of src/server (http.* + api.*). In-process server on an ephemeral port with a
// MOCK generator, driven through raw sockets. No GPU. Prints "ALL: PASS" and returns 0 on success.
//
// The test opens about 12000 loopback connections. Its clients reset their connections instead of closing them
// normally, because a normal close leaves the client's port in TIME_WAIT for up to two minutes and Windows has only
// 16384 dynamic ports; about 2500 connections per run (the half-close fuzz) still end in TIME_WAIT. Do not run it
// more than four or five times within two minutes (the whole machine would be unable to open connections for a
// while); a connect that fails for lack of ports is retried and reported.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

#include "gpu/cuda.h"
#include "load/json.h"
#include "server/api.h"
#include "server/guard.h"
#include "server/hooks.h"
#include "server/internals.h"
#include "server/reqlog.h"
#include "server/sessions.h"
#include "model/sampler.h"

using namespace nc;
using Clock = std::chrono::steady_clock;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                                    \
    do {                                                                                 \
        g_checks++;                                                                      \
        if (!(c)) {                                                                      \
            g_fail++;                                                                    \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);                       \
            printf(__VA_ARGS__);                                                         \
            printf("\n");                                                                \
            fflush(stdout);                                                              \
        }                                                                                \
    } while (0)

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

static u64 fnv(std::string_view s) {
    u64 h = 0xCBF29CE484222325ull;
    for (char c : s) h = (h ^ (u8)c) * 0x100000001B3ull;
    return h;
}

// Deterministic hostile byte pieces for the "rnd:<seed>:<n>" mock mode: (is_reasoning, bytes). The channel changes
// now and then; the bytes are rich in UTF-8 boundary values and are cut at arbitrary places.
static std::vector<std::pair<bool, std::string>> rnd_pieces(unsigned long long seed, int n) {
    std::mt19937_64 rng(seed);
    static const unsigned char pool[] = {0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xEC, 0xED,
                                         0xEE, 0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF, 0x0A, 0x22, 0x5C, 0x3C};
    static const char* good[] = {"\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\xE2\x80\xA8", "\xEF\xBF\xBD", "\xED\x9F\xBF", "\xF4\x8F\xBF\xBF"};
    std::vector<std::pair<bool, std::string>> v;
    bool reasoning = false;
    std::string carry;
    for (int i = 0; i < n; i++) {
        if (rng() % 6 == 0) reasoning = !reasoning;
        std::string b = carry;
        carry.clear();
        int k = 1 + (int)(rng() % 5);
        for (int j = 0; j < k; j++) {
            unsigned x = (unsigned)(rng() % 4);
            if (x == 0) b.push_back((char)pool[rng() % sizeof pool]);
            else if (x == 1) b.push_back((char)('a' + rng() % 26));
            else b += good[rng() % 7];
        }
        // cut the piece at an arbitrary byte: the rest starts the next piece (possibly on the other channel)
        if (b.size() > 1 && rng() % 2) {
            size_t cut = 1 + rng() % (b.size() - 1);
            carry = b.substr(cut);
            b.resize(cut);
        }
        v.push_back({reasoning, b});
    }
    if (!carry.empty()) v.push_back({reasoning, carry});
    return v;
}

// ================================================================================================ mock generator
static bool g_mock_vision = false;                     // GeneratorInfo::vision of the next Mock
struct Mock : Generator {
    const bool with_vision = g_mock_vision;
    std::atomic<int> calls{0}, cancels{0}, finished{0}, emitted_last{0};
    std::atomic<long long> cancel_seen_ms{0};          // steady-clock ms when the last cancellation was observed
    bool demo = false;
    std::mutex m;
    std::vector<std::string> order;                   // last user content of every chat() call, in run order
    ChatRequest last;
    std::atomic<bool> sessions{false};                // A13 / A14 routes (the state is a word, not a model state)
    std::atomic<int> idles{0};
    bool can_sessions() const override { return sessions; }
    bool session_name_ok(const std::string& n) const override { return sessions && SnapshotStore::valid_name(n); }
    void sessions_list(ApiReply& a) override { a.body = "{\"object\":\"list\",\"data\":[]}"; }
    void session_read(const std::string& n, ApiReply& a) override { if (n == "a.b") a.body = "{\"name\":\"a.b\"}"; else a.fail(404, "none", "not_found", "name"); }
    void prompt_cache(bool wipe, ApiReply& a) override { a.body = wipe ? "{\"deleted\":2}" : "{\"enabled\":false}"; }
    void session_save(const SessionSave& q, TokenSink&, ApiReply& a) override {
        if (q.name == "taken" && !q.overwrite) return a.fail(409, "exists", "name_taken", "name");
        a.status = 201;
        a.body = "{\"name\":\"" + q.name + "\",\"title\":\"" + q.title + "\",\"from\":" + std::to_string(q.from_messages ? (int)q.prompt.messages.size() : 0) + "}";
    }
    void session_load(const std::string& n, TokenSink&, ApiReply& a) override { a.body = "{\"name\":\"" + n + "\",\"tokens\":7,\"load_ms\":1}"; }
    void idle() override { idles++; }

    GeneratorInfo info() const override {
        GeneratorInfo g;
        g.model_id = "mock-1";
        g.context_length = 4096;
        g.default_max_tokens = 16;
        g.default_effort = "high";
        g.default_temperature = 0.7f;
        g.vision = with_vision;
        return g;
    }
    std::string check(const ChatRequest& r) const override {
        if (r.cont && r.messages.back().role == "assistant") return "";      // A11: a partial answer to continue
        return "";
    }
    static long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }
    void chat(const ChatRequest& r, TokenSink& s) override {
        calls++;
        const std::string u = r.messages.back().content;
        {
            std::lock_guard<std::mutex> g(m);
            order.push_back(u.substr(0, 64));
            last = r;
        }
        Usage us;
        us.prompt_tokens = 0;
        for (auto& x : r.messages) us.prompt_tokens += (int)x.content.size();
        us.cached_tokens = 3;
        auto starts = [&](const char* p) { return u.compare(0, strlen(p), p) == 0; };
        if (demo) {          // --demo: something readable for a browser session
            std::string think = "The user wrote " + std::to_string(u.size()) + " bytes in a conversation of " + std::to_string(r.messages.size()) +
                                " messages (effort " + r.reasoning_effort + ", temperature " + strf("%.2f", r.temperature) + ").";
            std::string ans = "Mock answer \xE2\x80\x94 you said: \xC2\xAB" + u + "\xC2\xBB. Accents: \xC3\xA9\xC3\xA8 \xE2\x82\xAC \xF0\x9F\x98\x80. <b>not bold</b>";
            int n = 0;
            for (size_t i = 0; i < think.size() && n < r.max_tokens; i += 4, n++) {
                if (s.cancelled()) { cancels++; return; }
                sleep_ms(15);
                s.reasoning(think.substr(i, 4));
            }
            for (size_t i = 0; i < ans.size() && n < r.max_tokens; i += 3, n++) {     // splits UTF-8 on purpose
                if (s.cancelled()) { cancels++; return; }
                sleep_ms(25);
                s.content(ans.substr(i, 3));
            }
            us.completion_tokens = n;
            us.reasoning_tokens = (int)(think.size() + 3) / 4;
            s.finish(n >= r.max_tokens ? FinishReason::Length : FinishReason::Stop, us);
            return;
        }
        if (starts("ingest")) {              // A4: many progress calls, 30 ms apart
            for (int k = 0; k <= 40; k++) { s.progress(k * 10, 400, k * 30.0); if (k < 40) sleep_ms(30); }
            s.content("read");
            s.finish(FinishReason::Stop, us);
        } else if (starts("silent")) {       // a long prompt: 700 ms without an event, then an answer or an error
            sleep_ms(700);
            if (u == "silent-error") return s.error(400, "prompt too long for the context", "context_length_exceeded");
            s.content("read");
            s.finish(FinishReason::Stop, us);
        } else if (starts("toolcall")) {           // A6: white space around the arguments, a call without arguments
            s.content("\n ");
            s.tool_call(0, "get_weather");
            s.tool_args(0, "  \n{\"city\": ");
            s.tool_args(0, "\"Par\xC3");
            s.tool_args(0, "\xA9s\"} ");
            s.tool_args(0, " \n");
            s.tool_call(1, "noargs");
            us.completion_tokens = 9;
            s.finish(u == "toolcall-len" ? FinishReason::Length : FinishReason::ToolCalls, us);
        } else if (starts("stopseq")) {        // A7, as the engine generator does it: content through a StopMatcher
            StopMatcher sm(r.stop);
            for (const char* piece : {"Hello ", "wor", "ld", " EN", "D tail"}) {
                if (r.logprobs) { TokenLogprob lp; lp.bytes = piece; lp.logprob = -0.5; s.logprob(0, lp); }
                s.content(sm.push(piece));
                if (sm.matched()) break;
            }
            if (sm.matched()) s.stop_matched(sm.which()); else s.content(sm.flush());
            us.completion_tokens = 5;
            s.finish(FinishReason::Stop, us);
        } else if (starts("logprob")) {         // A8: entries before the text they belong to
            TokenLogprob a; a.bytes = "th"; a.logprob = -0.25; a.top = {{"th", -0.25}, {"\xC3", -2.0}};
            s.logprob(1, a);
            s.reasoning("th");
            TokenLogprob b; b.bytes = "\xC3"; b.logprob = -1.0;
            s.logprob(0, b);
            s.content("\xC3");
            TokenLogprob c; c.bytes = "\xA9"; c.logprob = -INFINITY;
            s.logprob(0, c);
            s.content("\xA9");
            us.completion_tokens = 3;
            s.finish(FinishReason::Stop, us);
        } else if (starts("internals")) {       // as the engine generator: the header, then a record before each token's text
            if (r.internals.any() && !r.internals.file) {
                s.internals("{\"header\":{\"version\":1}}");
                s.internals("{\"index\":0,\"token_id\":7,\"record\":\"AAAA\"}");
            }
            s.content("x");
            if (r.internals.any()) us.internals_json = "{\"records\":1}";
            us.completion_tokens = 1;
            s.finish(FinishReason::Stop, us);
        } else if (starts("utf8split")) {
            for (const char* piece : {"a\xC3", "\xA9" "b", "\xE2\x82", "\xAC", "\xF0\x9F", "\x98", "\x80", "z"}) s.content(piece);
            us.completion_tokens = 8;
            s.finish(FinishReason::Stop, us);
        } else if (starts("badutf8")) {
            s.content("x\xFFy");
            s.content("\xC3");
            us.completion_tokens = 2;
            s.finish(FinishReason::Stop, us);
        } else if (starts("budget")) {          // A10/A11 as the engine reports them
            s.reasoning("think");
            s.content("done");
            us.completion_tokens = 3;
            us.reasoning_tokens = 1;
            us.reasoning_truncated = true;
            us.continue_mode = r.cont ? "rendered" : "";
            us.ingest = "token_steps";
            us.prompt_ids_hash = "0123456789abcdef";
            us.output_ids_hash = "fedcba9876543210";
            s.finish(FinishReason::Stop, us);
        } else if (starts("reason")) {
            s.reasoning("think ");
            s.reasoning("more");
            s.content("answer");
            us.completion_tokens = 3;
            us.reasoning_tokens = 2;
            s.finish(FinishReason::Stop, us);
        } else if (starts("error-early")) {
            s.error(400, "prompt too long for the context", "context_length_exceeded");
        } else if (starts("error-late")) {
            s.content("part");
            s.error(500, "boom", "");
        } else if (starts("throw")) {
            throw std::runtime_error("mock exception");
        } else if (starts("nofinish")) {
            s.content("x");
        } else if (starts("echo-len")) {
            s.content(strf("%zu:%016llx", u.size(), (unsigned long long)fnv(u)));
            us.completion_tokens = 1;
            s.finish(FinishReason::Stop, us);
        } else if (starts("big")) {
            // 1 KiB per token, no delay: a response far larger than the socket buffers
            std::string piece(1024, 'x');
            for (int n = 0; n < r.max_tokens; n++) {
                if (s.cancelled()) { cancels++; cancel_seen_ms = now_ms(); return; }
                s.content(piece);
            }
            us.completion_tokens = r.max_tokens;
            finished++;
            s.finish(FinishReason::Length, us);
        } else if (starts("rnd:")) {
            unsigned long long seed = 0;
            int n = 0;
            sscanf(u.c_str() + 4, "%llu:%d", &seed, &n);
            for (auto& pc : rnd_pieces(seed, n)) {
                if (pc.first) s.reasoning(pc.second);
                else s.content(pc.second);
            }
            s.finish(FinishReason::Stop, us);
        } else if (starts("chanflip")) {
            // a character left incomplete on the reasoning channel when the content starts (and the reverse)
            s.reasoning("r\xE2\x82");
            s.content("c\xF0\x9F");
            s.reasoning("R");
            s.content("C");
            s.finish(FinishReason::Stop, us);
        } else if (starts("params")) {
            s.content(strf("T=%.3f P=%.3f M=%.3f K=%d S=%d:%llu N=%d E=%s", r.temperature, r.top_p, r.min_p, r.top_k, (int)r.has_seed,
                           r.seed, r.max_tokens, r.reasoning_effort.c_str()));
            s.finish(FinishReason::Stop, us);
        } else {
            // "gen:<delay ms>[:<eos after>]" or anything else (delay 0): tokens "t0 ", "t1 ", ...
            int delay = 0, eos = -1;
            if (starts("gen:")) sscanf(u.c_str() + 4, "%d:%d", &delay, &eos);
            int n = 0;
            for (; n < r.max_tokens; n++) {
                if (s.cancelled()) {
                    cancels++;
                    cancel_seen_ms = now_ms();
                    emitted_last = n;
                    return;
                }
                if (delay) sleep_ms(delay);
                s.content("t" + std::to_string(n) + " ");
                if (n + 1 == eos) { n++; break; }
            }
            emitted_last = n;
            us.completion_tokens = n;
            if (starts("engine")) us.engine_json = "{\"prompt_ms\":1}";     // engine statistics (usage.engine)
            finished++;
            s.finish(n == eos ? FinishReason::Stop : FinishReason::Length, us);
        }
    }
};
static std::string expected_tokens(int n) {
    std::string s;
    for (int i = 0; i < n; i++) s += "t" + std::to_string(i) + " ";
    return s;
}

// ================================================================================================ raw client
struct Resp {
    bool ok = false;           // a complete response was parsed
    int status = 0;
    std::map<std::string, std::string> h;
    std::string body;
    bool chunked = false;
    std::vector<std::string> chunks;
    std::string hdr(const std::string& k) const { auto it = h.find(k); return it == h.end() ? "" : it->second; }
};

static std::atomic<int> g_connect_failed{0}, g_connect_error{0}, g_connect_retries{0};
static std::atomic<bool> g_refusal_expected{false};      // set while a test connects to a server that is stopping

struct Cli {
    SOCKET s = INVALID_SOCKET;
    std::string buf;
    int port = 0;
    bool closed = false;
    explicit Cli(int p) : port(p) {
        s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((u_short)p);
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        int rc = connect(s, (sockaddr*)&a, sizeof a);
        for (int i = 0; rc != 0 && i < 100 && (WSAGetLastError() == WSAEADDRINUSE || WSAGetLastError() == WSAENOBUFS); i++) {
            g_connect_retries++;         // no dynamic port free: wait for some to leave TIME_WAIT
            closesocket(s);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            rc = connect(s, (sockaddr*)&a, sizeof a);
        }
        if (rc != 0) {
            int err = WSAGetLastError();
            if (!(err == WSAECONNREFUSED && g_refusal_expected)) {
                g_connect_error = err;
                g_connect_failed++;
            }
            closesocket(s);
            s = INVALID_SOCKET;
        }
        BOOL nd = TRUE;
        if (s != INVALID_SOCKET) setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof nd);
    }
    // The destructor resets the connection: a normal close by the client leaves its port in TIME_WAIT, and the
    // thousands of connections of this test would use up the machine's dynamic ports (16384) for a while. The
    // tests that are about a normal close call close() themselves.
    ~Cli() { abort_conn(); }
    void close() { if (s != INVALID_SOCKET) { closesocket(s); s = INVALID_SOCKET; } }      // FIN
    void abort_conn() {          // RST
        if (s == INVALID_SOCKET) return;
        linger l{1, 0};
        setsockopt(s, SOL_SOCKET, SO_LINGER, (const char*)&l, sizeof l);
        close();
    }
    bool send_all(std::string_view d) {
        while (!d.empty()) {
            int r = ::send(s, d.data(), (int)std::min<size_t>(d.size(), 1 << 20), 0);
            if (r <= 0) return false;
            d.remove_prefix((size_t)r);
        }
        return true;
    }
    // reads more bytes; false on timeout or close
    bool more(Clock::time_point deadline) {
        for (;;) {
            double left = std::chrono::duration<double, std::milli>(deadline - Clock::now()).count();
            if (left <= 0) return false;
            fd_set rd;
            FD_ZERO(&rd);
            FD_SET(s, &rd);
            timeval tv{0, (long)std::min(left, 100.0) * 1000};
            int r = select(0, &rd, nullptr, nullptr, &tv);
            if (r < 0) { closed = true; return false; }
            if (r == 0) continue;
            char b[65536];
            int k = recv(s, b, sizeof b, 0);
            if (k <= 0) { closed = true; return false; }
            buf.append(b, (size_t)k);
            return true;
        }
    }
    // true if the server closed the connection within ms (data that arrives is discarded)
    bool wait_closed(int ms) {
        auto dl = Clock::now() + std::chrono::milliseconds(ms);
        while (!closed) {
            if (!more(dl)) break;
            buf.clear();
        }
        return closed;
    }
    bool line(std::string& out, Clock::time_point dl) {
        for (;;) {
            size_t nl = buf.find("\r\n");
            if (nl != std::string::npos) { out = buf.substr(0, nl); buf.erase(0, nl + 2); return true; }
            if (!more(dl)) return false;
        }
    }
    bool need(size_t n, Clock::time_point dl) {
        while (buf.size() < n)
            if (!more(dl)) return false;
        return true;
    }
    // reads one response (skips 1xx interim responses unless keep_interim)
    Resp read(int timeout_ms = 5000, bool head = false, std::function<bool(const std::string&)> on_chunk = nullptr, bool keep_interim = false) {
        Resp r;
        auto dl = Clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            std::string ln;
            if (!line(ln, dl)) return r;
            if (ln.size() < 12 || ln.compare(0, 9, "HTTP/1.1 ") != 0) return r;
            r.status = atoi(ln.c_str() + 9);
            r.h.clear();
            for (;;) {
                if (!line(ln, dl)) return r;
                if (ln.empty()) break;
                size_t c = ln.find(':');
                if (c == std::string::npos) return r;
                std::string k = http::to_lower(ln.substr(0, c)), v = ln.substr(c + 1);
                while (!v.empty() && v[0] == ' ') v.erase(0, 1);
                r.h[k] = v;
            }
            if (r.status >= 100 && r.status < 200 && !keep_interim) continue;
            break;
        }
        if (head || r.status == 204 || r.status < 200) { r.ok = true; return r; }
        if (http::iequals(r.hdr("transfer-encoding"), "chunked")) {
            r.chunked = true;
            for (;;) {
                std::string ln;
                if (!line(ln, dl)) return r;
                size_t n = strtoull(ln.c_str(), nullptr, 16);
                if (n == 0) {
                    if (!line(ln, dl)) return r;    // empty trailer line
                    break;
                }
                if (!need(n + 2, dl)) return r;
                std::string c = buf.substr(0, n);
                buf.erase(0, n + 2);
                r.body += c;
                r.chunks.push_back(c);
                if (on_chunk && !on_chunk(c)) return r;
            }
            r.ok = true;
            return r;
        }
        if (r.h.count("content-length")) {
            size_t n = strtoull(r.hdr("content-length").c_str(), nullptr, 10);
            if (!need(n, dl)) return r;
            r.body = buf.substr(0, n);
            buf.erase(0, n);
            r.ok = true;
            return r;
        }
        while (more(dl)) {}
        r.body = buf;
        buf.clear();
        r.ok = closed;
        return r;
    }
};

static const char kToken[] = "test-token-0123456789";      // ApiOptions::token of the fixtures
static std::string req(int port, const std::string& method, const std::string& path, const std::string& body = "",
                       const std::string& extra = "", const char* ct = "application/json") {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
    if (path.compare(0, 5, "/api/") == 0) r += std::string("X-NC-Token: ") + kToken + "\r\n";
    if (ct && (method == "POST" || !body.empty())) r += std::string("Content-Type: ") + ct + "\r\n";
    if (method == "POST" || !body.empty()) r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    r += extra + "\r\n" + body;
    return r;
}
static std::string chat_body(const std::string& user, bool stream, int max_tokens = -1, const std::string& more = "") {
    std::string b = "{\"model\":\"mock-1\",\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},{\"role\":\"user\",\"content\":";
    json_quote(b, user);
    b += "}]";
    if (stream) b += ",\"stream\":true";
    if (max_tokens > 0) b += ",\"max_tokens\":" + std::to_string(max_tokens);
    b += more + "}";
    return b;
}
static Resp roundtrip(int port, const std::string& raw, int timeout_ms = 5000, bool head = false) {
    Cli c(port);
    if (!c.send_all(raw)) return Resp();
    return c.read(timeout_ms, head);
}
// parse a JSON body safely (validated first: nc::Json dies on errors)
static bool parse_json(const std::string& s, Json& out) {
    if (!json_validate(s).empty()) return false;
    out = Json::parse(s.data(), s.size());
    return true;
}
struct Sse {
    bool ok = true, done = false;
    std::vector<Json> events;
    std::string content, reasoning, finish, error;
    bool usage = false;
    bool reasoning_after_content = false;
    std::string why;
};
static Sse parse_sse(const std::string& body) {
    Sse r;
    size_t p = 0;
    while (p < body.size()) {
        size_t e = body.find("\n\n", p);
        if (e == std::string::npos) { r.ok = false; r.why = "unterminated event"; break; }
        std::string ev = body.substr(p, e - p);
        p = e + 2;
        if (ev.compare(0, 6, "data: ") != 0) { r.ok = false; r.why = "event without data: " + ev.substr(0, 40); break; }
        std::string d = ev.substr(6);
        if (r.done) { r.ok = false; r.why = "data after [DONE]"; break; }
        if (d == "[DONE]") { r.done = true; continue; }
        Json j;
        if (!parse_json(d, j)) { r.ok = false; r.why = "bad JSON: " + d.substr(0, 80); break; }
        if (const Json* er = j.find("error")) { r.error = er->at("message").as_string(); r.events.push_back(std::move(j)); continue; }
        if (j.find("usage") && !j.at("usage").is_null()) r.usage = true;
        const Json& ch = j.at("choices");
        if (ch.size() > 0) {
            const Json& c0 = ch.at(0);
            const Json& d0 = c0.at("delta");
            if (const Json* c = d0.find("content")) {
                if (!utf8_valid(c->as_string())) { r.ok = false; r.why = "delta not valid UTF-8"; }
                r.content += c->as_string();
            }
            if (const Json* c = d0.find("reasoning_content")) {
                if (!utf8_valid(c->as_string())) { r.ok = false; r.why = "reasoning delta not valid UTF-8"; }
                r.reasoning += c->as_string();
                if (!r.content.empty()) r.reasoning_after_content = true;
            }
            if (!c0.at("finish_reason").is_null()) r.finish = c0.at("finish_reason").as_string();
        }
        r.events.push_back(std::move(j));
    }
    return r;
}

// ================================================================================================ fixtures
struct Fixture {
    Mock mock;
    std::unique_ptr<ApiServer> srv;
    std::thread runner;
    int port = 0;
    std::vector<std::string> logs;
    std::mutex lm;
    explicit Fixture(ApiOptions o) {
        o.http.port = 0;
        o.log = [this](const std::string& s) { std::lock_guard<std::mutex> g(lm); logs.push_back(s); };
        srv.reset(new ApiServer(mock, o));
        std::string e = srv->start();
        if (!e.empty()) { printf("FATAL: cannot start the server: %s\n", e.c_str()); exit(1); }
        port = srv->port();
        runner = std::thread([this] { srv->run(); });
    }
    double stop() {
        auto t = Clock::now();
        srv->stop();
        if (runner.joinable()) runner.join();
        return ms_since(t);
    }
    ~Fixture() { stop(); }
};
static ApiOptions test_options() {
    ApiOptions o;
    o.http.io_threads = 8;
    o.http.header_timeout_ms = 800;
    o.http.idle_timeout_ms = 1000;
    o.http.body_timeout_ms = 1500;
    o.http.max_body_bytes = 2u << 20;
    o.max_queue = 2;
    o.token = kToken;
    return o;
}
static bool wait_until(std::function<bool()> f, int ms) {
    auto dl = Clock::now() + std::chrono::milliseconds(ms);
    while (Clock::now() < dl) {
        if (f()) return true;
        sleep_ms(5);
    }
    return f();
}

// ================================================================================================ unit tests
// Reference UTF-8 sanitiser written from the definition (independent of api.cpp's table): a byte string b is a valid
// prefix of a sequence of length L if the code points whose encoding starts with b intersect the valid scalar values
// of length L (no overlong form, no surrogate, <= U+10FFFF). Maximal subpart: the longest valid prefix (>= 1 byte)
// becomes one U+FFFD.
static int lead_len(u8 c) { return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0; }
static bool valid_prefix(const u8* b, int k, int L) {
    if (L == 1) return k == 1;
    for (int i = 1; i < k; i++)
        if ((b[i] & 0xC0) != 0x80) return false;
    u32 lo = b[0] & (0x7F >> L), hi = lo;
    for (int i = 1; i < L; i++) {
        u32 x = i < k ? (u32)(b[i] & 0x3F) : 0, y = i < k ? (u32)(b[i] & 0x3F) : 0x3F;
        lo = (lo << 6) | x;
        hi = (hi << 6) | y;
    }
    static const u32 mn[5] = {0, 0, 0x80, 0x800, 0x10000}, mx[5] = {0, 0, 0x7FF, 0xFFFF, 0x10FFFF};
    u32 a = std::max(lo, mn[L]), z = std::min(hi, mx[L]);
    if (a > z) return false;
    // remove the surrogates [D800, DFFF]
    if (a >= 0xD800 && z <= 0xDFFF) return false;
    return true;
}
static std::string ref_sanitize(std::string_view s) {
    std::string o;
    const u8* p = (const u8*)s.data();
    size_t n = s.size(), i = 0;
    while (i < n) {
        int L = lead_len(p[i]);
        if (L == 0) { o += "\xEF\xBF\xBD"; i++; continue; }
        int k = 0;
        for (int t = 1; t <= L && i + (size_t)t <= n; t++)
            if (valid_prefix(p + i, t, L)) k = t;
            else break;
        if (k == L) { o.append((const char*)p + i, (size_t)L); i += (size_t)L; continue; }
        o += "\xEF\xBF\xBD";
        i += (size_t)std::max(k, 1);
    }
    return o;
}

static void test_utf8() {
    printf("[utf8] sanitiser vs reference, streaming splits\n");
    // exhaustive 1- and 2-byte strings
    int bad = 0;
    for (int a = 0; a < 256; a++)
        for (int b = -1; b < 256; b++) {
            std::string s(1, (char)a);
            if (b >= 0) s.push_back((char)b);
            if (api_utf8_sanitize(s) != ref_sanitize(s)) bad++;
        }
    CHECK(bad == 0, "%d mismatches on 1-2 byte strings", bad);
    // random strings rich in boundary bytes
    std::mt19937_64 rng(1234);
    const u8 pool[] = {0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE, 0xEF,
                       0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xFF};
    int bad2 = 0, bad_stream = 0, bad_valid = 0;
    for (int it = 0; it < 200000; it++) {
        int n = 1 + (int)(rng() % 12);
        std::string s;
        for (int i = 0; i < n; i++) s.push_back((char)(rng() % 3 ? pool[rng() % sizeof pool] : (u8)rng()));
        std::string ref = ref_sanitize(s);
        if (api_utf8_sanitize(s) != ref) bad2++;
        Utf8Stream u;
        std::string cat;
        size_t i = 0;
        while (i < s.size()) {
            size_t k = 1 + rng() % 4;
            std::string part = u.push(std::string_view(s).substr(i, k));
            if (!utf8_valid(part)) bad_valid++;
            cat += part;
            i += k;
        }
        cat += u.flush();
        if (cat != ref) bad_stream++;
        if (!utf8_valid(ref)) bad_valid++;
    }
    CHECK(bad2 == 0, "%d random mismatches", bad2);
    CHECK(bad_stream == 0, "%d streaming mismatches", bad_stream);
    CHECK(bad_valid == 0, "%d outputs not valid UTF-8", bad_valid);
    CHECK(utf8_valid("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"), "valid string rejected");
    CHECK(!utf8_valid("\xED\xA0\x80") && !utf8_valid("\xC0\x80") && !utf8_valid("\xF4\x90\x80\x80") && !utf8_valid("\xE2\x82"),
          "invalid strings accepted");
}

static void test_json_quote() {
    printf("[json] quoting round trip through nc::Json\n");
    std::mt19937_64 rng(99);
    int bad = 0, raw = 0;
    for (int it = 0; it < 20000; it++) {
        int n = (int)(rng() % 20);
        std::string s;
        for (int i = 0; i < n; i++) {
            int k = (int)(rng() % 6);
            if (k == 0) s.push_back((char)(rng() % 0x20));
            else if (k == 1) s += "\"\\<>&/";
            else if (k == 2) s += "\xE2\x80\xA8\xE2\x80\xA9\xC3\xA9";
            else if (k == 3) s.push_back((char)(u8)rng());
            else s.push_back((char)('a' + rng() % 26));
        }
        std::string q;
        json_quote(q, s);
        for (char c : q)
            if ((u8)c < 0x20 || c == '<' || c == '>' || c == '&') raw++;
        if (q.find("\xE2\x80\xA8") != std::string::npos) raw++;
        std::string doc = "[" + q + "]";
        if (!json_validate(doc).empty()) { bad++; continue; }
        Json j = Json::parse(doc.data(), doc.size());
        if (j.at(0).as_string() != api_utf8_sanitize(s)) bad++;
    }
    CHECK(bad == 0, "%d round-trip mismatches", bad);
    CHECK(raw == 0, "%d raw control / HTML characters in quoted output", raw);
}

static void test_json_validate() {
    printf("[json] validator: accepted texts must parse with nc::Json; hostile texts rejected\n");
    struct C { const char* t; bool ok; } cases[] = {
        {"{}", true}, {"[]", true}, {" {\"a\" : [1, -2.5e+3, true, false, null, \"x\\u00e9\\ud83d\\ude00\"]} ", true},
        {"\xEF\xBB\xBF{}", true}, {"{\"a\":1,}", false}, {"[1,]", false}, {"{\"a\":1", false}, {"{\"a\" 1}", false},
        {"01", false}, {"1.", false}, {"-", false}, {"1e", false}, {"tru", false}, {"nul", false}, {"\"\\x\"", false},
        {"\"\\u12\"", false}, {"\"a\nb\"", false}, {"{\"a\":1,\"a\":2}", false}, {"{\"a\":1,\"\\u0061\":2}", false},
        {"\"\xC3\"", false}, {"\"\xED\xA0\x80\"", false}, {"\"\xFF\"", false}, {"[1] x", false}, {"", false}, {"  ", false},
        {"\"\\ud800\"", true}, {"\"\\ud800\\u0041\"", true}, {"\"\\ud800\\uZZZZ\"", false}, {"123456789012345678901234567890", true},
        {"1e999", true}, {"{\"\\ud800\":1,\"\\ufffd\":2}", false},
    };
    for (auto& c : cases) {
        std::string e = json_validate(c.t);
        CHECK(e.empty() == c.ok, "'%s' -> %s", c.t, e.empty() ? "accepted" : e.c_str());
        if (e.empty()) Json::parse(c.t, strlen(c.t));      // dies (test failure) if the validator was too lenient
    }
    std::string deep(100000, '[');
    CHECK(!json_validate(deep).empty(), "deep nesting accepted");
    std::string many = "[";
    for (int i = 0; i < 300000; i++) many += "0,";
    many += "0]";
    CHECK(!json_validate(many).empty(), "300001 values accepted");
    // random mutations: anything accepted must be parsed by nc::Json without dying
    std::mt19937_64 rng(7);
    std::string base = "{\"messages\":[{\"role\":\"user\",\"content\":\"h\\u00e9llo \\\"q\\\"\"}],\"a\":[1,2.5,-3e2,true,false,null],\"b\":{}}";
    const char alpha[] = "{}[]\",:\\u0123456789eE+-.tfnrl \x80\xC3\xA9";
    int accepted = 0;
    for (int it = 0; it < 30000; it++) {
        std::string s = base;
        int k = 1 + (int)(rng() % 4);
        for (int m = 0; m < k; m++) {
            size_t pos = rng() % (s.size() + 1);
            int op = (int)(rng() % 3);
            if (op == 0 && pos < s.size()) s.erase(pos, 1);
            else if (op == 1) s.insert(pos, 1, alpha[rng() % (sizeof alpha - 1)]);
            else if (pos < s.size()) s[pos] = alpha[rng() % (sizeof alpha - 1)];
        }
        if (json_validate(s).empty()) {
            accepted++;
            Json::parse(s.data(), s.size());
        }
    }
    printf("  %d of 30000 mutated texts were valid and parsed by nc::Json\n", accepted);
}

// ================================================================================================ server tests
// --page (ApiOptions::page_html), usage.engine (Usage::engine_json) and /health "engine" (ApiOptions::health_extra):
// with none of them set, every answer is byte-identical to the server without these options.
static void test_page_and_stats() {
    printf("[api] page_html, usage.engine, health_extra\n");
    static const char* const kHdrs[] = {"content-type", "cache-control", "x-content-type-options", "x-frame-options", "referrer-policy",
                                        "content-security-policy"};
    const std::string usage_today = "{\"prompt_tokens\":13,\"completion_tokens\":5,\"total_tokens\":18,\"prompt_tokens_details\":{\"cached_tokens\":3},"
                                    "\"completion_tokens_details\":{\"reasoning_tokens\":0}}";
    std::map<std::string, std::string> built_in;
    {   // nothing set: the built-in page, /health and usage as before
        Fixture f(test_options());
        const int P = f.port;
        Resp r = roundtrip(P, req(P, "GET", "/"));
        // a new nonce at every request, the same in the policy and in the page
        auto nonce_of = [](Resp& x) { const std::string p = x.hdr("content-security-policy"); const size_t a = p.find("script-src 'nonce-"); return a == std::string::npos ? std::string() : p.substr(a + 18, 32); };
        const std::string nonce = nonce_of(r);
        CHECK(r.ok && r.status == 200 && nonce.size() == 32 && r.body == guard::render_page(chat_page_html(), nonce, kToken) && r.body.find("<script nonce=\"" + nonce + "\">") != std::string::npos &&
                  r.body.find("__NC_") == std::string::npos, "built-in page: %d, %zu bytes", r.status, r.body.size());
        for (const char* k : kHdrs) built_in[k] = r.hdr(k);
        r = roundtrip(P, req(P, "GET", "/"));
        CHECK(nonce_of(r).size() == 32 && nonce_of(r) != nonce && r.hdr("content-security-policy").find("script-src 'unsafe-inline'") == std::string::npos, "another nonce: %s", r.hdr("content-security-policy").c_str());
        CHECK(built_in["content-security-policy"].find("default-src 'none'") != std::string::npos, "built-in CSP: %s", built_in["content-security-policy"].c_str());
        r = roundtrip(P, req(P, "GET", "/health"));
        CHECK(r.status == 200 && r.body == "{\"status\":\"ok\",\"model\":\"mock-1\",\"busy\":false,\"queued\":0,\"vision\":false,\"workspace\":false,\"context_length\":4096,\"version\":{},\"features\":{\"tokenize\":false,\"sessions\":false,\"prompt_cache\":false}}", "health unchanged: %s", r.body.c_str());
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", false, 5)));
        const size_t at = r.body.find("\"usage\":");
        CHECK(r.status == 200 && at != std::string::npos && r.body.compare(at + 8, usage_today.size() + 11, usage_today + ",\"recipe\":{") == 0, "usage unchanged: %s", r.body.c_str());
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", true, 5, ",\"stream_options\":{\"include_usage\":true}")));
        CHECK(r.status == 200 && r.body.find("\"usage\":" + usage_today + "}") != std::string::npos, "stream usage unchanged: %s", r.body.c_str());
        // a generator that sets engine_json: usage.engine in the JSON answer and in the final usage chunk, still valid JSON
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("engine", false, 4)));
        Json j;
        CHECK(r.status == 200 && json_validate(r.body).empty() && parse_json(r.body, j) && j.at("usage").at("engine").at("prompt_ms").as_i64() == 1 &&
                  j.at("usage").at("completion_tokens").as_i64() == 4 && r.body.find("\"engine\":{\"prompt_ms\":1}},\"recipe\":{") != std::string::npos,
              "usage.engine (JSON): %s", r.body.c_str());
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("engine", true, 4, ",\"stream_options\":{\"include_usage\":true}")));
        Sse s = parse_sse(r.body);
        bool last_ok = false;
        if (s.ok && !s.events.empty()) {
            const Json& e = s.events.back();
            last_ok = e.at("choices").size() == 0 && e.at("usage").at("engine").at("prompt_ms").as_i64() == 1;
        }
        CHECK(r.status == 200 && s.ok && s.done && s.usage && last_ok && r.body.find("\"engine\":{\"prompt_ms\":1}") != std::string::npos,
              "usage.engine (stream): %s", r.body.c_str());
    }
    {   // page_html and health_extra set
        ApiOptions o = test_options();
        o.page_html = "<!DOCTYPE html><p>x";
        o.health_extra = [] { return std::string("{\"x\":1}"); };
        Fixture f(o);
        const int P = f.port;
        Resp r = roundtrip(P, req(P, "GET", "/"));
        CHECK(r.ok && r.status == 200 && r.body == "<!DOCTYPE html><p>x", "page_html: %d '%s'", r.status, r.body.c_str());
        for (const char* k : kHdrs) CHECK(r.hdr(k).size() == built_in[k].size() && (!strcmp(k, "content-security-policy") || r.hdr(k) == built_in[k]), "header %s: '%s' against '%s'", k, r.hdr(k).c_str(), built_in[k].c_str());
        r = roundtrip(P, req(P, "HEAD", "/"), 5000, true);
        CHECK(r.status == 200 && r.body.empty() && r.hdr("content-security-policy").size() == built_in["content-security-policy"].size(), "HEAD / with page_html: %d",
              r.status);
        r = roundtrip(P, req(P, "GET", "/health"));
        Json j;
        CHECK(r.status == 200 && r.body == "{\"status\":\"ok\",\"model\":\"mock-1\",\"busy\":false,\"queued\":0,\"vision\":false,\"workspace\":false,\"context_length\":4096,\"version\":{},\"features\":{\"tokenize\":false,\"sessions\":false,\"prompt_cache\":false},\"engine\":{\"x\":1}}" &&
                  parse_json(r.body, j) && j.at("engine").at("x").as_i64() == 1,
              "health_extra: %s", r.body.c_str());
    }
    {   // health_extra returning "": no member
        ApiOptions o = test_options();
        o.health_extra = [] { return std::string(); };
        Fixture f(o);
        Resp r = roundtrip(f.port, req(f.port, "GET", "/health"));
        CHECK(r.status == 200 && r.body == "{\"status\":\"ok\",\"model\":\"mock-1\",\"busy\":false,\"queued\":0,\"vision\":false,\"workspace\":false,\"context_length\":4096,\"version\":{},\"features\":{\"tokenize\":false,\"sessions\":false,\"prompt_cache\":false}}", "health_extra empty: %s", r.body.c_str());
    }
}

static void test_basic(Fixture& f) {
    printf("[api] health, models, page, non-streaming and streaming chat\n");
    int P = f.port;
    Resp r = roundtrip(P, req(P, "GET", "/health"));
    Json j;
    CHECK(r.ok && r.status == 200 && parse_json(r.body, j) && j.at("status").as_string() == "ok", "health: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "GET", "/v1/models"));
    CHECK(r.ok && r.status == 200 && parse_json(r.body, j) && j.at("data").at(0).at("id").as_string() == "mock-1", "models: %s", r.body.c_str());
    r = roundtrip(P, req(P, "GET", "/v1/models/mock-1"));
    CHECK(r.status == 200, "model by id: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/v1/models/other"));
    CHECK(r.status == 404, "unknown model id: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/"));
    CHECK(r.ok && r.status == 200 && r.hdr("content-type").find("text/html") == 0 && r.body.find("/v1/chat/completions") != std::string::npos &&
              r.body.find("http://") == std::string::npos && r.body.find("https://") == std::string::npos &&
              r.hdr("content-security-policy").find("default-src 'none'") != std::string::npos,
          "page: %d, %zu bytes", r.status, r.body.size());

    // non-streaming
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", false, 5)));
    CHECK(r.ok && r.status == 200 && r.hdr("content-type") == "application/json", "chat: %d %s", r.status, r.body.c_str());
    if (parse_json(r.body, j)) {
        CHECK(j.at("object").as_string() == "chat.completion" && j.at("id").as_string().compare(0, 9, "chatcmpl-") == 0 &&
                  j.at("model").as_string() == "mock-1",
              "envelope %s", r.body.c_str());
        const Json& c0 = j.at("choices").at(0);
        CHECK(c0.at("message").at("role").as_string() == "assistant" && c0.at("message").at("content").as_string() == expected_tokens(5),
              "content %s", r.body.c_str());
        CHECK(c0.at("finish_reason").as_string() == "length", "finish %s", r.body.c_str());
        CHECK(!c0.at("message").has("reasoning_content"), "no reasoning expected");
        const Json& u = j.at("usage");
        CHECK(u.at("completion_tokens").as_i64() == 5 && u.at("prompt_tokens").as_i64() == 13 && u.at("total_tokens").as_i64() == 18 &&
                  u.at("prompt_tokens_details").at("cached_tokens").as_i64() == 3,
              "usage %s", r.body.c_str());
    } else CHECK(false, "chat body not JSON: %s", r.body.c_str());
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        const ChatRequest& q = f.mock.last;
        CHECK(q.messages.size() == 2 && q.messages[0].role == "system" && q.messages[0].content == "be brief" && q.messages[1].content == "hello" &&
                  q.max_tokens == 5 && q.reasoning_effort == "high" && std::fabs(q.temperature - 0.7f) < 1e-6 && !q.has_seed,
              "request as seen by the generator");
    }
    // EOS before max_tokens -> "stop"
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:0:3", false, 10)));
    CHECK(parse_json(r.body, j) && j.at("choices").at(0).at("finish_reason").as_string() == "stop" &&
              j.at("choices").at(0).at("message").at("content").as_string() == expected_tokens(3),
          "eos: %s", r.body.c_str());
    // default max_tokens (16) and its clamp by the context (4096)
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("x", false)));
    CHECK(parse_json(r.body, j) && j.at("usage").at("completion_tokens").as_i64() == 16, "default max_tokens: %s", r.body.c_str());
    // parameters
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions",
                         chat_body("params", false, 1000000, ",\"temperature\":0,\"top_p\":0.5,\"min_p\":0.1,\"top_k\":40,\"seed\":-1,"
                                                             "\"reasoning_effort\":\"max\",\"n\":1,\"stop\":null,\"presence_penalty\":0,"
                                                             "\"tools\":[],\"response_format\":{\"type\":\"text\"},\"user\":\"u\",\"metadata\":{}")));
    CHECK(parse_json(r.body, j) && j.at("choices").at(0).at("message").at("content").as_string() ==
                                       "T=0.000 P=0.500 M=0.100 K=40 S=1:18446744073709551615 N=4096 E=max",
          "params: %s", r.body.c_str());
    // content parts, developer role, assistant reasoning replay
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions",
                         "{\"messages\":[{\"role\":\"developer\",\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"b\"}]},"
                         "{\"role\":\"user\",\"content\":\"q1\"},{\"role\":\"assistant\",\"content\":null,\"reasoning_content\":\"r1\"},"
                         "{\"role\":\"user\",\"content\":\"q2\"}]}"));
    CHECK(r.status == 200, "parts: %d %s", r.status, r.body.c_str());
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        const ChatRequest& q = f.mock.last;
        CHECK(q.messages.size() == 4 && q.messages[0].role == "system" && q.messages[0].content == "a\nb" && q.messages[2].content.empty() &&
                  q.messages[2].reasoning == "r1",
              "parts as seen by the generator");
    }
    // reasoning
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("reason", false)));
    CHECK(parse_json(r.body, j) && j.at("choices").at(0).at("message").at("reasoning_content").as_string() == "think more" &&
              j.at("choices").at(0).at("message").at("content").as_string() == "answer" &&
              j.at("usage").at("completion_tokens_details").at("reasoning_tokens").as_i64() == 2,
          "reasoning: %s", r.body.c_str());

    // streaming
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:2", true, 12, ",\"stream_options\":{\"include_usage\":true}")));
    CHECK(r.ok && r.status == 200 && r.chunked && r.hdr("content-type").find("text/event-stream") == 0 && r.hdr("cache-control") == "no-cache",
          "stream head: %d chunked=%d %s", r.status, (int)r.chunked, r.hdr("content-type").c_str());
    Sse s = parse_sse(r.body);
    CHECK(s.ok && s.done && s.content == expected_tokens(12) && s.finish == "length" && s.usage && s.error.empty(), "sse: ok=%d done=%d '%s' %s %s",
          (int)s.ok, (int)s.done, s.content.c_str(), s.finish.c_str(), s.why.c_str());
    if (!s.events.empty()) {
        const Json& d0 = s.events[0].at("choices").at(0).at("delta");
        CHECK(d0.at("role").as_string() == "assistant" && s.events[0].at("object").as_string() == "chat.completion.chunk", "first chunk");
        CHECK(s.events.back().at("choices").size() == 0 && s.events.back().at("usage").at("completion_tokens").as_i64() == 12, "usage chunk");
    }
    CHECK(r.chunks.size() >= 6, "the stream arrived in %zu chunks (expected incremental delivery)", r.chunks.size());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("reason", true)));
    s = parse_sse(r.body);
    CHECK(s.ok && s.done && s.reasoning == "think more" && s.content == "answer" && s.finish == "stop" && !s.usage, "stream reasoning");
    // UTF-8 split across deltas, invalid bytes from the generator
    for (bool st : {false, true}) {
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("utf8split", st)));
        std::string got;
        if (st) { s = parse_sse(r.body); got = s.content; CHECK(s.ok, "utf8 sse: %s", s.why.c_str()); }
        else if (parse_json(r.body, j)) got = j.at("choices").at(0).at("message").at("content").as_string();
        CHECK(got == "a\xC3\xA9" "b\xE2\x82\xAC\xF0\x9F\x98\x80z", "utf8split stream=%d: '%s'", (int)st, got.c_str());
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("badutf8", st)));
        if (st) { s = parse_sse(r.body); got = s.content; CHECK(s.ok, "badutf8 sse: %s", s.why.c_str()); }
        else if (parse_json(r.body, j)) got = j.at("choices").at(0).at("message").at("content").as_string();
        CHECK(got == "x\xEF\xBF\xBDy\xEF\xBF\xBD", "badutf8 stream=%d: '%s'", (int)st, got.c_str());
    }
    // generator errors
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("error-early", true)));
    CHECK(r.status == 400 && parse_json(r.body, j) && j.at("error").at("code").as_string() == "context_length_exceeded", "error-early: %d %s",
          r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("error-late", true)));
    s = parse_sse(r.body);
    CHECK(r.status == 200 && s.ok && s.done && s.content == "part" && s.error == "boom", "error-late stream: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("error-late", false)));
    CHECK(r.status == 500 && parse_json(r.body, j) && j.at("error").at("message").as_string() == "boom", "error-late json: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("throw", false)));
    CHECK(r.status == 500 && r.body.find("mock exception") != std::string::npos, "throw: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("nofinish", false)));
    CHECK(r.status == 500 && r.body.find("without finishing") != std::string::npos, "nofinish: %d %s", r.status, r.body.c_str());
    // the last message is one the model can answer
    for (const char* last : {"{\"role\":\"assistant\",\"content\":\"b\"}", "{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"f\"}}]}"}) {
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", std::string("{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},") + last + "]}"));
        CHECK(r.status == 400 && r.body.find("last message") != std::string::npos && r.body.find("invalid_conversation") != std::string::npos, "%s: %d %s", last, r.status, r.body.c_str());
    }
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"system\",\"content\":\"a\"}]}"));
    CHECK(r.status == 400, "only a system message: %d %s", r.status, r.body.c_str());
    // the server is still healthy after the failures
    r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200 && r.body.find("\"busy\":false") != std::string::npos, "health after errors: %s", r.body.c_str());
}

static void test_keepalive(Fixture& f) {
    printf("[http] keep-alive, pipelining, HEAD, OPTIONS, routes, Expect, chunked request\n");
    int P = f.port;
    Cli c(P);
    for (int i = 0; i < 3; i++) {
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("k", i == 1, 2)));
        Resp r = c.read();
        CHECK(r.ok && r.status == 200 && r.hdr("connection") == "keep-alive", "keep-alive request %d: %d", i, r.status);
    }
    // pipelined: three requests in one write
    c.send_all(req(P, "GET", "/health") + req(P, "POST", "/v1/chat/completions", chat_body("p", false, 3)) + req(P, "GET", "/v1/models"));
    Resp a = c.read(), b = c.read(), d = c.read();
    CHECK(a.status == 200 && a.body.find("\"status\"") != std::string::npos && b.status == 200 && b.body.find("t2 ") != std::string::npos &&
              d.status == 200 && d.body.find("\"list\"") != std::string::npos,
          "pipelined: %d %d %d", a.status, b.status, d.status);
    // HEAD: headers only, same connection usable afterwards
    c.send_all(req(P, "HEAD", "/health"));
    Resp h = c.read(5000, true);
    CHECK(h.ok && h.status == 200 && atoi(h.hdr("content-length").c_str()) > 0, "HEAD: %d len=%s", h.status, h.hdr("content-length").c_str());
    c.send_all(req(P, "HEAD", "/"));
    h = c.read(5000, true);
    CHECK(h.status == 200 && atoi(h.hdr("content-length").c_str()) == (int)guard::render_page(chat_page_html(), std::string(32, 'n'), kToken).size(), "HEAD /: %s", h.hdr("content-length").c_str());
    c.send_all(req(P, "GET", "/health"));
    h = c.read();
    CHECK(h.ok && h.status == 200 && h.body.find("\"ok\"") != std::string::npos, "GET after HEAD (no stray body bytes): %d '%s'", h.status, h.body.c_str());
    c.send_all(req(P, "OPTIONS", "/v1/chat/completions"));
    h = c.read();
    CHECK(h.status == 204 && h.hdr("allow").find("POST") != std::string::npos && h.body.empty(), "OPTIONS: %d allow=%s", h.status, h.hdr("allow").c_str());
    c.send_all("OPTIONS * HTTP/1.1\r\nHost: localhost\r\n\r\n");
    h = c.read();
    CHECK(h.status == 204, "OPTIONS *: %d", h.status);
    c.send_all(req(P, "GET", "/nope"));
    h = c.read();
    Json j;
    CHECK(h.status == 404 && parse_json(h.body, j) && j.has("error"), "404: %d %s", h.status, h.body.c_str());
    c.send_all(req(P, "GET", "/v1/chat/completions"));
    h = c.read();
    CHECK(h.status == 405 && h.hdr("allow").find("POST") != std::string::npos, "405: %d", h.status);
    c.send_all(req(P, "DELETE", "/health"));
    h = c.read();
    CHECK(h.status == 405, "DELETE: %d", h.status);
    c.send_all(req(P, "GET", "/etc/passwd") + req(P, "GET", "/../../x") + req(P, "GET", "/index.html"));
    for (int i = 0; i < 3; i++) { h = c.read(); CHECK(h.status == 404, "no file serving: %d", h.status); }
    // still the same connection
    c.send_all(req(P, "GET", "/health"));
    h = c.read();
    CHECK(h.status == 200 && !c.closed, "connection survived %d", h.status);
    // Expect: 100-continue
    {
        Cli e(P);
        std::string body = chat_body("e", false, 2);
        e.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n");
        Resp i = e.read(3000, false, nullptr, true);
        CHECK(i.status == 100, "100 Continue: %d", i.status);
        e.send_all(body);
        Resp r = e.read();
        CHECK(r.status == 200, "after 100: %d", r.status);
    }
    // chunked request body (with extension and trailer), HTTP/1.0
    {
        std::string body = chat_body("chunky", false, 2);
        std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n";
        for (size_t i = 0; i < body.size(); i += 7) {
            std::string part = body.substr(i, 7);
            raw += strf("%zx;ext=1\r\n", part.size()) + part + "\r\n";
        }
        raw += "0\r\nX-Trailer: 1\r\n\r\n";
        Resp r = roundtrip(P, raw);
        CHECK(r.status == 200 && r.body.find("t1 ") != std::string::npos, "chunked body: %d %s", r.status, r.body.c_str());
        {
            std::lock_guard<std::mutex> g(f.mock.m);
            CHECK(f.mock.last.messages.back().content == "chunky", "chunked body content");
        }
        r = roundtrip(P, "GET /health HTTP/1.0\r\n\r\n");
        CHECK(r.status == 200 && r.hdr("connection") == "close", "HTTP/1.0: %d %s", r.status, r.hdr("connection").c_str());
    }
}

static void test_errors(Fixture& f) {
    printf("[api] malformed input: JSON, content type, UTF-8, fields, protocol errors, limits\n");
    int P = f.port;
    auto post = [&](const std::string& body, const char* ct = "application/json") { return roundtrip(P, req(P, "POST", "/v1/chat/completions", body, "", ct)); };
    struct Bad { std::string body; int status; const char* needle; } bads[] = {
        {"", 400, "malformed JSON"},
        {"{", 400, "malformed JSON"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],}", 400, "malformed JSON"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"messages\":[]}", 400, "duplicate"},
        {"[1,2]", 400, "JSON object"},
        {"{}", 400, "messages"},
        {"{\"messages\":[]}", 400, "messages"},
        {"{\"messages\":\"hi\"}", 400, "messages"},
        {"{\"messages\":[1]}", 400, "messages[0]"},
        {"{\"messages\":[{\"content\":\"x\"}]}", 400, "role"},
        {"{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}", 400, "must follow"},
        {"{\"messages\":[{\"role\":\"function\",\"content\":\"x\"}]}", 400, "not supported"},
        {"{\"messages\":[{\"role\":\"user\"}]}", 400, "content is required"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":5}]}", 400, "content"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{}}]}]}", 400, "only text"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"system\",\"content\":\"b\"}]}", 400, "first message"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"a\",\"reasoning_content\":\"r\"}]}", 400, "assistant"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":3}", 400, "temperature"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":\"hot\"}", 400, "temperature"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":1e999}", 400, "temperature"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_p\":0}", 400, "top_p"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":0}", 400, "max_tokens"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":2.5}", 400, "max_tokens"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"seed\":1.5}", 400, "seed"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":\"yes\"}", 400, "stream"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"reasoning_effort\":\"extreme\"}", 400, "reasoning_effort"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"n\":2}", 400, "n = 1"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]}", 400, "stop"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stop\":[\"\"]}", 400, "stop"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"presence_penalty\":2.5}", 400, "presence_penalty"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logit_bias\":{\"x\":1}}", 400, "logit_bias"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"logit_bias\":{\"5\":101}}", 400, "logit_bias"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_logprobs\":21,\"logprobs\":true}", 400, "top_logprobs"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{}]}", 400, "tools"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"top_logprobs\":2}", 400, "top_logprobs"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"response_format\":{\"type\":\"json_object\"}}", 400, "response_format"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\xFF\"}]}", 400, "UTF-8"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\xC0\x80\"}]}", 400, "UTF-8"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\xED\xA0\x80\"}]}", 400, "UTF-8"},
        {"{\"messages\":[{\"role\":\"user\",\"content\":\"x\xE2\x82\"}]}", 400, "UTF-8"},
        {std::string(5000, '[') , 400, "too deep"},
    };
    for (auto& b : bads) {
        Resp r = post(b.body);
        Json j;
        bool js = parse_json(r.body, j) && j.has("error") && j.at("error").at("message").is_string();
        CHECK(r.ok && r.status == b.status && js && r.body.find(b.needle) != std::string::npos, "body '%.60s' -> %d %s", b.body.c_str(), r.status,
              r.body.c_str());
    }
    // escaped lone surrogate: accepted (becomes U+FFFD like nc::Json)
    Resp r = post("{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud800\"}],\"max_tokens\":1}");
    CHECK(r.status == 200, "lone surrogate escape: %d", r.status);
    // content type
    r = post(chat_body("x", false), "text/plain");
    CHECK(r.status == 415, "text/plain: %d", r.status);
    r = post(chat_body("x", false), nullptr);
    CHECK(r.status == 415, "no content type: %d", r.status);
    r = post(chat_body("x", false), "application/json; charset=latin-1");
    CHECK(r.status == 415, "latin-1: %d", r.status);
    r = post(chat_body("x", false, 1), "Application/JSON ; charset=\"UTF-8\"");
    CHECK(r.status == 200, "case-insensitive media type: %d %s", r.status, r.body.c_str());
    // protocol errors: each must get a 4xx/5xx and a close
    struct Raw { std::string raw; int status; } raws[] = {
        {"HELLO\r\n\r\n", 400},
        {"GET /health HTTP/1.1\r\n\r\n", 400},                                        // no Host
        {"GET /health HTTP/2.0\r\nHost: x\r\n\r\n", 505},
        {"GET /health HTTP/1.1\r\nHost: localhost\r\nHost: localhost\r\n\r\n", 400},
        {"GET  /health HTTP/1.1\r\nHost: localhost\r\n\r\n", 400},
        {"GET http://localhost/health HTTP/1.1\r\nHost: localhost\r\n\r\n", 400},
        {"GET /health HTTP/1.1\r\nHost: localhost\r\nBad Header: x\r\n\r\n", 400},
        {"GET /health HTTP/1.1\r\nHost: localhost\r\n folded\r\n\r\n", 400},
        {"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400},
        {"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n12345", 400},
        {"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n", 400},
        {"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n", 501},
        {"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 400},
        {"GET /health HTTP/1.1\r\nHost: localhost\r\nX: " + std::string(20000, 'a') + "\r\n\r\n", 431},
        {"GET /" + std::string(9000, 'a') + " HTTP/1.1\r\nHost: localhost\r\n\r\n", 414},
        {"GET /health HTTP/1.1\r\nHost: evil.example.com\r\n\r\n", 403},
        {"GET /health HTTP/1.1\r\nHost: localhost:abc\r\n\r\n", 403},
    };
    for (auto& x : raws) {
        Cli c(P);
        c.send_all(x.raw);
        Resp rr = c.read(3000);
        bool closed = rr.status == 403 ? true : c.wait_closed(3000);
        CHECK(rr.ok && rr.status == x.status && closed, "raw '%.40s' -> %d (closed %d)", x.raw.c_str(), rr.status, (int)closed);
    }
    {
        std::string many = "GET /health HTTP/1.1\r\nHost: localhost\r\n";
        for (int i = 0; i < 150; i++) many += "X-" + std::to_string(i) + ": 1\r\n";
        Resp rr = roundtrip(P, many + "\r\n");
        CHECK(rr.status == 431, "150 header fields: %d", rr.status);
    }
    // oversized bodies (limit 2 MB in this fixture)
    {
        Cli c(P);
        c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 3000000\r\n\r\n");
        Resp rr = c.read(3000);
        CHECK(rr.status == 413, "oversized Content-Length: %d", rr.status);
        Json e;                              // the layout of every other error: a client library reads "code" as a text
        CHECK(parse_json(rr.body, e) && e.at("error").at("code").is_string() && e.at("error").at("code").as_string() == "too_large" && e.at("error").at("param").is_null(),
              "error of the HTTP layer: %s", rr.body.c_str());
    }
    {   // a client that sends all of its body before it reads: the answer still arrives
        Cli c(P);
        const size_t n = (size_t)24 << 20;
        bool sent = c.send_all(strf("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n\r\n", n));
        const std::string piece(65536, 'a');
        for (size_t i = 0; i < n && sent; i += piece.size()) sent = c.send_all(piece);
        Resp rr = c.read(5000);
        CHECK(sent && rr.status == 413, "24 MB in pieces: sent %d, %d", (int)sent, rr.status);
    }
    {
        Cli c(P);
        c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n");
        std::string piece(256 * 1024, 'a');
        std::string ch = strf("%zx\r\n", piece.size()) + piece + "\r\n";
        bool rejected = false;
        for (int i = 0; i < 20 && !rejected; i++) {
            if (!c.send_all(ch)) break;
            fd_set rd;
            FD_ZERO(&rd);
            FD_SET(c.s, &rd);
            timeval tv{0, 1000};
            if (select(0, &rd, nullptr, nullptr, &tv) > 0) rejected = true;
        }
        Resp rr = c.read(3000);
        CHECK(rr.status == 413, "oversized chunked body: %d", rr.status);
    }
    r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200, "alive after protocol errors");
    // a card without the instructions of the kernels is refused by name (gpu::init)
    CHECK(gpu::arch_error("RTX 3090", 8, 6).empty() && gpu::arch_error("RTX 5070 Ti", 12, 0).empty() && gpu::arch_error("TITAN RTX", 7, 5).find("TITAN RTX") != std::string::npos, "arch_error");
}

static void test_big_prompt(Fixture& f) {
    printf("[api] 1 MB prompt\n");
    int P = f.port;
    std::string u = "echo-len ";
    std::mt19937 rng(5);
    const char* pieces[] = {"abc ", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\"q\"", "\\", "\n", "\t", "<>&"};
    while (u.size() < (1u << 20)) u += pieces[rng() % 9];
    u.resize(1u << 20);
    u = api_utf8_sanitize(u);          // the cut may have split a character
    while (u.size() > (1u << 20)) u.pop_back();
    if (!utf8_valid(u)) u.pop_back();
    if (!utf8_valid(u)) u.pop_back();
    if (!utf8_valid(u)) u.pop_back();
    std::string body = chat_body(u, false);
    auto t = Clock::now();
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", body), 15000);
    double ms = ms_since(t);
    Json j;
    std::string want = strf("%zu:%016llx", u.size(), (unsigned long long)fnv(u));
    CHECK(r.status == 200 && parse_json(r.body, j) && j.at("choices").at(0).at("message").at("content").as_string() == want, "1 MB prompt: %d %s",
          r.status, r.body.substr(0, 200).c_str());
    printf("  prompt of %zu bytes (JSON body %zu bytes) answered in %.1f ms\n", u.size(), body.size(), ms);
}

static void test_queue_and_cancel(Fixture& f) {
    printf("[api] concurrency: queue, 503, disconnects (streaming, non-streaming, queued)\n");
    int P = f.port;
    Mock& m = f.mock;
    {
        std::lock_guard<std::mutex> g(m.m);
        m.order.clear();
    }
    // A: streaming, 30 tokens x 30 ms
    Cli A(P);
    A.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:30", true, 30)));
    std::string a_body;
    Resp ra;
    std::thread ta([&] { ra = A.read(10000); });
    CHECK(wait_until([&] { return roundtrip(P, req(P, "GET", "/health")).body.find("\"busy\":true") != std::string::npos; }, 3000), "A running");
    // B, C queued
    Cli B(P), C(P);
    B.send_all(req(P, "POST", "/v1/chat/completions", chat_body("B-job", false, 3)));
    CHECK(wait_until([&] { return f.srv->stats().queued == 1; }, 15000), "B queued");
    C.send_all(req(P, "POST", "/v1/chat/completions", chat_body("C-job", false, 3)));
    CHECK(wait_until([&] { return f.srv->stats().queued == 2; }, 15000), "C queued");
    Resp hq = roundtrip(P, req(P, "GET", "/health"));
    CHECK(hq.body.find("\"queued\":2") != std::string::npos, "health shows the queue: %s", hq.body.c_str());
    // D: queue full -> 503 at once
    auto t = Clock::now();
    Resp rd = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("D-job", false, 3)));
    double d_ms = ms_since(t);
    CHECK(rd.status == 503 && rd.hdr("retry-after") == "1" && rd.body.find("busy") != std::string::npos && d_ms < 500, "D: %d in %.0f ms", rd.status,
          d_ms);
    Resp rb = B.read(10000), rc = C.read(10000);
    ta.join();
    Sse sa = parse_sse(ra.body);
    CHECK(ra.status == 200 && sa.ok && sa.done && sa.content == expected_tokens(30), "A content");
    CHECK(rb.status == 200 && rb.body.find("t2 ") != std::string::npos && rc.status == 200, "B %d C %d", rb.status, rc.status);
    {
        std::lock_guard<std::mutex> g(m.m);
        bool ok = m.order.size() == 3 && m.order[0] == "gen:30" && m.order[1] == "B-job" && m.order[2] == "C-job";
        CHECK(ok, "FIFO order (%zu runs)", m.order.size());
    }

    // streaming disconnect mid-generation
    int c0 = m.cancels;
    {
        Cli E(P);
        E.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", true, 1000)));
        int events = 0;
        E.read(10000, false, [&](const std::string& c) {
            for (size_t p = c.find("data: "); p != std::string::npos; p = c.find("data: ", p + 1)) events++;
            return events < 5;
        });
        CHECK(events >= 5, "E received %d events before closing", events);
        auto tc = Clock::now();
        long long t_close = std::chrono::duration_cast<std::chrono::milliseconds>(tc.time_since_epoch()).count();
        E.close();
        bool seen = wait_until([&] { return m.cancels > c0; }, 3000);
        CHECK(seen && m.emitted_last < 100, "the generator was told to stop (cancels %d, emitted %d)", m.cancels.load(), m.emitted_last.load());
        printf("  streaming client closed: generator cancelled %lld ms later after %d tokens\n", (long long)(m.cancel_seen_ms - t_close),
               m.emitted_last.load());
    }
    // non-streaming disconnect (abortive close)
    c0 = m.cancels;
    {
        Cli H(P);
        H.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", false, 1000)));
        CHECK(wait_until([&] { return f.srv->stats().busy; }, 15000), "H running");
        sleep_ms(200);
        long long t_close = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
        H.abort_conn();
        bool seen = wait_until([&] { return m.cancels > c0; }, 3000);
        CHECK(seen, "non-streaming disconnect cancelled the generator");
        printf("  non-streaming client reset: generator cancelled %lld ms later\n", (long long)(m.cancel_seen_ms - t_close));
    }
    // disconnect while queued: the job must never run
    CHECK(wait_until([&] { return !f.srv->stats().busy; }, 3000), "idle again");
    {
        Cli F(P);
        F.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", false, 25)));
        CHECK(wait_until([&] { return f.srv->stats().busy; }, 15000), "F running");
        {
            Cli G(P);
            G.send_all(req(P, "POST", "/v1/chat/completions", chat_body("G-queued-then-gone", false, 3)));
            CHECK(wait_until([&] { return f.srv->stats().queued == 1; }, 15000), "G queued");
            G.close();
            CHECK(wait_until([&] { return f.srv->stats().queued == 0; }, 2000), "G removed from the queue at once");
        }
        Resp rf = F.read(10000);
        CHECK(rf.status == 200, "F completed: %d", rf.status);
        sleep_ms(100);
        std::lock_guard<std::mutex> g(m.m);
        bool ran = std::find(m.order.begin(), m.order.end(), "G-queued-then-gone") != m.order.end();
        CHECK(!ran, "the abandoned queued request was not generated");
    }
    // many concurrent short clients: every one gets 200 or 503, nothing hangs
    {
        std::vector<std::thread> th;
        std::atomic<int> ok{0}, busy{0}, other{0};
        for (int i = 0; i < 12; i++)
            th.emplace_back([&, i] {
                Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:5", i % 2 == 0, 4)), 10000);
                if (r.status == 200) ok++;
                else if (r.status == 503) busy++;
                else other++;
            });
        for (auto& t2 : th) t2.join();
        CHECK(other == 0 && ok >= 3 && ok + busy == 12, "12 concurrent clients: %d ok, %d busy, %d other", ok.load(), busy.load(), other.load());
        printf("  12 concurrent clients: %d served, %d got 503\n", ok.load(), busy.load());
    }
}

static void test_timeouts(Fixture& f) {
    printf("[http] slow-loris head, slow body, idle keep-alive\n");
    int P = f.port;
    {
        Cli c(P);
        auto t = Clock::now();
        std::string head = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Slow: ";
        c.send_all(head);
        bool closed = false;
        for (int i = 0; i < 40 && !closed; i++) {        // one byte every 100 ms, forever
            if (!c.send_all("a")) break;
            fd_set rd;
            FD_ZERO(&rd);
            FD_SET(c.s, &rd);
            timeval tv{0, 100000};
            if (select(0, &rd, nullptr, nullptr, &tv) > 0) closed = true;
        }
        Resp r = c.read(2000);
        double ms = ms_since(t);
        CHECK(r.status == 408 && ms < 2500, "slow-loris: %d after %.0f ms", r.status, ms);
        printf("  slow-loris head cut after %.0f ms (header timeout 800 ms)\n", ms);
    }
    {
        Cli c(P);
        auto t = Clock::now();
        c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{\"mess");
        Resp r = c.read(4000);
        double ms = ms_since(t);
        CHECK(r.status == 408 && ms > 1300 && ms < 3000, "slow body: %d after %.0f ms", r.status, ms);
    }
    for (int way = 0; way < 3; way++) {
        // a slow link: the body takes longer than the 1500 ms of the option. It is read while it goes on arriving (with a length, in
        // chunks); after a pause of more than 1500 ms, or with a few bytes at a time, it is cut
        Cli c(P);
        auto t = Clock::now();
        const std::string head = "{\"messages\":[{\"role\":\"user\",\"content\":\"", tail = "\"}]}";
        const std::string body = head + std::string(10 * 12000 - head.size() - tail.size(), 'a') + tail;
        c.send_all(std::string("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n") +
                   (way == 1 ? "Transfer-Encoding: chunked\r\n\r\n" : "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n"));
        for (size_t k = 0; k < (way == 2 ? 3 : 10); k++) {
            sleep_ms(250);
            if (!c.send_all(way == 1 ? strf("%x\r\n", 12000) + body.substr(k * 12000, 12000) + "\r\n" : body.substr(k * 12000, 12000))) break;
        }
        if (way == 1) c.send_all("0\r\n\r\n");
        Resp r = c.read(8000);
        double ms = ms_since(t);
        if (way < 2) CHECK(r.status == 200 && ms > 2400, "steady body, way %d: %d after %.0f ms", way, r.status, ms);
        else CHECK(r.status == 408 && ms > 2000 && ms < 5000, "a body that stops: %d after %.0f ms", r.status, ms);
    }
    {
        Cli c(P);
        auto t = Clock::now();
        Resp r = c.read(4000);          // never send anything
        double ms = ms_since(t);
        CHECK(r.status == 408 && ms < 2000, "silent connection: %d after %.0f ms", r.status, ms);
    }
    {
        Cli c(P);
        c.send_all(req(P, "GET", "/health"));
        Resp r = c.read();
        auto t = Clock::now();
        bool closed = c.wait_closed(4000);
        double ms = ms_since(t);
        CHECK(r.status == 200 && closed && ms > 800 && ms < 2500, "idle keep-alive closed after %.0f ms (idle timeout 1000)", ms);
    }
}

static void test_fuzz(Fixture& f) {
    printf("[api] hostile input: 3000 mutated requests\n");
    int P = f.port;
    std::mt19937_64 rng(4242);
    std::string base = chat_body("fz", false, 2, ",\"temperature\":0.5,\"stream_options\":{\"include_usage\":false}");
    const char alpha[] = "{}[]\",:\\u0123456789eE+-.tfnrl \x80\xC3\xA9\xFF\x00";
    std::map<int, int> seen;
    int incomplete = 0;
    std::unique_ptr<Cli> c(new Cli(P));
    for (int it = 0; it < 3000; it++) {
        std::string s = base;
        int k = 1 + (int)(rng() % 5);
        for (int m = 0; m < k; m++) {
            size_t pos = rng() % (s.size() + 1);
            int op = (int)(rng() % 3);
            if (op == 0 && pos < s.size()) s.erase(pos, 1);
            else if (op == 1) s.insert(pos, 1, alpha[rng() % (sizeof alpha - 1)]);
            else if (pos < s.size()) s[pos] = alpha[rng() % (sizeof alpha - 1)];
        }
        bool stream = s.find("\"stream\"") != std::string::npos;
        if (!c->send_all(req(P, "POST", "/v1/chat/completions", s))) { c.reset(new Cli(P)); c->send_all(req(P, "POST", "/v1/chat/completions", s)); }
        Resp r = c->read(5000);
        if (!r.ok) incomplete++;
        seen[r.status]++;
        if (r.status != 200 || stream || c->closed || r.hdr("connection") == "close") c.reset(new Cli(P));
    }
    std::string hist;
    for (auto& [k, v] : seen) hist += strf(" %d:%d", k, v);
    printf("  statuses:%s\n", hist.c_str());
    CHECK(incomplete == 0, "%d incomplete responses", incomplete);
    for (auto& [k, v] : seen) CHECK(k == 200 || k == 400, "unexpected status %d (%d times)", k, v);
    Resp r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200, "alive after fuzzing");
}

static void test_api_key() {
    printf("[api] bearer API key\n");
    ApiOptions o = test_options();
    o.api_key = "s3cret-key";
    Fixture f(o);
    int P = f.port;
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("k", false, 1)));
    CHECK(r.status == 401 && r.hdr("www-authenticate") == "Bearer", "no key: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("k", false, 1), "Authorization: Bearer wrong\r\n"));
    CHECK(r.status == 401, "wrong key: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("k", false, 1), "Authorization: Bearer s3cret-key2\r\n"));
    CHECK(r.status == 401, "longer key: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("k", false, 1), "Authorization: Bearer s3cret-key\r\n"));
    CHECK(r.status == 200, "right key: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/v1/models", "", "Authorization: bearer s3cret-key\r\n"));
    CHECK(r.status == 200, "scheme is case-insensitive: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/v1/models"));
    CHECK(r.status == 401, "models without key: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200, "health without key: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/"));
    CHECK(r.status == 200, "page without key: %d", r.status);
    CHECK(f.mock.calls == 1, "only the authorised request reached the generator (%d)", f.mock.calls.load());
}

static void test_shutdown() {
    printf("[http] shutdown with active clients, start/stop cycles (handles, sockets)\n");
    double worst = 0;
    DWORD h0 = 0, h1 = 0;
    for (int cycle = 0; cycle < 6; cycle++) {
        if (cycle == 1) GetProcessHandleCount(GetCurrentProcess(), &h0);
        ApiOptions o = test_options();
        Fixture f(o);
        int P = f.port;
        // a streaming client, a queued one, an idle keep-alive one, a half-sent head
        Cli s(P), q(P), idle(P), half(P);
        s.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", true, 1000)));
        wait_until([&] { return f.srv->stats().busy; }, 15000);
        q.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:0", false, 3)));
        idle.send_all(req(P, "GET", "/health"));
        idle.read();
        half.send_all("GET /health HTTP/1.1\r\nHo");
        wait_until([&] { return f.srv->stats().queued == 1; }, 15000);
        sleep_ms(100);
        double ms = f.stop();
        worst = std::max(worst, ms);
        CHECK(ms < 2000, "stop took %.0f ms", ms);
        CHECK(f.srv->stats().http.open_connections == 0, "open connections after stop: %d", f.srv->stats().http.open_connections);
        Resp rq = q.read(2000);
        CHECK(rq.status == 503 || !rq.ok, "queued request at shutdown: %d", rq.status);
        CHECK(s.wait_closed(2000) && idle.wait_closed(2000) && half.wait_closed(2000), "clients see the close");
    }
    GetProcessHandleCount(GetCurrentProcess(), &h1);
    CHECK(h1 <= h0 + 4, "handle count %lu -> %lu over 5 start/stop cycles", (unsigned long)h0, (unsigned long)h1);
    printf("  slowest stop: %.0f ms; process handles %lu -> %lu over 5 cycles\n", worst, (unsigned long)h0, (unsigned long)h1);
    // a port in use is reported, not fatal
    {
        ApiOptions o = test_options();
        Fixture f(o);
        Mock m2;
        ApiOptions o2 = test_options();
        o2.http.port = f.port;
        ApiServer s2(m2, o2);
        std::string e = s2.start();
        CHECK(!e.empty(), "second bind on the same port must fail");
        printf("  port in use: \"%s\"\n", e.c_str());
        ApiOptions o3 = test_options();
        o3.http.bind = "not-an-ip";
        ApiServer s3(m2, o3);
        CHECK(!s3.start().empty(), "invalid bind address must fail");
    }
}

static void test_throughput(Fixture& f) {
    printf("[api] streaming throughput through the server (generator without delay)\n");
    int P = f.port;
    const int N = 4000;
    auto t = Clock::now();
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:0", true, N)), 20000);
    double ms = ms_since(t);
    Sse s = parse_sse(r.body);
    CHECK(s.ok && s.done && s.content == expected_tokens(N), "throughput stream content");
    printf("  %d tokens streamed in %.1f ms (%.1f us per token, %zu SSE events, %zu chunks)\n", N, ms, ms * 1000 / N, s.events.size(), r.chunks.size());
}

// ================================================================================================ adversarial tests
// Adversarial tests. The references used here are independent of the code under test:
//   * UTF-8: the decoder state machine of the WHATWG Encoding Standard (api.cpp uses a per-lead-byte range table);
//   * HTTP framing: requests are GENERATED from a description that says what they mean, so the expected responses
//     never come from parsing the bytes the server parses.

// WHATWG "UTF-8 decoder": invalid input -> one U+FFFD per maximal subpart, the offending byte is reprocessed.
static std::string whatwg_utf8(std::string_view s) {
    std::string out, cur;
    int needed = 0;
    u8 lower = 0x80, upper = 0xBF;
    size_t i = 0;
    while (i < s.size()) {
        u8 b = (u8)s[i];
        if (needed == 0) {
            i++;
            if (b <= 0x7F) out.push_back((char)b);
            else if (b >= 0xC2 && b <= 0xDF) { needed = 1; cur.assign(1, (char)b); }
            else if (b >= 0xE0 && b <= 0xEF) {
                if (b == 0xE0) lower = 0xA0;
                if (b == 0xED) upper = 0x9F;
                needed = 2;
                cur.assign(1, (char)b);
            } else if (b >= 0xF0 && b <= 0xF4) {
                if (b == 0xF0) lower = 0x90;
                if (b == 0xF4) upper = 0x8F;
                needed = 3;
                cur.assign(1, (char)b);
            } else out += "\xEF\xBF\xBD";
            continue;
        }
        if (b < lower || b > upper) {       // not consumed: reprocessed as the start of something else
            needed = 0;
            lower = 0x80;
            upper = 0xBF;
            out += "\xEF\xBF\xBD";
            continue;
        }
        lower = 0x80;
        upper = 0xBF;
        cur.push_back((char)b);
        i++;
        if (--needed == 0) out += cur;
    }
    if (needed) out += "\xEF\xBF\xBD";
    return out;
}

static void test_adv_utf8(Fixture& f) {
    printf("[adv] UTF-8: hostile byte pieces cut anywhere, two channels, WHATWG decoder as reference\n");
    int P = f.port;
    // unit level first: the sanitiser against the WHATWG decoder on every 1-3 byte string over a boundary alphabet
    {
        const u8 al[] = {0x00, 0x41, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1, 0xEC, 0xED, 0xEE,
                         0xEF, 0xF0, 0xF1, 0xF3, 0xF4, 0xF5, 0xF8, 0xFF};
        const int A = (int)sizeof al;
        int bad = 0, n = 0;
        for (int a = 0; a < A; a++)
            for (int b = -1; b < A; b++)
                for (int c = -1; c < A; c++)
                    for (int d = -1; d < A; d++) {
                        if ((b < 0 && c >= 0) || (c < 0 && d >= 0)) continue;
                        std::string s(1, (char)al[a]);
                        if (b >= 0) s.push_back((char)al[b]);
                        if (c >= 0) s.push_back((char)al[c]);
                        if (d >= 0) s.push_back((char)al[d]);
                        n++;
                        std::string w = whatwg_utf8(s);
                        if (api_utf8_sanitize(s) != w) bad++;
                        // every split into two pushes gives the same text, and each part is valid on its own
                        for (size_t k = 1; k < s.size(); k++) {
                            Utf8Stream u;
                            std::string p1 = u.push(std::string_view(s).substr(0, k)), p2 = u.push(std::string_view(s).substr(k)), p3 = u.flush();
                            if (p1 + p2 + p3 != w || !utf8_valid(p1) || !utf8_valid(p2) || !utf8_valid(p3)) bad++;
                        }
                        std::string q;
                        json_quote(q, s);
                        if (!utf8_valid(q)) bad++;
                    }
        CHECK(bad == 0, "%d mismatches against the WHATWG decoder over %d strings", bad, n);
    }
    int bad = 0, shown = 0;
    size_t total = 0;
    for (unsigned long long seed = 1; seed <= 80; seed++) {
        int n = 20 + (int)(seed * 37 % 300);
        auto pieces = rnd_pieces(seed, n);
        // expected: every maximal run of pieces on one channel is decoded on its own (an incomplete character at the
        // end of a run cannot be completed by text of the other channel, so it must not wait for it)
        std::string want_c, want_r, run;
        bool cur = false;
        auto flush = [&] { (cur ? want_r : want_c) += whatwg_utf8(run); run.clear(); };
        for (auto& pc : pieces) {
            if (pc.first != cur) { flush(); cur = pc.first; }
            run += pc.second;
            total += pc.second.size();
        }
        flush();
        for (bool st : {true, false}) {
            Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body(strf("rnd:%llu:%d", seed, n), st)));
            std::string got_c, got_r, why;
            bool ok = r.ok && r.status == 200 && utf8_valid(r.body);
            if (!ok) why = strf("status %d, body valid UTF-8: %d", r.status, (int)utf8_valid(r.body));
            if (st) {
                Sse s = parse_sse(r.body);
                if (!(s.ok && s.done)) { ok = false; why = "sse: " + s.why; }
                got_c = s.content;
                got_r = s.reasoning;
            } else {
                Json j;
                if (parse_json(r.body, j)) {
                    const Json& m = j.at("choices").at(0).at("message");
                    got_c = m.at("content").as_string();
                    if (const Json* rc = m.find("reasoning_content")) got_r = rc->as_string();
                } else { ok = false; why = "body not JSON"; }
            }
            if (ok && got_c != want_c) { ok = false; why = "content differs"; }
            if (ok && got_r != want_r) { ok = false; why = "reasoning differs"; }
            if (!ok) {
                bad++;
                if (shown++ < 3) printf("    seed %llu stream=%d: %s\n", seed, (int)st, why.c_str());
            }
        }
    }
    CHECK(bad == 0, "%d of 160 hostile streams differ from the reference", bad);
    printf("  160 responses, %zu hostile bytes per mode, all deltas valid UTF-8 and equal to the reference\n", total);
}

// ---------------------------------------------------------------------------------------------- HTTP framing
struct AdvReq {
    std::string raw;
    int status = 0, alt = 0;     // expected status (alt: a second acceptable one, 0 = none)
    bool head = false;
    bool fatal = false;          // a protocol error: the server must answer and close, nothing after it is processed
    std::string what;
};

static std::string adv_chunked(const std::string& body, std::mt19937_64& rng, const std::string& eol) {
    std::string o;
    size_t i = 0;
    while (i < body.size()) {
        size_t k = std::min<size_t>(1 + rng() % 40, body.size() - i);
        std::string hx = strf(rng() % 2 ? "%zx" : "%zX", k);
        if (rng() % 2) hx = (rng() % 2 ? "0" : "00") + hx;                                           // leading zeros
        o += hx;
        if (rng() % 3 == 0) o += ";ext=1";
        if (rng() % 5 == 0) o += " ;a";
        o += eol;
        o.append(body, i, k);
        o += eol;
        i += k;
    }
    o += rng() % 2 ? "0" : "000";
    o += eol;
    if (rng() % 3 == 0) o += "X-Trailer: v" + eol;
    o += eol;
    return o;
}

// One request. `last`: carries "Connection: close". `allow_bad`: may be one of the protocol errors.
static AdvReq adv_make(std::mt19937_64& rng, int P, bool last, bool allow_bad) {
    // bytes that look like a complete request: as a body they must be skipped, never answered
    static const std::string smuggle = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n";
    AdvReq q;
    std::string method, path, body, version = "HTTP/1.1";
    int route = (int)(rng() % 6);
    switch (route) {
    case 0: method = "GET"; path = "/health"; q.status = 200; break;
    case 1: method = "GET"; path = "/v1/models"; q.status = 200; break;
    case 2: method = "POST"; path = "/v1/chat/completions"; q.status = 200; body = chat_body("sm", false, 1); break;
    case 3: method = "GET"; path = "/nope?x=1"; q.status = 404; break;
    case 4: method = "POST"; path = "/health"; q.status = 405; body = smuggle; break;
    default: method = "HEAD"; path = "/health"; q.status = 200; q.head = true; break;
    }
    if (body.empty() && rng() % 3 == 0) body = rng() % 2 ? smuggle : smuggle + "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}";
    const std::string eol = rng() % 5 == 0 ? "\n" : "\r\n";
    std::vector<std::string> hs;
    hs.push_back("Host: localhost:" + std::to_string(P));
    if (route == 2) hs.push_back(rng() % 2 ? "Content-Type: application/json" : "content-type: application/json; charset=utf-8");
    if (last) hs.push_back(rng() % 2 ? "Connection: close" : "Connection: foo, Close");
    if (rng() % 2) hs.push_back("X-Pad: " + std::string(rng() % 60, 'p'));
    std::string payload;
    int mal = allow_bad ? 1 + (int)(rng() % 22) : 0;
    q.what = strf("%s %s mal=%d eol=%s", method.c_str(), path.c_str(), mal, eol == "\n" ? "LF" : "CRLF");
    if (mal == 0) {
        int framing = body.empty() ? 0 : 1 + (int)(rng() % 2);
        if (framing == 1) {
            hs.push_back((rng() % 2 ? "Content-Length: " : "content-length:") + std::to_string(body.size()));
            if (rng() % 4 == 0) hs.push_back("Content-Length:  " + std::to_string(body.size()) + " ");      // repeated, equal: allowed
            payload = body;
        } else if (framing == 2) {
            hs.push_back(rng() % 2 ? "Transfer-Encoding: chunked" : "transfer-encoding: \t CHUNKED ");
            payload = adv_chunked(body, rng, eol);
        }
        q.what += strf(" framing=%d", framing);
        if (framing && (route == 3 || route == 4)) q.fatal = true;       // refused before its body is read: the connection closes
    } else {
        q.fatal = true;
        q.status = 400;
        const std::string junk = "hello" + smuggle;
        payload = junk;
        switch (mal) {
        case 1: hs.push_back("Content-Length: 5"); hs.push_back("Transfer-Encoding: chunked"); payload = "0\r\n\r\n" + smuggle; break;
        case 2: hs.push_back("Transfer-Encoding: chunked"); hs.push_back("Content-Length: 5"); payload = "5\r\nhello\r\n0\r\n\r\n" + smuggle; break;
        case 3: hs.push_back("Content-Length: 5"); hs.push_back("Content-Length: 6"); break;
        case 4: hs.push_back("Content-Length: +5"); break;
        case 5: hs.push_back("Content-Length: 5, 5"); break;
        case 6: hs.push_back("Content-Length: 0x5"); break;
        case 7: hs.push_back("Content-Length:"); break;
        case 8: hs.push_back("Content-Length: 5 5"); break;
        case 9: hs.push_back("Content-Length: 99999999999999999999999"); break;
        case 10: hs.push_back("Content-Length: 3000000"); q.status = 413; break;                // limit 2 MiB in the fixture
        case 11: hs.push_back("Transfer-Encoding: gzip"); q.status = 501; break;
        case 12: hs.push_back("Transfer-Encoding: gzip, chunked"); q.status = 501; q.alt = 400; payload = "0\r\n\r\n" + smuggle; break;
        case 13: hs.push_back("Transfer-Encoding: chunked"); hs.push_back("Transfer-Encoding: chunked"); q.status = 501; q.alt = 400;
                 payload = "0\r\n\r\n" + smuggle; break;
        case 14: hs.push_back("Content-Length : 5"); break;
        case 15: hs.push_back("X-A: 1" + eol + " Content-Length: 5"); break;                      // obs-fold
        case 16: hs.erase(hs.begin()); payload.clear(); break;                                    // no Host
        case 17: hs.push_back("Transfer-Encoding: chunked"); payload = "zz\r\nhello\r\n0\r\n\r\n" + smuggle; break;
        case 18: hs.push_back("Transfer-Encoding: chunked"); payload = "3\r\nabcX\r\n0\r\n\r\n" + smuggle; break;
        case 19: hs.push_back(std::string("X-A: a\rContent-Length: 5")); break;                   // bare CR
        case 20: hs.push_back(std::string("X-A\0B: 1", 8)); payload.clear(); break;               // NUL in a field name
        case 21: version = "HTTP/1.0"; hs.push_back("Transfer-Encoding: chunked"); payload = "0\r\n\r\n" + smuggle; break;
        default: version = "HTTP/2.0"; q.status = 505; payload.clear(); break;
        }
        if ((mal == 17 || mal == 18) && (route == 3 || route == 4)) q.alt = route == 3 ? 404 : 405;     // refused before the bad chunk is read
    }
    // the header fields in a random order (Host anywhere)
    std::shuffle(hs.begin(), hs.end(), rng);
    q.raw = method + " " + path + " " + version + eol;
    for (auto& h : hs) q.raw += h + eol;
    q.raw += eol + payload;
    return q;
}

static void test_adv_framing(Fixture& f) {
    printf("[adv] HTTP framing: generated pipelines, bodies that look like requests, 22 kinds of protocol error\n");
    int P = f.port;
    std::mt19937_64 rng(20261218);
    int seqs = 0, reqs = 0, fatal = 0, bad = 0, shown = 0;
    std::map<int, int> hist;
    for (int it = 0; it < 500; it++) {
        int n = 1 + (int)(rng() % 4);
        bool with_bad = rng() % 100 < 45;
        int bad_at = with_bad ? (int)(rng() % n) : -1;
        std::vector<AdvReq> seq;
        for (int i = 0; i < n; i++) seq.push_back(adv_make(rng, P, i == n - 1, i == bad_at));
        size_t expect = 1;
        while (expect < (size_t)n && !seq[expect - 1].fatal) expect++;
        std::string raw;
        for (auto& q : seq) raw += q.raw;
        Cli c(P);
        // one write, or cut at up to three arbitrary bytes
        int cuts = (int)(rng() % 4);
        size_t at = 0;
        bool sent = true;
        for (int k = 0; k < cuts && at < raw.size(); k++) {
            size_t len = 1 + rng() % (raw.size() - at);
            sent = sent && c.send_all(std::string_view(raw).substr(at, len));
            at += len;
            if (rng() % 2) sleep_ms(1);
        }
        if (at < raw.size()) c.send_all(std::string_view(raw).substr(at));     // may fail if the server already closed: fine
        std::string why;
        for (size_t i = 0; i < expect && why.empty(); i++) {
            Resp r = c.read(4000, seq[i].head);
            hist[r.status]++;
            if (!r.ok) why = strf("response %zu incomplete (status %d)", i, r.status);
            else if (r.status != seq[i].status && r.status != seq[i].alt) why = strf("response %zu: status %d, expected %d", i, r.status, seq[i].status);
            else if (seq[i].fatal && r.hdr("connection") != "close") why = strf("response %zu: protocol error without Connection: close", i);
            reqs++;
        }
        // nothing else may be answered, and the connection must close (error, or Connection: close on the last one)
        if (why.empty()) {
            auto dl = Clock::now() + std::chrono::milliseconds(4000);
            while (!c.closed && c.more(dl)) {}
            if (!c.closed) why = "connection not closed";
            else if (!c.buf.empty()) why = strf("%zu unexpected bytes after the last expected response: %.60s", c.buf.size(), c.buf.c_str());
        }
        seqs++;
        if (with_bad) fatal++;
        if (!why.empty()) {
            bad++;
            if (shown++ < 5) {
                printf("    sequence %d: %s\n", it, why.c_str());
                for (auto& q : seq) printf("      %s -> %d%s\n", q.what.c_str(), q.status, q.fatal ? " (fatal)" : "");
            }
        }
    }
    std::string h;
    for (auto& [k, v] : hist) h += strf(" %d:%d", k, v);
    CHECK(bad == 0, "%d of %d pipelines answered differently from their description", bad, seqs);
    printf("  %d pipelines (%d with a protocol error), %d responses:%s\n", seqs, fatal, reqs, h.c_str());
    Resp r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200, "alive after the framing tests");
}

// Everything a closed connection delivered must be a sequence of well-formed responses. A response to HEAD has a
// Content-Length and no body (the next response, or the end, follows the header block); a stream may be cut short
// by the close (the client had half-closed, which the server takes as a disconnect).
static bool adv_parse_responses(const std::string& b, std::map<int, int>& hist) {
    size_t p = 0;
    while (p < b.size()) {
        if (b.compare(p, 9, "HTTP/1.1 ") != 0) return false;
        size_t e = b.find("\r\n\r\n", p);
        if (e == std::string::npos) return false;
        int status = atoi(b.c_str() + p + 9);
        std::string head = http::to_lower(b.substr(p, e - p)) + "\r\n";
        p = e + 4;
        hist[status]++;
        if (status == 204 || status < 200) continue;
        if (head.find("\r\ntransfer-encoding: chunked\r\n") != std::string::npos) {
            for (;;) {
                size_t le = b.find("\r\n", p);
                if (le == std::string::npos) return true;              // cut short by the close
                size_t n = strtoull(b.c_str() + p, nullptr, 16);
                p = le + 2;
                if (n == 0) {
                    if (b.compare(p, 2, "\r\n") != 0) return p >= b.size();
                    p += 2;
                    break;
                }
                if (p + n + 2 > b.size()) return true;                  // cut short by the close
                if (b.compare(p + n, 2, "\r\n") != 0) return false;
                p += n + 2;
            }
            continue;
        }
        size_t cl = head.find("\r\ncontent-length: ");
        if (cl == std::string::npos) return false;                      // every response is framed
        size_t n = strtoull(head.c_str() + cl + 18, nullptr, 10);
        if (p == b.size() || b.compare(p, 9, "HTTP/1.1 ") == 0) continue;      // answer to a HEAD
        if (p + n > b.size()) return false;
        p += n;
    }
    return true;
}

// random byte damage on whole raw requests (head included); the client then half-closes, so the server sees the end
static void test_adv_rawfuzz(Fixture& f) {
    printf("[adv] raw fuzz: damaged request heads and bodies, client half-close\n");
    int P = f.port;
    std::mt19937_64 rng(555);
    std::string chunked = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n";
    {
        std::string b = chat_body("fz", false, 1);
        chunked += strf("%zx\r\n", b.size()) + b + "\r\n0\r\n\r\n";
    }
    const std::string bases[] = {
        req(P, "GET", "/health"),
        req(P, "POST", "/v1/chat/completions", chat_body("fz", false, 1)),
        req(P, "POST", "/v1/chat/completions", chat_body("fz", true, 2)),
        chunked,
        req(P, "HEAD", "/") + req(P, "OPTIONS", "/v1/models") + req(P, "GET", "/v1/models"),
    };
    const char alpha[] = "\r\n\r\n :;,/0123456789abcdefxHTP.\t\x00\x80\xFF\x7F-+";
    int hung = 0, malformed = 0, n = 0;
    std::map<int, int> hist;
    double worst = 0;
    for (int it = 0; it < 2500; it++) {
        std::string s = bases[rng() % 5];
        int k = 1 + (int)(rng() % 4);
        for (int m = 0; m < k; m++) {
            size_t pos = rng() % (s.size() + 1);
            int op = (int)(rng() % 4);
            if (op == 0 && pos < s.size()) s.erase(pos, 1 + rng() % 3);
            else if (op == 1) s.insert(pos, 1, alpha[rng() % (sizeof alpha - 1)]);
            else if (op == 2 && pos < s.size()) s[pos] = alpha[rng() % (sizeof alpha - 1)];
            else if (pos < s.size()) s.insert(pos, s.substr(pos, 1 + rng() % 30));      // duplicate a run (e.g. a header line)
        }
        Cli c(P);
        auto t = Clock::now();
        c.send_all(s);
        shutdown(c.s, SD_SEND);
        // zero or more complete responses, then the close
        auto dl = Clock::now() + std::chrono::milliseconds(5000);
        while (!c.closed && c.more(dl)) {}
        if (!c.closed) { hung++; continue; }
        worst = std::max(worst, ms_since(t));
        if (!adv_parse_responses(c.buf, hist)) {
            malformed++;
            if (malformed <= 3) printf("    not HTTP: %.80s\n", c.buf.c_str());
        }
        n++;
    }
    std::string h;
    for (auto& [k, v] : hist) h += strf(" %d:%d", k, v);
    CHECK(hung == 0, "%d connections were not closed within 5 s after the client's half-close", hung);
    CHECK(malformed == 0, "%d connections received bytes that are not an HTTP response", malformed);
    for (auto& [k, v] : hist)
        CHECK(k == 200 || k == 204 || (k >= 400 && k <= 431) || k == 501 || k == 503 || k == 505, "unexpected status %d (%d times)", k, v);
    printf("  %d damaged requests:%s; slowest close %.0f ms\n", n, h.c_str(), worst);
    CHECK(wait_until([&] { ApiStats st = f.srv->stats(); return !st.busy && st.queued == 0 && st.http.open_connections == 0; }, 5000),
          "the server settles (busy %d, queued %d, open %d)", (int)f.srv->stats().busy, f.srv->stats().queued, f.srv->stats().http.open_connections);
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:0:2", false, 5)));
    CHECK(r.status == 200 && r.body.find("t0 t1 ") != std::string::npos, "a normal request after the fuzz: %d", r.status);
}

// a body made of tiny chunks: the cost per chunk must not depend on what is already buffered
static void test_adv_tiny_chunks(Fixture& f) {
    printf("[adv] chunked request body in 1-byte chunks\n");
    int P = f.port;
    std::string u = "echo-len ";
    while (u.size() < 300000) u += "abcdefghij";
    std::string body = chat_body(u, false);
    std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n";
    raw.reserve(body.size() * 6 + 256);
    for (char ch : body) { raw += "1\r\n"; raw.push_back(ch); raw += "\r\n"; }
    raw += "0\r\n\r\n";
    auto t = Clock::now();
    Resp r = roundtrip(P, raw, 20000);
    double ms = ms_since(t);
    std::string want = strf("%zu:%016llx", u.size(), (unsigned long long)fnv(u));
    CHECK(r.status == 200 && r.body.find(want) != std::string::npos, "1-byte chunks: %d %.80s", r.status, r.body.c_str());
    CHECK(ms < 1000, "%zu one-byte chunks took %.0f ms", body.size(), ms);
    printf("  %zu chunks of 1 byte (%zu bytes on the wire) in %.0f ms\n", body.size(), raw.size(), ms);
}

static void test_adv_params(Fixture& f) {
    printf("[adv] numeric ranges after the conversion to float, cross-origin, half-close\n");
    int P = f.port;
    auto post = [&](const std::string& more) {
        return roundtrip(P, req(P, "POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"params\"}]" + more + "}"));
    };
    // the documented ranges are top_p (0, 1] and min_p [0, 1): they must hold for the float the generator receives
    Resp r = post(",\"top_p\":1e-300");
    CHECK(r.status == 400 || r.body.find("P=0.000") == std::string::npos, "top_p 1e-300 reached the generator as 0: %d %s", r.status, r.body.c_str());
    r = post(",\"top_p\":1e-60");
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        CHECK(r.status == 400 || f.mock.last.top_p > 0.0f, "top_p 1e-60 reached the generator as %g", (double)f.mock.last.top_p);
    }
    r = post(",\"min_p\":0.99999999999");
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        CHECK(r.status == 400 || f.mock.last.min_p < 1.0f, "min_p 0.99999999999 reached the generator as %g", (double)f.mock.last.min_p);
    }
    r = post(",\"temperature\":2.0000000001");
    CHECK(r.status == 400, "temperature just above 2: %d", r.status);
    r = post(",\"top_p\":1,\"min_p\":0,\"temperature\":2,\"seed\":9223372036854775807,\"top_k\":0");
    CHECK(r.status == 200, "boundary values accepted: %d %s", r.status, r.body.c_str());
    r = post(",\"seed\":9223372036854775808");
    CHECK(r.status == 400, "seed beyond int64: %d", r.status);
    r = post(",\"max_tokens\":99999999999999999999");
    CHECK(r.status == 400, "max_tokens beyond int64: %d", r.status);
    // no response may grant cross-origin access (a browser page from another site must not be able to use the API)
    for (const std::string& raw : {req(P, "OPTIONS", "/v1/chat/completions", "", "Origin: http://evil.example\r\nAccess-Control-Request-Method: POST\r\n"),
                                   req(P, "GET", "/v1/models", "", "Origin: http://evil.example\r\n"),
                                   req(P, "POST", "/v1/chat/completions", chat_body("x", false, 1), "Origin: http://evil.example\r\n")}) {
        Resp x = roundtrip(P, raw);
        bool cors = false;
        for (auto& [k, v] : x.h) cors = cors || k.compare(0, 15, "access-control-") == 0;
        CHECK(x.ok && x.status == 403 && !cors, "cross-origin headers in a response (%d)", x.status);
    }
    // a "simple" cross-origin POST (no preflight) cannot carry application/json
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("x", false, 1), "", "text/plain"));
    CHECK(r.status == 415, "text/plain POST: %d", r.status);
    // a client that half-closes after a GET still gets its answer
    {
        Cli c(P);
        c.send_all(req(P, "GET", "/health"));
        shutdown(c.s, SD_SEND);
        Resp x = c.read(3000);
        CHECK(x.ok && x.status == 200, "GET then half-close: %d", x.status);
    }
}

// cancellation racing with completion: clients leave at a random moment around the end of their generation
static void test_adv_cancel_race() {
    printf("[adv] disconnects racing with the end of the generation\n");
    ApiOptions o = test_options();
    Fixture f(o);
    int P = f.port;
    Mock& m = f.mock;
    std::mt19937 rng(77);
    const int N = 240;
    for (int it = 0; it < N; it++) {
        bool stream = rng() & 1;
        int k = 1 + (int)(rng() % 5);
        Cli c(P);
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:2:" + std::to_string(k), stream, 50)));
        // leave somewhere between "just queued" and "just after the last token"
        int wait_us = (int)(rng() % (unsigned)(k * 2600 + 4000));
        auto dl = Clock::now() + std::chrono::microseconds(wait_us);
        while (Clock::now() < dl) std::this_thread::yield();
        switch (rng() % 3) {
        case 0: c.close(); break;
        case 1: c.abort_conn(); break;
        default: shutdown(c.s, SD_SEND); break;      // half-close; the socket itself is closed by ~Cli just after
        }
        if (it % 3 == 2) sleep_ms(1);                // sometimes let the queue fill, sometimes drain
    }
    bool settled = wait_until([&] { ApiStats st = f.srv->stats(); return !st.busy && st.queued == 0 && st.http.open_connections == 0; }, 8000);
    ApiStats st = f.srv->stats();
    CHECK(settled, "settled: busy %d, queued %d, open connections %d", (int)st.busy, st.queued, st.http.open_connections);
    CHECK(m.calls == m.finished + m.cancels, "every generation either finished or saw the cancellation: %d calls, %d finished, %d cancelled",
          m.calls.load(), m.finished.load(), m.cancels.load());
    // (a reset can destroy a request before the server has read it: N is an upper bound of what arrived)
    CHECK(st.chat_requests <= (unsigned long long)N && st.chat_requests >= (unsigned long long)N * 3 / 4 && st.chat_requests == st.http.requests &&
              st.completed + st.cancelled + st.rejected_busy + st.errors == st.chat_requests,
          "each request is counted once: %llu requests (%llu seen by the HTTP layer, %d sent) = %llu completed + %llu cancelled + %llu busy + %llu errors",
          st.chat_requests, (unsigned long long)st.http.requests, N, st.completed, st.cancelled, st.rejected_busy, st.errors);
    printf("  %d requests: %llu completed, %llu cancelled, %llu refused (queue full); generator ran %d, finished %d, cancelled %d\n", N, st.completed,
           st.cancelled, st.rejected_busy, m.calls.load(), m.finished.load(), m.cancels.load());
    // nothing of an abandoned request leaks into the next one
    for (bool s : {false, true}) {
        Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:1:4", s, 50)));
        std::string got;
        Json j;
        if (s) got = parse_sse(r.body).content;
        else if (parse_json(r.body, j)) got = j.at("choices").at(0).at("message").at("content").as_string();
        CHECK(r.status == 200 && got == expected_tokens(4), "request after the race (stream %d): %d '%s'", (int)s, r.status, got.c_str());
    }
}

// a non-streaming client that pipelined something and then left: the generation must still be cancelled
static void test_adv_pipelined_disconnect() {
    printf("[adv] disconnect of a client that has pipelined input pending\n");
    ApiOptions o = test_options();
    Fixture f(o);
    int P = f.port;
    Mock& m = f.mock;
    for (int mode = 0; mode < 3; mode++) {
        int c0 = m.cancels;
        Cli c(P);
        // the chat request, then input that the server cannot process before the answer: a stray CRLF (old browsers)
        // or a whole second request
        std::string extra = mode == 0 ? "\r\n" : req(P, "GET", "/health");
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", false, 400)) + extra);
        CHECK(wait_until([&] { return f.srv->stats().busy; }, 15000), "running");
        sleep_ms(150);
        auto t = Clock::now();
        if (mode == 2) c.abort_conn();
        else c.close();
        bool seen = wait_until([&] { return m.cancels > c0; }, 3000);
        CHECK(seen, "mode %d: generation cancelled after the client left (pipelined input pending)", mode);
        if (seen) printf("  mode %d (%s): cancelled after %.0f ms\n", mode, mode == 0 ? "stray CRLF, close" : mode == 1 ? "second request, close" : "second request, reset", ms_since(t));
        CHECK(wait_until([&] { return !f.srv->stats().busy; }, 9000), "idle again");
    }
    // pipelined input that stays is still served, in order, after the generation
    {
        Cli c(P);
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:5", false, 20)) + req(P, "GET", "/health") + req(P, "GET", "/v1/models"));
        Resp a = c.read(5000), b = c.read(5000), d = c.read(5000);
        CHECK(a.status == 200 && a.body.find("t19 ") != std::string::npos && b.status == 200 && b.body.find("\"status\"") != std::string::npos &&
                  d.status == 200 && d.body.find("\"list\"") != std::string::npos,
              "pipelined requests behind a generation: %d %d %d", a.status, b.status, d.status);
    }
    // a flood of pipelined input during a generation is not buffered without bound
    {
        Cli c(P);
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:10", false, 60)));
        std::string flood;
        for (int i = 0; i < 4000; i++) flood += req(P, "GET", "/nope");
        bool sent = c.send_all(flood);
        Resp a = c.read(8000);
        CHECK(sent && a.status == 200, "generation with %zu bytes of pipelined input pending: %d", flood.size(), a.status);
    }
}

// a streaming client that stops reading: the response does not fit in the socket buffers, the I/O thread blocks in
// send(). stop() must not wait for the send timeout.
static void test_adv_stalled_reader() {
    printf("[adv] shutdown and cancellation with a client that does not read\n");
    for (int mode = 0; mode < 2; mode++) {
        ApiOptions o = test_options();
        o.http.send_timeout_ms = mode == 0 ? 20000 : 700;
        Fixture f(o);
        int P = f.port;
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        int rb = 4096;
        setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char*)&rb, sizeof rb);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons((u_short)P);
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        CHECK(connect(s, (sockaddr*)&a, sizeof a) == 0, "connect");
        std::string rq = req(P, "POST", "/v1/chat/completions", chat_body("big", true, 4096));      // 4 MiB of text
        send(s, rq.data(), (int)rq.size(), 0);
        CHECK(wait_until([&] { return f.mock.finished >= 1; }, 5000), "the generator is not slowed down by the stalled client");
        sleep_ms(300);                                 // the I/O thread is now blocked in send()
        if (mode == 0) {
            double ms = f.stop();
            CHECK(ms < 1500, "stop() with a blocked send took %.0f ms (send timeout 20 s)", ms);
            printf("  stop() with an I/O thread blocked in send(): %.0f ms\n", ms);
        } else {
            // the send timeout turns the stalled client into a disconnected one; the server stays usable meanwhile
            Resp h = roundtrip(P, req(P, "GET", "/health"));
            CHECK(h.status == 200, "health while a client stalls: %d", h.status);
            auto t = Clock::now();
            bool freed = wait_until([&] { return f.srv->stats().http.open_connections == 0; }, 5000);
            CHECK(freed, "stalled connection dropped after the send timeout (open %d)", f.srv->stats().http.open_connections);
            printf("  stalled reader dropped %.0f ms after the probe (send timeout 700 ms)\n", ms_since(t));
        }
        closesocket(s);
    }
}

static void test_adv_bind_and_restart() {
    printf("[adv] bind address, Host check, restart, concurrent stop\n");
    CHECK(ApiOptions().http.bind == "127.0.0.1" && http::Options().bind == "127.0.0.1", "default bind address");
    CHECK(http::is_loopback_address("127.0.0.1") && http::is_loopback_address("127.9.9.9") && http::is_loopback_address("::1") &&
              !http::is_loopback_address("0.0.0.0") && !http::is_loopback_address("::") && !http::is_loopback_address("192.168.1.10") &&
              !http::is_loopback_address("localhost") && !http::is_loopback_address("::ffff:192.168.1.10"),
          "is_loopback_address");
    {
        Fixture f(test_options());
        // the default listener must not be reachable through any other address of this machine
        char name[256] = "";
        gethostname(name, sizeof name);
        addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        int tried = 0, reached = 0;
        if (getaddrinfo(name, nullptr, &hints, &res) == 0) {
            for (addrinfo* p = res; p; p = p->ai_next) {
                sockaddr_in a = *(sockaddr_in*)p->ai_addr;
                if ((ntohl(a.sin_addr.s_addr) >> 24) == 127) continue;
                a.sin_port = htons((u_short)f.port);
                SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
                u_long nb = 1;
                ioctlsocket(s, FIONBIO, &nb);
                connect(s, (sockaddr*)&a, sizeof a);
                fd_set wr, ex;
                FD_ZERO(&wr);
                FD_ZERO(&ex);
                FD_SET(s, &wr);
                FD_SET(s, &ex);
                timeval tv{1, 500000};
                int r = select(0, nullptr, &wr, &ex, &tv);
                tried++;
                if (r > 0 && FD_ISSET(s, &wr)) reached++;
                closesocket(s);
            }
            freeaddrinfo(res);
        }
        CHECK(reached == 0, "the default listener answers on %d non-loopback address(es)", reached);
        printf("  default bind: %d non-loopback address(es) of this machine tried, %d reached the server\n", tried, reached);
    }
    // other loopback binds: the Host check must accept the address the server was told to listen on
    for (const char* bind : {"127.0.0.2", "::1"}) {
        ApiOptions o = test_options();
        o.http.bind = bind;
        o.http.port = 0;
        Mock m;
        ApiServer srv(m, o);
        std::string e = srv.start();
        if (!e.empty()) { printf("  bind %s not available here (%s): skipped\n", bind, e.c_str()); continue; }
        std::thread runner([&] { srv.run(); });
        bool v6 = strchr(bind, ':') != nullptr;
        SOCKET s = socket(v6 ? AF_INET6 : AF_INET, SOCK_STREAM, IPPROTO_TCP);
        int rc;
        if (v6) {
            sockaddr_in6 a{};
            a.sin6_family = AF_INET6;
            a.sin6_port = htons((u_short)srv.port());
            inet_pton(AF_INET6, bind, &a.sin6_addr);
            rc = connect(s, (sockaddr*)&a, sizeof a);
        } else {
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons((u_short)srv.port());
            inet_pton(AF_INET, bind, &a.sin_addr);
            rc = connect(s, (sockaddr*)&a, sizeof a);
        }
        CHECK(rc == 0, "connect to %s", bind);
        std::string host = v6 ? std::string("[") + bind + "]" : std::string(bind);
        std::string rq = "GET /health HTTP/1.1\r\nHost: " + host + ":" + std::to_string(srv.port()) + "\r\nConnection: close\r\n\r\n";
        send(s, rq.data(), (int)rq.size(), 0);
        std::string got;
        char buf[4096];
        for (;;) {
            fd_set rd;
            FD_ZERO(&rd);
            FD_SET(s, &rd);
            timeval tv{3, 0};
            if (select(0, &rd, nullptr, nullptr, &tv) <= 0) break;
            int k = recv(s, buf, sizeof buf, 0);
            if (k <= 0) break;
            got.append(buf, (size_t)k);
        }
        closesocket(s);
        CHECK(got.compare(0, 12, "HTTP/1.1 200") == 0, "bind %s, Host %s: %.20s", bind, host.c_str(), got.c_str());
        srv.stop();
        runner.join();
    }
    // stop() from several threads at once while requests are in flight, then the same object starts again
    {
        ApiOptions o = test_options();
        Mock m;
        o.http.port = 0;
        ApiServer srv(m, o);
        for (int round = 0; round < 3; round++) {
            std::string e = srv.start();
            CHECK(e.empty(), "start, round %d: %s", round, e.c_str());
            int P = srv.port();
            std::thread runner([&] { srv.run(); });
            Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:0:3", false, 9)));
            CHECK(r.status == 200 && r.body.find("t2 ") != std::string::npos, "request in round %d: %d", round, r.status);
            std::atomic<bool> go{true};
            g_refusal_expected = true;       // the load threads keep connecting while and after the server stops
            std::vector<std::thread> load;
            for (int i = 0; i < 4; i++)
                load.emplace_back([&, i] {
                    while (go) roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:3", i % 2 == 0, 8)), 2000);
                });
            sleep_ms(120);
            auto t = Clock::now();
            std::thread s1([&] { srv.stop(); }), s2([&] { srv.stop(); }), s3([&] { srv.stop(); });
            s1.join();
            s2.join();
            s3.join();
            runner.join();
            double ms = ms_since(t);
            go = false;
            for (auto& th : load) th.join();
            g_refusal_expected = false;
            CHECK(ms < 2000 && srv.stats().http.open_connections == 0 && !srv.stats().busy && srv.stats().queued == 0,
                  "round %d: three concurrent stop() calls took %.0f ms, open %d", round, ms, srv.stats().http.open_connections);
        }
        // stop() before run(): run() returns at once
        CHECK(srv.start().empty(), "start again");
        srv.stop();
        auto t = Clock::now();
        srv.run();
        CHECK(ms_since(t) < 200, "run() after stop() returns");
    }
}

// silent connections must not take the server away from clients that do talk
static void test_adv_silent_clients() {
    printf("[adv] silent connections against the I/O pool\n");
    ApiOptions o = test_options();
    o.http.header_timeout_ms = 3000;      // long enough to see whether a talking client has to wait for it
    Fixture f(o);
    int P = f.port;
    std::vector<std::unique_ptr<Cli>> silent;
    for (int i = 0; i < 24; i++) silent.emplace_back(new Cli(P));      // more than the I/O threads
    sleep_ms(200);
    auto t = Clock::now();
    Resp r = roundtrip(P, req(P, "GET", "/health"), 6000);
    double ms = ms_since(t);
    CHECK(r.status == 200 && ms < 1500, "a request behind 24 silent connections took %.0f ms (%d); header timeout 3000 ms", ms, r.status);
    printf("  GET /health behind 24 silent connections: %.0f ms\n", ms);
    // the silent ones are still cut in the end
    auto t2 = Clock::now();
    bool all = true;
    for (auto& c : silent) all = all && c->wait_closed(8000);
    CHECK(all, "silent connections closed by the server");
    printf("  all silent connections closed %.0f ms later\n", ms_since(t2));
}


// ================================================================================================ second review
// The HTTP layer alone, with a handler written for the test.
static void test_rv_http_direct() {
    printf("[rv] HTTP layer alone: handler failures, HTTP/1.0 streams, Connection options, 503 from the poll thread, wait_gone\n");
    http::Options o;
    o.port = 0;
    o.io_threads = 1;
    o.max_pending = 1;
    o.header_timeout_ms = 2000;
    o.idle_timeout_ms = 2000;
    std::atomic<int> entered{0}, gone_seen{0};
    std::atomic<double> gone_ms{0};
    http::Server srv(o, [&](http::Request& rq, http::Exchange& ex) {
        entered++;
        if (rq.path == "/throw") throw std::runtime_error("x");
        if (rq.path == "/none") return;
        if (rq.path == "/cut") {
            ex.begin_stream(200, "text/plain");
            ex.send_chunk("partial");
            return;
        }
        if (rq.path == "/stream") {
            ex.begin_stream(200, "text/plain", {{"X-Ok", "1"}, {"X-Bad\r\nInjected", "1"}, {"X-Bad2", "a\r\nInjected: 1"}});
            ex.send_chunk("abc");
            ex.send_chunk("");
            ex.send_chunk("def");
            ex.end_stream();
            return;
        }
        if (rq.path == "/block") {
            auto t = Clock::now();
            while (ms_since(t) < 600 && !ex.stopping()) sleep_ms(5);
            ex.respond(200, "text/plain", "late");
            return;
        }
        if (rq.path == "/gone") {
            auto t = Clock::now();
            bool g = false;
            while (ms_since(t) < 3000 && !ex.stopping() && !(g = ex.wait_gone(20))) {}
            gone_ms = ms_since(t);
            gone_seen = g ? 1 : -1;
            ex.respond(200, "text/plain", "x");
            return;
        }
        ex.respond(200, "text/plain", "ok:" + rq.method + ":" + rq.body);
    });
    std::string e = srv.start();
    CHECK(e.empty(), "start: %s", e.c_str());
    int P = srv.port();
    auto get = [&](const std::string& path, const char* ver = "HTTP/1.1", const std::string& extra = "") {
        return "GET " + path + " " + ver + "\r\nHost: localhost\r\n" + extra + "\r\n";
    };
    Json j;
    // handler failures
    {
        Cli c(P);
        c.send_all(get("/throw"));
        Resp r = c.read();
        CHECK(r.ok && r.status == 500 && parse_json(r.body, j) && r.hdr("connection") == "close" && c.wait_closed(2000), "handler exception: %d", r.status);
        Resp n = roundtrip(P, get("/none"));
        CHECK(n.ok && n.status == 500 && parse_json(n.body, j), "handler without response: %d", n.status);
    }
    // a stream the handler did not end: the client must see a truncated response (no terminating chunk) and a close
    {
        Cli c(P);
        c.send_all(get("/cut"));
        Resp r = c.read(3000);
        CHECK(!r.ok && r.status == 200 && r.body == "partial" && c.closed, "unterminated stream: ok=%d '%s' closed=%d", (int)r.ok, r.body.c_str(), (int)c.closed);
    }
    // streams: HTTP/1.1 chunked, HTTP/1.0 raw + close, HEAD; header injection through extra headers is impossible
    {
        Resp r = roundtrip(P, get("/stream"));
        CHECK(r.ok && r.chunked && r.body == "abcdef" && r.chunks.size() == 2 && r.hdr("x-ok") == "1" && !r.h.count("injected") && !r.h.count("x-bad2"),
              "HTTP/1.1 stream: '%s' in %zu chunks", r.body.c_str(), r.chunks.size());
        Cli c(P);
        c.send_all(get("/stream", "HTTP/1.0"));
        Resp r0 = c.read(3000);
        CHECK(r0.status == 200 && !r0.h.count("transfer-encoding") && !r0.h.count("content-length") && r0.hdr("connection") == "close" &&
                  r0.body == "abcdef" && c.closed,
              "HTTP/1.0 stream must not be chunked: te='%s' body='%s' closed=%d", r0.hdr("transfer-encoding").c_str(), r0.body.c_str(), (int)c.closed);
        Cli h(P);
        h.send_all("HEAD /stream HTTP/1.1\r\nHost: localhost\r\n\r\n" + get("/x"));
        Resp rh = h.read(3000, true), rx = h.read(3000);
        CHECK(rh.ok && rh.status == 200 && rx.ok && rx.body == "ok:GET:", "HEAD of a stream sends no body: %d then '%s'", rh.status, rx.body.c_str());
    }
    // Connection options: "close" in any field wins; HTTP/1.0 keeps alive only on request
    {
        Cli c(P);
        c.send_all(get("/a", "HTTP/1.1", "Connection: keep-alive\r\nConnection: close\r\n") + get("/never"));
        Resp r = c.read();
        auto dl = Clock::now() + std::chrono::milliseconds(2000);
        while (!c.closed && c.more(dl)) {}
        CHECK(r.ok && r.hdr("connection") == "close" && c.closed && c.buf.empty(), "second Connection field says close: '%s', %zu bytes after it",
              r.hdr("connection").c_str(), c.buf.size());
        Cli d(P);
        d.send_all(get("/a", "HTTP/1.0", "Connection: keep-alive, close\r\n"));
        r = d.read();
        CHECK(r.ok && r.hdr("connection") == "close" && d.wait_closed(2000), "HTTP/1.0 keep-alive, close: '%s'", r.hdr("connection").c_str());
        Cli k(P);
        k.send_all("GET /a HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n");
        r = k.read();
        bool ka = r.ok && r.hdr("connection") == "keep-alive";
        sleep_ms(50);
        k.send_all("GET /b HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n");
        Resp r2 = k.read();
        CHECK(ka && r2.ok && r2.body == "ok:GET:", "HTTP/1.0 keep-alive on request: '%s' then %d", r.hdr("connection").c_str(), r2.status);
    }
    // one I/O thread, one waiting place: the third connection with a request gets a complete 503 from the poll thread
    {
        int e0 = entered;
        Cli a(P), b(P), c(P);
        a.send_all(get("/block"));
        CHECK(wait_until([&] { return entered > e0; }, 2000), "A is being served");
        b.send_all("POST /b HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\nhi");
        sleep_ms(100);
        auto t = Clock::now();
        c.send_all("POST /c HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3\r\n\r\nabc");
        Resp rc = c.read(3000);
        double ms = ms_since(t);
        CHECK(rc.ok && rc.status == 503 && rc.hdr("retry-after") == "1" && parse_json(rc.body, j) && ms < 300 && c.wait_closed(2000),
              "third connection: %d after %.0f ms", rc.status, ms);
        Resp ra = a.read(3000), rb = b.read(3000);
        CHECK(ra.ok && ra.body == "late" && rb.ok && rb.body == "ok:POST:hi", "A '%s', B '%s'", ra.body.c_str(), rb.body.c_str());
        CHECK(srv.stats().rejected_busy == 1, "rejected_busy %llu", (unsigned long long)srv.stats().rejected_busy);
    }
    // wait_gone: close, reset, half-close, and a close hidden behind pipelined input
    for (int mode = 0; mode < 4; mode++) {
        gone_seen = 0;
        Cli c(P);
        c.send_all(get("/gone") + (mode == 3 ? get("/next") : std::string()));
        sleep_ms(120);
        if (mode == 0 || mode == 3) c.close();
        else if (mode == 1) c.abort_conn();
        else shutdown(c.s, SD_SEND);
        bool seen = wait_until([&] { return gone_seen != 0; }, 4000);
        CHECK(seen && gone_seen == 1 && gone_ms < 400, "wait_gone mode %d: seen %d after %.0f ms", mode, gone_seen.load(), gone_ms.load());
    }
    // stop() while the only I/O thread is inside a handler, with idle and silent connections around
    {
        Cli a(P), idle(P), silent(P);
        idle.send_all(get("/x"));
        idle.read();
        int e0 = entered;
        a.send_all(get("/block"));
        wait_until([&] { return entered > e0; }, 2000);
        auto t = Clock::now();
        srv.stop();
        double ms = ms_since(t);
        CHECK(ms < 700 && srv.stats().open_connections == 0, "stop: %.0f ms, %d connections left", ms, srv.stats().open_connections);
        CHECK(idle.wait_closed(2000) && silent.wait_closed(2000), "idle and silent connections closed by stop()");
        srv.stop();        // idempotent
        CHECK(srv.start().empty(), "restart");
        Resp r = roundtrip(srv.port(), get("/again"));
        CHECK(r.ok && r.body == "ok:GET:", "request after a restart: %d", r.status);
        srv.stop();
    }
}

static void test_rv_idle_connections() {
    printf("[rv] connections without input hold no I/O thread: keep-alive latency, many idle clients, eviction, request cap\n");
    {
        ApiOptions o = test_options();
        o.http.idle_timeout_ms = 4000;
        o.http.header_timeout_ms = 6000;     // a new silent connection outlives an idle kept-alive one, as with the defaults
        o.http.max_idle = 40;
        Fixture f(o);
        int P = f.port;
        // 30 keep-alive clients (8 I/O threads), each served once, then idle
        std::vector<std::unique_ptr<Cli>> idle;
        int ok = 0;
        for (int i = 0; i < 30; i++) {
            idle.emplace_back(new Cli(P));
            idle.back()->send_all(req(P, "GET", "/health"));
            if (idle.back()->read().status == 200) ok++;
        }
        CHECK(ok == 30, "%d of 30 keep-alive clients served", ok);
        auto t = Clock::now();
        Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:0:2", false, 5)));
        double ms = ms_since(t);
        CHECK(r.status == 200 && ms < 300, "a chat request beside 30 idle connections: %d in %.1f ms", r.status, ms);
        // none of them was closed to make room: all answer a second request
        ok = 0;
        for (auto& c : idle) {
            c->send_all(req(P, "GET", "/v1/models"));
            Resp x = c->read();
            if (x.status == 200 && !c->closed) ok++;
        }
        CHECK(ok == 30, "%d of 30 idle connections still usable", ok);
        // request/response ping-pong on one connection: every request goes poll thread -> I/O thread
        {
            Cli k(P);
            const int N = 900;           // (a connection serves at most max_requests_per_conn = 1000 requests)
            double worst = 0;
            auto t0 = Clock::now();
            int good = 0;
            for (int i = 0; i < N; i++) {
                auto ti = Clock::now();
                k.send_all(req(P, "GET", "/health"));
                Resp x = k.read();
                worst = std::max(worst, ms_since(ti));
                if (x.status == 200) good++;
            }
            double total = ms_since(t0);
            CHECK(good == N && total / N < 2.0 && worst < 80, "keep-alive ping-pong: %d ok, %.3f ms per request, worst %.1f ms", good, total / N, worst);
            printf("  %d requests on one kept-alive connection: %.0f us each, worst %.1f ms\n", N, total * 1000 / N, worst);
        }
        // more silent connections than max_idle (40): the oldest are closed, the server stays responsive
        std::vector<std::unique_ptr<Cli>> silent;
        for (int i = 0; i < 60; i++) silent.emplace_back(new Cli(P));
        sleep_ms(200);
        r = roundtrip(P, req(P, "GET", "/health"));
        int open = f.srv->stats().http.open_connections, closed_idle = 0, closed_new = 0;
        for (auto& c : idle) closed_idle += c->wait_closed(1) ? 1 : 0;
        for (size_t i = 40; i < silent.size(); i++) closed_new += silent[i]->wait_closed(1) ? 1 : 0;
        CHECK(r.status == 200 && open <= 41 && closed_idle == 30 && closed_new == 0,
              "eviction: health %d, %d connections open (max_idle 40), %d of 30 old idle closed, %d of the 20 newest closed", r.status, open, closed_idle,
              closed_new);
        printf("  90 connections without input, max_idle 40: %d kept open, the 30 oldest (idle keep-alive) closed first\n", open);
    }
    {
        ApiOptions o = test_options();
        o.http.max_requests_per_conn = 5;
        Fixture f(o);
        int P = f.port;
        Cli c(P);
        std::string conn;
        for (int i = 0; i < 5; i++) {
            c.send_all(req(P, "GET", "/health"));
            Resp x = c.read();
            conn += x.hdr("connection") + " ";
            sleep_ms(20);        // the connection goes back to the poll thread between requests
        }
        CHECK(conn == "keep-alive keep-alive keep-alive keep-alive close " && c.wait_closed(2000), "max_requests_per_conn across idle periods: %s", conn.c_str());
    }
}

static void test_rv_api_details() {
    printf("[rv] API: channel order, HTTP/1.0 SSE, accounting at shutdown\n");
    ApiOptions o = test_options();
    Fixture f(o);
    int P = f.port;
    // a character left incomplete on one channel is given up when the other channel speaks: order of production kept
    {
        Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("chanflip", true)));
        Sse s = parse_sse(r.body);
        std::vector<std::pair<char, std::string>> runs;      // consecutive deltas of one channel, joined
        auto add = [&](char k, const std::string& t) {
            if (t.empty()) return;
            if (runs.empty() || runs.back().first != k) runs.push_back({k, ""});
            runs.back().second += t;
        };
        for (auto& ev : s.events) {
            const Json& ch = ev.at("choices");
            if (ch.size() == 0) continue;
            const Json& d = ch.at(0).at("delta");
            if (const Json* x = d.find("reasoning_content")) add('r', x->as_string());
            if (const Json* x = d.find("content")) add('c', x->as_string());
        }
        std::string seq;
        for (auto& [k, t] : runs) seq += std::string(1, k) + "[" + t + "]";
        CHECK(s.ok && s.done && seq == "r[r\xEF\xBF\xBD]c[c\xEF\xBF\xBD]r[R]c[C]", "stream order: %s", seq.c_str());
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("chanflip", false)));
        Json j;
        CHECK(parse_json(r.body, j) && j.at("choices").at(0).at("message").at("reasoning_content").as_string() == "r\xEF\xBF\xBDR" &&
                  j.at("choices").at(0).at("message").at("content").as_string() == "c\xEF\xBF\xBD" "C",
              "non-streaming: %s", r.body.c_str());
    }
    // an HTTP/1.0 client (e.g. behind a proxy with default settings) gets the events without the chunked coding
    {
        std::string body = chat_body("gen:1", true, 6);
        Cli c(P);
        c.send_all("POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        Resp r = c.read(5000);
        Sse s = parse_sse(r.body);
        CHECK(r.status == 200 && !r.h.count("transfer-encoding") && c.closed && s.ok && s.done && s.content == expected_tokens(6),
              "HTTP/1.0 SSE: %d te='%s' ok=%d done=%d '%s' %s", r.status, r.hdr("transfer-encoding").c_str(), (int)s.ok, (int)s.done, s.content.c_str(),
              s.why.c_str());
    }
    // every request is counted exactly once, also those cut by stop(): running stream, running-then-queued, queued
    {
        ApiStats s0 = f.srv->stats();
        Cli a(P), b(P), c(P);
        a.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", true, 1000)));
        wait_until([&] { return f.srv->stats().busy; }, 15000);
        b.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", false, 1000)));
        c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:20", true, 1000)));
        CHECK(wait_until([&] { return f.srv->stats().queued == 2; }, 15000), "two queued");
        sleep_ms(60);
        double ms = f.stop();
        ApiStats s1 = f.srv->stats();
        unsigned long long n = s1.chat_requests - s0.chat_requests;
        unsigned long long sum = (s1.completed - s0.completed) + (s1.cancelled - s0.cancelled) + (s1.rejected_busy - s0.rejected_busy) + (s1.errors - s0.errors);
        CHECK(n == 3 && sum == 3 && ms < 1500 && !s1.busy && s1.queued == 0, "at shutdown: %llu requests, %llu accounted, stop %.0f ms", n, sum, ms);
        Resp rb = b.read(2000);
        CHECK(rb.status == 503 || !rb.ok, "queued request at shutdown: %d", rb.status);
    }
}

static void test_adv_all() {
    test_rv_http_direct();
    test_rv_idle_connections();
    test_rv_api_details();
    {
        Fixture f(test_options());
        test_adv_utf8(f);
        test_adv_framing(f);
        test_adv_rawfuzz(f);
        test_adv_tiny_chunks(f);
        test_adv_params(f);
    }
    test_adv_cancel_race();
    test_adv_pipelined_disconnect();
    test_adv_stalled_reader();
    test_adv_bind_and_restart();
    test_adv_silent_clients();
}

// 1.2: loading state, X-Request-Id, system_fingerprint, /v1/requests and cancel, hook routes, tokenize without tokenizer
static void test_night_api() {
    printf("[1.2] loading state, request ids, /v1/requests, cancel, hook routes\n");
    hooks::add_route("/api/testhook", [](const hooks::HttpCall& c, hooks::HttpReply& r) {
        if (c.path == "/api/testhook/no") return false;
        if (c.path == "/api/testhook/die") Json::parse("{", 1);      // nc::Json is fatal on an error (base.h, SoftErrors)
        r.body = "{\"method\":\"" + c.method + "\",\"ready\":" + (c.engine_ready ? "true" : "false") + ",\"body\":" + (c.body.empty() ? "null" : c.body) + "}";
        return true;
    });
    ApiOptions o = test_options();
    o.start_loading = true;
    o.version_json = "{\"v\":1}";
    Fixture f(o);
    const int P = f.port;
    Json j;
    Resp r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200 && parse_json(r.body, j) && j.at("status").as_string() == "loading" && j.at("loading").at("phase").is_string() &&
              j.at("version").at("v").as_i64() == 1 && !j.has("context_length"), "health while loading: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", false, 3)));
    CHECK(r.status == 503 && r.body.find("\"model_loading\"") != std::string::npos && r.hdr("retry-after") == "2" &&
              r.hdr("x-request-id").compare(0, 9, "chatcmpl-") == 0, "chat while loading: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "GET", "/v1/models"));
    CHECK(r.status == 503 && r.body.find("\"model_loading\"") != std::string::npos, "models while loading: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/api/testhook"));
    CHECK(r.status == 200 && r.body == "{\"method\":\"GET\",\"ready\":false,\"body\":null}", "hook while loading: %d %s", r.status, r.body.c_str());
    f.srv->set_ready("{\"v\":2}", "fp-test");
    r = roundtrip(P, req(P, "GET", "/health"));
    CHECK(r.status == 200 && parse_json(r.body, j) && j.at("status").as_string() == "ok" && !j.has("loading") && j.at("version").at("v").as_i64() == 2 &&
              j.at("context_length").as_i64() == 4096, "health when ready: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", false, 3)));
    CHECK(r.status == 200 && parse_json(r.body, j) && j.at("system_fingerprint").as_string() == "fp-test" && r.hdr("x-request-id") == j.at("id").as_string(),
          "chat id and fingerprint: %s / %s", r.hdr("x-request-id").c_str(), r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", "{", "", "application/json"));
    CHECK(r.status == 400 && r.hdr("x-request-id").compare(0, 9, "chatcmpl-") == 0, "error with request id: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/v1/tokenize", "{\"text\":\"x\"}"));
    CHECK(r.status == 501 && r.body.find("\"not_implemented\"") != std::string::npos, "tokenize without tokenizer: %d %s", r.status, r.body.c_str());
    // hook routes: POST body checks, a path the hook declines
    r = roundtrip(P, req(P, "POST", "/api/testhook/x", "{\"a\":1}"));
    CHECK(r.status == 200 && r.body == "{\"method\":\"POST\",\"ready\":true,\"body\":{\"a\":1}}", "hook POST: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/api/testhook/x", "a=1", "", "text/plain"));
    CHECK(r.status == 415, "hook POST text/plain: %d", r.status);
    r = roundtrip(P, strf("POST /api/testhook/x HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nOrigin: https://other.example\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", P));
    CHECK(r.status == 403, "hook POST from another site: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/api/testhook/no"));
    CHECK(r.status == 404, "hook declines: %d", r.status);
    r = roundtrip(P, req(P, "GET", "/api/testhook/die"));
    CHECK(r.status == 500 && parse_json(r.body, j) && j.at("error").at("type").as_string() == "server_error" && roundtrip(P, req(P, "GET", "/health")).status == 200,
          "a fatal error in a request ends the request, not the server: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "GET", "/api/testhookx"));
    CHECK(r.status == 404, "prefix is not a word prefix: %d", r.status);
    // /v1/requests and cancel: one running (streamed), one queued
    Resp ra, rb;
    std::thread ta([&] { Cli c(P); c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:40", true, 200))); ra = c.read(20000); });
    sleep_ms(150);
    std::thread tb([&] { Cli c(P); c.send_all(req(P, "POST", "/v1/chat/completions", chat_body("gen:0", false, 5))); rb = c.read(20000); });
    sleep_ms(150);
    r = roundtrip(P, req(P, "GET", "/v1/requests"));
    std::string id_run, id_q;
    if (parse_json(r.body, j) && j.at("data").size() == 2) {
        id_run = j.at("data").at(0).at("id").as_string();
        id_q = j.at("data").at(1).at("id").as_string();
        CHECK(j.at("data").at(0).at("position").as_i64() == 0 && j.at("data").at(0).at("state").as_string() == "ingesting" &&
                  j.at("data").at(1).at("position").as_i64() == 1 && j.at("data").at(1).at("state").as_string() == "queued" &&
                  j.at("data").at(1).at("kind").as_string() == "chat", "requests list: %s", r.body.c_str());
    } else CHECK(false, "requests list: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/requests/" + id_q + "/cancel", ""));
    CHECK(r.status == 200 && r.body == "{\"id\":\"" + id_q + "\",\"cancelled\":true}", "cancel queued: %d %s", r.status, r.body.c_str());
    tb.join();
    CHECK(rb.status == 409 && rb.body.find("\"cancelled\"") != std::string::npos, "queued client after cancel: %d %s", rb.status, rb.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/requests/" + id_run + "/cancel", "{}"));
    CHECK(r.status == 200, "cancel running: %d %s", r.status, r.body.c_str());
    ta.join();
    CHECK(ra.status == 200 && ra.body.find("\"cancelled\"") != std::string::npos && ra.body.find("[DONE]") != std::string::npos,
          "running client after cancel: %d %s", ra.status, ra.body.substr(ra.body.size() > 300 ? ra.body.size() - 300 : 0).c_str());
    r = roundtrip(P, req(P, "POST", "/v1/requests/" + id_run + "/cancel", ""));
    CHECK(r.status == 404, "cancel finished: %d", r.status);
    hooks::routes().clear();
}

// guard.h: every route has a class. `hooked`: the routes the other parts registered, before main() cleared them.
static std::string source_text(const std::string& path) {
    std::string t;
    if (FILE* f = fopen(path.c_str(), "rb")) {
        char b[65536];
        for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) t.append(b, n);
        fclose(f);
    }
    return t;
}
static void test_guard(const std::vector<std::string>& hooked) {
    printf("[guard] the class of every route, Host, Origin, token\n");
    using guard::Access;
    // ---- the table itself
    std::map<std::string, Access> seen;
    for (const guard::RouteRule& r : guard::route_table()) {
        const std::string p = r.pattern;
        CHECK(seen.emplace(p, r.access).second && guard::find_route(p) == &r, "%s is listed once and found", r.pattern);
        const bool api = p.compare(0, 5, "/api/") == 0;
        CHECK(api == (r.access == Access::Private), "%s: every /api/ route, and no other, needs the token", r.pattern);
    }
    // ---- the routes of the hooks and every route named in the sources have a line in it
    auto listed = [&](const std::string& p) {
        for (auto& [pat, a] : seen) if (pat == p || (pat.size() > p.size() && pat.compare(0, p.size(), p) == 0 && pat[p.size()] == '/')) return true;
        return guard::find_route(p) != nullptr;
    };
    CHECK(hooked.size() >= 7, "%zu hook routes", hooked.size());
    for (const std::string& h : hooked) CHECK(listed(h), "%s has no class: add it to route_table() in src/server/guard.cpp", h.c_str());
    std::string root = __FILE__;             // relative to the repository (build.ps1 removes the prefix)
    root = root.substr(0, root.size() - strlen("tests/t_server.cpp"));
    char exe[MAX_PATH] = "";
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (source_text(root + "src/server/api.cpp").empty()) root = std::string(exe).substr(0, std::string(exe).find_last_of("\\/")) + "\\..\\";      // build\t_server.exe
    int found = 0;
    std::function<void(const std::string&)> walk = [&](const std::string& dir) {
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA((dir + "\\*").c_str(), &fd);
        if (h == INVALID_HANDLE_VALUE) return;
        do {
            const std::string n = fd.cFileName;
            if (n == "." || n == "..") continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { walk(dir + "\\" + n); continue; }
            if (n == "guard.cpp" || n.size() < 5 || n.compare(n.size() - 4, 4, ".cpp") != 0) continue;
            const std::string t = source_text(dir + "\\" + n);
            for (const char* pre : {"\"/api/", "\"/v1/"})
                for (size_t p = 0; (p = t.find(pre, p)) != std::string::npos; p++) {
                    std::string lit = t.substr(p + 1, t.find('"', p + 1) - p - 1);
                    if (lit.find_first_of(" \\%?") != std::string::npos) continue;               // a sentence, not a route
                    if (lit.back() == '/') lit.pop_back();
                    if (lit == "/api" || lit == "/v1") continue;
                    found++;
                    CHECK(listed(lit), "%s names %s, which has no class: add it to route_table() in src/server/guard.cpp", n.c_str(), lit.c_str());
                }
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    };
    walk(root + "src");
    CHECK(found > 40, "the sources were read (%d route names)", found);
    CHECK(!guard::find_route("/api/new-thing") && !guard::find_route("/api/files/") && !guard::find_route("/api/sessions/a/b") && !guard::find_route("/v1") &&
              guard::find_route("/v1/models/a/b") && guard::find_route("/v1/requests/x/cancel"), "patterns");
    // ---- the checks on real requests
    hooks::add_route("/api/testhook", [](const hooks::HttpCall&, hooks::HttpReply& r) { r.body = "{}"; return true; });
    ApiOptions o = test_options();
    o.allow_hosts = {"desk.lan"};
    Fixture f(o);
    const int P = f.port;
    auto send = [&](const std::string& m, const std::string& path, const std::string& host, const std::string& extra, const std::string& ct = "application/json") {
        const std::string body = m == "POST" ? "{}" : "";
        return roundtrip(P, m + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\n" + (body.empty() ? "" : "Content-Type: " + ct + "\r\nContent-Length: 2\r\n") + extra + "Connection: close\r\n\r\n" + body);
    };
    const std::string me = "127.0.0.1:" + std::to_string(P), tok = std::string("X-NC-Token: ") + kToken + "\r\n";
    auto code = [](const Resp& r, const char* c) { return r.body.find(std::string("\"code\":\"") + c + "\"") != std::string::npos; };
    for (const char* path : {"/", "/health", "/v1/models", "/api/testhook"}) {
        Resp r = send("GET", path, "evil.example:" + std::to_string(P), tok);
        CHECK(r.status == 403 && code(r, "host_not_allowed"), "%s with a foreign Host: %d", path, r.status);
        CHECK(send("GET", path, "desk.lan:" + std::to_string(P), tok).status == 200 && send("GET", path, "localhost", tok).status == 200, "%s with a known Host", path);
        for (const std::string& x : {std::string("Origin: http://evil.example\r\n"), std::string("Origin: null\r\n"), std::string("Origin: http://127.0.0.1:1\r\n"),
                                     std::string("Sec-Fetch-Site: cross-site\r\n"), std::string("Sec-Fetch-Site: same-site\r\n")}) {
            r = send("GET", path, me, tok + x);
            CHECK(r.status == 403 && code(r, "foreign_origin"), "%s, %s: %d", path, x.substr(0, x.size() - 2).c_str(), r.status);
        }
        r = send("GET", path, me, tok + "Origin: http://" + me + "\r\nSec-Fetch-Site: same-origin\r\n");
        CHECK(r.status == 200 && r.hdr("x-content-type-options") == "nosniff" && r.hdr("x-frame-options") == "DENY" && r.hdr("referrer-policy") == "no-referrer" &&
                  r.hdr("cross-origin-resource-policy") == "same-origin" && r.hdr("content-security-policy").find("default-src 'none'") == 0, "%s from the page: %d", path, r.status);
    }
    CHECK(send("GET", "/", me, "Sec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: navigate\r\nSec-Fetch-Dest: document\r\n").status == 200, "a link to the page works");
    CHECK(send("GET", "/", me, "Sec-Fetch-Site: cross-site\r\nSec-Fetch-Mode: navigate\r\nSec-Fetch-Dest: iframe\r\n").status == 403, "a frame does not");
    CHECK(send("GET", "/health", me, "").status == 200 && send("GET", "/v1/models", me, "").status == 200, "a local program needs no token there");
    for (const char* t : {"", "X-NC-Token: \r\n", "X-NC-Token: test-token-0123456788\r\n", "X-NC-Token: test-token-0123456789a\r\n", "X-NC-Token: test\r\n"}) {
        Resp r = send("GET", "/api/testhook", me, t);
        CHECK(r.status == 403 && code(r, "invalid_token"), "token '%s': %d", t, r.status);
        r = send("POST", "/api/testhook", me, t);
        CHECK(r.status == 403 && code(r, "invalid_token"), "POST, token '%s': %d", t, r.status);
    }
    // refused from the head alone: the body that is announced never comes, and the answer does not wait for it
    auto head_only = [&](int port, const std::string& path, const std::string& host, const std::string& extra, bool chunked) {
        return roundtrip(port, "POST " + path + " HTTP/1.1\r\nHost: " + host + "\r\nContent-Type: application/json\r\n" +
                                   (chunked ? "Transfer-Encoding: chunked\r\n" : "Content-Length: 1000000\r\n") + extra + "\r\n");
    };
    for (bool ch : {false, true}) {
        Resp r = head_only(P, "/v1/chat/completions", "evil.example", "", ch);
        CHECK(r.status == 403 && code(r, "host_not_allowed") && r.hdr("connection") == "close", "foreign Host with a body: %d", r.status);
        r = head_only(P, "/v1/chat/completions", me, "Origin: http://evil.example\r\nExpect: 100-continue\r\n", ch);
        CHECK(r.status == 403 && code(r, "foreign_origin"), "foreign origin with a body: %d", r.status);
        r = head_only(P, "/api/testhook", me, "", ch);
        CHECK(r.status == 403 && code(r, "invalid_token"), "no token with a body: %d", r.status);
        r = head_only(P, "/v1/chat/completions", me, "", ch);
        CHECK(r.status == 408, "control: an accepted request waits for its body: %d", r.status);
    }
    {
        ApiOptions ko = test_options();
        ko.api_key = "k";
        Fixture kf(ko);
        Resp r = head_only(kf.port, "/v1/chat/completions", "localhost", "", false);
        CHECK(r.status == 401 && code(r, "invalid_api_key"), "no key with a body: %d", r.status);
    }
    CHECK(send("POST", "/api/testhook", me, tok, "text/plain").status == 415 && send("POST", "/v1/tokenize", me, "", "application/x-www-form-urlencoded").status == 415, "a form post");
    CHECK(guard::host_allowed("192.168.1.5:80", "0.0.0.0", {}) && guard::host_allowed("[fe80::1]", "::", {}) && !guard::host_allowed("192.168.1.5", "127.0.0.1", {}) &&
              !guard::host_allowed("rebind.example", "0.0.0.0", {}) && !guard::host_allowed("1.2.3.4.example", "0.0.0.0", {}) && !guard::host_allowed("", "127.0.0.1", {}), "Host on the network");
    {   // no fixed token: a random one, another at each start; the file for scripts
        Mock m;
        ApiOptions a, b;
        ApiServer s1(m, a), s2(m, b);
        CHECK(s1.token().size() == 64 && s1.token() != s2.token(), "random token");
        char tmp[MAX_PATH];
        GetTempPathA(MAX_PATH, tmp);
        const std::string dir = std::string(tmp) + "nc_guard_" + std::to_string(GetCurrentProcessId());
        std::string e = guard::write_token_file(dir, "http://127.0.0.1:1", 1, s1.token());
        const std::string file = dir + "\\run\\server-1.json", t = source_text(file);
        Json j;
        CHECK(e.empty() && parse_json(t, j) && j.at("token").as_string() == s1.token() && j.at("header").as_string() == "X-NC-Token", "token file: %s %s", e.c_str(), t.c_str());
        guard::remove_token_file();
        CHECK(GetFileAttributesA(file.c_str()) == INVALID_FILE_ATTRIBUTES, "deleted at exit");
        RemoveDirectoryA((dir + "\\run").c_str());
        RemoveDirectoryA(dir.c_str());
    }
    hooks::routes().clear();
}

static void test_night_tools() {
    printf("[1.2] tool calling (A6)\n");
    Fixture f(test_options());
    const int P = f.port;
    Json j;
    const std::string tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"d/\xC3\xA9\","
                              "\"parameters\":{\"type\":\"object\",\"x\":1.5,\"y\":10,\"z\":1e20,\"w\":[true,null]}}}]";
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("toolcall", false, 20, tools)));
    bool ok = r.status == 200 && parse_json(r.body, j);
    if (ok) {
        const Json& m = j.at("choices").at(0).at("message");
        const Json& tc = m.at("tool_calls");
        ok = j.at("choices").at(0).at("finish_reason").as_string() == "tool_calls" && m.at("content").is_null() && tc.size() == 2 &&
             tc.at(0).at("id").as_string().size() == 29 && tc.at(0).at("id").as_string().compare(0, 5, "call_") == 0 &&
             tc.at(0).at("type").as_string() == "function" && tc.at(0).at("function").at("name").as_string() == "get_weather" &&
             tc.at(0).at("function").at("arguments").as_string() == "{\"city\": \"Par\xC3\xA9s\"}" &&
             tc.at(1).at("function").at("name").as_string() == "noargs" && tc.at(1).at("function").at("arguments").as_string() == "" &&
             tc.at(0).at("id").as_string() != tc.at(1).at("id").as_string();
    }
    CHECK(ok, "tool calls (json): %d %s", r.status, r.body.c_str());
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        CHECK(f.mock.last.tools_json == "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"d/\xC3\xA9\", "
                                        "\"parameters\": {\"type\": \"object\", \"x\": 1.5, \"y\": 10, \"z\": 1e+20, \"w\": [true, null]}}}]" &&
                  !f.mock.last.tool_choice_none, "canonical tools: %s", f.mock.last.tools_json.c_str());
    }
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("toolcall", true, 20, tools + ",\"tool_choice\":\"none\"")));
    Sse sse = parse_sse(r.body);
    std::string args, names;
    int firsts = 0;
    for (const Json& e : sse.events) {
        const Json* ch = e.find("choices");
        if (!ch || ch->size() == 0) continue;
        const Json* tc = ch->at(0).at("delta").find("tool_calls");
        if (!tc) continue;
        const Json& c = tc->at(0);
        if (c.find("id")) { firsts++; names += c.at("function").at("name").as_string() + ";"; CHECK(c.at("function").at("arguments").as_string().empty(), "first delta has empty arguments"); }
        else if (c.at("index").as_i64() == 0) args += c.at("function").at("arguments").as_string();
    }
    CHECK(sse.ok && sse.done && sse.finish == "tool_calls" && firsts == 2 && names == "get_weather;noargs;" && args == "{\"city\": \"Par\xC3\xA9s\"}" &&
              sse.content == "\n ", "tool calls (stream): %s", r.body.c_str());
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        CHECK(f.mock.last.tool_choice_none, "tool_choice none reaches the generator");
    }
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("toolcall-len", false, 20, tools)));
    CHECK(r.status == 200 && r.body.find("\"finish_reason\":\"length\"") != std::string::npos && r.body.find("\"tool_calls\":[") != std::string::npos,
          "tool call cut by length: %s", r.body.c_str());
    // a conversation with tool calls and tool results
    const std::string conv = "{\"messages\":[{\"role\":\"user\",\"content\":\"w?\"},{\"role\":\"assistant\",\"content\":null,\"tool_calls\":["
                             "{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"P\\\"}\"}}]},"
                             "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":[{\"type\":\"text\",\"text\":\"20 C\"}]}]" + tools + "}";
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", conv));
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        const auto& ms = f.mock.last.messages;
        CHECK(r.status == 200 && ms.size() == 3 && ms[1].tool_calls.size() == 1 && ms[1].tool_calls[0].name == "get_weather" &&
                  ms[1].tool_calls[0].arguments == "{\"city\": \"P\"}" && ms[2].role == "tool" && ms[2].content == "20 C",
              "tool conversation: %d %s", r.status, r.body.c_str());
    }
    struct Bad { std::string more, code; };
    for (const Bad& b : std::vector<Bad>{
             {",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a b\"}}]", "invalid_tools"},
             {",\"tools\":{}", "invalid_tools"},
             {",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a\",\"parameters\":3}}]", "invalid_tools"},
             {tools + ",\"tool_choice\":\"required\"", "not_supported"},
             {tools + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}", "not_supported"}}) {
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("x", false, 5, b.more)));
        CHECK(r.status == 400 && r.body.find("\"" + b.code + "\"") != std::string::npos, "bad tools %s: %d %s", b.more.c_str(), r.status, r.body.c_str());
    }
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions",
                         "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"tool_calls\":[{\"type\":\"function\",\"function\":"
                         "{\"name\":\"f\",\"arguments\":{\"a\":1}}}]},{\"role\":\"tool\",\"content\":\"r\"}]}"));
    CHECK(r.status == 400 && r.body.find("\"invalid_tools\"") != std::string::npos, "arguments as an object: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions",
                         "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"},{\"role\":\"tool\",\"content\":\"r\"}]}"));
    CHECK(r.status == 400 && r.body.find("\"invalid_conversation\"") != std::string::npos, "tool after a plain answer: %d %s", r.status, r.body.c_str());
}

// The shapes of the requests that Open WebUI 0.14.3 and OpenCode 2.6.7 send, written from their public source (open_webui/
// utils/middleware.py, utils/misc.py, routers/system_model.py, routers/openai.py; packages/ai/src/protocols/openai-chat.ts,
// packages/core/src/session/title.ts), and the rules for joined messages, effort names and the default length. The programs
// themselves were not run.
static void test_clients() {
    printf("[1.5] requests of client programs: joined messages, effort names, default length\n");
    g_mock_vision = true;
    Fixture f(test_options());
    g_mock_vision = false;
    const int P = f.port;
    Json j;
    auto post = [&](const std::string& body) { return roundtrip(P, req(P, "POST", "/v1/chat/completions", body)); };
    auto seen = [&] { std::lock_guard<std::mutex> g(f.mock.m); return f.mock.last; };
    const std::string png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
    const std::string img = "{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + png + "\"}}";
    auto text = [](const std::string& t) { return "{\"type\":\"text\",\"text\":\"" + t + "\"}"; };
    auto user = [](const std::string& content) { return "{\"role\":\"user\",\"content\":" + content + "}"; };
    // ---- user messages that follow each other: Mistral's own rule (mistral-common, _aggregate_content_chunks)
    Resp r = post("{\"messages\":[" + user("\"one\"") + "," + user("\"\"") + "," + user("\"two\"") + "," + user("[" + text("a") + "," + text("b") + "]") + "]}");
    ChatRequest q = seen();
    CHECK(r.status == 200 && q.messages.size() == 1 && q.messages[0].content == "one\n\ntwo\n\na\nb" && q.messages[0].parts.empty(), "joined texts: %d %s", r.status, r.body.c_str());
    r = post("{\"messages\":[" + user("\"\"") + "," + user("\"x\"") + "," + user("\"\"") + "]}");
    q = seen();
    CHECK(r.status == 200 && q.messages.size() == 1 && q.messages[0].content == "x", "an empty text adds nothing: %s", r.body.c_str());
    r = post("{\"messages\":[" + user("[" + text("look") + "," + img + "]") + "," + user("\"and this\"") + "," + user("[" + text("here") + "," + img + "," + text("end") + "]") + "]}");
    q = seen();
    CHECK(r.status == 200 && q.messages.size() == 1 && q.messages[0].parts.size() == 5, "joined pictures: %d %s", r.status, r.body.c_str());
    if (q.messages.size() == 1 && q.messages[0].parts.size() == 5) {
        const std::vector<ContentPart>& p = q.messages[0].parts;
        CHECK(p[0].text == "look" && p[1].kind == ContentPart::IMAGE && p[2].text == "and this\n\nhere" && p[3].kind == ContentPart::IMAGE && !p[3].image.empty() &&
                  p[3].hash == p[1].hash && p[4].text == "end" && q.messages[0].content == "look\nand this\n\nhere\nend",
              "joined pictures: the parts in order, \"\\n\\n\" between texts of two messages only");
    }
    // one message alone is what it was
    r = post("{\"messages\":[" + user("[" + text("a") + "," + img + "," + text("") + "," + text("b") + "]") + "]}");
    q = seen();
    CHECK(r.status == 200 && q.messages.size() == 1 && q.messages[0].parts.size() == 4 && q.messages[0].content == "a\n\nb", "a single message is not touched");
    r = post("{\"messages\":[" + user("\"q\"") + ",{\"role\":\"assistant\",\"content\":\"a\"}," + user("\"r\"") + "]}");
    q = seen();
    CHECK(r.status == 200 && q.messages.size() == 3 && chat_error(q.messages, q.reasoning_effort).empty(), "messages in turn stay apart");
    // a message keeps its number in the request, whatever was joined before it
    r = post("{\"messages\":[" + user("\"q\"") + "," + user("\"q2\"") + ",{\"role\":\"assistant\",\"content\":\"a\"}," + user("\"r\"") + "]}");
    q = seen();
    CHECK(r.status == 200 && q.messages.size() == 3 && q.messages[0].index == 0 && q.messages[1].index == 2 && q.messages[2].index == 3, "the places in the request");
    if (q.messages.size() == 3) {
        q.messages.back().role = "assistant";
        CHECK(chat_error(q.messages, "high").find("message 3:") == 0, "an error names the message as the client counts: %s", chat_error(q.messages, "high").c_str());
    }
    // ---- a later system message: refused, and the answer says what to do
    r = post("{\"messages\":[" + user("\"q\"") + ",{\"role\":\"system\",\"content\":\"s\"}," + user("\"r\"") + "]}");
    CHECK(r.status == 400 && r.body.find("first system message, or send it as a user message") != std::string::npos && r.body.find("messages[1].role") != std::string::npos,
          "later system message: %d %s", r.status, r.body.c_str());
    // ---- effort names
    struct E { const char *sent, *used; } es[] = {{"none", "low"}, {"minimal", "low"}, {"low", "low"}, {"medium", "high"}, {"high", "high"}, {"xhigh", "max"}, {"max", "max"}};
    for (const E& e : es) {
        r = post(chat_body("hello", false, 5, std::string(",\"reasoning_effort\":\"") + e.sent + "\""));
        const bool ok = r.status == 200 && parse_json(r.body, j);
        const bool mapped = std::string(e.sent) != e.used;
        CHECK(ok && seen().reasoning_effort == e.used && j.at("recipe").at("reasoning_effort").as_string() == e.used && j.at("recipe").has("reasoning_effort_sent") == mapped &&
                  (!mapped || j.at("recipe").at("reasoning_effort_sent").as_string() == e.sent),
              "effort %s -> %s: %d %s", e.sent, e.used, r.status, r.body.c_str());
    }
    for (const char* bad : {"\"High\"", "\"ultra\"", "\"\"", "3"}) {
        r = post(chat_body("hello", false, 5, std::string(",\"reasoning_effort\":") + bad));
        CHECK(r.status == 400 && r.body.find("\"param\":\"reasoning_effort\"") != std::string::npos, "effort %s: %d", bad, r.status);
    }
    // ---- length: the default is the generator's (16 here), an explicit limit is obeyed under both names
    r = post(chat_body("x", false));
    CHECK(r.status == 200 && seen().max_tokens == 16, "no limit: the default");
    for (const char* k : {"max_tokens", "max_completion_tokens"}) {
        r = post(chat_body("x", false, -1, std::string(",\"") + k + "\":3"));
        CHECK(r.status == 200 && seen().max_tokens == 3, "%s 3 is obeyed", k);
    }
    // ---- continue_final_message (Open WebUI with the provider "llama.cpp", its button Continue Response)
    r = post("{\"model\":\"mock-1\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"continue_final_message\":true,\"add_generation_prompt\":false,\"messages\":[" +
             user("\"q\"") + ",{\"role\":\"assistant\",\"content\":\"budget so\",\"reasoning_content\":\"r\"}]}");
    CHECK(r.status == 200 && seen().cont && seen().messages.back().reasoning == "r", "continue_final_message: %d %s", r.status, r.body.c_str());
    r = post("{\"continue_final_message\":true,\"messages\":[" + user("\"q\"") + "]}");
    CHECK(r.status == 400 && r.body.find("\"param\":\"continue_final_message\"") != std::string::npos, "continue_final_message after a question: %d", r.status);
    // ---- the shapes
    struct Shape { const char* name; std::string body; size_t n; } shapes[] = {
        {"Open WebUI: a chat", "{\"stream\":true,\"model\":\"mock-1\",\"messages\":[{\"role\":\"system\",\"content\":\"s\"}," + user("\"q1\"") +
             ",{\"role\":\"assistant\",\"content\":\"a1\",\"reasoning_content\":\"r1\"}," + user("\"q2\"") + "],\"stream_options\":{\"include_usage\":true}}", 4},
        {"Open WebUI: a title", "{\"model\":\"mock-1\",\"messages\":[" + user("\"### Task: ...\"") + "],\"stream\":false,\"max_tokens\":1000}", 1},
        {"Open WebUI: follow-up questions, tags", "{\"model\":\"mock-1\",\"messages\":[" + user("\"### Task: ...\"") + "],\"stream\":false}", 1},
        {"Open WebUI: tool results with a picture", "{\"model\":\"mock-1\",\"stream\":true,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"shot\",\"description\":\"d\","
             "\"parameters\":{\"type\":\"object\",\"properties\":{}}}}],\"messages\":[" + user("\"q\"") + ",{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\","
             "\"type\":\"function\",\"function\":{\"name\":\"shot\",\"arguments\":\"{}\"}}],\"reasoning_content\":\"\"},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"\"}," +
             user("[" + text("Here are the images from the tool results above. Please analyze them.") + "," + img + "]") + "," + user("\"go on\"") + "]}", 4},
        {"OpenCode: a step with tools", "{\"model\":\"mistral-5-nano\",\"messages\":[{\"role\":\"system\",\"content\":\"s\"}," + user("\"q\"") + ",{\"role\":\"assistant\",\"content\":null,"
             "\"tool_calls\":[{\"id\":\"abcdefghi\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a\\\"}\"}}],\"reasoning_content\":\"r\"},"
             "{\"role\":\"tool\",\"tool_call_id\":\"abcdefghi\",\"content\":\"text\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"d\","
             "\"parameters\":{\"type\":\"object\"},\"strict\":false}}],\"tool_choice\":\"auto\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_completion_tokens\":32000}", 4},
        {"OpenCode: an interrupted step, then a message", "{\"model\":\"mistral-5-nano\",\"messages\":[{\"role\":\"system\",\"content\":\"s\"}," + user("\"q\"") + ",{\"role\":\"assistant\",\"content\":null,"
             "\"tool_calls\":[{\"id\":\"abcdefghi\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"abcdefghi\",\"content\":\"aborted\"},"
             "{\"role\":\"assistant\",\"content\":\"Done.\"}," + user("\"go on\"") + "],\"tools\":[],\"stream\":true,\"max_completion_tokens\":32000}", 6},
        {"OpenCode: a title", "{\"model\":\"mistral-5-nano\",\"messages\":[{\"role\":\"system\",\"content\":\"You name conversations.\"}," + user("\"Here is the first message ...\"") +
             "],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_completion_tokens\":32000}", 2}};
    for (const Shape& s : shapes) {
        r = post(s.body);
        q = seen();
        const std::string why = chat_error(q.messages, q.reasoning_effort);          // the check of the real generator
        CHECK(r.status == 200 && q.messages.size() == s.n && why.empty(), "%s: %d, %zu messages, %s %s", s.name, r.status, q.messages.size(), why.c_str(), r.body.c_str());
    }
    // ---- which conversation may wait in the file while another request has the engine
    auto conv = [](const char* first, bool answered) {
        SavedConv c;
        c.msgs.push_back({"system", "s", "", {}});
        c.msgs.push_back({"user", first, "", {}});
        if (answered) { c.msgs.push_back({"assistant", "a", "", {}}); c.msgs.push_back({"user", "more", "", {}}); }
        return c;
    };
    const SavedConv chat = conv("long", true), title = conv("### Task", false), other = conv("other", true), again = conv("long", false);
    CHECK(may_replace_parked(title, 300, nullptr, 0), "nothing waits: anything may");
    CHECK(!may_replace_parked(title, 300, &chat, 64000) && !may_replace_parked(other, kParkMin - 1, &chat, 64000) && !may_replace_parked(again, 300, &chat, 300),
          "a short state never replaces a waiting one");
    CHECK(!may_replace_parked(title, 9000, &chat, 64000), "follow-up questions on six long messages: the chat stays");
    CHECK(may_replace_parked(title, 70000, &chat, 64000) && may_replace_parked(other, 9000, &chat, 64000) && may_replace_parked(again, 9000, &chat, 64000),
          "a longer one, another conversation that goes on, the same one tried again");
}

// the file of the conversation put aside: how long it lives (--put-aside-minutes)
static void test_aside_file() {
    printf("[1.5] the file of the conversation put aside\n");
    const std::string dir = "build\\t_server_aside", path = dir + "\\parked.ncsess";
    make_dirs(dir);
    auto put = [&](const std::string& p) { FILE* f = fopen(p.c_str(), "wb"); if (f) { fputs("text of a chat", f); fclose(f); } };
    auto ex = [&] { int n = 0; for (const char* e : {"", ".json", ".tmp", ".json.tmp"}) n += file_exists(path + e); return n; };
    auto save = [&](AsideFile& a, long long tokens) { a.begin(); put(path); put(path + ".json"); SideInfo s; s.tokens = tokens; s.conv.content = "c"; a.written(s); };
    auto gone_after = [&](auto t0) { while (ex() && ms_since(t0) < 5000) sleep_ms(5); return ms_since(t0); };
    const AsideFile::Test any = [](const SideInfo&) { return true; };
    SideInfo got;
    {
        AsideFile a;
        put(path); put(path + ".json"); put(path + ".tmp"); put(path + ".json.tmp");
        a.open(path, true, 300);
        CHECK(!ex() && !a.look(any) && !a.claim(got), "what a killed server left is deleted at the start");
        save(a, 5000);
        auto t0 = Clock::now();
        CHECK(ex() == 2 && a.look([](const SideInfo& s) { return s.tokens == 5000; }) && !a.look([](const SideInfo&) { return false; }), "it waits");
        double ms = gone_after(t0);
        CHECK(ms > 200 && ms < 1500 && !a.look(any) && !a.claim(got), "not needed: deleted after %.0f ms (limit 300)", ms);
        // a newer one has its own full time
        save(a, 5000); sleep_ms(180); save(a, 6000); t0 = Clock::now(); sleep_ms(180);
        CHECK(ex() == 2 && a.look([](const SideInfo& s) { return s.tokens == 6000; }), "a newer one starts its own time");
        ms = gone_after(t0);
        CHECK(ms > 200 && ms < 1500, "and is deleted after %.0f ms", ms);
        // a request that is just reading it keeps it, however long it takes
        save(a, 7000);
        CHECK(a.claim(got) && got.tokens == 7000 && got.conv.content == "c" && !a.claim(got), "claimed once");
        sleep_ms(600);
        CHECK(ex() == 2, "not deleted while it is read");
        a.drop();
        CHECK(!ex() && !a.look(any), "read back: deleted at once");
        // a write that takes longer than the limit
        a.begin(); put(path + ".tmp"); sleep_ms(500);
        CHECK(ex() == 1 && !a.look(any), "not touched while it is written");
        put(path); a.written(got); a.drop();
        CHECK(!ex(), "all of its files are deleted");
        // "forget this" while an answer runs: at once, but never a file that is just being read, nor another conversation
        save(a, 8000);
        CHECK(!a.drop_waiting([](const SideInfo&) { return false; }) && ex() == 2, "another conversation stays");
        CHECK(a.claim(got) && !a.drop_waiting(any) && ex() == 2, "being read: left to the engine");
        a.drop();
        save(a, 8000);
        CHECK(a.drop_waiting(any) && !ex() && !a.look(any), "waiting: deleted at once");
    }
    {
        AsideFile a;
        a.open(path, true, 100, 100);
        save(a, 5000);
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        sleep_ms(400);
        CHECK(h != INVALID_HANDLE_VALUE && ex() == 1 && !a.look(any), "in use: its text beside it is deleted, and nobody reads it any more");
        CloseHandle(h);
        const double ms = gone_after(Clock::now());
        CHECK(ms < 1500, "deleted %.0f ms after the other program closed it", ms);
        save(a, 5000);
        a.close();
        CHECK(!ex(), "deleted when the server stops");
    }
    {
        AsideFile a;
        a.open(path, true, 0, 50);
        save(a, 5000);
        sleep_ms(500);
        CHECK(ex() == 2 && a.look(any), "0: no limit");
    }
    CHECK(!ex(), "deleted at the end, without a limit too");
    {   // the race: a request that reads it back at the moment its time is up gets the whole file or nothing
        AsideFile a;
        a.open(path, true, 15, 5);
        int read = 0, none = 0, torn = 0;
        for (int i = 0; i < 120; i++) {
            save(a, 5000 + i);
            const auto t = Clock::now();
            while (ms_since(t) < 5 + (i % 30)) std::this_thread::yield();
            if (!a.claim(got)) { none++; torn += ex() != 0; continue; }
            read++;
            sleep_ms(1);
            torn += ex() != 2 || got.tokens != 5000 + i;
            a.drop();
        }
        CHECK(torn == 0 && read > 0 && none > 0, "race: %d read back, %d expired, %d torn", read, none, torn);
    }
    RemoveDirectoryA(dir.c_str());
}

static void test_night_recipe() {
    printf("[1.2] thinking budget, include_reasoning, continue, recipe (A10-A12)\n");
    Fixture f(test_options());
    const int P = f.port;
    Json j;
    // recipe of an unseeded request: a drawn seed in [0, 2^53), not reproducible
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hello", false, 5)));
    bool ok = r.status == 200 && parse_json(r.body, j);
    CHECK(ok && j.at("recipe").at("seed").as_i64() >= 0 && j.at("recipe").at("seed").as_i64() < (1ll << 53) && !j.at("recipe").at("reproducible").as_bool() &&
              j.at("recipe").at("temperature").as_double() > 0.69 && j.at("recipe").at("max_tokens").as_i64() == 5 &&
              j.at("recipe").at("max_reasoning_tokens").is_null() && !j.at("recipe").at("penalties").as_bool() && f.mock.last.seed_drawn && !f.mock.last.has_seed,
          "recipe (unseeded): %s", r.body.c_str());
    CHECK(r.body.find("\"temperature\":0.7,") != std::string::npos, "recipe float text: %s", r.body.c_str());
    // seeded, with a budget and hidden reasoning: seed echoed, reproducible, reasoning_truncated, no reasoning sent
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("budget", false, 9, ",\"seed\":-5,\"max_reasoning_tokens\":7,\"include_reasoning\":false")));
    ok = r.status == 200 && parse_json(r.body, j);
    CHECK(ok && j.at("recipe").at("seed").as_i64() == -5 && j.at("recipe").at("reproducible").as_bool() && j.at("recipe").at("max_reasoning_tokens").as_i64() == 7 &&
              j.at("choices").at(0).at("reasoning_truncated").as_bool() && r.body.find("reasoning_content") == std::string::npos &&
              j.at("recipe").at("prompt_ids_hash").as_string() == "0123456789abcdef" && j.at("recipe").at("ingest").as_string() == "token_steps" &&
              f.mock.last.max_reasoning_tokens == 7 && !f.mock.last.include_reasoning,
          "budget + hidden reasoning (json): %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("budget", true, 9, ",\"include_reasoning\":false")));
    Sse sse = parse_sse(r.body);
    CHECK(sse.ok && sse.done && sse.reasoning.empty() && sse.content == "done" && r.body.find("\"reasoning_truncated\":true") != std::string::npos &&
              r.body.find("\"recipe\":{") != std::string::npos,
          "budget + hidden reasoning (stream): %s", r.body.c_str());
    // continue: the last message must be the assistant's partial answer; a rendered continue is not reproducible
    const std::string conv = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":\"budget so far\"}],\"temperature\":0,\"continue\":true";
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", conv + "}"));
    ok = r.status == 200 && parse_json(r.body, j);
    CHECK(ok && f.mock.last.cont && !j.at("recipe").at("reproducible").as_bool(), "continue (rendered): %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hi", false, 5, ",\"continue\":true")));
    CHECK(r.status == 400 && r.body.find("\"param\":\"continue\"") != std::string::npos, "continue after a user message: %d %s", r.status, r.body.c_str());
    for (const char* bad : {",\"max_reasoning_tokens\":0", ",\"max_reasoning_tokens\":1.5", ",\"include_reasoning\":1", ",\"continue\":\"yes\""}) {
        r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hi", false, 5, bad)));
        CHECK(r.status == 400, "bad A10/A11 value %s: %d", bad, r.status);
    }
}

static void test_restore_points() {
    const std::vector<int> one{1000}, twins{1000, 1010, 5000}, long_first{50000, 50500, 51000};
    CHECK(restore_point_to_drop(one, 2000) == 0 && restore_point_to_drop(std::vector<int>(), 5) == 0, "one point, none");
    CHECK(restore_point_to_drop(twins, 6000) < 2, "two points side by side: one is enough");
    CHECK(restore_point_to_drop(long_first, 51001) == 1, "a long first prompt is kept");
    // 200 turns of 1000 tokens with 4 points kept: the last ones stay close together, the first lie further apart
    std::vector<int> at;
    bool sorted = true, recent = true, close_by = true;
    for (int n = 1000; n <= 200000; n += 1000) {
        if (!at.empty()) {
            recent &= at.back() == n - 1000;                       // the turn before the last one is always there
            for (size_t i = 1; i < at.size(); i++) sorted &= at[i - 1] < at[i];
        }
        at.push_back(n);
        if (at.size() > 4) {
            const size_t k = restore_point_to_drop(at, n + 1000);
            CHECK(k < at.size(), "a point that exists");
            at.erase(at.begin() + (ptrdiff_t)k);
        }
        if (n >= 10000) close_by &= n - at[1] <= n / 2;                // an edit in the second half finds a point that is not far
    }
    CHECK(sorted && recent && close_by && at.size() == 4, "points %d %d %d %d", at[0], at[1], at[2], at[3]);
}

static void test_same_calls() {
    printf("[1.6] tool calls that a program wrote back in another way\n");
    const auto same = [](const char* a, const char* b) {
        const std::vector<ToolCall> x = {{"f", a}}, y = {{"f", b}};
        const bool r = same_calls(x, y);
        // the index of the prompt cache must agree with the comparison
        ChatMessage p{"assistant", "", "", {}}, q = p;
        p.tool_calls = x;
        q.tool_calls = y;
        CHECK(same_calls(y, x) == r && (conv_hashes("high", "", {p}) == conv_hashes("high", "", {q})) == r, "the comparison and the hash differ: %s | %s", a, b);
        return r;
    };
    const char* equal[][2] = {
        {"{\"a\": 1, \"b\": [1, 2]}", "{\"b\":[1,2],\"a\":1}"},                                  // order of the keys, white space
        {"{\"o\":{\"y\":null,\"x\":true}}", " {\"o\": {\"x\": true, \"y\": null}}\n"},          // also inside
        {"{\"s\":\"\\u00e9\\/\"}", "{\"s\":\"\xC3\xA9/\"}"},                                    // escapes
        {"{\"n\":1.0}", "{\"n\":1}"}, {"{\"n\":1e2}", "{\"n\":100}"}, {"{\"n\":0.50}", "{\"n\":0.5}"},
        {"", "{}"}, {" ", "{ }"},                                                                 // no arguments
        {"{\"a\":", " {\"a\": "},                                                               // no valid JSON: the text, trimmed
        {"{\"n\":12345678901234567890123}", "{\"n\":12345678901234567890123}"},
    };
    for (auto& e : equal) CHECK(same(e[0], e[1]), "must be the same: %s | %s", e[0], e[1]);
    const char* other[][2] = {
        {"{\"a\":1}", "{\"a\":2}"}, {"{\"a\":1}", "{\"b\":1}"}, {"{\"a\":1}", "{\"a\":1,\"b\":null}"}, {"{\"a\":1}", "{\"a\":\"1\"}"},
        {"{\"l\":[1,2]}", "{\"l\":[2,1]}"},                                                     // the order of a list has a meaning
        {"{\"s\":\"a b\"}", "{\"s\":\"a  b\"}"}, {"{\"s\":\"x\"}", "{\"s\":\"x \"}"},             // white space in a string too
        {"{\"n\":9007199254740993}", "{\"n\":9007199254740992}"},
        {"{\"n\":12345678901234567890123}", "{\"n\":12345678901234567890124}"},                 // one double, two numbers
        {"{\"n\":0.1}", "{\"n\":0.1000001}"}, {"{\"a\":1", "{\"a\":1}"}, {"{\"a\":1,\"a\":2}", "{\"a\":2}"}, {"\xEF\xBB\xBF{\"a\":1}", "{\"a\":2}"},
    };
    for (auto& e : other) CHECK(!same(e[0], e[1]), "must differ: %s | %s", e[0], e[1]);
    const std::vector<ToolCall> two = {{"f", "{}"}, {"g", "{}"}}, turned = {{"g", "{}"}, {"f", "{}"}}, one = {{"f", "{}"}}, named = {{" f ", "{}"}};
    CHECK(!same_calls(two, turned) && !same_calls(two, one) && same_calls(one, named) && same_calls({}, {}), "names, number and order of the calls");
    const std::string deep = std::string(100, '[') + std::string(100, ']');
    CHECK(canonical_args(deep) == deep && same_calls({{"f", deep}}, {{"f", " " + deep}}), "very deep JSON stays a text");
}

static void test_night_sessions() {
    printf("[1.2] snapshots, prompt cache, ingestion progress (A13, A14, A4)\n");
    // ---- sidecars, stores
    const std::string dir = "build\\t_server_sessions";
    const std::string b1 = "{\"version\":\"1\",\"commit\":\"c\",\"dirty\":false,\"kernel_hash\":\"k\",\"checkpoint_id\":\"i\",\"kv\":\"fp8\",\"system_fingerprint\":\"f\"}";
    const std::string b2 = "{\"version\":\"1\",\"commit\":\"c\",\"kernel_hash\":\"k\",\"checkpoint_id\":\"i\",\"kv\":\"fp32\"}";
    CHECK(same_build(b1, b1) && !same_build(b1, b2) && !same_build("{}", "{}"), "same_build");
    for (const char* n : {"linux-mm", "a.b_C9", ".."}) CHECK(SnapshotStore::valid_name(n), "name %s", n);
    for (const char* n : {"", "a/b", "a b", "con", "NUL.x", "com1", "a\\b"}) CHECK(!SnapshotStore::valid_name(n), "bad name %s", n);
    SnapshotStore st;
    st.open(dir + "\\s", 1000);
    CHECK(st.make_dir(), "make_dir");
    SideInfo si;
    si.name = "one";
    si.title = "Titre \xC3\xA9";
    si.created = 5;
    si.tokens = 42;
    si.bytes = 3;
    si.effort = "high";
    si.build = b1;
    si.key = "00000000000000aa";
    si.conv.tools_json = "[{\"a\": 1}]";
    ChatMessage u{"user", "x\ny", "", {}};
    ContentPart t, im;
    t.text = "x";
    im.kind = ContentPart::IMAGE;
    im.mime = "image/png";
    im.hash = 0xF00Dull;
    im.text = "123";
    ContentPart t2 = t;
    t2.text = "y";
    u.parts = {t, im, t2};
    ChatMessage as{"assistant", "ok", "why", {}};
    as.tool_calls = {{"f", "{\"q\": 1}"}};
    si.conv.msgs = {{"system", "s", "", {}}, u, as};
    si.conv.content = "answer";
    si.conv.reasoning = "r";
    si.conv.eos = si.conv.hidden = true;
    CHECK(write_file_atomic(st.path("one"), "abc") && write_file_atomic(st.path("one") + ".json", side_json(si, true)), "write");
    SideInfo r2;
    CHECK(side_read(st.path("one") + ".json", r2, true) && side_json(r2, true) == side_json(si, true) && r2.conv.msgs[1].content == "x\ny" &&
              r2.conv.msgs[1].parts[1].hash == 0xF00Dull && conv_hashes("high", si.conv.tools_json, r2.conv.msgs) == conv_hashes("high", si.conv.tools_json, si.conv.msgs),
          "sidecar round trip: %s", side_json(r2, true).c_str());
    std::string l = st.list_json(b1);
    CHECK(l.find("\"name\":\"one\"") != std::string::npos && l.find("\"compatible\":true") != std::string::npos && st.list_json(b2).find("\"compatible\":false") != std::string::npos &&
              st.used() > 3 && st.used("one") == 0, "list: %s", l.c_str());
    bool existed = false;
    write_file_atomic(st.path("one") + ".tmp", "a second save was interrupted");
    CHECK(st.remove("one", existed) && existed && !st.exists("one") && st.used() == 0 && !file_exists(st.path("one") + ".tmp"), "remove");
    {   // what an interrupted save leaves goes at the next start; what somebody else put there stays
        const std::string left[4] = {st.path("doc-1") + ".tmp", st.path("doc-1") + ".json.tmp", st.path("two"), dir + "\\s\\notes.tmp"};
        for (const std::string& f : left) write_file_atomic(f, "x");
        SnapshotStore s2;
        s2.open(dir + "\\s", 1000);
        CHECK(!file_exists(left[0]) && !file_exists(left[1]) && file_exists(left[2]) && file_exists(left[3]), "leftovers of an interrupted save");
        CHECK(s2.remove("two", existed) && existed, "remove two");
        DeleteFileA(left[3].c_str());
    }
    {
        PromptCache pc;
        pc.open(dir + "\\p", 100, 4);
        pc.clear();
        auto put = [&](const char* k, u64 n) {
            if (!pc.make_room(n).empty()) return false;
            write_file_atomic(pc.path(k), std::string((size_t)n - 2, 'x'));
            write_file_atomic(pc.path(k) + ".json", "{}");
            CacheEntry e;
            e.key = k;
            e.tokens = 10;
            e.bytes = n;
            pc.add(e);
            sleep_ms(3);
            return true;
        };
        CHECK(put("00000000000000a1", 40) && put("00000000000000a2", 40), "cache add");
        CHECK(pc.touch("00000000000000a1") && put("00000000000000a3", 40), "cache evict");
        CHECK(pc.entries().size() == 2 && !file_exists(pc.path("00000000000000a2")) && !pc.make_room(101).empty(), "least recently used first: %s", pc.json().c_str());
        write_file_atomic(pc.path("00000000000000ff"), "left over");
        PromptCache p2;
        p2.open(dir + "\\p", 100, 4);
        CHECK(p2.entries().size() == 2 && !file_exists(p2.path("00000000000000ff")) && p2.clear() == 2 && p2.entries().empty(), "cache reopen, clear");
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    // ---- routes
    Fixture f(test_options());
    const int P = f.port;
    Resp r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"x\"}"));
    CHECK(r.status == 501 && r.body.find("not_implemented") != std::string::npos, "sessions off: %d %s", r.status, r.body.c_str());
    f.mock.sessions = true;
    r = roundtrip(P, req(P, "GET", "/api/sessions"));
    CHECK(r.status == 200 && r.body.find("\"list\"") != std::string::npos, "list route: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"x\",\"title\":\"T\"}"));
    CHECK(r.status == 201 && r.body == "{\"name\":\"x\",\"title\":\"T\",\"from\":0}" && r.hdr("x-request-id").compare(0, 4, "job-") == 0, "save: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"d\",\"messages\":[{\"role\":\"system\",\"content\":\"doc\"}]}"));
    CHECK(r.status == 201 && r.body.find("\"from\":1") != std::string::npos, "save messages: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"d\",\"messages\":[{\"role\":\"user\",\"content\":\"doc\"}]}"));
    CHECK(r.status == 400, "messages ending with user: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"d\",\"continue\":true,\"messages\":[{\"role\":\"user\",\"content\":\"doc\"},{\"role\":\"assistant\",\"content\":\"\"}]}"));
    CHECK(r.status == 400 && r.body.find("\"param\":\"continue\"") != std::string::npos, "a snapshot of a partial answer: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"taken\"}"));
    CHECK(r.status == 409 && r.body.find("name_taken") != std::string::npos, "name taken: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/api/sessions", "{\"name\":\"../x\"}"));
    CHECK(r.status == 400, "bad name: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/api/sessions/a.b/load", "{}"));
    CHECK(r.status == 200 && r.body.find("\"tokens\":7") != std::string::npos, "load: %d %s", r.status, r.body.c_str());
    CHECK(roundtrip(P, req(P, "GET", "/api/sessions/a.b")).status == 200 && roundtrip(P, req(P, "GET", "/api/sessions/zz")).status == 404 &&
              roundtrip(P, req(P, "GET", "/api/sessions/a/b/c")).status == 404 && roundtrip(P, req(P, "PUT", "/api/sessions/a", "{}")).status == 405, "read routes");
    r = roundtrip(P, req(P, "DELETE", "/api/prompt-cache"));
    CHECK(r.status == 200 && r.body == "{\"deleted\":2}", "wipe: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hi", false, 3, ",\"session\":\"a.b\",\"save_prompt_state\":true")));
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        CHECK(r.status == 200 && f.mock.last.session == "a.b" && f.mock.last.save_prompt_state, "session reaches the generator: %d", r.status);
    }
    CHECK(wait_until([&] { return f.mock.idles > 0; }, 2000), "idle() after the jobs");
    // ---- progress comments: 1.2 s of ingestion -> the first, two or three in between, the last
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("ingest", true, 3, ",\"stream_options\":{\"include_progress\":true}")));
    int n = 0;
    for (size_t p = 0; (p = r.body.find(": progress {\"phase\":\"ingest\"", p)) != std::string::npos; p++) n++;
    CHECK(r.status == 200 && n >= 3 && n <= 6 && r.body.compare(0, 11, ": progress ") == 0 && r.body.find("\"done\":400,\"total\":400") != std::string::npos &&
              r.body.find("\"content\":\"read\"") != std::string::npos && r.body.find("\"role\":\"assistant\"") != std::string::npos, "progress: %d lines, %s", n, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("ingest", true, 3)));
    CHECK(r.status == 200 && r.body.find("progress") == std::string::npos, "no progress by default");
    // ---- a silent prompt: the headers and comment lines at once, the same events after them
    {
        ApiOptions o = test_options();
        o.stream_open_ms = 100;
        o.keepalive_ms = 150;
        Fixture g(o);
        const int Q = g.port;
        auto events = [](const std::string& b) {           // the data lines, without what differs between two requests
            std::string out;
            for (size_t p = 0, e; p < b.size(); p = e + 1) {
                e = std::min(b.find('\n', p), b.size());
                std::string l = b.substr(p, e - p);
                for (const char* k : {"\"id\":\"", "\"created\":"})
                    if (size_t a = l.find(k); a != std::string::npos) { a += strlen(k); l.erase(a, l.find_first_of("\",", a) - a); }
                if (!l.empty() && l[0] != ':') out += l + "\n";
            }
            return out;
        };
        auto count = [](const std::string& b) { int k = 0; for (size_t p = 0; (p = b.find(": keep-alive\n\n", p)) != std::string::npos; p++) k++; return k; };
        r = roundtrip(Q, req(Q, "POST", "/v1/chat/completions", chat_body("silent", true, 3, ",\"seed\":1")));
        const int k = count(r.body);
        CHECK(r.status == 200 && k >= 2 && k <= 4 && r.body.compare(0, 14, ": keep-alive\n\n") == 0, "keep-alive: %d lines, %s", k, r.body.c_str());
        Resp plain = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("silent", true, 3, ",\"seed\":1")));      // the default times
        CHECK(plain.status == 200 && count(plain.body) == 0 && events(plain.body) == events(r.body) && events(r.body).find("data: [DONE]") != std::string::npos,
              "the same events: %s", events(r.body).c_str());
        r = roundtrip(Q, req(Q, "POST", "/v1/chat/completions", chat_body("silent-error", true, 3)));
        CHECK(r.status == 200 && r.body.find("context_length_exceeded") != std::string::npos && r.body.find("data: [DONE]") != std::string::npos, "late error: %d %s", r.status, r.body.c_str());
        r = roundtrip(Q, req(Q, "POST", "/v1/chat/completions", chat_body("error-early", true, 3)));
        CHECK(r.status == 400, "an early error keeps its status: %d", r.status);
        r = roundtrip(Q, req(Q, "POST", "/v1/chat/completions", chat_body("silent", false, 3)));
        CHECK(r.status == 200 && r.body.compare(0, 1, "{") == 0, "without streaming nothing is sent before the answer: %s", r.body.c_str());
        Cli c(Q);                                           // the first bytes come long before the answer
        const auto t = Clock::now();
        double first = -1;
        c.send_all(req(Q, "POST", "/v1/chat/completions", chat_body("silent", true, 3)));
        r = c.read(5000, false, [&](const std::string&) { if (first < 0) first = ms_since(t); return true; });
        CHECK(r.ok && first > 0 && first < 550, "the first comment after %.0f ms", first);
    }
}

// the internals API: the request field, the stream events, the record format, the files and their routes
static void test_internals() {
    printf("[1.2] internals\n");
    using namespace nc::internals;
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string dir = std::string(tmp) + "nc_internals_" + std::to_string(GetCurrentProcessId());
    Store st;
    st.open(dir, 3u << 20);
    hooks::add_route("/api/internals", [&st](const hooks::HttpCall& c, hooks::HttpReply& r) { return st.route(c, r); });
    {
        Fixture f(test_options());
        const int P = f.port;
        auto post = [&](bool stream, const std::string& in) { return roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("internals", stream, 5, in.empty() ? in : ",\"internals\":" + in))); };
        Resp r = post(true, "");
        CHECK(r.status == 200 && r.body.find("internals\"") == std::string::npos, "off by default: %s", r.body.c_str());
        r = post(true, "{\"experts\":true,\"top_logits\":3}");
        const size_t a = r.body.find("\"choices\":[],\"internals\":{\"header\""), b = r.body.find("\"internals\":{\"index\":0,\"token_id\":7"), c = r.body.find("\"content\":\"x\""),
                     d = r.body.find("\"internals\":{\"records\":1}");
        CHECK(r.status == 200 && a != std::string::npos && a < b && b < c && c < d && d != std::string::npos, "stream: %s", r.body.c_str());
        r = post(false, "{\"attention\":true}");
        CHECK(r.status == 200 && r.body.find("\"internals\":{\"records\":1}") != std::string::npos && f.mock.last.internals.file && f.mock.last.internals.attention, "json: %s", r.body.c_str());
        for (const char* bad : {"true", "{}", "{\"experts\":1}", "{\"experts\":true,\"x\":1}", "{\"top_logits\":101}", "{\"experts\":true,\"output\":\"stream\"}"})
            CHECK(post(false, bad).status == 400, "refused: %s", bad);
        // ---- a recording
        Shape s;
        s.moe_blocks = {1, 3}; s.attn_blocks = {2}; s.top_k = 3; s.n_experts = 8; s.attn_topk = 4; s.dim = 2; s.vocab = 10; s.n_top = 1;
        s.parts = EXPERTS | ATTENTION | HIDDEN | TOP_LOGITS;
        const u16 ex[6] = {1, 2, 3, 4, 5, 6}; const f32 w[6] = {1, 2, 3, 4, 5, 6}; const u8 ti[6] = {0, 1, 2, 0, 1, 2};
        const int at[4] = {0, 5, 6, 9}, top = 7; const f32 h[2] = {0.5f, -1}, tv = 3.5f;
        Token t;
        t.index = 1; t.position = 9; t.input_id = 4; t.token_id = 7; t.forced = true; t.expert = ex; t.weight = w; t.tier = ti; t.n_attended = 4; t.attended = at;
        t.hidden = h; t.top_id = &top; t.top_logit = &tv;
        const std::string rec = encode(s, t);
        u32 hd[8];
        memcpy(hd, rec.data(), 32);
        CHECK(rec.size() == s.max_record_bytes() && rec.size() == 32 + 44 + 16 + 8 + 8 && hd[0] == rec.size() && hd[5] == 31 && hd[6] == 4 && hd[7] == 1 && !memcmp(rec.data() + 76, at, 16), "record (%zu bytes)", rec.size());
        CHECK(base64("ab") == "YWI=" && base64("abc") == "YWJj" && base64("a") == "YQ==", "base64");
        int code = 0;
        std::string msg;
        auto wr = st.create("chatcmpl-0a", code, msg);
        CHECK(wr != nullptr, "create: %s", msg.c_str());
        if (wr) {
            wr->header(header_json(s, "chatcmpl-0a", 5, "m", ""));
            CHECK(wr->append(rec) && !wr->append(std::string(4u << 20, 'x')) && !wr->append(rec), "the quota stops a recording");
            CHECK(wr->finish(), "finish");
        }
        CHECK(!st.create("..\\x", code, msg) && !st.create("chatcmpl-a/b", code, msg), "names");
        { auto gone = st.create("chatcmpl-0b", code, msg); gone->append(rec); }       // cancelled
        Json j;
        r = roundtrip(P, req(P, "GET", "/api/internals"));
        CHECK(r.status == 200 && parse_json(r.body, j) && j.at("data").size() == 1 && j.at("data").at(0).at("header").at("top_k").as_i64() == 3, "list: %s", r.body.c_str());
        Resp all = roundtrip(P, req(P, "GET", "/api/internals/chatcmpl-0a"));
        CHECK(all.status == 200 && all.body.compare(0, 8, "NCINTRN1") == 0 && all.body.compare(all.body.size() - rec.size(), rec.size(), rec) == 0 && all.hdr("x-total-bytes") == std::to_string(all.body.size()), "download: %d, %zu bytes", all.status, all.body.size());
        r = roundtrip(P, req(P, "GET", "/api/internals/chatcmpl-0a?offset=8&length=4"));
        CHECK(r.status == 200 && r.body == all.body.substr(8, 4), "a part");
        CHECK(roundtrip(P, req(P, "GET", "/api/internals/chatcmpl-zz")).status == 404, "unknown id");
        CHECK(roundtrip(P, req(P, "DELETE", "/api/internals/chatcmpl-0a")).status == 200 && st.used() == 0, "delete");
    }
    hooks::routes().clear();
    RemoveDirectoryA(dir.c_str());
}

static void test_night_sampling() {
    printf("[1.2] stop, logprobs, penalties (A7-A9)\n");
    {   // StopMatcher alone
        StopMatcher sm({"END", "ld E"});
        std::string out = sm.push("Hello wor");
        out += sm.push("ld");          // "ld" may start "ld E": held
        CHECK(out == "Hello wor" && !sm.matched(), "stop hold: '%s'", out.c_str());
        out += sm.push(" EN");
        CHECK(sm.matched() && sm.which() == "ld E" && out == "Hello wor", "stop earliest match: '%s' %s", out.c_str(), sm.which().c_str());
        StopMatcher sn({"xyz"});
        std::string o2 = sn.push("abx");
        o2 += sn.push("y");
        o2 += sn.flush();
        CHECK(o2 == "abxy" && !sn.matched(), "stop flush: '%s'", o2.c_str());
        // a continued answer: the stop string began before the cut
        struct Case { const char *sent, *next, *want; bool hit; };
        for (const auto& [sent, next, want, hit] : std::vector<Case>{{"The answer.</en", "d>more", "", true}, {"The answer.\n", "\nTranslation: x", "", true},
                                                     {"The answer.</en", "try> more", "try> more", false}, {"The answer.", " Yes</end>", " Yes", true}, {"a</end>", "b", "b", false}, {"", "x</end>", "x", true}}) {
            StopMatcher sc({"</end>", "\n\nTranslation"});
            sc.resume(sent);
            std::string o3;
            for (const char* c = next; *c && !sc.matched(); c++) o3 += sc.push(std::string(1, *c));
            o3 += sc.flush();
            CHECK(o3 == want && sc.matched() == hit, "stop after '%s' then '%s': '%s' %d", sent, next, o3.c_str(), (int)sc.matched());
        }
    }
    Fixture f(test_options());
    const int P = f.port;
    Json j;
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("stopseq", false, 20, ",\"stop\":[\"END\",\"zz\"]")));
    bool ok = r.status == 200 && parse_json(r.body, j);
    CHECK(ok && j.at("choices").at(0).at("message").at("content").as_string() == "Hello world " &&
              j.at("choices").at(0).at("stop_reason").as_string() == "END" && j.at("choices").at(0).at("finish_reason").as_string() == "stop",
          "stop (json): %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("stopseq", true, 20, ",\"stop\":\"END\"")));
    Sse sse = parse_sse(r.body);
    CHECK(sse.ok && sse.done && sse.content == "Hello world " && r.body.find("\"stop_reason\":\"END\"") != std::string::npos,
          "stop (stream): %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("stopseq", false, 20, ",\"stop\":\"nothere\"")));
    CHECK(r.status == 200 && r.body.find("\"content\":\"Hello world END tail\"") != std::string::npos && r.body.find("\"stop_reason\":null") != std::string::npos,
          "stop not matched: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("stopseq", false, 20)));
    CHECK(r.status == 200 && r.body.find("stop_reason") == std::string::npos && r.body.find("logprobs") == std::string::npos,
          "no stop_reason / logprobs by default: %s", r.body.c_str());
    // logprobs (json): channels, sanitised token, exact bytes, -inf as -9999
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("logprob", false, 20, ",\"logprobs\":true,\"top_logprobs\":2")));
    ok = r.status == 200 && parse_json(r.body, j);
    if (ok) {
        const Json& lp = j.at("choices").at(0).at("logprobs");
        const Json& c = lp.at("content");
        const Json& rs = lp.at("reasoning_content");
        ok = c.size() == 2 && rs.size() == 1 && rs.at(0).at("token").as_string() == "th" && rs.at(0).at("top_logprobs").size() == 2 &&
             c.at(0).at("bytes").size() == 1 && c.at(0).at("bytes").at(0).as_i64() == 0xC3 && c.at(0).at("token").as_string() == "\xEF\xBF\xBD" &&
             c.at(1).at("logprob").as_double() == -9999.0 && j.at("choices").at(0).at("message").at("content").as_string() == "\xC3\xA9";
    }
    CHECK(ok, "logprobs (json): %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("logprob", true, 20, ",\"logprobs\":true")));
    sse = parse_sse(r.body);
    int n_c = 0, n_r = 0;
    for (const Json& e : sse.events) {
        const Json* ch = e.find("choices");
        if (!ch || ch->size() == 0) continue;
        const Json* lp = ch->at(0).find("logprobs");
        if (!lp) continue;
        if (const Json* c = lp->find("content")) n_c += (int)c->size();
        if (const Json* c = lp->find("reasoning_content")) n_r += (int)c->size();
    }
    CHECK(sse.ok && sse.done && n_c == 2 && n_r == 1 && sse.content == "\xC3\xA9", "logprobs (stream): %d %d %s", n_c, n_r, r.body.c_str());
    // penalties and logit_bias reach the generator (zero biases dropped)
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions",
                         chat_body("x", false, 3, ",\"presence_penalty\":0.5,\"frequency_penalty\":-1,\"logit_bias\":{\"7\":-100,\"9\":0,\"11\":2.5}")));
    {
        std::lock_guard<std::mutex> g(f.mock.m);
        const ChatRequest& q = f.mock.last;
        CHECK(r.status == 200 && q.presence_penalty == 0.5f && q.frequency_penalty == -1.0f && q.logit_bias.size() == 2 && q.logit_bias[0].first == 7 &&
                  q.logit_bias[0].second == -100.0f && q.logit_bias[1].first == 11, "penalties reach the generator: %d %s", r.status, r.body.c_str());
    }
    {   // Sampler::adjust
        f32 row[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        LogitAdjust a;
        a.presence = 0.5f;
        a.frequency = 0.25f;
        a.bias = {{0, -100.0f}, {2, 1.0f}, {9, 3.0f}};
        CHECK(a.active() && !LogitAdjust().active(), "LogitAdjust::active");
        SamplerParams sp;
        Sampler smp(sp);
        smp.adjust(row, 4, a, {0, 2, 1, 0});
        CHECK(row[0] == -INFINITY && row[1] == 2.0f - 1.0f && row[2] == 3.0f - 0.75f + 1.0f && row[3] == 4.0f, "Sampler::adjust: %g %g %g %g",
              row[0], row[1], row[2], row[3]);
    }
}

static void test_night_metrics() {
    printf("[1.2] /metrics, request log, admin routes, lost device (A15, A16)\n");
    {   // rotation: 3 files in all, the newest lines in the current one
        const std::string dir = "build\\t_server_log";
        RequestLog l;
        std::string e = l.open(dir + "\\a\\r.jsonl", 40, 3);
        CHECK(e.empty(), "log open: %s", e.c_str());
        for (int i = 0; i < 9; i++) l.write(strf("line-%d-0123456789", i));      // 18 bytes: two per file
        l.close();
        std::vector<char> b;
        CHECK(read_file(dir + "\\a\\r.jsonl", b) && std::string(b.begin(), b.end()) == "line-8-0123456789\n" && read_file(dir + "\\a\\r.jsonl.2", b) &&
                  std::string(b.begin(), b.end()).compare(0, 6, "line-4") == 0 && !file_exists(dir + "\\a\\r.jsonl.3"), "log rotation");
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::mutex m;
    std::vector<std::string> lines;
    std::atomic<int> stops{0};
    ApiOptions o = test_options();
    o.version_json = "{\"version\":\"9\",\"commit\":\"abc\"}";
    o.system_fingerprint = "fp";
    o.request_log = [&](std::string s) { std::lock_guard<std::mutex> g(m); lines.push_back(std::move(s)); };
    o.log_content = true;
    o.on_shutdown = [&] { stops++; };
    Fixture f(o);
    const int P = f.port;
    auto last_line = [&] { std::lock_guard<std::mutex> g(m); return lines.empty() ? std::string() : lines.back(); };
    Json j;
    Resp r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("budget", true, 9, ",\"seed\":7")));
    bool ok = parse_json(last_line(), j);
    CHECK(ok && j.at("id").as_string() == r.hdr("x-request-id") && j.at("kind").as_string() == "chat" && j.at("outcome").as_string() == "completed" &&
              j.at("status").as_i64() == 200 && j.at("finish_reason").as_string() == "stop" && j.at("completion_tokens").as_i64() == 3 && j.at("seed").as_i64() == 7 &&
              j.at("output_ids_hash").as_string() == "fedcba9876543210" && j.at("system_fingerprint").as_string() == "fp" && j.at("prompt_ms").is_null() &&
              j.at("messages").size() == 2 && j.at("content").as_string() == "done", "log line: %s", last_line().c_str());
    roundtrip(P, req(P, "POST", "/v1/chat/completions", "{"));
    CHECK(parse_json(last_line(), j) && j.at("outcome").as_string() == "errors" && j.at("status").as_i64() == 400 && j.at("code").as_string() == "invalid_json" &&
              j.at("seed").is_null(), "log line of a refused request: %s", last_line().c_str());
    hooks::metrics().push_back([] { return std::string("nc_gpu_power_watts 5\n"); });
    r = roundtrip(P, req(P, "GET", "/metrics"));
    CHECK(r.status == 200 && r.hdr("content-type").compare(0, 25, "text/plain; version=0.0.4") == 0, "metrics: %d %s", r.status, r.hdr("content-type").c_str());
    for (const char* w : {"nc_requests_total{outcome=\"completed\"} 1\n", "nc_requests_total{outcome=\"errors\"} 1\n", "\nnc_generated_tokens_total 3\n", "\nnc_reasoning_tokens_total 1\n",
                          "\nnc_cached_tokens_total 3\n", "\nnc_busy 0\n", "\nnc_queue_depth 0\n", "nc_info{version=\"9\",commit=\"abc\",system_fingerprint=\"fp\"} 1\n", "\nnc_gpu_power_watts 5\n"})
        CHECK(r.body.find(w) != std::string::npos, "metrics has %s: %s", w, r.body.c_str());
    // ---- memory mode
    r = roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"freed\"}"));
    CHECK(r.status == 501 && r.body.find("not_implemented") != std::string::npos, "no game mode: %d", r.status);
    std::string seen;
    hooks::vram_ctl() = [&](const std::string& mode, double gb) { std::lock_guard<std::mutex> g(m); seen += strf("%s:%g;", mode.c_str(), gb); return std::string(gb == 1 ? "too small" : ""); };
    hooks::health().push_back([] { return std::string("\"gpu\":{\"a\":[1,2]},\"vram\":{\"mode\":\"x,\\\"\",\"n\":{}}"); });
    r = roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"reduced\",\"vram_gb\":4}"));
    CHECK(r.status == 200 && r.body == "{\"vram\":{\"mode\":\"x,\\\"\",\"n\":{}}}" && last_line().find("\"kind\":\"vram\",\"outcome\":\"completed\"") != std::string::npos,
          "vram: %d %s", r.status, r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"reduced\",\"vram_gb\":1}"));
    CHECK(r.status == 409 && r.body.find("too small") != std::string::npos, "vram refused: %d %s", r.status, r.body.c_str());
    CHECK(roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"reduced\"}")).status == 400 && roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"off\"}")).status == 400 &&
              roundtrip(P, req(P, "GET", "/api/admin/vram")).status == 405 &&
              roundtrip(P, req(P, "POST", "/api/admin/vram", "{\"mode\":\"freed\"}", "Origin: http://evil.example\r\n")).status == 403, "vram: bad requests");
    hooks::request_vram()("normal", 0);
    CHECK(wait_until([&] { std::lock_guard<std::mutex> g(m); return seen == "reduced:4;reduced:1;normal:0;"; }, 2000), "request_vram: %s", seen.c_str());
    hooks::vram_ctl() = nullptr;
    hooks::health().clear();
    hooks::metrics().clear();
    // ---- shutdown
    r = roundtrip(P, req(P, "POST", "/api/admin/shutdown", "", "", "text/plain"));
    CHECK(r.status == 415 && stops == 0, "shutdown without a JSON body: %d", r.status);
    r = roundtrip(P, req(P, "POST", "/api/admin/shutdown", "{}"));
    CHECK(r.status == 202 && r.body == "{\"stopping\":true}" && wait_until([&] { return stops == 1; }, 1000), "shutdown: %d %s", r.status, r.body.c_str());
    // ---- a lost device: the running stream ends with an error event, new requests get 503
    std::thread t([&] { sleep_ms(200); hooks::device_lost() = true; });
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("gen:150", true, 40)), 10000);
    t.join();
    CHECK(r.status == 200 && r.body.find("\"device_lost\"") != std::string::npos && r.body.find("[DONE]") != std::string::npos, "stream on a lost device: %s", r.body.c_str());
    r = roundtrip(P, req(P, "POST", "/v1/chat/completions", chat_body("hi", false, 3)));
    CHECK(r.status == 503 && r.body.find("\"device_lost\"") != std::string::npos && roundtrip(P, req(P, "GET", "/health")).body.find("\"device_lost\"") != std::string::npos,
          "lost device: %d", r.status);
    hooks::device_lost() = false;
}

int main(int argc, char** argv) {
    // the server alone: without the routes, health members and features that the other parts of nc serve register
    std::vector<std::string> hooked;
    for (const hooks::Route& r : hooks::routes()) hooked.push_back(r.prefix);
    const bool demo = argc >= 4 && std::string(argv[1]) == "--demo";
    if (!demo) { hooks::routes().clear(); hooks::health().clear(); hooks::metrics().clear(); hooks::features().clear(); }
    setvbuf(stdout, nullptr, _IONBF, 0);
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
    if (demo) {
        // manual check in a browser: t_server.exe --demo PORT SECONDS
        // with a page, a data folder and the families that are open to other computers ("none" = the model only; the key from
        // NC_API_KEY): t_server.exe --demo PORT SECONDS web\chat.html DATA chats,tools   (tests/test_page_lock.py)
        Mock m;
        m.demo = true;
        ApiOptions o;
        o.http.port = atoi(argv[2]);
        o.log = [](const std::string& s) { printf("%s\n", s.c_str()); };
        if (argc >= 7) {
            o.page_html = source_text(argv[4]);
            caps::set_data_dir(argv[5]);
            o.workspace_dir = std::string(argv[5]) + "\\workspace";
            std::map<std::string, std::string> kv = {{"allow-remote", "1"}};
            for (std::string l = argv[6]; !l.empty();) {
                const size_t c = std::min(l.find(','), l.size());
                kv["remote-" + l.substr(0, c)] = "1";
                l.erase(0, c + 1);
            }
            const char* k = getenv("NC_API_KEY");
            o.api_key = k ? k : "";
            if (const std::string e = remote::configure(kv, "127.0.0.1", o.api_key, o.door); !e.empty()) { printf("%s\n", e.c_str()); return 1; }
            o.door.test_network = true;
            o.allow_hosts = {"desk.test"};
        }
        ApiServer srv(m, o);
        std::string e = srv.start();
        if (!e.empty()) { printf("cannot start: %s\n", e.c_str()); return 1; }
        std::thread stopper([&] { sleep_ms(atoi(argv[3]) * 1000); srv.stop(); });
        srv.run();
        stopper.join();
        return 0;
    }
    auto t0 = Clock::now();
    test_utf8();
    test_json_quote();
    test_json_validate();
    test_page_and_stats();
    test_guard(hooked);
    test_night_api();
    test_night_tools();
    test_internals();
    test_night_sampling();
    test_night_recipe();
    test_clients();
    test_aside_file();
    test_same_calls();
    test_restore_points();
    test_night_sessions();
    test_night_metrics();
    {
        Fixture f(test_options());
        printf("server on 127.0.0.1:%d\n", f.port);
        test_basic(f);
        test_keepalive(f);
        test_errors(f);
        test_big_prompt(f);
        test_queue_and_cancel(f);
        test_timeouts(f);
        test_fuzz(f);
        test_throughput(f);
        ApiStats st = f.srv->stats();
        printf("  stats: %llu chat requests, %llu completed, %llu cancelled, %llu rejected busy, %llu errors; http: %llu connections, %llu requests,"
               " %llu protocol errors, %llu timeouts\n",
               st.chat_requests, st.completed, st.cancelled, st.rejected_busy, st.errors, (unsigned long long)st.http.accepted,
               (unsigned long long)st.http.requests, (unsigned long long)st.http.protocol_errors, (unsigned long long)st.http.timeouts);
        std::lock_guard<std::mutex> g(f.lm);
        CHECK(!f.logs.empty() && f.logs[0].find("listening on http://127.0.0.1:") == 0, "log lines (%zu)", f.logs.size());
    }
    test_api_key();
    test_shutdown();
    test_adv_all();
    WSACleanup();
    CHECK(g_connect_failed == 0, "%d connections of the test could not be opened (last error %d; 10048/10055 = the machine ran out of dynamic ports)",
          g_connect_failed.load(), g_connect_error.load());
    if (g_connect_retries) printf("  note: %d connects had to wait for a free dynamic port\n", g_connect_retries.load());
    printf("%d checks, %d failed, %.1f s\n", g_checks, g_fail, ms_since(t0) / 1000);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}
