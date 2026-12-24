// http.cpp — see http.h for the behaviour contract.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define FD_SETSIZE 1024      // the poll thread select()s on the listener, the wake socket and up to 1000 idle sockets
#include <winsock2.h>
#include <ws2tcpip.h>

#include "http.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

namespace nc::http {

using Clock = std::chrono::steady_clock;

// ------------------------------------------------------------------------------------------------ helpers
std::string to_lower(std::string_view s) {
    std::string r(s);
    for (char& c : r)
        if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return r;
}
bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = (char)(x + 32);
        if (y >= 'A' && y <= 'Z') y = (char)(y + 32);
        if (x != y) return false;
    }
    return true;
}
bool is_loopback_address(const std::string& addr) {
    WSADATA w;
    bool init = WSAStartup(MAKEWORD(2, 2), &w) == 0;
    bool r = false;
    in_addr a4;
    in6_addr a6;
    if (inet_pton(AF_INET, addr.c_str(), &a4) == 1) r = (ntohl(a4.s_addr) >> 24) == 127;
    else if (inet_pton(AF_INET6, addr.c_str(), &a6) == 1) r = IN6_IS_ADDR_LOOPBACK(&a6);
    if (init) WSACleanup();
    return r;
}

const std::string* Request::header(std::string_view lname) const {
    for (const Header& h : headers)
        if (h.name == lname) return &h.value;
    return nullptr;
}

const char* reason_phrase(int s) {
    switch (s) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 414: return "URI Too Long";
    case 415: return "Unsupported Media Type";
    case 421: return "Misdirected Request";
    case 422: return "Unprocessable Content";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    }
    return "Unknown";
}

static bool is_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    return strchr("!#$%&'*+-.^_`|~", c) != nullptr && c != 0;
}

// {"error":{message, type, param, code}}, the layout of every other error (docs/API.md)
static std::string error_json(int status, const std::string& msg) {
    std::string r = "{\"error\":{\"message\":\"";
    for (char c : msg) {
        if (c == '"' || c == '\\') { r += '\\'; r += c; }
        else if ((unsigned char)c < 0x20) r += ' ';
        else r += c;
    }
    const char* code = "bad_request";
    switch (status) {
    case 403: code = "refused"; break;
    case 408: code = "request_timeout"; break;
    case 413: code = "too_large"; break;
    case 414: code = "uri_too_long"; break;
    case 431: code = "headers_too_large"; break;
    case 500: code = "internal_error"; break;
    case 501: code = "not_implemented"; break;
    case 503: code = "server_busy"; break;
    case 505: code = "http_version_not_supported"; break;
    }
    const char* type = status == 403 ? "permission_error" : status == 503 ? "overloaded_error" : status >= 500 ? "server_error" : "invalid_request_error";
    r += std::string("\",\"type\":\"") + type + "\",\"param\":null,\"code\":\"" + code + "\"}}";
    return r;
}

// > 0: readable (input, FIN or error pending), 0: timeout, < 0: select failed
static int wait_readable(SOCKET s, long ms) {
    fd_set rd;
    FD_ZERO(&rd);
    FD_SET(s, &rd);
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    return select(0, &rd, nullptr, nullptr, &tv);
}
static void wait_writable(SOCKET s, long ms) {
    fd_set wr;
    FD_ZERO(&wr);
    FD_SET(s, &wr);
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    select(0, nullptr, &wr, nullptr, &tv);
}

// ------------------------------------------------------------------------------------------------ server state
struct Server::Impl {
    struct Ready {                      // a connection with input, waiting for an I/O thread
        SOCKET s;
        std::string peer;
        int served;                     // requests already answered on it
    };
    struct Parked {                     // a connection without input, watched by the poll thread
        SOCKET s;
        std::string peer;
        int served;
        Clock::time_point deadline;
    };
    Server* self = nullptr;
    SOCKET listener = INVALID_SOCKET;
    SOCKET wake = INVALID_SOCKET;       // UDP socket connected to itself: a datagram interrupts the poll thread's select
    std::thread poller;
    std::vector<std::thread> workers;
    std::mutex mu;                      // pending, to_park
    std::condition_variable cv;
    std::deque<Ready> pending;
    std::vector<Parked> to_park;        // handed back by the I/O threads, adopted by the poll thread
    std::mutex life_mu;                 // start / stop
    std::atomic<uint64_t> accepted{0}, rejected_busy{0}, requests{0}, protocol_errors{0}, timeouts{0};
    std::atomic<int> open{0};
    bool wsa = false;

    void poll_loop();
    void worker_loop();
    void park(SOCKET s, std::string peer, int served);
    void quick_reply(SOCKET s, int status, const std::string& msg);
    void close_socket(SOCKET s, int drain_ms);
};

// ------------------------------------------------------------------------------------------------ connection
class Conn {
  public:
    Conn(Server::Impl* m, SOCKET s, std::string peer, int served) : m_(m), s_(s), peer_(std::move(peer)), served_(served) {}
    // Serves requests while input is there. Returns true when the connection is idle and may be kept (the caller
    // gives it back to the poll thread), false when it must be closed.
    bool serve();

    // ---- used by Exchange
    // The socket is non-blocking: a send that cannot make progress waits in 100 ms slices, and gives up (the client
    // is then gone) after send_timeout_ms without progress or as soon as the server stops.
    bool send_all(const char* p, size_t n) {
        if (gone_) return false;
        bool waiting = false;
        Clock::time_point stall;
        while (n > 0) {
            int k = (int)std::min<size_t>(n, 1 << 20);
            int r = ::send(s_, p, k, 0);
            if (r > 0) {
                p += r;
                n -= (size_t)r;
                waiting = false;
                continue;
            }
            if (r == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK) {
                auto now = Clock::now();
                if (!waiting) {
                    waiting = true;
                    stall = now + std::chrono::milliseconds(m_->self->options().send_timeout_ms);
                }
                if (stopping() || now >= stall) { gone_ = true; return false; }
                wait_writable(s_, 100);
                continue;
            }
            gone_ = true;
            return false;
        }
        return true;
    }
    // Input that arrives while the handler waits is read ahead (it belongs to the next request), so that the end
    // of the connection stays visible behind it.
    static constexpr size_t kReadAhead = (size_t)256 << 10;
    bool probe_gone(int wait_ms) {
        if (gone_) return true;
        if (blind_) {          // read-ahead full: only a failed send can reveal a disconnect now
            if (wait_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
            return gone_;
        }
        int r = wait_readable(s_, wait_ms);
        if (r < 0) { gone_ = true; return true; }
        if (r == 0) return false;
        size_t have = in_.size() - pos_;
        if (have >= kReadAhead) { blind_ = true; return false; }
        char buf[16384];
        int k = recv(s_, buf, (int)std::min(sizeof buf, kReadAhead - have), 0);
        if (k > 0) { in_.append(buf, (size_t)k); return false; }
        if (k < 0 && WSAGetLastError() == WSAEWOULDBLOCK) return false;
        gone_ = true;          // FIN (k == 0) or reset
        return true;
    }
    bool stopping() const { return m_->self->is_stopping(); }
    const std::string& server_name() const { return m_->self->options().server_name; }
    const std::vector<Header>& common_headers() const { return m_->self->options().headers; }

  private:
    enum Rd { RD_OK, RD_TIMEOUT, RD_CLOSED, RD_STOP };
    // Reads more input into in_, waiting at most until `deadline`.
    Rd fill(Clock::time_point deadline) {
        for (;;) {
            if (stopping()) return RD_STOP;
            auto now = Clock::now();
            if (now >= deadline) return RD_TIMEOUT;
            long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (ms > 100) ms = 100;
            if (ms < 1) ms = 1;
            int r = wait_readable(s_, ms);
            if (r < 0) { gone_ = true; return RD_CLOSED; }
            if (r == 0) continue;
            char buf[16384];
            int k = recv(s_, buf, sizeof buf, 0);
            if (k > 0) { in_.append(buf, (size_t)k); return RD_OK; }
            if (k < 0 && WSAGetLastError() == WSAEWOULDBLOCK) continue;
            gone_ = true;
            return RD_CLOSED;
        }
    }
    void compact() {
        if (pos_ > 0) { in_.erase(0, pos_); pos_ = 0; }
        // a large request body leaves a large buffer behind: do not keep it for the life of the connection
        if (in_.capacity() > ((size_t)1 << 20) && in_.size() < ((size_t)1 << 16)) in_.shrink_to_fit();
    }
    // a response produced by the HTTP layer itself (always followed by a close)
    void fail(int status, const std::string& msg) {
        m_->protocol_errors++;
        if (status == 408) m_->timeouts++;
        std::string body = error_json(status, msg);
        std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) + "\r\n";
        if (!server_name().empty()) h += "Server: " + server_name() + "\r\n";
        h += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n";
        if (!head_request_) h += body;       // a response to HEAD never has content
        send_all(h.data(), h.size());
        close_ = true;
    }
    // reads one request; returns false if the connection must be closed (an error response was already sent if due)
    bool read_request(Request& rq);
    bool read_body(Request& rq, bool chunked, size_t length);

  public:
    Server::Impl* m_;
    SOCKET s_;
    std::string peer_;
    int served_;
    std::string in_;
    size_t pos_ = 0;
    bool gone_ = false, blind_ = false, close_ = false, head_request_ = false;
    friend class Exchange;
};

bool Conn::read_request(Request& rq) {
    const Options& o = m_->self->options();
    compact();
    head_request_ = false;
    // ---- request head (its first byte is buffered or readable: the poll thread waited for it)
    auto head_deadline = Clock::now() + std::chrono::milliseconds(o.header_timeout_ms);
    size_t start = pos_, line_start = pos_;
    std::vector<std::pair<size_t, size_t>> lines;      // [begin, end) without the line terminator
    for (;;) {
        size_t nl = in_.find('\n', line_start);
        if (nl == std::string::npos) {
            if (in_.size() - start > o.max_header_bytes) { fail(431, "request head too large"); return false; }
            Rd r = fill(head_deadline);
            if (r == RD_TIMEOUT) { fail(408, "request head not received in time"); return false; }
            if (r != RD_OK) return false;
            continue;
        }
        size_t e = nl;
        if (e > line_start && in_[e - 1] == '\r') e--;
        size_t b = line_start;
        line_start = nl + 1;
        if (line_start - start > o.max_header_bytes) { fail(431, "request head too large"); return false; }
        if (e == b) {
            if (lines.empty()) continue;     // empty line(s) before the request line
            break;
        }
        lines.push_back({b, e});
        if ((int)lines.size() > o.max_headers + 1) { fail(431, "too many header fields"); return false; }
    }
    pos_ = line_start;
    // ---- request line
    std::string_view rl(in_.data() + lines[0].first, lines[0].second - lines[0].first);
    size_t sp1 = rl.find(' ');
    size_t sp2 = sp1 == std::string_view::npos ? sp1 : rl.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || rl.find(' ', sp2 + 1) != std::string_view::npos) {
        fail(400, "malformed request line");
        return false;
    }
    std::string_view method = rl.substr(0, sp1), target = rl.substr(sp1 + 1, sp2 - sp1 - 1), ver = rl.substr(sp2 + 1);
    if (method.empty()) { fail(400, "malformed request line"); return false; }
    for (char c : method)
        if (!is_tchar((unsigned char)c)) { fail(400, "invalid method"); return false; }
    head_request_ = method == "HEAD";
    if (ver.size() != 8 || ver.substr(0, 5) != "HTTP/" || ver[6] != '.' || ver[5] < '0' || ver[5] > '9' || ver[7] < '0' || ver[7] > '9') {
        fail(400, "malformed HTTP version");
        return false;
    }
    if (ver[5] != '1') { fail(505, "only HTTP/1.x is supported"); return false; }
    rq.minor = ver[7] - '0';
    if (target.empty()) { fail(400, "empty request target"); return false; }
    if (target.size() > o.max_target) { fail(414, "request target too long"); return false; }
    for (char c : target)
        if ((unsigned char)c <= 0x20 || (unsigned char)c >= 0x7F) { fail(400, "invalid character in request target"); return false; }
    if (target[0] != '/' && !(target == "*" && method == "OPTIONS")) { fail(400, "only origin-form request targets are accepted"); return false; }
    rq.method = std::string(method);
    rq.target = std::string(target);
    size_t q = target.find('?');
    rq.path = std::string(target.substr(0, q));
    rq.query = q == std::string_view::npos ? "" : std::string(target.substr(q + 1));
    rq.peer = peer_;
    // ---- header fields
    for (size_t i = 1; i < lines.size(); i++) {
        std::string_view ln(in_.data() + lines[i].first, lines[i].second - lines[i].first);
        if (ln[0] == ' ' || ln[0] == '\t') { fail(400, "obsolete line folding is not accepted"); return false; }
        size_t colon = ln.find(':');
        if (colon == std::string_view::npos || colon == 0) { fail(400, "malformed header field"); return false; }
        std::string_view name = ln.substr(0, colon), value = ln.substr(colon + 1);
        for (char c : name)
            if (!is_tchar((unsigned char)c)) { fail(400, "invalid header field name"); return false; }
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.remove_suffix(1);
        for (char c : value) {
            unsigned char u = (unsigned char)c;
            if ((u < 0x20 && u != '\t') || u == 0x7F) { fail(400, "control character in header field value"); return false; }
        }
        rq.headers.push_back({to_lower(name), std::string(value)});
    }
    // ---- framing
    int n_host = 0;
    bool has_cl = false, chunked = false, has_te = false;
    uint64_t length = 0;
    for (const Header& h : rq.headers) {
        if (h.name == "host") n_host++;
        else if (h.name == "content-length") {
            const std::string& v = h.value;
            if (v.empty() || v.size() > 18) { fail(400, "invalid Content-Length"); return false; }
            uint64_t x = 0;
            for (char c : v) {
                if (c < '0' || c > '9') { fail(400, "invalid Content-Length"); return false; }
                x = x * 10 + (uint64_t)(c - '0');
            }
            if (has_cl && x != length) { fail(400, "conflicting Content-Length fields"); return false; }
            has_cl = true;
            length = x;
        } else if (h.name == "transfer-encoding") {
            if (has_te || !iequals(h.value, "chunked")) { fail(501, "only the chunked transfer coding is supported"); return false; }
            has_te = chunked = true;
        }
    }
    if (rq.minor >= 1 && n_host == 0) { fail(400, "missing Host header"); return false; }
    if (n_host > 1) { fail(400, "more than one Host header"); return false; }
    if (has_te && has_cl) { fail(400, "both Content-Length and Transfer-Encoding"); return false; }
    if (has_te && rq.minor == 0) { fail(400, "Transfer-Encoding in an HTTP/1.0 request"); return false; }
    if (has_cl && length > o.max_body_bytes) {
        fail(413, "request body too large (limit " + std::to_string(o.max_body_bytes) + " bytes)");
        return false;
    }
    // ---- body
    if (chunked || length > 0) {
        if (m_->self->gate_) {
            Exchange gx(this, rq.method == "HEAD", false, rq.minor == 0);
            if (!m_->self->gate_(rq, gx)) {
                if (!gx.responded()) gx.respond(403, "application/json", error_json(403, "refused"));
                close_ = true;               // the caller drains the rest for a moment, so that the client can read the answer
                return false;
            }
        }
        const std::string* ex = rq.header("expect");
        if (ex && iequals(*ex, "100-continue") && rq.minor >= 1 && pos_ >= in_.size() && (chunked || length > 0)) {
            static const char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
            if (!send_all(k100, sizeof k100 - 1)) return false;
        }
        if (!read_body(rq, chunked, (size_t)length)) return false;
    }
    return true;
}

bool Conn::read_body(Request& rq, bool chunked, size_t length) {
    const Options& o = m_->self->options();
    // A slow link may take minutes for a photo or a part of a backup: the time grows with what has arrived. A client that stops
    // sending, or that keeps the thread with a few bytes at a time, is cut as before.
    const auto wait = std::chrono::milliseconds(o.body_timeout_ms);
    const Clock::time_point t0 = Clock::now();
    Clock::time_point last = t0;
    uint64_t got = 0;
    auto more = [&] {
        const size_t had = in_.size();
        const auto earned = std::chrono::milliseconds(o.body_min_rate > 0 ? (long long)(got * 1000 / (uint64_t)o.body_min_rate) : 0);
        const Rd r = fill(std::min(last + wait, t0 + wait + earned));
        if (in_.size() > had) { got += in_.size() - had; last = Clock::now(); }
        return r;
    };
    auto need = [&](size_t n) -> bool {           // at least n bytes available after pos_
        while (in_.size() - pos_ < n) {
            Rd r = more();
            if (r == RD_TIMEOUT) { fail(408, "request body not received in time"); return false; }
            if (r != RD_OK) return false;
        }
        return true;
    };
    auto line = [&](std::string& out) -> bool {   // one line (CRLF or LF), bounded
        for (;;) {
            size_t nl = in_.find('\n', pos_);
            if (nl != std::string::npos) {
                size_t e = nl;
                if (e > pos_ && in_[e - 1] == '\r') e--;
                if (e - pos_ > 4096) { fail(400, "chunk line too long"); return false; }
                out.assign(in_, pos_, e - pos_);
                pos_ = nl + 1;
                return true;
            }
            if (in_.size() - pos_ > 4096) { fail(400, "chunk line too long"); return false; }
            Rd r = more();
            if (r == RD_TIMEOUT) { fail(408, "request body not received in time"); return false; }
            if (r != RD_OK) return false;
        }
    };
    if (!chunked) {
        if (!need(length)) return false;
        rq.body.assign(in_, pos_, length);
        pos_ += length;
        return true;
    }
    std::string ln;
    for (;;) {
        if (!line(ln)) return false;
        size_t i = 0;
        uint64_t sz = 0;
        int nd = 0;
        for (; i < ln.size(); i++) {
            char c = ln[i];
            int v = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10 : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
            if (v < 0) break;
            if (++nd > 15) { fail(400, "chunk size too large"); return false; }
            sz = sz * 16 + (uint64_t)v;
        }
        if (nd == 0) { fail(400, "malformed chunk size"); return false; }
        while (i < ln.size() && (ln[i] == ' ' || ln[i] == '\t')) i++;
        if (i < ln.size() && ln[i] != ';') { fail(400, "malformed chunk size"); return false; }
        if (sz == 0) break;
        if (rq.body.size() + sz > o.max_body_bytes) {
            fail(413, "request body too large (limit " + std::to_string(o.max_body_bytes) + " bytes)");
            return false;
        }
        if (!need((size_t)sz + 1)) return false;
        rq.body.append(in_, pos_, (size_t)sz);
        pos_ += (size_t)sz;
        // chunk terminator
        if (!need(1)) return false;
        if (in_[pos_] == '\r') {
            if (!need(2)) return false;
            if (in_[pos_ + 1] != '\n') { fail(400, "malformed chunk terminator"); return false; }
            pos_ += 2;
        } else if (in_[pos_] == '\n') {
            pos_ += 1;
        } else {
            fail(400, "malformed chunk terminator");
            return false;
        }
        compact();
    }
    // trailer section: lines until an empty one (bounded by the header limit)
    size_t trailer = 0;
    for (;;) {
        if (!line(ln)) return false;
        if (ln.empty()) break;
        trailer += ln.size() + 2;
        if (trailer > o.max_header_bytes) { fail(431, "trailer section too large"); return false; }
    }
    return true;
}

bool Conn::serve() {
    const Options& o = m_->self->options();
    for (;;) {
        compact();
        if (pos_ >= in_.size()) {
            // nothing buffered: go on only if the next request has started to arrive
            int r = wait_readable(s_, 0);
            if (r < 0) { gone_ = true; return false; }
            if (r == 0) return !stopping();      // idle: back to the poll thread
        }
        Request rq;
        if (!read_request(rq)) return false;
        m_->requests++;
        served_++;
        bool opt_close = false, opt_keep = false;      // options of every Connection field
        for (const Header& h : rq.headers) {
            if (h.name != "connection") continue;
            const std::string& c = h.value;
            size_t a = 0;
            while (a <= c.size()) {
                size_t b = c.find(',', a);
                if (b == std::string::npos) b = c.size();
                std::string_view t(c.data() + a, b - a);
                while (!t.empty() && (t.front() == ' ' || t.front() == '\t')) t.remove_prefix(1);
                while (!t.empty() && (t.back() == ' ' || t.back() == '\t')) t.remove_suffix(1);
                if (iequals(t, "close")) opt_close = true;
                else if (iequals(t, "keep-alive")) opt_keep = true;
                a = b + 1;
            }
        }
        bool keep = !opt_close && (rq.minor >= 1 || opt_keep);
        if (served_ >= o.max_requests_per_conn) keep = false;
        compact();                               // the body now lives in rq: release the raw copy
        blind_ = false;
        Exchange ex(this, rq.method == "HEAD", keep, rq.minor == 0);
        try {
            m_->self->handler_(rq, ex);
        } catch (...) {
            ex.close_after();                    // before the response: its header must say "Connection: close"
            if (!ex.responded()) ex.respond(500, "application/json", error_json(500, "internal error in the request handler"));
        }
        if (!ex.responded()) ex.respond(500, "application/json", error_json(500, "the handler produced no response"));
        if (ex.streaming()) ex.close_after();     // unterminated stream: closing tells the client it was truncated
        if (!keep || ex.close_ || gone_ || close_ || stopping()) return false;
    }
}

// ------------------------------------------------------------------------------------------------ exchange
bool Exchange::send_head(int status, std::string_view ct, const std::vector<Header>& extra, const char* framing) {
    bool keep = keep_ && !close_ && !c_->stopping();
    if (!keep) close_ = true;
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) + "\r\n";
    if (!c_->server_name().empty()) h += "Server: " + c_->server_name() + "\r\n";
    if (!ct.empty()) { h += "Content-Type: "; h += ct; h += "\r\n"; }
    h += framing;
    h += keep ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    auto add = [&](const Header& x) {
        bool ok = !x.name.empty();
        for (char c : x.name) ok = ok && is_tchar((unsigned char)c);
        for (char c : x.value) ok = ok && c != '\r' && c != '\n';
        if (ok) h += x.name + ": " + x.value + "\r\n";       // never let a caller inject header lines
    };
    for (const Header& x : extra) add(x);
    for (const Header& x : c_->common_headers())
        if (std::none_of(extra.begin(), extra.end(), [&](const Header& e) { return iequals(e.name, x.name); })) add(x);
    h += "\r\n";
    return c_->send_all(h.data(), h.size());
}

bool Exchange::respond(int status, std::string_view ct, std::string_view body, const std::vector<Header>& extra) {
    if (state_ != 0) return false;
    state_ = 2;
    bool no_body = status == 204 || status == 304 || (status >= 100 && status < 200);
    std::string framing = no_body ? std::string() : "Content-Length: " + std::to_string(body.size()) + "\r\n";
    if (!send_head(status, no_body ? std::string_view() : ct, extra, framing.c_str())) return false;
    if (head_ || no_body || body.empty()) return true;
    return c_->send_all(body.data(), body.size());
}

bool Exchange::begin_stream(int status, std::string_view ct, const std::vector<Header>& extra) {
    if (state_ != 0) return false;
    // HTTP/1.0 has no chunked coding: the stream is the rest of the connection
    if (http10_) { raw_stream_ = true; close_ = true; }
    const char* framing = raw_stream_ ? "" : "Transfer-Encoding: chunked\r\n";
    if (head_) {
        state_ = 2;
        return send_head(status, ct, extra, framing);
    }
    state_ = 1;
    return send_head(status, ct, extra, framing);
}

bool Exchange::send_chunk(std::string_view d) {
    if (state_ != 1) return false;
    if (d.empty()) return !c_->gone_;
    if (raw_stream_) return c_->send_all(d.data(), d.size());
    char hx[24];
    int n = snprintf(hx, sizeof hx, "%zx\r\n", d.size());
    std::string buf;
    buf.reserve(d.size() + 32);
    buf.append(hx, (size_t)n);
    buf.append(d);
    buf.append("\r\n");
    return c_->send_all(buf.data(), buf.size());
}

bool Exchange::end_stream() {
    if (state_ != 1) return false;
    state_ = 2;
    if (raw_stream_) return !c_->gone_;
    return c_->send_all("0\r\n\r\n", 5);
}

bool Exchange::client_gone() { return c_->probe_gone(0); }
bool Exchange::wait_gone(int ms) { return c_->probe_gone(ms < 0 ? 0 : ms); }
bool Exchange::stopping() const { return c_->stopping(); }

// ------------------------------------------------------------------------------------------------ server
Server::Server(const Options& opt, Handler h, Gate g) : opt_(opt), handler_(std::move(h)), gate_(std::move(g)), m_(new Impl) { m_->self = this; }

Server::~Server() { stop(); }

Stats Server::stats() const {
    Stats s;
    s.accepted = m_->accepted;
    s.rejected_busy = m_->rejected_busy;
    s.requests = m_->requests;
    s.protocol_errors = m_->protocol_errors;
    s.timeouts = m_->timeouts;
    s.open_connections = m_->open;
    return s;
}

// A UDP socket bound to an ephemeral loopback port and connected to itself: sending one byte to it makes the poll
// thread's select() return. INVALID_SOCKET if it cannot be made (the poll thread then polls every 10 ms).
static SOCKET make_wake_socket() {
    SOCKET w = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (w == INVALID_SOCKET) return w;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int al = sizeof a;
    u_long nb = 1;
    if (bind(w, (sockaddr*)&a, sizeof a) != 0 || getsockname(w, (sockaddr*)&a, &al) != 0 || connect(w, (sockaddr*)&a, sizeof a) != 0 ||
        ioctlsocket(w, FIONBIO, &nb) != 0) {
        closesocket(w);
        return INVALID_SOCKET;
    }
    return w;
}

std::string Server::start() {
    std::lock_guard<std::mutex> lg(m_->life_mu);
    if (running_) return "server already running";
    if (opt_.io_threads < 1 || opt_.max_pending < 1) return "io_threads and max_pending must be >= 1";
    WSADATA w;
    if (int e = WSAStartup(MAKEWORD(2, 2), &w)) return "WSAStartup failed (" + std::to_string(e) + ")";
    m_->wsa = true;
    addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_NUMERICHOST | AI_PASSIVE | AI_NUMERICSERV;
    std::string port = std::to_string(opt_.port);
    if (opt_.port < 0 || opt_.port > 65535 || getaddrinfo(opt_.bind.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        WSACleanup();
        m_->wsa = false;
        return "invalid bind address or port: " + opt_.bind + ":" + port + " (a numeric IPv4/IPv6 address is required)";
    }
    SOCKET l = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    std::string err;
    if (l == INVALID_SOCKET) err = "socket() failed (" + std::to_string(WSAGetLastError()) + ")";
    if (err.empty()) {
        BOOL ex = TRUE;      // nobody else may bind the same port while we hold it
        setsockopt(l, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&ex, sizeof ex);
        u_long nb = 1;
        if (bind(l, res->ai_addr, (int)res->ai_addrlen) != 0)
            err = "cannot bind " + opt_.bind + ":" + port + " (error " + std::to_string(WSAGetLastError()) + ")";
        else if (listen(l, opt_.backlog) != 0)
            err = "listen() failed (" + std::to_string(WSAGetLastError()) + ")";
        else if (ioctlsocket(l, FIONBIO, &nb) != 0)
            err = "ioctlsocket() failed (" + std::to_string(WSAGetLastError()) + ")";
    }
    freeaddrinfo(res);
    if (!err.empty()) {
        if (l != INVALID_SOCKET) closesocket(l);
        WSACleanup();
        m_->wsa = false;
        return err;
    }
    sockaddr_storage ss{};
    int sl = sizeof ss;
    getsockname(l, (sockaddr*)&ss, &sl);
    port_ = ntohs(ss.ss_family == AF_INET6 ? ((sockaddr_in6*)&ss)->sin6_port : ((sockaddr_in*)&ss)->sin_port);
    m_->listener = l;
    m_->wake = make_wake_socket();
    stopping_ = false;
    running_ = true;
    m_->poller = std::thread([this] { m_->poll_loop(); });
    for (int i = 0; i < opt_.io_threads; i++) m_->workers.emplace_back([this] { m_->worker_loop(); });
    return "";
}

void Server::stop() {
    std::lock_guard<std::mutex> lg(m_->life_mu);      // a concurrent stop() returns only when the server has stopped
    if (!running_.exchange(false)) return;
    stopping_ = true;
    if (m_->wake != INVALID_SOCKET) send(m_->wake, "w", 1, 0);
    if (m_->poller.joinable()) m_->poller.join();
    {
        std::lock_guard<std::mutex> g(m_->mu);
        m_->cv.notify_all();
    }
    for (auto& t : m_->workers)
        if (t.joinable()) t.join();
    m_->workers.clear();
    // connections that were between the poll thread and an I/O thread when the threads ended
    for (auto& p : m_->pending) m_->close_socket(p.s, 0);
    m_->pending.clear();
    for (auto& p : m_->to_park) m_->close_socket(p.s, 0);
    m_->to_park.clear();
    if (m_->listener != INVALID_SOCKET) closesocket(m_->listener);
    m_->listener = INVALID_SOCKET;
    if (m_->wake != INVALID_SOCKET) closesocket(m_->wake);
    m_->wake = INVALID_SOCKET;
    if (m_->wsa) WSACleanup();
    m_->wsa = false;
}

void Server::Impl::close_socket(SOCKET s, int drain_ms) {
    shutdown(s, SD_SEND);
    if (drain_ms > 0) {
        // read what the client still sends (e.g. an unread body) so that closing does not reset the connection
        // before it has read our response: most clients read it only when their whole body is out. For drain_ms of silence, and
        // after an error for at most 10 s and 256 MB
        const bool long_one = drain_ms >= 1000;
        const auto silence = std::chrono::milliseconds(drain_ms);
        const auto last = Clock::now() + (long_one ? std::chrono::milliseconds(10000) : silence);
        auto deadline = std::min(last, Clock::now() + silence);
        size_t drained = 0;
        char buf[65536];
        while (drained < (size_t)(long_one ? 256 : 1) << 20 && !self->is_stopping()) {
            auto now = Clock::now();
            if (now >= deadline) break;
            long ms = (long)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (ms > 100) ms = 100;
            if (ms < 1) ms = 1;
            int r = wait_readable(s, ms);
            if (r < 0) break;
            if (r == 0) continue;
            int k = recv(s, buf, sizeof buf, 0);
            if (k > 0) { drained += (size_t)k; if (long_one) deadline = std::min(last, Clock::now() + silence); continue; }
            if (k < 0 && WSAGetLastError() == WSAEWOULDBLOCK) continue;
            break;
        }
    }
    closesocket(s);
    open--;
}

// An answer from the poll thread itself, which must never block: what has already arrived is read (so that the
// close does not reset the connection before the client has read the answer), the response is sent (it always fits
// in the empty send buffer of such a connection) and the connection is closed.
void Server::Impl::quick_reply(SOCKET s, int status, const std::string& msg) {
    char buf[16384];
    for (size_t drained = 0; drained < ((size_t)1 << 18);) {
        int k = recv(s, buf, sizeof buf, 0);
        if (k <= 0) break;
        drained += (size_t)k;
    }
    std::string body = error_json(status, msg);
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason_phrase(status) + "\r\n";
    if (!self->options().server_name.empty()) h += "Server: " + self->options().server_name + "\r\n";
    h += "Content-Type: application/json\r\n";
    if (status == 503) h += "Retry-After: 1\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    send(s, h.data(), (int)h.size(), 0);
    close_socket(s, 0);
}

void Server::Impl::park(SOCKET s, std::string peer, int served) {
    auto deadline = Clock::now() + std::chrono::milliseconds(self->options().idle_timeout_ms);
    {
        std::lock_guard<std::mutex> g(mu);
        to_park.push_back({s, std::move(peer), served, deadline});
    }
    if (wake != INVALID_SOCKET) send(wake, "w", 1, 0);
}

// The poll thread: accepts, and watches every connection that has no input yet. Such a connection costs no I/O
// thread; it goes to the pool when it becomes readable and is closed when its deadline passes.
void Server::Impl::poll_loop() {
    const Options& o = self->options();
    const size_t cap = (size_t)std::min(std::max(o.max_idle, 1), 1000);
    std::vector<Parked> parked;
    auto drop = [&](size_t i) {
        if (i + 1 != parked.size()) parked[i] = std::move(parked.back());
        parked.pop_back();
    };
    while (!self->is_stopping()) {
        {
            std::lock_guard<std::mutex> g(mu);
            for (auto& p : to_park) parked.push_back(std::move(p));
            to_park.clear();
        }
        // more silent connections than allowed: close those closest to their timeout
        while (parked.size() > cap) {
            size_t v = 0;
            for (size_t i = 1; i < parked.size(); i++)
                if (parked[i].deadline < parked[v].deadline) v = i;
            timeouts++;
            close_socket(parked[v].s, 0);
            drop(v);
        }
        fd_set rd;               // filled directly: FD_SET searches the whole set for a duplicate on every call
        rd.fd_count = 0;
        rd.fd_array[rd.fd_count++] = listener;
        if (wake != INVALID_SOCKET) rd.fd_array[rd.fd_count++] = wake;
        auto now = Clock::now();
        long wait_ms = wake != INVALID_SOCKET ? 100 : 10;
        for (auto& p : parked) {         // parked.size() <= cap <= FD_SETSIZE - 2
            rd.fd_array[rd.fd_count++] = p.s;
            long left = (long)std::chrono::duration_cast<std::chrono::milliseconds>(p.deadline - now).count() + 1;
            if (left < wait_ms) wait_ms = left < 0 ? 0 : left;
        }
        timeval tv{0, wait_ms * 1000};
        int r = select(0, &rd, nullptr, nullptr, &tv);
        if (self->is_stopping()) break;
        if (r < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            r = 0;
        }
        if (r > 0 && wake != INVALID_SOCKET && FD_ISSET(wake, &rd)) {
            char b[64];
            while (recv(wake, b, sizeof b, 0) > 0) {}
        }
        now = Clock::now();
        for (size_t i = 0; i < parked.size();) {
            Parked& p = parked[i];
            if (r > 0 && FD_ISSET(p.s, &rd)) {
                char c;
                int k = recv(p.s, &c, 1, MSG_PEEK);
                if (k == 0 || (k < 0 && WSAGetLastError() != WSAEWOULDBLOCK)) {      // the client closed or reset
                    close_socket(p.s, 0);
                    drop(i);
                    continue;
                }
                if (k < 0) { i++; continue; }
                bool queued = false;
                {
                    std::lock_guard<std::mutex> g(mu);
                    if ((int)pending.size() < o.max_pending) {
                        pending.push_back({p.s, std::move(p.peer), p.served});
                        queued = true;
                    }
                }
                if (queued) cv.notify_one();
                else {
                    rejected_busy++;
                    quick_reply(p.s, 503, "server busy: too many connections");
                }
                drop(i);
                continue;
            }
            if (now >= p.deadline) {
                timeouts++;
                if (p.served == 0) {
                    protocol_errors++;
                    quick_reply(p.s, 408, "no request received in time");
                } else {
                    close_socket(p.s, 0);
                }
                drop(i);
                continue;
            }
            i++;
        }
        if (r > 0 && FD_ISSET(listener, &rd)) {
            for (int n = 0; n < 64; n++) {
                sockaddr_storage ss{};
                int sl = sizeof ss;
                SOCKET c = accept(listener, (sockaddr*)&ss, &sl);
                if (c == INVALID_SOCKET) {
                    // out of sockets or buffers: do not spin on a listener that stays readable
                    if (n == 0 && WSAGetLastError() != WSAEWOULDBLOCK) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    break;
                }
                u_long nb = 1;
                ioctlsocket(c, FIONBIO, &nb);
                BOOL nd = TRUE;
                setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*)&nd, sizeof nd);
                open++;
                accepted++;
                char host[INET6_ADDRSTRLEN] = "?";
                int port = 0;
                if (ss.ss_family == AF_INET) {
                    inet_ntop(AF_INET, &((sockaddr_in*)&ss)->sin_addr, host, sizeof host);
                    port = ntohs(((sockaddr_in*)&ss)->sin_port);
                } else if (ss.ss_family == AF_INET6) {
                    inet_ntop(AF_INET6, &((sockaddr_in6*)&ss)->sin6_addr, host, sizeof host);
                    port = ntohs(((sockaddr_in6*)&ss)->sin6_port);
                }
                parked.push_back({c, std::string(host) + ":" + std::to_string(port), 0, now + std::chrono::milliseconds(o.header_timeout_ms)});
            }
        }
    }
    for (auto& p : parked) close_socket(p.s, 0);
}

void Server::Impl::worker_loop() {
    for (;;) {
        Ready c;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return self->is_stopping() || !pending.empty(); });
            if (self->is_stopping()) return;
            c = std::move(pending.front());
            pending.pop_front();
        }
        int drain = 0, served = 0;
        bool idle = false;
        {
            Conn conn(this, c.s, c.peer, c.served);
            try { idle = conn.serve(); } catch (const std::exception&) { conn.close_ = true; }      // no memory for a body: this connection ends, not the server
            served = conn.served_;
            // after an error response the client may still be sending (e.g. an oversized body): drain longer
            if (!conn.gone_ && !self->is_stopping()) drain = conn.close_ ? 1000 : 200;
        }
        if (idle && !self->is_stopping()) park(c.s, std::move(c.peer), served);
        else close_socket(c.s, drain);
    }
}

} // namespace nc::http
