// http.h — a small HTTP/1.1 server on the Windows sockets API (no third-party code). Link with -lws2_32.
//
// Scope: what a local model server needs, nothing else. No file serving, no TLS, no compression, no HTTP/2.
//
// Threads: one accept/poll thread + a fixed pool of I/O threads (Options::io_threads). A connection holds an I/O
// thread only while it has input to process: the poll thread keeps every connection that has sent nothing yet (new,
// or kept alive between two requests; at most Options::max_idle of them) and hands it to the pool when its first
// byte arrives. So silent connections (browser pre-connects, port scanners, idle keep-alive clients) cost one socket
// each and never delay a client that talks. A connection with input waits in a bounded queue (Options::max_pending)
// for a free I/O thread; when that queue is full the poll thread answers 503 itself and closes. An I/O thread serves
// one connection, request after request while input is already there, and calls the Handler on that thread. A
// handler may block (e.g. while a generation runs elsewhere); it learns that the client went away through
// Exchange::client_gone() or a failed send, and that the server is stopping through Exchange::stopping().
// All sockets are non-blocking: a send that cannot make progress gives up after send_timeout_ms, or at once when the
// server stops (stop() never waits for a client that does not read).
//
// Protocol handling (RFC 9110/9112, strict where it matters for safety):
//   * request line "METHOD SP origin-form SP HTTP/1.x" ("*" accepted for OPTIONS); CRLF or bare LF line ends; empty
//     lines before a request are skipped; header names must be tokens, no whitespace before ':', no obs-fold, no
//     control characters in values -> 400. Header block larger than max_header_bytes or more than max_headers
//     fields -> 431. Request target longer than max_target -> 414. HTTP/1.1 without Host -> 400.
//   * bodies: Content-Length (digits only; repeated with equal values ok, differing -> 400) or
//     Transfer-Encoding: chunked (extensions ignored, trailers read and discarded). Both together -> 400 (request
//     smuggling), any other transfer coding -> 501. Body larger than max_body_bytes -> 413 (a too large
//     Content-Length is refused before any body byte is read). "Expect: 100-continue" is honoured.
//     A Gate, when there is one, sees the head first and may refuse the request before any body byte is read.
//   * timeouts: header_timeout_ms for a new connection to send its first byte (-> 408 and close);
//     idle_timeout_ms before the first byte of the next request on a kept-alive connection (silent close);
//     header_timeout_ms for the whole request head counted from its first byte (slow-loris -> 408 and close);
//     body_timeout_ms for the whole body (-> 408 and close); send_timeout_ms for a send that makes no progress (the
//     client is then considered gone). When max_idle silent connections are open, a new one evicts the one closest
//     to its timeout.
//   * keep-alive: HTTP/1.1 unless "Connection: close" (in any Connection field); HTTP/1.0 only with
//     "Connection: keep-alive". The server closes after any protocol error, after max_requests_per_conn requests and
//     when stopping.
//   * HEAD: the handler sees method "HEAD" and answers as for GET; Exchange sends the headers (with the
//     Content-Length of the body it was given) and no body. Error responses of the HTTP layer itself carry no body
//     either when the request line said HEAD.
//   * every response carries Content-Length, or Transfer-Encoding: chunked for streams (begin_stream / send_chunk /
//     end_stream; server-sent events are built on this by the caller). An HTTP/1.0 client cannot read the chunked
//     coding: its stream is sent raw and ended by closing the connection. A handler that returns without responding
//     produces a 500; an exception escaping the handler produces a 500 (if nothing was sent yet) and a close.
//   * disconnect detection (Exchange::client_gone): the connection is read ahead while the handler waits, so a
//     close or reset is seen even when the client had pipelined more input (up to 256 KiB of it; beyond that only a
//     failed send reveals the disconnect). A client that half-closes (FIN) after its request counts as gone, as in
//     most servers: with no response bytes flowing, a FIN is the only sign a non-streaming client gives.
//   * a connection closed after an error response is shut down gracefully (send side first, then the remaining input
//     is read and dropped while it goes on arriving, at most 10 s and 256 MB) so that the client can read the response.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace nc::http {

struct Header {
    std::string name;     // lower-case in a Request; as given in a response
    std::string value;
};

struct Request {
    std::string method;   // case-sensitive token as sent ("GET", "POST", ...)
    std::string target;   // as sent: path [? query]
    std::string path;     // target before '?' (not percent-decoded)
    std::string query;    // after '?', without it
    int minor = 1;        // HTTP/1.<minor>
    std::vector<Header> headers;     // names lower-cased, values trimmed, in arrival order
    std::string body;                // de-chunked
    std::string peer;                // "ip:port" of the client
    // value of the first header with that (lower-case) name, nullptr if absent
    const std::string* header(std::string_view lname) const;
};

struct Options {
    std::string bind = "127.0.0.1";  // numeric IPv4 or IPv6 address; anything but loopback must be chosen explicitly
    int port = 8080;                 // 0 = ephemeral (read it back with Server::port())
    int io_threads = 8;              // connections being served (reading a request or running the handler)
    int max_pending = 64;            // connections with input waiting for an I/O thread (more -> 503 from the poll thread)
    int max_idle = 256;              // connections that have sent nothing yet / idle keep-alive (no thread held); 1..1000
    int backlog = 64;                // listen() backlog
    size_t max_header_bytes = 16384; // request line + header fields (+ chunked trailers)
    int max_headers = 100;
    size_t max_target = 8192;
    size_t max_body_bytes = (size_t)16 << 20;
    int idle_timeout_ms = 5000;
    int header_timeout_ms = 10000;
    int body_timeout_ms = 60000;     // a body: the longest pause between two pieces, and the time that every body may take
    int body_min_rate = 16384;       // bytes per second: a body that goes on arriving may take body_timeout_ms and one second more for each
    int send_timeout_ms = 30000;
    int max_requests_per_conn = 1000;
    std::string server_name = "nc";  // "Server:" header ("" = none)
    std::vector<Header> headers;     // added to every response that does not set a header of the same name itself
};

struct Stats {
    uint64_t accepted = 0, rejected_busy = 0;     // connections; rejected_busy = 503 from the poll thread
    uint64_t requests = 0;                        // complete requests handed to the handler
    uint64_t protocol_errors = 0;                 // 4xx/5xx produced by the HTTP layer itself
    uint64_t timeouts = 0;                        // 408 + idle closes
    int open_connections = 0;                     // sockets currently owned by the server (accepted, not yet closed)
};

class Conn;

// The response side of one request. Used only by the handler, on its I/O thread.
class Exchange {
  public:
    // Complete response with a body. Returns false if the client is gone (the response could not be sent).
    // Content-Length, Connection and Server are added; extra headers are sent as given. Only one response per request.
    bool respond(int status, std::string_view content_type, std::string_view body, const std::vector<Header>& extra = {});
    // Streaming response with Transfer-Encoding: chunked (status line + headers are sent now).
    bool begin_stream(int status, std::string_view content_type, const std::vector<Header>& extra = {});
    bool send_chunk(std::string_view data);       // one chunk (empty data is ignored); false if the client is gone
    bool end_stream();                            // the terminating zero-size chunk
    // Non-blocking probe: true if the client closed, half-closed or reset the connection (or a send already failed).
    // Input the client sent after the request (pipelining) is buffered for the next request, up to 256 KiB; beyond
    // that the probe can no longer see a close and relies on send failures.
    bool client_gone();
    // Waits up to ms milliseconds for the connection to become readable (close, reset or new input); returns
    // client_gone(). Used to wait for something while watching the client.
    bool wait_gone(int ms);
    bool stopping() const;                        // the server is shutting down: finish quickly
    bool responded() const { return state_ != 0; }
    bool streaming() const { return state_ == 1; }
    void close_after() { close_ = true; }         // send "Connection: close" and close after this response
    bool is_head() const { return head_; }

  private:
    friend class Conn;
    Exchange(Conn* c, bool head, bool keep, bool http10) : c_(c), head_(head), keep_(keep), http10_(http10) {}
    bool send_head(int status, std::string_view content_type, const std::vector<Header>& extra, const char* framing);
    Conn* c_;
    bool head_, keep_, http10_;
    bool close_ = false;
    bool raw_stream_ = false;   // HTTP/1.0 client: stream without the chunked coding, ended by the close
    int state_ = 0;        // 0 nothing sent, 1 streaming, 2 complete
};

// The handler may modify the request (e.g. release a large body once it is parsed).
using Handler = std::function<void(Request&, Exchange&)>;
// Called before the body of a request that has one is read (rq.body is empty): it answers and returns false to refuse the
// request. Nothing of the body is then kept, and the connection is closed. Requests without a body go to the Handler only.
using Gate = std::function<bool(const Request&, Exchange&)>;

const char* reason_phrase(int status);

class Server {
  public:
    Server(const Options& opt, Handler h, Gate g = {});
    ~Server();                         // stop()
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    // Binds, listens and starts the threads. Returns "" on success, otherwise a description of the failure.
    std::string start();
    // Idempotent, thread-safe (concurrent calls all return once the server has stopped). Stops accepting, makes every
    // I/O thread finish (handlers see stopping(); blocked reads, waits and sends end within ~100 ms), closes all
    // connections and joins all threads. Must not be called from a handler.
    void stop();
    bool running() const { return running_.load(); }
    bool is_stopping() const { return stopping_.load(); }
    int port() const { return port_; }
    Stats stats() const;
    const Options& options() const { return opt_; }

    struct Impl;
  private:
    friend class Conn;
    Options opt_;
    Handler handler_;
    Gate gate_;
    std::atomic<bool> running_{false}, stopping_{false};
    int port_ = 0;
    std::unique_ptr<Impl> m_;
};

// ---- small helpers shared with the API layer
std::string to_lower(std::string_view s);
bool iequals(std::string_view a, std::string_view b);
// true if `addr` is a numeric loopback address (127.x.x.x, ::1)
bool is_loopback_address(const std::string& addr);

} // namespace nc::http
