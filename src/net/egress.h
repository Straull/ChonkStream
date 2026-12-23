// egress.h - the single network exit of the engine (version 1.2 tools, web_fetch, sandboxed tools, MCP servers).
//
// Nothing else in the engine may open an outgoing connection. Two entry points share the same rules:
//   * Egress::fetch()  - one HTTP(S) request (web_fetch, web_search providers). Built on WinHTTP, which is pointed
//                        at a private in-process tunnel that accepts connections from this process only, so the
//                        address checks below run on the address that is actually connected.
//   * Proxy            - a CONNECT / forward HTTP proxy on 127.0.0.1 (random port) for sandboxed processes. Each
//                        client gets its own token (Proxy-Authorization Basic, any user name, the token as password).
//
// The rules (every hop, every connection):
//   * http and https only; https never redirects to http; redirects are followed by hand (at most Limits::max_redirects)
//     and every hop is checked again (syntax, host policy, approval when the host changes, addresses);
//   * strict URL syntax: no user info, no percent-encoded or non-ASCII host, no trailing dot, no decimal / octal /
//     hexadecimal / short IPv4 forms, no IPv6 zone id, no single-label or reserved names (localhost, .local, ...);
//   * the host name is resolved ONCE per connection, every address is checked, the connection goes to a checked
//     address only (no second resolution: DNS rebinding); refused: loopback, private, link-local, carrier-grade NAT,
//     multicast, unspecified, broadcast, documentation, benchmark and other reserved ranges, IPv4-mapped /
//     IPv4-compatible / 6to4 / Teredo / NAT64 forms of non-public addresses, unique-local and site-local IPv6, and
//     everything outside 2000::/3 in IPv6; if any address of a name is refused, the name is refused;
//   * host policy: an allow-list (exact names or "*.suffix"), and for other hosts either "refuse" or "ask": the
//     approval callback decides, and with no callback the answer is no;
//   * exfiltration signals (long base64 / hexadecimal runs, text shared with a private context the caller supplies)
//     always go to the approval callback, even for allowed hosts; with no callback the request is refused. They are
//     signals, not guarantees: encoded, paraphrased or slowly leaked data is not detected;
//   * WinHTTP: no cookies, no automatic authentication, no stored credentials, no client certificate, no proxy
//     auto-detection, no automatic redirects, certificate validation always on (TLS 1.2 or later);
//   * caps: wire bytes, decoded (decompressed) bytes, total time across all hops, request body size;
//   * a content-type allow-list for what is returned as text;
//   * a ledger: one JSON line per request, local, rotated, path without query string, never a body.
//
// What it cannot do: see docs/SECURITY-MODEL.md (inside TLS the proxy sees only host, port and byte counts).
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../common/jsonl.h"

namespace nc::net {

// ------------------------------------------------------------------------------------------------ addresses
struct IpAddr {
    bool v6 = false;
    uint8_t b[16] = {};   // IPv4 in b[0..3]
    bool operator==(const IpAddr& o) const;
};
bool parse_ipv4_literal(std::string_view s, IpAddr& out);   // canonical dotted quad only (no leading zeros, 4 parts)
bool parse_ipv6_literal(std::string_view s, IpAddr& out);   // RFC 4291 text form (embedded dotted quad allowed), no zone
std::string ip_to_string(const IpAddr& a);
// nullptr for a public unicast address, else the name of the refused class ("loopback", "private", ...)
const char* refused_address_class(const IpAddr& a);
// Addresses that look public and are not: with IPv6 every device of a home has one. The addresses of the network cards of this
// computer, and the networks they are on (a prefix shorter than /48, or /16 with IPv4, is not a local network). Read at every call.
struct LocalNet { IpAddr address; int prefix = 0; };
std::vector<LocalNet> local_networks();
const char* local_address_class(const IpAddr& a, const std::vector<LocalNet>& nets);      // nullptr = not one of them
const char* refused_address(const IpAddr& a);                                             // both checks

// ------------------------------------------------------------------------------------------------ names and URLs
bool valid_host_name(std::string_view host, std::string& why);            // lower-case DNS name, >= 2 labels, not reserved
bool host_matches(const std::vector<std::string>& patterns, std::string_view host);   // "example.org", "*.example.org"

struct Url {
    std::string scheme;     // "http" or "https"
    std::string host;       // lower case; an IPv6 literal without brackets
    int port = 0;
    std::string path = "/"; // percent-encoded as sent
    std::string query;      // without '?'
    bool host_is_ip = false;
    IpAddr ip;
    std::string authority() const;        // host[:port] (brackets for IPv6, port omitted when default)
    std::string target() const;           // path[?query]
    std::string str() const;              // full URL, fragment dropped
    std::string str_no_query() const;
};
bool parse_url(std::string_view text, Url& out, std::string& why);
bool resolve_location(const Url& base, std::string_view location, Url& out, std::string& why);
bool redirect_allowed(const Url& from, const Url& to, std::string& why);   // https -> http refused
std::string percent_decode(std::string_view s);
std::string random_hex(size_t bytes);      // from the system's secure generator; "" when it is not available

// ------------------------------------------------------------------------------------------------ resolution
using ResolveFn = std::function<bool(const std::string& host, std::vector<IpAddr>& out, std::string& why)>;
bool system_resolve(const std::string& host, std::vector<IpAddr>& out, std::string& why);   // getaddrinfo, once

// ------------------------------------------------------------------------------------------------ exfiltration signals
// Text the caller considers private (files the tools read, earlier conversation, ...). Kept as sampled hashes of
// 24-character windows of the normalised text (lower-case letters and digits only); at most 4 MB of text is used.
class PrivateContext {
  public:
    void add(std::string_view text);
    bool empty() const { return hashes_.empty(); }
    size_t shared_chars(std::string_view outgoing) const;   // rough count of characters also present in the context
  private:
    std::vector<uint64_t> hashes_;   // sorted
    size_t used_ = 0;
};
std::vector<std::string> exfil_signals(std::string_view outgoing, const PrivateContext* ctx);   // URL text / body
std::vector<std::string> host_signals(std::string_view host, const PrivateContext* ctx);        // CONNECT host name

// ------------------------------------------------------------------------------------------------ ledger
struct LedgerEntry {
    std::string ts;                    // filled by Ledger::append when empty (UTC ISO 8601)
    std::string client;                // "web_fetch", "mcp:files", "proxy:<label>"
    std::string project, conversation;
    std::string method;                // GET, POST, HEAD, CONNECT
    std::string scheme, host;
    int port = 0;
    std::string path;                  // without query; replaced by "[redacted]" when a signal fired
    uint64_t bytes_out = 0, bytes_in = 0;
    int status = 0;
    std::string decision;              // "allow" or "deny"
    std::string reason;                // "allow-list", "approved", "host not allowed", ...
    std::string outcome;               // "ok", "redirect", "error: ..."
    std::vector<std::string> warnings;
};
class Ledger {
  public:
    // path: the .jsonl file; rotated to <path>.1 ... <path>.<keep> when it would pass max_bytes
    explicit Ledger(std::string path, uint64_t max_bytes = 16ull << 20, int keep = 5);
    bool append(LedgerEntry e);
    static std::string to_json(const LedgerEntry& e);
    // What left this machine for one conversation ("" = all): {"conversation","requests","allowed","denied",
    // "bytes_out","bytes_in","first","last","hosts":[{"host","requests","denied","bytes_out","bytes_in","clients":[..]}]}
    std::string summary_json(std::string_view conversation) const;
    const std::string& path() const { return path_; }
    JsonlCount remove(const LineTest& drop, bool dry);         // lines of every file ("forget this", retention)
  private:
    std::string path_;
    uint64_t max_bytes_;
    int keep_;
    mutable std::mutex mu_;
};

// ------------------------------------------------------------------------------------------------ policy
struct EgressAsk {                      // what the approval callback is shown
    std::string client, project, conversation;
    std::string method;
    std::string url;                    // full URL with query (https CONNECT: "https://host:port")
    std::string host;
    int port = 0;
    bool tunnel = false;                // CONNECT: only host, port and byte counts will be visible
    bool host_allowed = false;          // in the allow-list (asked because of a signal)
    std::vector<std::string> warnings;  // exfiltration signals
};
using ApproveFn = std::function<bool(const EgressAsk&)>;   // true = allow this request; must not throw

struct Policy {
    std::vector<std::string> allowed_hosts;   // exact or "*.suffix"
    bool ask_other_hosts = true;              // false: hosts outside the list are refused without asking
    ApproveFn approve;                        // empty: every question is answered "no"
    std::vector<int> ports = {80, 443};
    ResolveFn resolve;                        // empty: system_resolve
    // Addresses the USER named in a configuration file (an MCP server URL in mcp.json, the web search provider in
    // tools.json, nc serve for "nc mcp"), accepted although their class is refused (a service on 127.0.0.1 or on the
    // LAN). Never filled from text the model wrote. Use with a one-host allow-list, ask_other_hosts = false and the
    // one port of that service: see configured_endpoint().
    std::vector<IpAddr> configured_addresses;
    // TEST ONLY. Addresses accepted although their class is refused (the negative tests use 127.0.0.1 servers).
    std::vector<IpAddr> test_allow_addresses;
};
struct Limits {
    int max_redirects = 5;
    uint64_t max_wire_bytes = 8ull << 20;       // bytes received on the connection, per hop
    uint64_t max_decoded_bytes = 16ull << 20;   // body after decompression
    uint64_t max_request_body = 1ull << 20;
    int timeout_ms = 20000;                     // whole fetch, all hops
};
struct FetchResult;
struct FetchRequest {
    std::string url;
    std::string method = "GET";                 // GET, HEAD or POST; DELETE only with configured_endpoint
    std::string body, content_type;             // POST only
    std::string client = "web_fetch", project, conversation;
    const PrivateContext* private_ctx = nullptr;
    // extra request headers (names are tokens, no line breaks; Host, Content-Length, Transfer-Encoding, Connection,
    // Cookie and Proxy-* are refused). An "Accept" here replaces the default one.
    std::vector<std::pair<std::string, std::string>> headers;
    std::vector<std::string> want_headers;      // response headers to copy into FetchResult::headers
    // sees each piece of the decoded body as it arrives (server-sent events); false stops reading (the fetch then
    // ends with ok = true and the body read so far)
    std::function<bool(std::string_view)> on_data;
    // called once with the final answer's status, Content-Type and wanted headers, before on_data sees the body
    std::function<void(const FetchResult&)> on_head;
    // the request goes to a service the user configured (see Policy::configured_addresses): every content type is
    // returned, DELETE is allowed, and the exfiltration signals are not checked (the user approved the call that
    // sends this body, or trusted the tool)
    bool configured_endpoint = false;
};
struct FetchResult {
    bool ok = false;
    std::string error;                          // when !ok: a clear reason
    int status = 0;
    std::string final_url, content_type, content_encoding;
    int64_t content_length = -1;
    std::string body;                           // decoded bytes (at most max_decoded_bytes)
    int redirects = 0;
    uint64_t bytes_out = 0, bytes_in = 0;       // wire bytes, all hops
    std::vector<std::string> warnings;          // signals the user approved
    std::vector<std::pair<std::string, std::string>> headers;   // the wanted response headers that were present
    bool body_truncated = false;                // on_data stopped the read, or the cap of a configured endpoint
};

// A policy for one service the user configured by URL (MCP server, search provider, nc serve): only that host and
// port, no question to anyone, its resolved addresses accepted even when private or loopback ("localhost" is read as
// 127.0.0.1, and fixed_url receives the URL to request). Returns false with why when the URL is invalid or cannot be
// resolved.
bool configured_endpoint(const std::string& url, Policy& out, std::string& why, std::string* fixed_url = nullptr);

// TEST ONLY: called with the port of the private tunnel of each fetch when it starts (lets a test try to use the
// tunnel from another process). Empty in normal use.
extern std::function<void(int port)> g_test_tunnel_hook;

class Egress {
  public:
    Egress(Policy policy, Limits limits = {}, Ledger* ledger = nullptr);
    FetchResult fetch(const FetchRequest& req);

    struct Verdict { bool allow = false; std::string reason; };
    Verdict decide(const EgressAsk& ask) const;
    bool host_allowed(std::string_view host) const;
    // resolve once and check every address; out = the addresses that may be connected
    bool resolve_checked(const std::string& host, std::vector<IpAddr>& out, std::string& why) const;
    bool address_ok(const IpAddr& a, std::string& why) const;
    bool port_allowed(int port) const;
    void set_allowed_hosts(std::vector<std::string> hosts);   // thread-safe (an "always allow" answer)
    const Limits& limits() const { return limits_; }
    Ledger* ledger() const { return ledger_; }
  private:
    Policy policy_;
    Limits limits_;
    Ledger* ledger_;
    mutable std::mutex mu_;
};

// ------------------------------------------------------------------------------------------------ proxy
struct ProxyLimits {
    int tunnel_timeout_ms = 10 * 60 * 1000;     // one connection, whole life
    uint64_t tunnel_max_bytes = 256ull << 20;   // received, per connection
    int max_connections = 32;
    int head_timeout_ms = 10000;
};
class Proxy {
  public:
    explicit Proxy(Egress& egress, ProxyLimits limits = {});
    ~Proxy();
    bool start(std::string& why);               // binds 127.0.0.1 on a random port
    void stop();                                 // closes the listener and every open connection, waits for them
    int port() const;
    // a new client: returns its token ("" when no secure random number is available: fail closed)
    std::string add_client(std::string label, std::string project = "", std::string conversation = "",
                           const PrivateContext* ctx = nullptr);
    void remove_client(const std::string& token);
    std::string proxy_url(const std::string& token) const;   // http://nc:<token>@127.0.0.1:<port>
    struct Impl;
  private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace nc::net
