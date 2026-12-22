// http_client.h - HTTP for the MCP lane: the streamable HTTP transport of the MCP client (servers the user configured
// in mcp.json) and the forwarding of "nc mcp" to a running nc serve.
//
// Every request is an nc::net::Egress fetch (src/net/egress.h, the single network exit): this file opens no socket.
// The URL is a service the USER configured, so its own address may be loopback or private (net::configured_endpoint):
// only that host and that port are reachable, no redirect is followed (a 3xx is an error), nothing is asked. No proxy,
// no cookies, no automatic credentials; the headers of mcp.json are sent as given.
#pragma once
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nc::net { class Ledger; }

namespace nc::mcp {

struct HttpRequest {
    std::string method = "POST";                                  // GET, POST or DELETE
    std::string url;                                              // http(s)://host[:port]/path?query
    std::vector<std::pair<std::string, std::string>> headers;     // sent as given (Content-Type included)
    std::string body;
    int timeout_ms = 60000;                                       // whole exchange
    size_t max_bytes = (size_t)32 << 20;                          // body bytes accepted (more: the request fails)
    std::vector<std::string> want_headers;                        // response headers to read back (case-insensitive)
    net::Ledger* ledger = nullptr;                                // one line per request when set
    std::string client = "mcp";                                   // the ledger's client name
};
struct HttpResponse {
    int status = 0;
    std::string content_type;                                     // lower-case media type without parameters
    std::vector<std::pair<std::string, std::string>> headers;     // the wanted ones that were present
    std::string body;
    bool truncated = false;
    const std::string* header(std::string_view name) const;
};

// Sends the request and reads the answer. on_data, when set, sees every piece of the body as it arrives (for
// server-sent events); returning false stops reading (the exchange then ends successfully). Returns false with err
// when the request could not be made (refused, connection refused, timeout, TLS failure, ...).
bool http_request(const HttpRequest& rq, HttpResponse& rs, std::string& err,
                  const std::function<bool(std::string_view)>& on_data = {});

} // namespace nc::mcp
