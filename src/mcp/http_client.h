// http_client.h - a small HTTP client on WinHTTP (loaded at run time from System32, so nothing new is linked) for
// the MCP lane: the streamable HTTP transport of the MCP client (servers the user configured in mcp.json) and the
// forwarding of "nc mcp" to a running nc serve.
//
// Unlike web_fetch (src/tools/web.h) this client does NOT refuse local or private addresses: the user names these
// URLs in a configuration file or on the command line, and a local MCP server or nc serve on 127.0.0.1 is the usual
// case. No proxy, no cookies, no automatic credentials, redirects are not followed (a 3xx is returned as it is).
#pragma once
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nc::mcp {

struct HttpRequest {
    std::string method = "POST";
    std::string url;                                              // http(s)://host[:port]/path?query
    std::vector<std::pair<std::string, std::string>> headers;     // sent as given
    std::string body;
    int timeout_ms = 60000;                                       // whole exchange
    size_t max_bytes = (size_t)32 << 20;                          // body bytes kept (more: truncated = true)
    std::vector<std::string> want_headers;                        // response headers to read back (case-insensitive)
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
// when the request could not be made (connection refused, timeout, TLS failure, ...).
bool http_request(const HttpRequest& rq, HttpResponse& rs, std::string& err,
                  const std::function<bool(std::string_view)>& on_data = {});

} // namespace nc::mcp
