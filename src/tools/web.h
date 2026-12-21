// web.h - web_fetch and web_search (contract B2) on the system HTTP stack (WinHTTP, loaded at run time with
// LoadLibraryW / GetProcAddress, so nothing new is linked).
//
// Safety of a fetch:
//   * http and https only, no user:password in the URL, ports 1..65535;
//   * the host is resolved first (getaddrinfo): every address must be public; loopback, private (10/8, 172.16/12,
//     192.168/16), CGNAT (100.64/10), link-local, multicast, "this network", ULA (fc00::/7), site-local and IPv4-mapped
//     forms of these are refused. After the connection is made, the address WinHTTP really connected to is read back
//     (WINHTTP_OPTION_CONNECTION_INFO) and checked again before a byte of the body is read (DNS rebinding);
//   * no proxy (WINHTTP_ACCESS_TYPE_NO_PROXY), so the checked address is the server's;
//   * redirects are followed by hand, at most 5, each one checked as above; a redirect to another host is followed only
//     if FetchOptions::host_ok accepts it (an allowed host), otherwise the fetch stops and reports the new URL;
//   * at most 8 MB are read, and the whole fetch has a 20 s deadline;
//   * no cookies, no credentials, a fixed generic User-Agent.
#pragma once
#include <functional>
#include <string>
#include <string_view>

#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

struct Url {
    std::string scheme, host, path_query;   // host lower-case, without brackets for IPv6
    int port = 0;
    std::string str() const;
};
bool parse_url(std::string_view s, Url& u, std::string& err);

struct FetchOptions {
    size_t max_bytes = 8u << 20;
    int timeout_ms = 20000;
    int max_redirects = 5;
    bool allow_private = false;                         // the configured search provider (and tests) only
    std::function<bool(const std::string& host)> host_ok; // may a redirect go to this other host? (empty = no)
};
struct FetchResult {
    int status = 0;
    std::string url;             // final URL
    std::string content_type;    // lower-case media type, without parameters
    std::string charset;         // lower-case, "" if not given
    std::string body;
    bool truncated = false;      // more than max_bytes
    std::string redirect_blocked;   // set when a redirect to another host was not followed
};
// GET. Returns false with err on any failure (including a refused address).
bool http_get(const std::string& url, const FetchOptions& o, FetchResult& r, std::string& err);

// HTML to readable text: scripts, styles and comments dropped; block elements become line breaks; list items get "- ";
// links keep their text; entities decoded; runs of blank space collapsed. title receives <title>.
std::string html_to_text(std::string_view html, std::string* title);

// The tools.
ToolOut web_fetch(const Settings& s, const tj::Value& args, const std::string& approved_host);
ToolOut web_search(const Settings& s, const tj::Value& args);

// For the test program only: lets web_fetch reach loopback addresses (a local test server). Never set by nc serve.
void web_allow_loopback_for_tests(bool on);

} // namespace nc::tools
