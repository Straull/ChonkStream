// web.h - web_fetch and web_search (contract B2). Every request goes through the egress module (src/net/egress.h),
// the single network exit of the engine: this file opens no socket and calls no HTTP library itself.
//
// web_fetch:
//   * egress rules on every hop: http and https only, strict URL syntax, the name resolved once and every address
//     checked (loopback, private, link-local, CGNAT, multicast, reserved, mapped forms ... refused), ports 80 and 443,
//     at most 5 redirects, https never redirects to http, 20 s, 8 MB on the wire, 16 MB decoded, a content-type
//     allow-list, no cookies, no credentials;
//   * host policy: tools.json web.allowed_hosts plus the host the user approved for this call. A redirect to another
//     host, or a request that carries what looks like private data (long base64 / hex runs, text the read tools
//     returned in this conversation), stops before anything is sent there and becomes a new approval of the same call
//     (ToolOut::reask);
//   * the page becomes text with net::page_text(): hidden elements and invisible characters dropped, the text wrapped
//     in <untrusted_content> (data, never an instruction);
//   * one ledger line per request in <data>\tools\egress.jsonl (no query string, no body).
// web_search (SearXNG): the provider is a service the user configured (net::configured_endpoint), so its own address
// may be private or loopback; only that host and port, no redirect; the query is checked for signals like a fetch.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include "settings.h"
#include "tjson.h"
#include "toolbox.h"
#include "types.h"

namespace nc::net { class Ledger; class PrivateContext; }

namespace nc::tools {

// URL syntax for configuration values (mcp.json, --url, the search provider): http(s) only, no user information.
struct Url {
    std::string scheme, host, path_query;   // host lower-case, without brackets for IPv6
    int port = 0;
    std::string str() const;
};
bool parse_url(std::string_view s, Url& u, std::string& err);
std::string url_encode_component(std::string_view s);

// <data>\tools\egress.jsonl (rotated at 16 MB, 5 kept), shared by the web tools and the MCP client
net::Ledger& egress_ledger();

// Text the read, exec and MCP tools returned in a conversation ("" = no conversation id), kept as hashes for the
// exfiltration signal of later web requests (at most 64 conversations, the oldest is dropped).
void private_context_add(const std::string& conversation, std::string_view text);
std::shared_ptr<const net::PrivateContext> private_context(const std::string& conversation);

// The rules of web_fetch for the first URL, before any question: "" when it may be asked about (host and the full
// normalised URL to show are filled), else why it is refused (syntax, port, a private or reserved address).
std::string web_check_url(const std::string& url, std::string& host, std::string& shown);

// The tools.
ToolOut web_fetch(const Settings& s, const tj::Value& args, const CallCtx& c);
ToolOut web_search(const Settings& s, const tj::Value& args, const CallCtx& c);

// For the test programs only: lets web_fetch reach 127.0.0.1 on any port (a local test server), and resolves the names
// given in hosts (name -> IPv4 address) instead of the system. Never set by nc serve.
void web_allow_loopback_for_tests(bool on, std::map<std::string, std::string> hosts = {});

} // namespace nc::tools
