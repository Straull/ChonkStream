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
//   * the page becomes text with net::page_text(): hidden elements and invisible characters dropped; toolbox.cpp marks it
//     as untrusted (data, never an instruction), like every tool result;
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

// The private text of a conversation ("" = no conversation id): what the read, exec and MCP tools returned, and what the
// workspace store reports (the user's messages, the system prompt, attached documents). Kept as hashes, in memory only, for
// the exfiltration signal of later requests (at most 64 conversations, the oldest is dropped; the store reports a
// conversation again each time it is saved). The same text is added once.
void private_context_add(const std::string& conversation, std::string_view text);
// null while the conversation holds no text from outside (taint.h): then nobody but the user can have steered the request
std::shared_ptr<const net::PrivateContext> private_context(const std::string& conversation);
// Addresses the user typed in a message are not a leak when the model fetches exactly them.
void user_urls_add(const std::string& conversation, std::string_view text);
bool user_typed_url(const std::string& conversation, const std::string& url);
// true when this file was reported for the conversation before (and marks it as reported)
bool private_file_seen(const std::string& conversation, const std::string& file_id);
void private_context_forget(const std::string& conversation);
// The signals of a GET to this URL, as the egress module would raise them (private_context of the conversation).
std::vector<std::string> url_signals(const std::string& conversation, const std::string& url);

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
