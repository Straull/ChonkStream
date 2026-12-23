// guard.h - who may call which route of nc serve: the table of all routes with their class, and the checks that run
// before any route. The attacker is a web page open in the user's browser (docs/SECURITY-MODEL.md): it can send requests
// to 127.0.0.1, but it cannot choose its Origin, its Sec-Fetch-* headers or the Host its name stands for, and it cannot
// read an answer of this server.
//
// The checks, in this order (ApiServer::Impl::handle):
//   1. Host: a loopback name, the bind address, or a name given with --allow-host (DNS rebinding)      -> 403
//   2. every route except the page: no foreign Origin, Sec-Fetch-Site same-origin / none / absent       -> 403
//   3. the route and its methods, from the table below                                                  -> 404, 405
//   4. every class except Page and Status: the API key, when one is set                                 -> 401
//   5. class Private: the token of this server start, in the header X-NC-Token                          -> 403
// A visitor from another computer (remote.h) also needs, for a route of class Private, that every family of the route was
// opened with its --remote-* option -> 403.
// A new route needs a line in the table (guard.cpp). t_server fails when a route in the sources has none; a route
// registered through hooks.h without a line is treated as Private.
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "http.h"

namespace nc::guard {

enum class Access {
    Page,      // the chat page: may be opened from a link; not embedded, not fetched by another origin
    Status,    // no key and no token, nothing private in it; not for pages of another origin
    Program,   // the OpenAI-compatible routes: local programs without the token; not for pages of another origin
    Private,   // changes something or shows local data: needs the token
};
// What a route of class Private touches (bits): each family is closed to other computers until its own option opens it.
enum : unsigned {
    F_Chats = 1, F_Tools = 2, F_Mcp = 4, F_Folders = 8, F_Jobs = 16, F_Runs = 32, F_Snapshots = 64, F_Backup = 128, F_Settings = 256,
    F_Any = 1u << 30,        // nothing private in it: any visitor with the key and a token
    F_Never = 1u << 31,      // no option opens it
};
enum class Part { Server, Workspace, Hook };      // who answers: api.cpp, the workspace store, a route of hooks.h

struct RouteRule {
    const char* pattern;     // "{x}" stands for one segment that is not empty, "{*}" (last) for all the rest
    const char* methods;     // for Part::Hook the route answers 405 itself: informative
    Access access;
    Part part;
    unsigned family = 0;     // Private: the families that must all be open to a remote visitor; 0 (forgotten) = closed
    unsigned needs() const { return family ? family : (unsigned)F_Never; }
};
const std::vector<RouteRule>& route_table();
const RouteRule* find_route(std::string_view path);      // nullptr: no such route

// 1. `bind`: the address the server listens on. `names`: the names of --allow-host. When the server listens on the
// network, any IP address is accepted too: DNS rebinding needs a name.
bool host_allowed(const std::string& host, const std::string& bind, const std::vector<std::string>& names);
// 2. true: the request comes from a page of another origin
bool foreign_origin(const http::Request& rq);
// class Page: opened as a page of its own, or by the page itself (not embedded, not fetched by another origin)
bool page_request_ok(const http::Request& rq);

std::string random_secret(int bytes = 32);                          // hex; ends the process when there is no generator
bool equal_secret(std::string_view a, std::string_view b);          // the time does not depend on where they differ

// The page: __NC_NONCE__ and __NC_TOKEN__ in it are replaced at every request.
std::string render_page(std::string_view html, const std::string& nonce, const std::string& token);
std::string page_policy(const std::string& nonce);                  // its Content-Security-Policy

// <data>\run\server-<port>.json for scripts of the same user: {"pid","port","url","header","token"}. Only this Windows
// account can open it. "" or an error. remove_token_file(): at every exit, any thread, may be called again.
std::string write_token_file(const std::string& data_dir, const std::string& url, int port, const std::string& token);
void remove_token_file();

} // namespace nc::guard
