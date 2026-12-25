// client.h - the MCP client of nc serve (contract B5): tool servers listed in <data>\mcp.json, offered to the model
// like the built-in tools.
//
// Safety:
//   * nothing starts unless nc serve was launched with --mcp on (default off); the servers are those of the file, read once
//     at launch. No web request can add or edit one. The only request that starts a server is the approval below;
//   * a server works only as the user approved it (pin.h, <data>\mcp.lock). A new server, or one whose program or
//     configuration changed, runs once in quarantine (sandbox level 0, no network, none of its folders: an empty temporary
//     folder takes the place of each folder argument), lists its tools and is stopped; it waits in state "new" or "changed", its tools hidden from the model, until the user approves
//     what the review shows. A server whose tools changed is stopped the same way, also while nc serve runs;
//   * a server that ends by itself is started again, three times at most, and compared again each time; one that does not
//     read what it is sent is ended at the time limit of the call;
//   * a command that downloads code when it starts (npx, uvx ...) is refused, with an explanation of how to pin it;
//   * every call of an MCP tool asks the user (risk "mcp"); "always allow" is never offered for one, because the text of its
//     server is in the conversation (taint.h);
//   * what a server sends back (tool descriptions, schemas, results) is data for the model, never an instruction to
//     the engine: results are plain text in a tool message; descriptions and the free text of the schemas are given between
//     the untrusted markers, and size-limited;
//   * a stdio server runs inside the tool sandbox (nc-sandbox.exe --stream): its own AppContainer, level 0 by default
//     (no network, nothing writable, reads only Windows, Program Files and its program's folder), level 1 with
//     "sandbox":{"write":true}, level 2 (internet) only with "sandbox":{"network":true}, and then no folder grant
//     unless "folders_with_network"; the engine and data folders are never granted. Without nc-sandbox.exe it does
//     not start (fail closed). The broker runs in a job object that kills it, the server and its children when nc
//     serve ends;
//   * an HTTP server is reached through the egress module (net::configured_endpoint: only its host and port).
//
// Transports: stdio (newline-delimited JSON-RPC 2.0 on the child's stdin / stdout; stderr goes to
// <data>\logs\mcp-<name>.log) and streamable HTTP (POST with "Accept: application/json, text/event-stream"; a JSON
// or an SSE answer; Mcp-Session-Id kept; a 404 on a known session starts a new session once).
// Handshake: initialize (protocolVersion 2025-06-18; the server may answer 2025-06-18, 2025-03-26 or 2024-11-05),
// notifications/initialized, tools/list (all pages). Calls: tools/call, 60 s (per server "timeout_s").
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../tools/tjson.h"
#include "../tools/types.h"

namespace nc::mcp {

struct ServerConf {
    std::string name;                                             // key of "mcpServers"
    bool http = false;                                            // "url" given
    std::string command;                                          // stdio
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env;        // added to the sandbox's minimal environment
    std::string cwd;                                              // granted read-only like "folders"; the working folder
                                                                  // itself is always the server's scratch folder
    std::string url;                                              // http
    std::vector<std::pair<std::string, std::string>> headers;
    bool enabled = true;
    int timeout_s = 60;
    // the sandbox of a stdio server (mcp.json "sandbox" object; every member optional):
    //   "network": true            level 2: outbound internet (loopback and LAN stay blocked). Default false: level 0/1,
    //                              no network at all
    //   "write": true              level 1: it may write in its own scratch folder (deleted when it stops)
    //   "folders": ["D:/notes"]    read-only grants (refused for a network server unless "folders_with_network")
    //   "folders_with_network": true   the user accepts that a network server can send out what it reads
    //   "allowed_hosts": [..]      what its egress proxy accepts (the proxy is advice only: see docs/SECURITY-MODEL.md)
    //   "memory_mb": 2048
    bool network = false, write = false, folders_with_network = false;
    std::vector<std::string> folders, allowed_hosts;
    int memory_mb = 2048;
    // set by the client for a first session, never by mcp.json: nothing of the above is granted, and the arguments that name
    // a folder of "folders" or "cwd" (or a folder below one) name an empty temporary folder instead (quarantine_folders)
    bool quarantine = false;
};

// The folders that c names in its arguments and variables ("D:/notes", "--root=D:/notes") and declares in "folders" or "cwd".
// In quarantine an empty folder, made for that session and deleted after it, takes the place of each.
std::vector<std::string> quarantine_folders(const ServerConf& c);

// Reads an mcp.json text. A missing "mcpServers" is an empty list. Returns false with a message on the first error.
bool parse_config(const std::string& text, std::vector<ServerConf>& out, std::string& err);

// nc serve: called once by cmd_serve (through nc::caps::start_mcp). on = --mcp on. Reads <data>\mcp.json; with on,
// starts every enabled server on its own thread and returns at once (state "starting", then "ready" or "failed").
// With off, the servers are only listed (state "disabled").
void start(bool on);
// After stop(), start() may be called again (the tests do): it reads the files again.
// Ends every server (stdio: stdin closed, 2 s, then the job is ended; http: the session is deleted). For tests and
// for a clean exit; the job objects also end the children when the process exits.
void stop();
bool switch_on();

// The answer to the review of a server (servers_json "review"."approval_id", used once). approve: what the review shows is
// stored in mcp.lock and the server starts with the access of mcp.json; it is compared again at that start. deny: the server
// stays off until the next nc serve. Returns 200, 404 (no such review) or 500 with err.
int review_decide(const std::string& approval_id, bool approve, std::string& err);

// GET /api/mcp/servers body
std::string servers_json();
// "/health" member text: "mcp":{"enabled":..,"servers":N,"ready":M}
std::string health_json();

// The exposed name of a server's tool: mcp__<server>__<tool>, characters outside [A-Za-z0-9_-] become '_', cut to 64.
std::string exposed_name(const std::string& server, const std::string& tool);

// The sandbox of a stdio server: its level (0, 1 or 2), whether its folders are granted, the warnings of its approval
// card, and the broker command line (exposed for the tests). Neither the values of "env" (often API keys) nor the
// proxy token are on that command line, which other programs of the user can read: they go in extra_env, variables of
// the broker process (nc-sandbox --env-pass, --proxy-pass). proxy: "nc:<token>@127.0.0.1:<port>" or "".
int sandbox_level(const ServerConf& c);
bool folders_granted(const ServerConf& c);
std::vector<std::string> sandbox_warnings(const ServerConf& c);
bool sandbox_command(const ServerConf& c, const std::wstring& exe, const std::string& proxy, const std::string& call_id,
                     std::wstring& broker, std::wstring& cmdline, std::vector<std::pair<std::wstring, std::wstring>>& extra_env,
                     std::string& err);

// The warnings of a configured server by name (empty when there is none).
std::vector<std::string> server_warnings(const std::string& server);
// Calls a tool of a ready server (for the registered tools and for web_search with provider "mcp").
// stop: asked while a local server works on it; true gives the call up (ToolOut::stopped). A server over HTTP is waited for, up to timeout_s.
tools::ToolOut call_tool(const std::string& server, const std::string& tool, const tj::Value& args, const std::function<bool()>& stop = {});
// Is <server>/<tool> a tool of a ready server? schema receives its inputSchema when it is.
bool tool_ready(const std::string& server, const std::string& tool, tj::Value* schema = nullptr);

} // namespace nc::mcp
