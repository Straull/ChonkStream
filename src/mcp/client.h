// client.h - the MCP client of nc serve (contract B5): tool servers listed in <data>\mcp.json, offered to the model
// like the built-in tools.
//
// Safety:
//   * nothing starts unless nc serve was launched with --mcp on (default off); the servers are started once, at
//     launch, from the file. No web request can add, edit, start or restart a server (there is no such route);
//   * every call of an MCP tool asks the user (risk "mcp"), unless the user chose "always allow" for that tool, which
//     puts it in tools.json "mcp_trusted";
//   * what a server sends back (tool descriptions, schemas, results) is data for the model, never an instruction to
//     the engine: results are plain text in a tool message, and descriptions and schemas are size-limited;
//   * a stdio server runs with the user's rights (there is no sandbox), in a job object that kills it and its
//     children when nc serve ends; only its three pipe or file handles are inherited.
//
// Transports: stdio (newline-delimited JSON-RPC 2.0 on the child's stdin / stdout; stderr goes to
// <data>\logs\mcp-<name>.log) and streamable HTTP (POST with "Accept: application/json, text/event-stream"; a JSON
// or an SSE answer; Mcp-Session-Id kept; a 404 on a known session starts a new session once).
// Handshake: initialize (protocolVersion 2025-06-18; the server may answer 2025-06-18, 2025-03-26 or 2024-11-05),
// notifications/initialized, tools/list (all pages). Calls: tools/call, 60 s (per server "timeout_s").
#pragma once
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
    std::vector<std::pair<std::string, std::string>> env;        // added to (or replacing in) the inherited environment
    std::string cwd;                                              // optional working folder (default: the data folder)
    std::string url;                                              // http
    std::vector<std::pair<std::string, std::string>> headers;
    bool enabled = true;
    int timeout_s = 60;
};

// Reads an mcp.json text. A missing "mcpServers" is an empty list. Returns false with a message on the first error.
bool parse_config(const std::string& text, std::vector<ServerConf>& out, std::string& err);

// nc serve: called once by cmd_serve (through nc::caps::start_mcp). on = --mcp on. Reads <data>\mcp.json; with on,
// starts every enabled server on its own thread and returns at once (state "starting", then "ready" or "failed").
// With off, the servers are only listed (state "disabled").
void start(bool on);
// Ends every server (stdio: stdin closed, 2 s, then the job is ended; http: the session is deleted). For tests and
// for a clean exit; the job objects also end the children when the process exits.
void stop();
bool switch_on();

// GET /api/mcp/servers body
std::string servers_json();
// "/health" member text: "mcp":{"enabled":..,"servers":N,"ready":M}
std::string health_json();

// The exposed name of a server's tool: mcp__<server>__<tool>, characters outside [A-Za-z0-9_-] become '_', cut to 64.
std::string exposed_name(const std::string& server, const std::string& tool);

// Calls a tool of a ready server (for the registered tools and for web_search with provider "mcp").
tools::ToolOut call_tool(const std::string& server, const std::string& tool, const tj::Value& args);
// Is <server>/<tool> a tool of a ready server? schema receives its inputSchema when it is.
bool tool_ready(const std::string& server, const std::string& tool, tj::Value* schema = nullptr);

} // namespace nc::mcp
