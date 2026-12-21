// register.h - the capabilities lane (tools, web, MCP, retrieval) in nc serve.
//
// src/server/hooks.h includes this header when it exists, so build.ps1 links register.cpp (and, through its
// includes, every module of the lane) into each program that includes hooks.h. register.cpp registers the routes
// /api/tools* and the "tools" feature flag through hooks::add_route / add_feature during static initialisation.
//
// The two calls below are for cmd_serve (whoever owns it), before the server raises its ready flag:
//   nc::caps::set_data_dir(<--data-dir, or "" for the default <root>\data>);
//   nc::caps::set_tools(<--tools on|off, default on>);
//   nc::caps::start_mcp(<--mcp on|off, default off>);     (after set_data_dir: reads <data>\mcp.json)
// Without them the lane uses <root>\data and "on" (the tools themselves stay off until tools.json enables them), and
// no MCP server is started (GET /api/mcp/servers then lists nothing).
// "nc mcp" (the MCP server mode) registers itself through hooks::add_command("mcp", ...).
#pragma once
#include <string>

namespace nc::caps {

void set_data_dir(const std::string& dir);
void set_tools(bool on);
// Call once at server start, whatever the value of --mcp: removes the access entries a dead sandbox broker left, then
// starts the MCP servers of <data>\mcp.json when on (each on its own thread; returns at once).
void start_mcp(bool on);
// Ends them (also done by the job objects when the process exits).
void stop_mcp();

} // namespace nc::caps
