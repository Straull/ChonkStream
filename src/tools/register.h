// register.h - the capabilities lane (tools, web, MCP, retrieval) in nc serve.
//
// src/server/hooks.h includes this header when it exists, so build.ps1 links register.cpp (and, through its
// includes, every module of the lane) into each program that includes hooks.h. register.cpp registers the routes
// /api/tools* and the "tools" feature flag through hooks::add_route / add_feature during static initialisation.
//
// The two calls below are for cmd_serve (whoever owns it), before the server raises its ready flag:
//   nc::caps::set_data_dir(<--data-dir, or "" for the default <root>\data>);
//   nc::caps::set_tools(<--tools on|off, default on>);
// Without them the lane uses <root>\data and "on" (the tools themselves stay off until tools.json enables them).
#pragma once
#include <string>

namespace nc::caps {

void set_data_dir(const std::string& dir);
void set_tools(bool on);

} // namespace nc::caps
