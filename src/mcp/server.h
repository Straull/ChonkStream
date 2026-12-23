// server.h - "nc mcp": an MCP server over stdio that forwards to a running nc serve (contract B8).
//
//   nc mcp [--url http://127.0.0.1:8080] [--api-key K | env NC_API_KEY] [--allow-dir "D:/a;D:/b"]
//
// It never loads the model. An MCP client (an editor, a desktop assistant, another agent) starts it as a stdio server;
// each tool call becomes one HTTP request to nc serve. stdout carries only JSON-RPC messages (one per line); logs go
// to stderr. Tools:
//   ask            {prompt, system?, reasoning_effort? = "high", max_tokens? = 2048}  -> /v1/chat/completions
//   summarize_file {path, instructions?, max_tokens? = 1024}  a UTF-8 file of at most 32 MB inside an allowed folder,
//                  sent as a <file path="..."> block followed by the instructions
//   count_tokens   {text? | path?}                            -> /v1/tokenize
// Allowed folders (--allow-dir, ';'-separated; default the current folder) are compared after every junction and
// link is resolved (GetFinalPathNameByHandle), so a link inside an allowed folder cannot lead outside it. When
// nc serve is not running or still loading, the tool result is an error that says so (with the /health state).
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace nc::mcp {

struct NcMcpOptions {
    std::string url = "http://127.0.0.1:8080";
    std::string api_key;
    std::vector<std::string> allow_dirs;     // as given; resolved when a file is opened
    int progress_ms = 10000;                 // between two notifications/progress of a tool call
};

// Options from the command line (kv as hooks::CommandFn receives them) and NC_API_KEY.
NcMcpOptions ncmcp_options(const std::map<std::string, std::string>& kv);
// Handles one incoming line (a JSON-RPC message or a batch). Returns the reply line, or "" when no reply is due
// (notifications). Thread-safe. notify (optional) gets the lines to send while a tool runs: when the client gave a
// progressToken, a notifications/progress every progress_ms with the seconds elapsed (the total is not known). It is
// called on another thread, never after ncmcp_handle returned.
std::string ncmcp_handle(const NcMcpOptions& o, const std::string& line, const std::function<void(const std::string&)>& notify = {});
// The command: reads stdin until EOF. Returns the exit code.
int ncmcp_main(const std::map<std::string, std::string>& kv);

} // namespace nc::mcp
