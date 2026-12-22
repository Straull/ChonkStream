// toolbox.h - the tool registry, calls, approvals and the audit log (contract B1, B3, B4).
//
// Execution model: the model returns tool_calls on /v1/chat/completions; the page (or any client) asks
// POST /api/tools/call for each, shows the approval dialog when the answer is "needs_approval", posts the user's
// decision, and sends the results back as tool messages. Nothing here touches the engine.
//
// Who asks: risk "none" and "read" never ask (the folder checks still apply); "write" and "exec" always ask and never
// offer "always allow"; "network" asks unless the host is in web.allowed_hosts; "mcp" always asks (mcp_trusted of
// tools.json is kept in the file and has no effect). Once a conversation holds text from outside (taint.h), every call in it is in the STRICT tier: it asks,
// whatever its risk, "always allow" neither applies nor is offered, and the card carries the sources and the passages
// that look like instructions. Every result is marked as untrusted for the model (net::wrap_untrusted), except what the
// engine wrote itself. Approvals live in memory for 5 minutes and are used once. Every finished call (done, denied, expired)
// is one line of <data>\tools\audit.jsonl (rotated at 16 MB, 5 files kept). Tool output given back to the model is cut
// at 100,000 characters.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

struct CallCtx {
    std::string call_id, conversation_id, project;   // project: "" or the workspace project of the conversation
    std::string approved_host;      // network tools: the host the user approved (or that is allowed)
    std::vector<std::string> approved_hosts;   // more hosts the user approved for this call (redirects)
    std::vector<std::string> approved_urls;    // URLs the user approved although they raised an exfiltration signal
    bool signals_approved = false;             // web_search: the user has seen the signals of this very query
    bool strict = false;                        // the conversation holds text from outside
    int reasks = 0;                             // questions asked again during this call (bounded)
};

struct Check {
    std::string refuse, refuse_code;    // non-empty: the call ends at once as a tool error
    bool ask = false;
    std::string summary;                // what the user approves (full URL, path, script, server/tool/arguments)
    size_t hidden = 0;                  // characters of the arguments that the summary leaves out (cut_summary)
    std::vector<std::string> warnings;  // shown on the approval card above the summary (sandbox and network notes)
    std::string host;                   // network: the host; "" otherwise
    std::string url;                    // web_fetch: the exact URL (its exfiltration signals are shown on the first card)
    bool can_always = false;
    bool sends_out = false;             // MCP: the arguments leave the machine (HTTP server, or a sandbox with network): the
                                        // exfiltration signals are checked, and one of them asks even for a trusted tool
    std::string trust;                  // "always allow" puts this tool name in mcp_trusted (default: the tool itself;
                                        // network tools with a host allow the host instead)
};

struct ToolDef {
    std::string name;            // ^[A-Za-z0-9_-]{1,64}$
    std::string risk;            // none | read | write | network | exec | mcp
    bool pure = false;           // computes from its arguments only (reads, writes and sends nothing, and its result holds
                                 // no text from outside): never asks, not even in a conversation with outside text
    std::string source = "builtin";   // "builtin" or "mcp:<server>"
    std::function<bool(const Settings&)> offered;                         // listed and callable now?
    std::function<std::string(const Settings&)> description;
    std::function<std::string(const Settings&)> parameters;               // JSON Schema text
    std::function<Check(const Settings&, const tj::Value& args)> check;   // empty: default rule of the risk
    std::function<ToolOut(const Settings&, const tj::Value& args, const CallCtx&)> run;
};

// The first n bytes of s, for a summary; what is left out is said at the end of the text and added to hidden, so that the
// card shows the full arguments.
std::string cut_summary(const std::string& s, size_t n, size_t& hidden);

// Registers a tool (thread-safe; a later registration with the same name replaces the earlier one). The built-in
// tools are registered on first use of any function below.
void add_tool(ToolDef d);

// GET /api/tools body
std::string tools_list_json();
// POST /api/tools/call: the body object of the 200 answer. untrusted: [{"kind","source"}] outside text the client knows of
// (attachments of a chat that is not in the workspace store); it can only make the call stricter.
std::string tool_call(const std::string& call_id, const std::string& name, const std::string& arguments,
                      const std::string& conversation_id, const std::string& project = "", const tj::Value* untrusted = nullptr);
// POST /api/tools/approvals/{id}: sets status (200, 400, 404, 410) and returns the body
std::string approval_decide(const std::string& approval_id, const std::string& decision, int& status);
// GET /api/tools/approvals body
std::string approvals_json();
// A line of the audit log for a decision that is not a tool call (an MCP server that is new, changed, approved, refused).
void audit_event(const std::string& what, const std::string& risk, const char* decision, const std::string& detail);
// GET /api/tools/audit body (latest first)
std::string audit_json(int limit);

// The cap on tool output (characters), with the "[truncated: N more characters]" line.
std::string cap_output(const std::string& s, size_t max_chars = 100000);

// For tests: how long an approval lives (default 300 s).
void set_approval_ttl_ms(long long ms);

} // namespace nc::tools
