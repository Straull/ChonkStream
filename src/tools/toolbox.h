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
// engine wrote itself. One exception to "exec always asks", and only for run_python: the user said "do not ask again in this chat"
// for the programs of the option "Calculate with Python" (chat_permit.h). Approvals live in memory for 5 minutes and are used once. Every finished call (done, denied, expired)
// is one line of <data>\tools\audit.jsonl (rotated at 16 MB, 5 files kept). Tool output given back to the model is cut
// at 100,000 characters.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "../common/jsonl.h"
#include "program_input.h"
#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

// What the user allowed in advance for one job without the user present (src/runs/jobs.cpp). Only these three kinds exist:
// programs and MCP tools can never be allowed in advance.
struct Grant {
    std::string tool;            // a tool that only reads, or:
    std::string path;            // fs_write: "<folder>/<sub-folder or file>", and everything below it
    bool overwrite = false;      // fs_write: also mode overwrite and append (default: new files only)
    std::string host;            // web_fetch: this site; web_search has none (it goes to the search provider)
};
// A call made by a job. "Always allow" of the settings does not count; a call without a grant asks, whatever its risk.
struct JobCall {
    std::vector<Grant> grants;
    std::vector<std::string> cards;          // questions of this very call that the user has answered with yes (hashes)
    std::vector<std::string> hosts, urls;    // ... and what those questions were about (reask_host, reask_url)
    std::string warning;                     // not empty: the call asks in any case, with this line first on the card
    // Asked several times a second while a program or a tool of a local MCP server runs; true ends it: the body is then {"status":"stopped"}.
    std::function<bool()> stop;
};

// Where a call or an answer comes from, when it is not a job.
struct From {
    bool page = false;                              // the chat page on this computer (HttpCall::page)
    std::shared_ptr<const ProgramInput> program;    // "program" of the request: run_python of the option "Calculate with Python"
    std::function<bool()> gone;                     // the client has left: a program is then ended. Valid during the call only
};

struct CallCtx {
    bool job = false;               // questions are not kept here: the job keeps them until the user answers
    std::string call_id, conversation_id, project;   // project: "" or the workspace project of the conversation
    std::string approved_host;      // network tools: the host the user approved (or that is allowed)
    std::vector<std::string> approved_hosts;   // more hosts the user approved for this call (redirects)
    std::vector<std::string> approved_urls;    // URLs the user approved although they raised an exfiltration signal
    bool signals_approved = false;             // web_search: the user has seen the signals of this very query
    bool strict = false;                        // the conversation holds text from outside
    int reasks = 0;                             // questions asked again during this call (bounded)
    std::function<bool()> stop;                 // JobCall::stop, or From::gone for a program
    std::shared_ptr<const ProgramInput> program;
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

// GET /api/tools body. page: as From::page
std::string tools_list_json(bool page = false);
// What a tool reaches besides itself, as families of guard.h: F_Mcp for the tool of an MCP server, F_Folders for one that
// reads or writes the folders of the settings, 0 for the others and for an unknown name.
unsigned tool_reach(const std::string& name);
// POST /api/tools/call: the body object of the 200 answer. untrusted: [{"kind","source"}] outside text the client knows of
// (attachments of a chat that is not in the workspace store); it can only make the call stricter.
std::string tool_call(const std::string& call_id, const std::string& name, const std::string& arguments,
                      const std::string& conversation_id, const std::string& project = "", const tj::Value* untrusted = nullptr,
                      const JobCall* job = nullptr, const From* from = nullptr);
// With `job`, a needs_approval body has no approval_id; it has "card" (the hash of the question), "reask_host" and
// "reask_url": the call is made again with them in JobCall once the user has said yes.

// "" if the grant can be given: the tool exists, is enabled and is of a kind that can be allowed in advance.
std::string grant_error(const Grant& g);
// The risk of a tool ("" = unknown); `pure` tools never ask.
std::string tool_risk(const std::string& name, bool* pure = nullptr);
// The conversation holds text that is private (a file, a program output, ...): not only web pages.
bool holds_private_text(const std::string& conversation_id);

// Called after every tool call, question and decision with the answer the client gets (flight recorder). Set once,
// before the server is ready. `decision`: what the user answered, "" for a call.
struct ToolEvent { std::string call_id, conversation_id, name, arguments, decision; const std::string& body; };
void set_tool_observer(std::function<void(const ToolEvent&)> f);
// POST /api/tools/approvals/{id}: sets status (200, 400, 404, 410) and returns the body
std::string approval_decide(const std::string& approval_id, const std::string& decision, int& status, const From& from = {});
// GET /api/tools/approvals body. page: as From::page
std::string approvals_json(bool page = false);
// "Do not ask again in this chat": GET and DELETE /api/tools/programs/{chat}; the number of chats that had it, for DELETE /api/tools/programs
std::string programs_json(const std::string& conversation_id);
std::string programs_ask_again(const std::string& conversation_id);
size_t programs_ask_again_all(const std::string& why = "");
// After new tool settings: ends it everywhere when Python is off or the sandbox is not at its strictest setting.
void programs_settings_changed(const Settings& s);
// A line of the audit log for a decision that is not a tool call (an MCP server that is new, changed, approved, refused).
void audit_event(const std::string& what, const std::string& risk, const char* decision, const std::string& detail);
// A line of the audit log for a call that this registry does not know: a step of the agent mode (src/agent).
void audit_call(const std::string& call_id, const std::string& conversation_id, const std::string& tool, const std::string& risk, const char* decision,
                const std::string& arguments, size_t result_bytes, bool is_error, double ms);
// GET /api/tools/audit body (latest first). with_agent false: without the lines of the agent mode, for a visitor from another computer.
std::string audit_json(int limit, bool with_agent = true);
// Removes lines of the audit log, all its files ("forget this", retention; privacy.h). dry: only counts.
JsonlCount audit_remove(const LineTest& drop, bool dry);

// The cap on tool output (characters), with the "[truncated: N more characters]" line.
std::string cap_output(const std::string& s, size_t max_chars = 100000);

// For tests: how long an approval lives (default 300 s).
void set_approval_ttl_ms(long long ms);

} // namespace nc::tools
