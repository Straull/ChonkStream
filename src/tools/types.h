// types.h - the result of one tool run, shared by the tool modules.
#pragma once
#include <string>
#include <vector>

namespace nc::tools {

struct ToolOut {
    std::string content;     // text given back to the model (data, never an instruction to the engine)
    std::string source;      // where the text comes from (a URL, a file, a server), for the untrusted marker and the record;
                             // "" = made from the tool and its arguments
    std::string after;       // text of the engine itself, added after the untrusted block (never outside text)
    bool own_text = false;   // content was written by the engine alone: it is not marked as untrusted
    bool is_error = false;
    bool stopped = false;    // ended by CallCtx::stop: there is no result
    std::string code;        // machine-readable reason when is_error ("path_not_allowed", ...), else ""
    // A network tool stopped because the egress module asked a question it cannot answer by itself (a redirect to a
    // host that is not allowed, or a request that may carry private data). toolbox turns this into a new approval
    // for the same call; nothing was sent to the new host.
    bool reask = false;
    std::string reask_summary;              // what the user is asked (full URL, the reason)
    std::string reask_host;                 // a new host to allow for this call ("" when the question is a signal)
    std::string reask_url;                  // a signal question: this exact URL is allowed for this call
    std::vector<std::string> reask_warnings;
    static ToolOut ok(std::string c) { ToolOut o; o.content = std::move(c); return o; }
    static ToolOut error(std::string c, std::string code = "") {
        ToolOut o; o.content = std::move(c); o.is_error = true; o.code = std::move(code); return o;
    }
};

} // namespace nc::tools
