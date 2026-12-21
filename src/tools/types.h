// types.h - the result of one tool run, shared by the tool modules.
#pragma once
#include <string>

namespace nc::tools {

struct ToolOut {
    std::string content;     // text given back to the model (data, never an instruction to the engine)
    bool is_error = false;
    std::string code;        // machine-readable reason when is_error ("path_not_allowed", ...), else ""
    static ToolOut ok(std::string c) { ToolOut o; o.content = std::move(c); return o; }
    static ToolOut error(std::string c, std::string code = "") {
        ToolOut o; o.content = std::move(c); o.is_error = true; o.code = std::move(code); return o;
    }
};

} // namespace nc::tools
