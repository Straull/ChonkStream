// hooks.h - extension points shared by the nc serve lanes. Header only; every branch carries exactly this text.
// Registration happens during static initialisation (add_* from a namespace-scope `static const bool`) or, for the
// runtime slots, before ApiServer raises its ready flag; afterwards everything here is read-only, except the atomics
// and LoadState (own lock). Functions registered here are called on I/O threads unless stated otherwise.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nc {
class WorkspaceStore;
namespace hooks {

// ---- HTTP routes of other lanes. prefix starts with "/api/"; it matches path == prefix or path starting with
// prefix + "/". Called after the checks of guard.h (Host, origin, API key, token), for paths no built-in route matched,
// also while the model loads. Return false when the path is not yours (the server then answers 404). Method checks (405)
// are yours. Every route needs a line in the table of guard.cpp: t_server fails without it.
struct HttpCall {
    std::string method;          // "GET", "HEAD", "POST", "PUT", "DELETE"
    std::string path;            // not percent-decoded
    std::string query;           // after '?', without it
    std::string body;            // POST / PUT: already checked to be valid JSON (application/json)
    bool engine_ready = false;
    unsigned closed = 0;         // families of guard.h that are closed to this visitor (0: a visitor on this computer)
    bool page = false;           // the browser says that the chat page itself sent it, on this computer
    std::function<bool()> gone;  // asked from the thread of the call: the client has left, or the server stops
};
struct HttpReply {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    std::vector<std::pair<std::string, std::string>> headers;
};
using RouteFn = std::function<bool(const HttpCall&, HttpReply&)>;
struct Route { std::string prefix; RouteFn fn; };
inline std::vector<Route>& routes() { static std::vector<Route> r; return r; }
inline bool add_route(std::string prefix, RouteFn fn) { routes().push_back({std::move(prefix), std::move(fn)}); return true; }

// The error body of every route: {"error":{"message":..,"type":..,"param":null,"code":..}} (type as err_type in api.cpp).
inline void json_str(std::string& o, std::string_view s) {
    static const char* hx = "0123456789abcdef";
    o += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20 || c == '<' || c == '>' || c == '&') { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; }
        else o += (char)c;
    }
    o += '"';
}
inline HttpReply error_reply(int status, std::string_view message, std::string_view code = "") {
    const char* type = status == 401 ? "authentication_error" : status == 403 ? "permission_error"
                     : status == 404 ? "not_found_error" : status == 503 ? "overloaded_error"
                     : status >= 500 ? "server_error" : "invalid_request_error";
    HttpReply r;
    r.status = status;
    r.body = "{\"error\":{\"message\":";
    json_str(r.body, message);
    r.body += ",\"type\":\"";
    r.body += type;
    r.body += "\",\"param\":null,\"code\":";
    if (code.empty()) r.body += "null"; else json_str(r.body, code);
    r.body += "}}";
    return r;
}

// ---- /health and /metrics extras. health: JSON members WITHOUT the braces ("\"gpu\":{...}") or "". metrics:
// Prometheus lines, each ending with '\n'. Called at any time, also while loading: read atomics or your own locked data.
using TextFn = std::function<std::string()>;
inline std::vector<TextFn>& health() { static std::vector<TextFn> v; return v; }
inline std::vector<TextFn>& metrics() { static std::vector<TextFn> v; return v; }
inline bool add_health(TextFn f) { health().push_back(std::move(f)); return true; }
inline bool add_metrics(TextFn f) { metrics().push_back(std::move(f)); return true; }
// ---- feature flags merged into /health "features" (name -> enabled), read on I/O threads
inline std::map<std::string, std::function<bool()>>& features() { static std::map<std::string, std::function<bool()>> m; return m; }
inline bool add_feature(std::string name, std::function<bool()> on) { features()[std::move(name)] = std::move(on); return true; }

// ---- "nc <name>" commands that need no model. kv: options (name without "--" -> value, flags "1"); kv["_args"]:
// positional words after the command, joined with '\n'. Returns the exit code. main() looks here before "unknown command".
using CommandFn = std::function<int(const std::map<std::string, std::string>& kv)>;
inline std::map<std::string, CommandFn>& commands() { static std::map<std::string, CommandFn> m; return m; }
inline bool add_command(std::string name, CommandFn f) { commands()[std::move(name)] = std::move(f); return true; }

// ---- runtime slots (set before the ready flag)
// tokenizer (api lane sets it in cmd_serve): plain BPE, no special tokens; thread-safe. Empty = not available.
inline std::function<std::vector<int>(std::string_view)>& tokenize() { static std::function<std::vector<int>(std::string_view)> f; return f; }
// the workspace store (api lane sets it in the ApiServer constructor; null when --workspace-dir off)
inline WorkspaceStore*& workspace() { static WorkspaceStore* p = nullptr; return p; }
// called on the ENGINE thread when a job starts (true) and ends (false) (ops lane: keep-awake)
inline std::vector<std::function<void(bool)>>& on_busy() { static std::vector<std::function<void(bool)>> v; return v; }
inline bool add_on_busy(std::function<void(bool)> f) { on_busy().push_back(std::move(f)); return true; }
// game mode (ops lane sets it in open_session): called on the ENGINE thread between jobs. mode "normal" | "reduced" |
// "freed"; vram_gb for "reduced". Returns "" or an error message.
using VramCtlFn = std::function<std::string(const std::string& mode, double vram_gb)>;
inline VramCtlFn& vram_ctl() { static VramCtlFn f; return f; }
// queue a vram job from any thread (api lane sets it; ops lane's auto trigger calls it). Empty = no server.
inline std::function<void(const std::string& mode, double vram_gb)>& request_vram() {
    static std::function<void(const std::string&, double)> f; return f;
}
// set by the GPU layer (ops lane) when the device is lost; read by the api lane before every job and by /health
inline std::atomic<bool>& device_lost() { static std::atomic<bool> b{false}; return b; }

// ---- load progress (ops lane writes from open_session; api lane reads for /health)
struct LoadState { std::mutex mu; std::string phase = "starting"; double progress = -1; std::string error; };
inline LoadState& load_state() { static LoadState s; return s; }
inline void set_load(const char* phase, double progress) {
    LoadState& s = load_state(); std::lock_guard<std::mutex> g(s.mu); s.phase = phase; s.progress = progress;
}
inline void set_load_error(const std::string& e) { LoadState& s = load_state(); std::lock_guard<std::mutex> g(s.mu); s.error = e; }

} // namespace hooks
} // namespace nc

// The capabilities lane's registrations (absent in the other branches; build.ps1 links register.cpp when it exists).
#if __has_include("../tools/register.h")
#include "../tools/register.h"
#endif
