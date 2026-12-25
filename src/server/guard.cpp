// guard.cpp - see guard.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <sddl.h>

#include "guard.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "../load/json.h"      // widen_path
#include "hooks.h"             // json_str
#include "sessions.h"          // make_dirs

namespace nc::guard {

// ------------------------------------------------------------------------------------------------ the routes
// The last column: what a visitor from another computer needs to be opened (remote.h). A route that opens two things names both.
const std::vector<RouteRule>& route_table() {
    using A = Access;
    using P = Part;
    static const std::vector<RouteRule> t = {
        {"/", "GET, HEAD, OPTIONS", A::Page, P::Server},
        {"/health", "GET, HEAD, OPTIONS", A::Status, P::Server},
        {"/metrics", "GET, HEAD, OPTIONS", A::Program, P::Server},
        // the OpenAI-compatible API
        {"/v1/models", "GET, HEAD, OPTIONS", A::Program, P::Server},
        {"/v1/models/{*}", "GET, HEAD, OPTIONS", A::Program, P::Server},
        {"/v1/chat/completions", "POST, OPTIONS", A::Program, P::Server},
        {"/v1/tokenize", "POST, OPTIONS", A::Program, P::Server},
        {"/v1/detokenize", "POST, OPTIONS", A::Program, P::Server},
        {"/v1/requests", "GET, HEAD, OPTIONS", A::Program, P::Server},              // ids and counts, no text
        {"/v1/requests/{id}/cancel", "POST, OPTIONS", A::Program, P::Server},
        // administration, snapshots, prompt cache
        {"/api/admin/vram", "POST, OPTIONS", A::Private, P::Server, F_Settings},
        {"/api/admin/shutdown", "POST, OPTIONS", A::Private, P::Server, F_Never},
        {"/api/sessions", "GET, HEAD, POST, OPTIONS", A::Private, P::Server, F_Snapshots},
        {"/api/sessions/{name}", "GET, HEAD, DELETE, OPTIONS", A::Private, P::Server, F_Snapshots},
        {"/api/sessions/{name}/load", "POST, OPTIONS", A::Private, P::Server, F_Snapshots},
        {"/api/prompt-cache", "GET, HEAD, DELETE, OPTIONS", A::Private, P::Server, F_Snapshots},
        // recordings of the internals API: token ids, thus conversation text; only this computer makes and reads them
        {"/api/internals", "GET, HEAD", A::Private, P::Hook, F_Never},
        {"/api/internals/{id}", "GET, HEAD, DELETE", A::Private, P::Hook, F_Never},
        // the workspace
        {"/api/projects", "GET, HEAD, POST, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/projects/{id}", "GET, HEAD, PUT, DELETE, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/conversations", "GET, HEAD, POST, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/conversations/{id}", "GET, HEAD, PUT, DELETE, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/files", "GET, HEAD, POST, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/files/{id}", "GET, HEAD, DELETE, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/files/{id}/meta", "GET, HEAD, OPTIONS", A::Private, P::Workspace, F_Chats},
        {"/api/backup", "GET, HEAD, OPTIONS", A::Private, P::Workspace, F_Backup},            // everything of the workspace in one file (backup.h)
        {"/api/backup/restore", "POST, OPTIONS", A::Private, P::Workspace, F_Backup},
        {"/api/backup/restore/{id}", "PUT, POST, DELETE, OPTIONS", A::Private, P::Workspace, F_Backup},
        {"/api/prompts", "GET, HEAD, POST", A::Private, P::Hook, F_Chats},
        {"/api/prompts/{id}", "GET, HEAD, PUT, DELETE", A::Private, P::Hook, F_Chats},
        {"/api/presets", "GET, HEAD, POST", A::Private, P::Hook, F_Chats},
        {"/api/presets/{id}", "GET, HEAD, PUT, DELETE", A::Private, P::Hook, F_Chats},
        {"/api/search", "GET, HEAD", A::Private, P::Hook, F_Chats},
        // the reader's books (reading.h), changed files (freshness.h), retention and "forget this" (privacy.h)
        {"/api/books", "GET, HEAD, POST", A::Private, P::Hook, F_Chats},
        {"/api/books/{id}", "GET, HEAD, PUT, DELETE", A::Private, P::Hook, F_Chats},
        {"/api/books/{id}/text", "GET, HEAD", A::Private, P::Hook, F_Chats},
        {"/api/context/locate", "POST", A::Private, P::Hook, F_Folders},
        {"/api/context/check", "POST", A::Private, P::Hook, F_Folders},
        {"/api/context/read", "POST", A::Private, P::Hook, F_Folders},
        {"/api/privacy/forget", "POST", A::Private, P::Hook, F_Chats | F_Jobs | F_Runs | F_Snapshots},
        {"/api/privacy/release", "POST", A::Private, P::Hook, F_Any},
        {"/api/privacy/retention", "GET, HEAD, PUT", A::Private, P::Hook, F_Settings},
        {"/api/privacy/retention/run", "POST", A::Private, P::Hook, F_Settings},
        // tools, MCP, retrieval, PDF
        {"/api/tools", "GET", A::Private, P::Hook, F_Tools},
        {"/api/tools/settings", "GET, PUT", A::Private, P::Hook, F_Settings},
        {"/api/tools/call", "POST", A::Private, P::Hook, F_Tools},
        {"/api/tools/untrusted/{conversation}", "GET", A::Private, P::Hook, F_Tools},
        {"/api/tools/programs", "DELETE", A::Private, P::Hook, F_Never},
        {"/api/tools/programs/{conversation}", "GET, DELETE", A::Private, P::Hook, F_Never},
        {"/api/tools/approvals", "GET", A::Private, P::Hook, F_Tools},
        {"/api/tools/approvals/{id}", "POST", A::Private, P::Hook, F_Tools},
        {"/api/tools/audit", "GET", A::Private, P::Hook, F_Tools},
        {"/api/mcp/servers", "GET", A::Private, P::Hook, F_Mcp},
        {"/api/mcp/approvals/{id}", "POST", A::Private, P::Hook, F_Mcp},
        {"/api/retrieval/indexes", "GET, POST", A::Private, P::Hook, F_Folders},
        {"/api/retrieval/indexes/{name}", "GET, DELETE", A::Private, P::Hook, F_Folders},
        {"/api/retrieval/indexes/{name}/query", "POST", A::Private, P::Hook, F_Folders},
        {"/api/pdf/render", "POST", A::Private, P::Hook, F_Tools},
        // recorded runs, replay, jobs
        {"/api/runs", "GET, DELETE", A::Private, P::Hook, F_Runs},
        {"/api/runs/{id}", "GET, DELETE", A::Private, P::Hook, F_Runs},
        {"/api/runs/{id}/steps/{n}", "GET", A::Private, P::Hook, F_Runs},
        {"/api/runs/{id}/fork", "POST", A::Private, P::Hook, F_Runs | F_Jobs},
        {"/api/replay", "GET, POST, DELETE", A::Private, P::Hook, F_Runs},
        {"/api/jobs", "GET, POST", A::Private, P::Hook, F_Jobs},
        {"/api/jobs/{id}", "GET, DELETE", A::Private, P::Hook, F_Jobs},
        {"/api/jobs/{id}/{action}", "POST", A::Private, P::Hook, F_Jobs},
        // agent mode: tasks on a private copy of a folder. It writes files and runs programs of this computer: no option opens it
        {"/api/agent", "GET", A::Private, P::Hook, F_Never},
        {"/api/agent/preview", "POST", A::Private, P::Hook, F_Never},
        {"/api/agent/tasks", "GET, POST", A::Private, P::Hook, F_Never},
        {"/api/agent/tasks/{id}", "GET, DELETE", A::Private, P::Hook, F_Never},
        {"/api/agent/tasks/{id}/{action}", "GET, POST", A::Private, P::Hook, F_Never},
    };
    return t;
}

static bool matches(std::string_view pat, std::string_view path) {
    while (!pat.empty() && !path.empty()) {
        // both start with '/': one segment of each
        const size_t a = std::min(pat.find('/', 1), pat.size()), b = std::min(path.find('/', 1), path.size());
        const std::string_view p = pat.substr(0, a), s = path.substr(0, b);
        if (p == "/{*}") return path.size() > 1;
        if (p.size() > 2 && p[1] == '{') { if (s.size() < 2) return false; }
        else if (p != s) return false;
        pat.remove_prefix(a);
        path.remove_prefix(b);
    }
    return pat.empty() && path.empty();
}
const RouteRule* find_route(std::string_view path) {
    if (path.empty() || path[0] != '/') return nullptr;
    for (const RouteRule& r : route_table())
        if (matches(r.pattern, path)) return &r;
    return nullptr;
}

// ------------------------------------------------------------------------------------------------ headers
static bool is_ip_literal(std::string_view h) {
    if (h.size() > 2 && h.front() == '[' && h.back() == ']') {
        for (char c : h.substr(1, h.size() - 2))
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == ':' || c == '.')) return false;
        return h.find(':') != std::string_view::npos;
    }
    int parts = 0;
    while (true) {
        const size_t d = std::min(h.find('.'), h.size());
        if (d < 1 || d > 3) return false;
        int v = 0;
        for (char c : h.substr(0, d)) {
            if (c < '0' || c > '9') return false;
            v = v * 10 + (c - '0');
        }
        if (v > 255 || ++parts > 4) return false;
        if (d == h.size()) return parts == 4;
        h.remove_prefix(d + 1);
    }
}

bool host_allowed(const std::string& h, const std::string& bind, const std::vector<std::string>& names) {
    std::string_view v(h), host;
    if (!v.empty() && v[0] == '[') {
        const size_t e = v.find(']');
        if (e == std::string_view::npos) return false;
        host = v.substr(0, e + 1);
        v.remove_prefix(e + 1);
    } else {
        const size_t c = std::min(v.find(':'), v.size());
        host = v.substr(0, c);
        v.remove_prefix(c);
    }
    if (!v.empty()) {                       // ":port"
        if (v[0] != ':' || v.size() < 2 || v.size() > 6) return false;
        for (char c : v.substr(1)) if (c < '0' || c > '9') return false;
    }
    if (http::iequals(host, "localhost") || host == "127.0.0.1" || host == "[::1]" || http::iequals(host, bind) || http::iequals(host, "[" + bind + "]")) return true;
    for (const std::string& n : names) if (!n.empty() && http::iequals(host, n)) return true;
    return !http::is_loopback_address(bind) && is_ip_literal(host);
}

bool foreign_origin(const http::Request& rq) {
    // every field of that name counts, not only the first one
    const std::string* host = rq.header("host");
    for (const http::Header& h : rq.headers) {
        if (h.name == "origin") {            // also "null": a file, a sandboxed frame
            if (!host || !(http::iequals(h.value, "http://" + *host) || http::iequals(h.value, "https://" + *host))) return true;
        } else if (h.name == "sec-fetch-site") {
            if (!http::iequals(h.value, "same-origin") && !http::iequals(h.value, "none")) return true;     // cross-site, same-site
        }
    }
    return false;
}

bool page_request_ok(const http::Request& rq) {
    if (!foreign_origin(rq)) return true;
    if (rq.header("origin")) return false;
    const std::string* m = rq.header("sec-fetch-mode");
    const std::string* d = rq.header("sec-fetch-dest");
    return m && http::iequals(*m, "navigate") && d && http::iequals(*d, "document");      // a link on another page
}

// ------------------------------------------------------------------------------------------------ secrets
std::string random_secret(int bytes) {
    std::vector<unsigned char> r((size_t)bytes);
    if (BCryptGenRandom(nullptr, r.data(), (ULONG)r.size(), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        fprintf(stderr, "serve: the system random generator is not available\n");
        abort();
    }
    static const char* hx = "0123456789abcdef";
    std::string s;
    for (unsigned char c : r) { s += hx[c >> 4]; s += hx[c & 15]; }
    return s;
}

bool equal_secret(std::string_view a, std::string_view b) {
    const size_t n = std::max(a.size(), b.size());
    volatile unsigned d = (unsigned)(a.size() != b.size());
    for (size_t i = 0; i < n; i++) d = d | ((unsigned)(unsigned char)(i < a.size() ? a[i] : 0) ^ (unsigned)(unsigned char)(i < b.size() ? b[i] : 0));
    return d == 0;
}

// ------------------------------------------------------------------------------------------------ the page
std::string render_page(std::string_view html, const std::string& nonce, const std::string& token) {
    static const std::string_view kN = "__NC_NONCE__", kT = "__NC_TOKEN__";
    std::string o;
    o.reserve(html.size() + 256);
    while (true) {
        const size_t p = html.find("__NC_");
        o.append(html.substr(0, p));
        if (p == std::string_view::npos) return o;
        html.remove_prefix(p);
        if (html.substr(0, kN.size()) == kN) { o += nonce; html.remove_prefix(kN.size()); }
        else if (html.substr(0, kT.size()) == kT) { o += token; html.remove_prefix(kT.size()); }
        else { o += "__NC_"; html.remove_prefix(5); }
    }
}

std::string page_policy(const std::string& nonce) {
    // style-src-attr: the page has style="" attributes; they cannot load anything (default-src 'none')
    return "default-src 'none'; script-src 'nonce-" + nonce + "'; style-src 'nonce-" + nonce + "'; style-src-attr 'unsafe-inline'; "
           "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
           "require-trusted-types-for 'script'; trusted-types 'none'";
}

// ------------------------------------------------------------------------------------------------ the token file
static std::mutex g_file_mu;
static std::wstring g_file;

static std::wstring user_sid() {
    std::wstring r;
    HANDLE t = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &t)) return r;
    alignas(TOKEN_USER) char b[sizeof(TOKEN_USER) + SECURITY_MAX_SID_SIZE];
    DWORD n = 0;
    LPWSTR s = nullptr;
    if (GetTokenInformation(t, TokenUser, b, sizeof b, &n) && ConvertSidToStringSidW(((TOKEN_USER*)b)->User.Sid, &s)) {
        r = s;
        LocalFree(s);
    }
    CloseHandle(t);
    return r;
}

std::string write_token_file(const std::string& data_dir, const std::string& url, int port, const std::string& token) {
    std::string dir = data_dir + "\\run";
    for (char& c : dir) if (c == '/') c = '\\';
    const std::string path = dir + "\\server-" + std::to_string(port) + ".json";
    if (!make_dirs(dir)) return "cannot create the folder " + dir;
    const std::wstring w = widen_path(path), sid = user_sid();
    if (sid.empty()) return "the Windows account of this process is not known";
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, FALSE};
    // one entry, for this account; nothing inherited from the folder
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW((L"D:P(A;;FA;;;" + sid + L")").c_str(), SDDL_REVISION_1, &sa.lpSecurityDescriptor, nullptr))
        return "cannot make the access list of " + path;
    DeleteFileW(w.c_str());              // left by a server that was killed: a new file, so that the access list is ours
    HANDLE h = CreateFileW(w.c_str(), GENERIC_WRITE, 0, &sa, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    const DWORD e = GetLastError();
    LocalFree(sa.lpSecurityDescriptor);
    if (h == INVALID_HANDLE_VALUE) return "cannot write " + path + " (Windows error " + std::to_string(e) + ")";
    std::string b = "{\"pid\":" + std::to_string(GetCurrentProcessId()) + ",\"port\":" + std::to_string(port) + ",\"url\":";
    hooks::json_str(b, url);
    b += ",\"header\":\"X-NC-Token\",\"token\":\"" + token + "\"}\n";
    DWORD n = 0;
    const bool ok = WriteFile(h, b.data(), (DWORD)b.size(), &n, nullptr) && n == b.size();
    CloseHandle(h);
    if (!ok) { DeleteFileW(w.c_str()); return "cannot write " + path; }
    std::lock_guard<std::mutex> g(g_file_mu);
    g_file = w;
    return "";
}

void remove_token_file() {
    std::lock_guard<std::mutex> g(g_file_mu);
    if (g_file.empty()) return;
    DeleteFileW(g_file.c_str());
    g_file.clear();
}

} // namespace nc::guard
