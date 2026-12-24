// settings.cpp - see settings.h.
#include "settings.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <mutex>

#include "../common/winpath.h"

namespace nc::tools {

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
std::string narrow(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}
bool is_directory(const std::string& path) {
    DWORD a = GetFileAttributesW(widen(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}
bool make_dirs(const std::string& path) {
    if (path.empty()) return false;
    if (is_directory(path)) return true;
    size_t cut = path.find_last_of("\\/");
    if (cut != std::string::npos && cut > 0 && path[cut - 1] != ':') {   // "C:\x": nothing to create above it
        if (!make_dirs(path.substr(0, cut))) return false;
    }
    if (CreateDirectoryW(widen(path).c_str(), nullptr)) return true;
    return GetLastError() == ERROR_ALREADY_EXISTS && is_directory(path);
}
bool read_whole_file(const std::string& path, std::string& out, bool& missing) {
    out.clear();
    missing = false;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int k = 0; k < 10; k++) {
        h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        const DWORD e = h == INVALID_HANDLE_VALUE ? GetLastError() : 0;
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) { missing = true; return false; }
        if (e != ERROR_SHARING_VIOLATION && e != ERROR_LOCK_VIOLATION) break;
        Sleep(30);
    }
    if (h == INVALID_HANDLE_VALUE) return false;
    char b[65536];
    DWORD n = 0;
    BOOL ok;
    while ((ok = ReadFile(h, b, sizeof b, &n, nullptr)) && n) out.append(b, n);
    CloseHandle(h);
    if (!ok) out.clear();
    return ok;
}
bool atomic_write_file(const std::string& path, const std::string& data) {
    std::string tmp = path + ".tmp" + std::to_string(GetCurrentThreadId());
    std::wstring wt = widen(tmp);
    HANDLE h = CreateFileW(wt.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD w = 0;
    bool ok = WriteFile(h, data.data(), (DWORD)data.size(), &w, nullptr) && w == data.size();
    ok = ok && FlushFileBuffers(h);
    CloseHandle(h);
    if (ok) ok = MoveFileExW(wt.c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
    if (!ok) DeleteFileW(wt.c_str());
    return ok;
}
std::string hex64(unsigned long long v) { char b[24]; snprintf(b, sizeof b, "%016llx", v); return b; }
unsigned long long fnv1a64(const void* p, size_t n) {
    unsigned long long h = 0xCBF29CE484222325ull;
    const unsigned char* c = (const unsigned char*)p;
    for (size_t k = 0; k < n; k++) { h ^= c[k]; h *= 0x100000001B3ull; }
    return h;
}
std::string random_id(const char* prefix) {
    // the system's cryptographic generator: whoever knows an approval id can answer it, so it must not be guessable
    typedef BOOLEAN(APIENTRY * GenRandom)(PVOID, ULONG);
    static GenRandom gen = [] {
        HMODULE h = LoadLibraryExW(L"advapi32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return h ? (GenRandom)(void*)GetProcAddress(h, "SystemFunction036") : nullptr;     // RtlGenRandom
    }();
    unsigned char r[12];
    if (!gen || !gen(r, sizeof r)) { fprintf(stderr, "tools: the system random generator is not available\n"); abort(); }
    static const char* hx = "0123456789abcdef";
    std::string s = prefix;
    for (unsigned char c : r) { s += hx[c >> 4]; s += hx[c & 15]; }
    return s;
}

// ------------------------------------------------------------------------------------------------ the object
static bool valid_folder_name(const std::string& n) {
    if (n.empty() || n.size() > 32) return false;
    for (char c : n) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return false;
    return true;
}
static bool valid_host(const std::string& h) {
    if (h.empty() || h.size() > 253) return false;
    for (char c : h) if (!(isalnum((unsigned char)c) || c == '-' || c == '.' || c == ':' || c == '[' || c == ']')) return false;
    return true;
}
static std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

tj::Value Settings::to_json() const {
    using tj::Value;
    Value j = Value::object();
    j.set("version", Value::integer(version));
    j.set("enabled", Value::boolean(enabled));
    Value fs = Value::array();
    for (auto& f : folders) {
        Value o = Value::object();
        o.set("name", Value::string(f.name));
        o.set("path", Value::string(f.path));
        o.set("write", Value::boolean(f.write));
        fs.push(std::move(o));
    }
    j.set("folders", std::move(fs));
    Value web = Value::object();
    web.set("fetch", Value::boolean(web_fetch));
    Value hs = Value::array();
    for (auto& h : allowed_hosts) hs.push(Value::string(h));
    web.set("allowed_hosts", std::move(hs));
    if (!project_hosts.empty()) {
        Value ph = Value::object();
        for (auto& [p, l] : project_hosts) {
            Value a = Value::array();
            for (auto& h : l) a.push(Value::string(h));
            ph.set(p, std::move(a));
        }
        web.set("project_hosts", std::move(ph));
    }
    Value se = Value::object();
    se.set("provider", Value::string(search_provider));
    se.set("url", Value::string(search_url));
    se.set("tool", Value::string(search_tool));
    web.set("search", std::move(se));
    j.set("web", std::move(web));
    Value ex = Value::object();
    ex.set("powershell", Value::boolean(exec_powershell));
    ex.set("python", Value::boolean(exec_python));
    ex.set("scratch_write", Value::boolean(exec_scratch_write));
    ex.set("read_folders", Value::boolean(exec_read_folders));
    ex.set("timeout_s", Value::integer(timeout_s));
    ex.set("memory_mb", Value::integer(memory_mb));
    j.set("exec", std::move(ex));
    Value mt = Value::array();
    for (auto& t : mcp_trusted) mt.push(Value::string(t));
    j.set("mcp_trusted", std::move(mt));
    j.set("audit_content", Value::boolean(audit_content));
    return j;
}
const Folder* Settings::folder(const std::string& name) const {
    for (auto& f : folders) if (f.name == name) return &f;
    return nullptr;
}
bool Settings::host_allowed(const std::string& host) const {
    std::string h = lower(host);
    for (auto& a : allowed_hosts) if (a == h) return true;
    return false;
}
Settings Settings::for_project(const std::string& project) const {
    Settings s = *this;
    if (project.empty()) return s;
    if (auto it = project_hosts.find(project); it != project_hosts.end())
        for (auto& h : it->second) if (!s.host_allowed(h)) s.allowed_hosts.push_back(h);
    return s;
}
bool valid_project_id(const std::string& p) {
    if (p.empty() || p.size() > 64) return false;
    for (char c : p) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return false;
    return true;
}

// A tool folder must not hold the engine's own files: the data folder has the keys of mcp.json, the conversations and
// the tool settings themselves; the program folder has the programs the engine starts. The folders are compared, not only
// their names: //localhost/C$, a second mount point or a subst drive are other names of the same folder.
static bool holds_engine_files(const std::string& path) {
    const std::wstring f = widen(path), d = widen(data_dir());
    wchar_t b[32768];
    std::wstring e(b, GetModuleFileNameW(nullptr, b, 32768));
    e.resize(std::min(e.find_last_of(L'\\'), e.size()));
    const std::wstring ff = winpath::final_folder(f), df = winpath::final_folder(d), ef = winpath::final_folder(e);
    if (ff.empty()) return false;       // it does not exist: refused by the caller
    if (winpath::within(df, ff) || winpath::within(ff, df) || winpath::within(ef, ff)) return true;
    const winpath::FileId fi = winpath::file_id(f), di = winpath::file_id(d), ei = winpath::file_id(e);
    if (winpath::same_or_inside(winpath::chain(d), fi) || winpath::same_or_inside(winpath::chain(e), fi) || winpath::same_or_inside(winpath::chain(f), di)) return true;
    // a share of the very disk that holds those files: the folders above its root cannot be seen, so it is never accepted
    auto network = [](const std::wstring& p) { return p.compare(0, 8, L"\\\\?\\UNC\\") == 0; };
    return network(ff) && fi.ok && ((!network(df) && di.ok && di.volume == fi.volume) || (!network(ef) && ei.ok && ei.volume == fi.volume));
}

bool settings_from_json(const tj::Value& j, Settings& out, std::string& err, bool check_folders) {
    using tj::Value;
    Settings s;
    if (!j.is_obj()) { err = "the settings must be a JSON object"; return false; }
    auto want_bool = [&](const Value& o, const char* k, bool& dst, const char* where) -> bool {
        const Value* v = o.get(k);
        if (!v || v->is_null()) return true;
        if (!v->is_bool()) { err = std::string(where) + k + " must be true or false"; return false; }
        dst = v->b;
        return true;
    };
    auto want_strs = [&](const Value* v, std::vector<std::string>& dst, const char* name, bool hosts) -> bool {
        if (!v || v->is_null()) return true;
        if (!v->is_arr() || v->a.size() > 1000) { err = std::string(name) + " must be an array of strings"; return false; }
        for (auto& x : v->a) {
            if (!x.is_str() || x.s.empty() || x.s.size() > 300) { err = std::string(name) + " must be an array of strings"; return false; }
            std::string t = hosts ? lower(x.s) : x.s;
            if (hosts && !valid_host(t)) { err = "invalid host name in " + std::string(name) + ": " + x.s; return false; }
            bool dup = false;
            for (auto& y : dst) if (y == t) dup = true;
            if (!dup) dst.push_back(t);
        }
        return true;
    };
    if (const Value* v = j.get("version"); v && !v->is_null()) {
        if (!v->is_num() || v->d != 1) { err = "version must be 1"; return false; }
    }
    if (!want_bool(j, "enabled", s.enabled, "")) return false;
    if (const Value* f = j.get("folders"); f && !f->is_null()) {
        if (!f->is_arr() || f->a.size() > 64) { err = "folders must be an array (at most 64)"; return false; }
        for (auto& x : f->a) {
            if (!x.is_obj()) { err = "each folder must be an object"; return false; }
            Folder fo;
            fo.name = x.str_or("name", "");
            fo.path = x.str_or("path", "");
            if (!valid_folder_name(fo.name)) { err = "folder name must match ^[A-Za-z0-9_-]{1,32}$: " + fo.name; return false; }
            if (s.folder(fo.name)) { err = "duplicate folder name: " + fo.name; return false; }
            for (auto& c : fo.path) if (c == '\\') c = '/';
            while (fo.path.size() > 3 && fo.path.back() == '/') fo.path.pop_back();
            bool abs = fo.path.size() >= 3 && isalpha((unsigned char)fo.path[0]) && fo.path[1] == ':' && fo.path[2] == '/';
            abs = abs || (fo.path.size() > 2 && fo.path[0] == '/' && fo.path[1] == '/');
            if (!abs) { err = "folder path must be absolute: " + fo.path; return false; }
            if (check_folders && !is_directory(fo.path)) { err = "folder does not exist: " + fo.path; return false; }
            if (check_folders && holds_engine_files(fo.path)) { err = "this folder holds the program or its data folder, which the tools never open; choose a smaller folder (for a share of this computer, give its path on the drive): " + fo.path; return false; }
            if (!want_bool(x, "write", fo.write, "folders[].")) return false;
            s.folders.push_back(std::move(fo));
        }
    }
    if (const Value* w = j.get("web"); w && !w->is_null()) {
        if (!w->is_obj()) { err = "web must be an object"; return false; }
        if (!want_bool(*w, "fetch", s.web_fetch, "web.")) return false;
        if (!want_strs(w->get("allowed_hosts"), s.allowed_hosts, "web.allowed_hosts", true)) return false;
        if (const Value* ph = w->get("project_hosts"); ph && !ph->is_null()) {
            if (!ph->is_obj() || ph->o.size() > 1000) { err = "web.project_hosts must be an object: project id -> array of host names"; return false; }
            for (auto& [p, l] : ph->o) {
                if (!valid_project_id(p)) { err = "invalid project id in web.project_hosts: " + p.substr(0, 80); return false; }
                std::vector<std::string> hs;
                if (!want_strs(&l, hs, "web.project_hosts", true)) return false;
                if (!hs.empty()) s.project_hosts[p] = std::move(hs);
            }
        }
        if (const Value* se = w->get("search"); se && !se->is_null()) {
            if (!se->is_obj()) { err = "web.search must be an object"; return false; }
            s.search_provider = se->str_or("provider", "none");
            s.search_url = se->str_or("url", "");
            s.search_tool = se->str_or("tool", "");
            if (s.search_provider != "none" && s.search_provider != "searxng" && s.search_provider != "mcp") {
                err = "web.search.provider must be none, searxng or mcp"; return false;
            }
            if (s.search_provider == "searxng") {
                std::string u = lower(s.search_url);
                if (u.rfind("http://", 0) != 0 && u.rfind("https://", 0) != 0) { err = "web.search.url must be an http(s) URL"; return false; }
            }
            if (s.search_provider == "mcp" && s.search_tool.find('/') == std::string::npos) {
                err = "web.search.tool must be \"<server>/<tool>\""; return false;
            }
        }
    }
    if (const Value* e = j.get("exec"); e && !e->is_null()) {
        if (!e->is_obj()) { err = "exec must be an object"; return false; }
        if (!want_bool(*e, "powershell", s.exec_powershell, "exec.")) return false;
        if (!want_bool(*e, "python", s.exec_python, "exec.")) return false;
        if (!want_bool(*e, "scratch_write", s.exec_scratch_write, "exec.")) return false;
        if (!want_bool(*e, "read_folders", s.exec_read_folders, "exec.")) return false;
        s.timeout_s = (int)e->int_or("timeout_s", 30);
        s.memory_mb = (int)e->int_or("memory_mb", 1024);
        if (s.timeout_s < 1 || s.timeout_s > 600) { err = "exec.timeout_s must be 1..600"; return false; }
        if (s.memory_mb < 64 || s.memory_mb > 65536) { err = "exec.memory_mb must be 64..65536"; return false; }
    }
    if (!want_strs(j.get("mcp_trusted"), s.mcp_trusted, "mcp_trusted", false)) return false;
    if (!want_bool(j, "audit_content", s.audit_content, "")) return false;
    out = std::move(s);
    return true;
}

// ------------------------------------------------------------------------------------------------ process state
namespace {
std::mutex g_mu;
std::string g_data_dir;
std::atomic<bool> g_switch{true};
bool g_loaded = false;
Settings g_settings;
std::string g_load_error;

std::string settings_path_locked() {
    std::string d = g_data_dir.empty() ? default_data_dir() : g_data_dir;
    return d + "\\tools.json";
}
void load_locked() {
    if (g_loaded) return;
    g_loaded = true;
    g_settings = Settings();
    g_load_error.clear();
    std::string path = settings_path_locked();
    std::wstring wp = widen(path);
    HANDLE h;
    DWORD e = 0;
    for (int k = 0; k < 10; k++) {              // a backup or a scan may hold the file for a moment
        h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        e = h == INVALID_HANDLE_VALUE ? GetLastError() : 0;
        if (e != ERROR_SHARING_VIOLATION && e != ERROR_LOCK_VIOLATION) break;
        Sleep(30);
    }
    if (e && e != ERROR_FILE_NOT_FOUND && e != ERROR_PATH_NOT_FOUND) {
        g_settings.enabled = false;             // never the defaults over settings that are only out of reach; asked again at the next use
        g_load_error = "cannot open tools.json (error " + std::to_string(e) + "): another program may hold it";
        g_loaded = false;
        return;
    }
    if (h == INVALID_HANDLE_VALUE) {
        // first use: write the defaults
        std::string dir = path.substr(0, path.find_last_of('\\'));
        make_dirs(dir);
        atomic_write_file(path, g_settings.to_json().dump() + "\n");
        return;
    }
    std::string text;
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    if (sz.QuadPart > (8 << 20)) { CloseHandle(h); g_load_error = "tools.json is larger than 8 MB"; g_settings.enabled = false; return; }
    text.resize((size_t)sz.QuadPart);
    DWORD rd = 0;
    bool ok = text.empty() || (ReadFile(h, text.data(), (DWORD)text.size(), &rd, nullptr) && rd == text.size());
    CloseHandle(h);
    tj::Value j;
    std::string err;
    if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);        // saved by an editor as "UTF-8 with BOM"
    if (!ok) err = "cannot read tools.json";
    else if (!tj::parse(text, j, err)) err = "tools.json is not valid JSON: " + err;
    else if (!settings_from_json(j, g_settings, err, false)) err = "tools.json: " + err;
    if (!err.empty()) {
        g_settings = Settings();
        g_settings.enabled = false;
        g_load_error = err;
    }
}
bool store_locked(const Settings& s, std::string& err) {
    std::string path = settings_path_locked();
    make_dirs(path.substr(0, path.find_last_of('\\')));
    if (!atomic_write_file(path, s.to_json().dump() + "\n")) { err = "cannot write tools.json"; return false; }
    g_settings = s;
    g_load_error.clear();
    return true;
}
} // namespace

std::string default_data_dir() {
    wchar_t buf[32768];
    DWORD n = GetModuleFileNameW(nullptr, buf, 32768);
    std::string exe = narrow(std::wstring(buf, n));
    size_t cut = exe.find_last_of("\\/");
    std::string d = cut == std::string::npos ? std::string(".") : exe.substr(0, cut);
    size_t c2 = d.find_last_of("\\/");
    std::string leaf = c2 == std::string::npos ? d : d.substr(c2 + 1);
    if (lower(leaf) == "build" && c2 != std::string::npos) d = d.substr(0, c2);
    return d + "\\data";
}
std::string data_dir() {
    std::lock_guard<std::mutex> g(g_mu);
    return g_data_dir.empty() ? default_data_dir() : g_data_dir;
}
void set_data_dir(const std::string& dir) {
    std::lock_guard<std::mutex> g(g_mu);
    g_data_dir = dir;
    for (auto& c : g_data_dir) if (c == '/') c = '\\';
    while (g_data_dir.size() > 3 && g_data_dir.back() == '\\') g_data_dir.pop_back();
    if (!g_data_dir.empty()) {      // absolute: the sandbox compares and grants full paths only
        wchar_t b[4096];
        DWORD n = GetFullPathNameW(widen(g_data_dir).c_str(), 4096, b, nullptr);
        if (n && n < 4096) g_data_dir = narrow(std::wstring(b, n));
    }
    g_loaded = false;
}
bool tools_switch() { return g_switch.load(); }
void set_tools_switch(bool on) { g_switch.store(on); }

Settings settings_get() {
    std::lock_guard<std::mutex> g(g_mu);
    load_locked();
    return g_settings;
}
std::string load_error() {
    std::lock_guard<std::mutex> g(g_mu);
    load_locked();
    return g_load_error;
}
bool settings_put(const tj::Value& j, Settings& stored, std::string& err) {
    Settings s;
    if (!settings_from_json(j, s, err, true)) return false;
    std::lock_guard<std::mutex> g(g_mu);
    load_locked();
    if (!store_locked(s, err)) return false;
    stored = s;
    return true;
}
bool settings_allow_host(const std::string& host, const std::string& project, std::string& err) {
    std::lock_guard<std::mutex> g(g_mu);
    load_locked();
    if (!g_load_error.empty()) { err = g_load_error; return false; }
    Settings s = g_settings;
    std::string h = lower(host);
    if (!valid_host(h)) { err = "invalid host"; return false; }
    if (s.for_project(project).host_allowed(h)) return true;
    if (project.empty()) s.allowed_hosts.push_back(h);
    else if (!valid_project_id(project)) { err = "invalid project id"; return false; }
    else s.project_hosts[project].push_back(h);
    return store_locked(s, err);
}
bool settings_trust_tool(const std::string& tool, std::string& err) {
    std::lock_guard<std::mutex> g(g_mu);
    load_locked();
    if (!g_load_error.empty()) { err = g_load_error; return false; }
    Settings s = g_settings;
    for (auto& t : s.mcp_trusted) if (t == tool) return true;
    s.mcp_trusted.push_back(tool);
    return store_locked(s, err);
}
void settings_reset_cache() {
    std::lock_guard<std::mutex> g(g_mu);
    g_loaded = false;
}

} // namespace nc::tools
