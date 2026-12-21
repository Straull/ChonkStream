// pin.cpp - see pin.h.
#include "pin.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <mutex>

#include "../net/egress.h"
#include "../net/egress_text.h"
#include "../tools/exec.h"
#include "../tools/settings.h"
#include "../tools/taint.h"

namespace nc::mcp {

namespace {

constexpr size_t kMaxDescription = 4000;                // characters of a description the model may see

std::string lower(std::string s) { for (auto& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c + 32); return s; }
std::wstring lower_w(std::wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); return s; }
std::wstring back_slashes(std::wstring p) { for (auto& c : p) if (c == L'/') c = L'\\'; return p; }
std::wstring folder_of(const std::wstring& p) { size_t k = p.find_last_of(L"\\/"); return k == std::wstring::npos ? std::wstring() : p.substr(0, k); }
bool is_file(const std::wstring& p) { DWORD a = GetFileAttributesW(p.c_str()); return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY); }
bool is_dir(const std::wstring& p) { DWORD a = GetFileAttributesW(p.c_str()); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }
bool absolute(const std::wstring& p) { return (p.size() > 3 && p[1] == L':' && (p[2] == L'\\' || p[2] == L'/')) || (p.size() > 2 && p[0] == L'\\' && p[1] == L'\\'); }
std::string ext_of(const std::string& p) {
    size_t s = p.find_last_of("\\/"), d = p.find_last_of('.');
    return d == std::string::npos || (s != std::string::npos && d < s) ? "" : lower(p.substr(d + 1));
}
bool one_of(const std::string& w, const char* list) {    // words separated by one space
    if (w.empty() || w.find(' ') != std::string::npos) return false;
    return (" " + std::string(list) + " ").find(" " + w + " ") != std::string::npos;
}
// "C:\x\npx.cmd" -> "npx"
std::string stem(std::string s) {
    size_t k = s.find_last_of("\\/");
    if (k != std::string::npos) s.erase(0, k + 1);
    s = lower(s);
    if (one_of(ext_of(s), "exe cmd bat com ps1 js mjs cjs py")) s.erase(s.find_last_of('.'));
    return s;
}
bool is_interpreter(const std::string& st) {
    return st.rfind("python", 0) == 0 ||
           one_of(st, "py pyw node nodejs deno bun powershell pwsh cmd java javaw ruby perl php bash sh wsl dotnet wscript cscript lua rscript tsx ts-node");
}
bool is_shell(const std::string& st) { return one_of(st, "cmd powershell pwsh bash sh wsl zsh"); }
bool code_ext(const std::string& e) {
    return one_of(e, "js mjs cjs ts mts cts jsx tsx py pyw pyz pyc ps1 psm1 bat cmd exe com dll jar rb pl php sh lua wasm zip whl tgz vbs wsf r");
}

// ------------------------------------------------------------------------------------------------ SHA-256
struct Sha {
    BCRYPT_ALG_HANDLE a = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    bool ok = false;
    Sha() { ok = BCryptOpenAlgorithmProvider(&a, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 && BCryptCreateHash(a, &h, nullptr, 0, nullptr, 0, 0) == 0; }
    ~Sha() { if (h) BCryptDestroyHash(h); if (a) BCryptCloseAlgorithmProvider(a, 0); }
    void add(const void* p, size_t n) { ok = ok && (n == 0 || BCryptHashData(h, (PUCHAR)p, (ULONG)n, 0) == 0); }
    std::string hex() {
        unsigned char d[32];
        if (!ok || BCryptFinishHash(h, d, sizeof d, 0) != 0) return "";
        static const char* hx = "0123456789abcdef";
        std::string s;
        for (unsigned char c : d) { s += hx[c >> 4]; s += hx[c & 15]; }
        return s;
    }
};
bool hash_file(const std::wstring& path, FileLocks& locks, std::string& hex, std::string& err) {
    // nobody can write, replace or delete the file while the handle is open: what is hashed is what is started
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot read " + tools::narrow(path) + " to check it (error " + std::to_string(GetLastError()) + "): another program may be writing it";
        return false;
    }
    locks.h.push_back(h);
    Sha s;
    std::vector<char> b(1 << 20);
    DWORD n = 0;
    BOOL ok;
    while ((ok = ReadFile(h, b.data(), (DWORD)b.size(), &n, nullptr)) && n) s.add(b.data(), n);
    hex = ok ? s.hex() : "";
    if (hex.empty()) { err = "cannot compute the hash of " + tools::narrow(path); return false; }
    return true;
}
std::string read_text(const std::wstring& path, size_t max) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return "";
    std::string t(max, '\0');
    DWORD n = 0;
    if (!ReadFile(h, t.data(), (DWORD)max, &n, nullptr)) n = 0;
    CloseHandle(h);
    t.resize(n);
    t.erase(std::remove(t.begin(), t.end(), '\0'), t.end());       // UTF-16 text becomes readable for the word list
    return t;
}

// ------------------------------------------------------------------------------------------------ package runners
struct Runner { const char* name; const char* subs; int family; };       // subs "": always; family 1 npm, 2 Python, 0 other
const Runner kRunners[] = {
    {"npx", "", 1}, {"pnpx", "", 1}, {"bunx", "", 1}, {"npx-cli", "", 1}, {"npm", "exec x init create install i ci add update", 1},
    {"npm-cli", "exec x init create install i ci add update", 1}, {"pnpm", "dlx exec create install i add", 1},
    {"yarn", "dlx create add install", 1}, {"yarnpkg", "dlx create add install", 1}, {"corepack", "npm npx pnpm yarn", 1}, {"bun", "x create add install", 1},
    {"uvx", "", 2}, {"uv", "run tool x pip sync", 2}, {"pipx", "run install", 2}, {"pip", "install download", 2}, {"pip3", "install download", 2},
    {"dnx", "", 0}, {"go", "run install get", 0}, {"cargo", "install run", 0}, {"docker", "run pull compose", 0}, {"podman", "run pull compose", 0},
    {"gem", "install exec", 0}, {"git", "clone pull fetch", 0}, {"winget", "install", 0}, {"choco", "install", 0}, {"scoop", "install", 0},
};
const Runner* runner_at(const std::vector<std::string>& t, size_t i, size_t* sub) {
    std::string s = stem(t[i]);
    for (auto& r : kRunners) {
        if (s != r.name) continue;
        *sub = i;
        if (!*r.subs) return &r;
        for (size_t k = i + 1, seen = 0; k < t.size() && seen < 2; k++) {        // the subcommand; an option may have a value
            if (t[k].empty() || t[k][0] == '-') continue;
            std::string w = lower(t[k]);
            if (one_of(w, r.subs)) { *sub = k; return &r; }
            if (one_of(w, "run start test")) break;
            seen++;
        }
    }
    return nullptr;
}
std::string runner_text(const std::vector<std::string>& t, size_t i, size_t sub, const Runner& r) {
    std::string cmd = stem(t[i]), pkg;
    if (sub != i) cmd += " " + lower(t[sub]);
    for (size_t k = sub + 1; k < t.size() && pkg.empty(); k++) if (!t[k].empty() && t[k][0] != '-') pkg = t[k].substr(0, 120);
    // "name@1.2.3" (npm; the name may start with '@') or "name==1.2.3" (Python)
    std::string name = pkg, ver;
    if (size_t e = pkg.find("=="); e != std::string::npos) { name = pkg.substr(0, e); ver = pkg.substr(e + 2); }
    else if (size_t a = pkg.find('@', 1); a != std::string::npos) { name = pkg.substr(0, a); ver = pkg.substr(a + 1); }
    bool exact = !ver.empty() && isdigit((unsigned char)ver[0]) && ver.find('.') != std::string::npos && ver.find_first_of("*xX^~<> ") == std::string::npos;
    std::string o = "this command downloads code when it starts (\"" + cmd + (pkg.empty() ? "" : " " + pkg) + "\"), so what you approve would not be what runs the next time. ";
    if (r.family)
        o += exact ? "The version is fixed, but the files are still fetched at the start and cannot be checked. "
                   : "It names no exact version: whatever is published next would run. ";
    if (name.empty() || (name[0] != '@' && name.find_first_of("\\/:") != std::string::npos)) name = "the-package";
    std::string leaf = name.substr(name.find_last_of('/') == std::string::npos ? 0 : name.find_last_of('/') + 1), want = exact ? ver : "1.2.3";
    if (r.family == 1)
        o += "To pin it, install one exact version yourself in a folder of its own, for example: npm install --prefix C:/tools/" + leaf + " " + name + "@" + want +
             " - then give the installed file in mcp.json: \"command\":\"node\",\"args\":[\"C:/tools/" + leaf + "/node_modules/" + name + "/<its main file>.js\"].";
    else if (r.family == 2)
        o += "To pin it, install one exact version yourself in a folder of its own, for example: python -m pip install --target C:/tools/" + leaf + " " + name + "==" + want +
             " - then give the installed script in mcp.json: \"command\":\"python\",\"args\":[\"C:/tools/" + leaf + "/<its main file>.py\"].";
    else o += "To pin it, install one exact version yourself in a folder of its own, and give the installed program in \"command\" of mcp.json.";
    return o + " Its files are then recorded in mcp.lock, and a change is shown to you.";
}
std::vector<std::string> words(const std::string& s, const char* seps) {
    std::vector<std::string> v;
    std::string w;
    for (char c : s) {
        if ((unsigned char)c <= ' ' || strchr(seps, c)) { if (!w.empty()) v.push_back(w); w.clear(); }
        else w += c;
    }
    if (!w.empty()) v.push_back(w);
    return v;
}
bool from_base64_utf16(const std::string& s, std::string& out) {
    std::wstring w;
    unsigned v = 0;
    int bits = 0, half = -1;
    for (char c : s) {
        int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
        if (c == '=') break;
        if (d < 0) return false;
        v = v << 6 | (unsigned)d;
        if ((bits += 6) < 8) continue;
        bits -= 8;
        int b = (int)(v >> bits & 255);
        if (half < 0) half = b; else { w += (wchar_t)(half | b << 8); half = -1; }
    }
    out = tools::narrow(w);
    return !w.empty();
}
const char* kShellSeps = ";|&(){}\"'`,=<>$";
// downloads: also refuse the usual download commands (a command line; in a script file they may belong to its work)
std::string shell_refusal(const std::string& text, bool downloads) {
    for (size_t p = 0; p < text.size();) {               // line by line; a comment line is skipped
        size_t e = std::min(text.find('\n', p), text.size());
        std::vector<std::string> t = words(text.substr(p, e - p), kShellSeps);
        p = e + 1;
        if (t.empty() || t[0][0] == '#' || t[0].rfind("::", 0) == 0 || one_of(lower(t[0]), "rem @rem")) continue;
        for (size_t i = 0; i < t.size(); i++) {
            if (t[i].size() > 1 && t[i][0] == '@') t[i].erase(0, 1);
            size_t sub = 0;
            if (const Runner* r = runner_at(t, i, &sub)) return runner_text(t, i, sub, *r);
            if (!downloads) continue;
            std::string w = lower(t[i]);
            for (const char* d : {"downloadstring", "downloadfile", "downloaddata", "openread", "webclient"}) if (w.find(d) != std::string::npos) w = "webclient";
            if (one_of(stem(w), "curl wget iwr irm invoke-webrequest invoke-restmethod webclient start-bitstransfer bitsadmin certutil"))
                return "this command line downloads something when it starts (\"" + t[i].substr(0, 80) + "\"), so what you approve would not be what runs the next time. "
                       "Download the program yourself, put it in a folder of its own, and start that file from mcp.json. Its hash is then recorded in mcp.lock.";
        }
    }
    return "";
}

// ------------------------------------------------------------------------------------------------ JSON helpers
tj::Value sorted(const tj::Value& v) {
    tj::Value r = v;
    for (auto& x : r.a) x = sorted(x);
    for (auto& [k, x] : r.o) x = sorted(x);
    std::sort(r.o.begin(), r.o.end(), [](auto& a, auto& b) { return a.first < b.first; });
    return r;
}
void each_string(tj::Value& v, const std::function<void(std::string&)>& f) {
    if (v.is_str()) f(v.s);
    for (auto& x : v.a) each_string(x, f);
    for (auto& [k, x] : v.o) { f(k); each_string(x, f); }
}
// for people: indented, with < > & as they are (the JSON around it is escaped)
void pretty(const tj::Value& v, std::string& o, size_t ind) {
    auto plain = [&](const std::string& s) {
        std::string q = tj::quoted(s);
        static const char* const kEsc[3][2] = {{"\\u003c", "<"}, {"\\u003e", ">"}, {"\\u0026", "&"}};
        for (auto& x : kEsc)
            for (size_t p = 0; (p = q.find(x[0], p)) != std::string::npos; p++)
                if (q[p - 1] != '\\') q.replace(p, 6, x[1]);
        o += q;
    };
    if (v.is_str()) { plain(v.s); return; }
    bool flat = true;
    for (auto& x : v.a) flat = flat && !x.is_arr() && !x.is_obj();
    if (v.is_arr() && flat) {
        o += '[';
        for (size_t k = 0; k < v.a.size(); k++) { if (k) o += ", "; pretty(v.a[k], o, 0); }
        o += ']';
        return;
    }
    if (!(v.is_obj() || v.is_arr()) || (v.is_obj() && v.o.empty())) { v.dump(o); return; }
    std::string pad(ind + 2, ' ');
    o += v.is_obj() ? "{\n" : "[\n";
    size_t n = v.is_obj() ? v.o.size() : v.a.size();
    for (size_t k = 0; k < n; k++) {
        o += pad;
        if (v.is_obj()) { plain(v.o[k].first); o += ": "; pretty(v.o[k].second, o, ind + 2); }
        else pretty(v.a[k], o, ind + 2);
        o += k + 1 < n ? ",\n" : "\n";
    }
    o += std::string(ind, ' ') + (v.is_obj() ? "}" : "]");
}
std::string pretty_schema(const std::string& json) {
    tj::Value v;
    std::string e, o;
    if (!tj::parse(json, v, e)) return json;
    pretty(v, o, 0);
    return o;
}
// Takes the free text out of a JSON schema. names: the members of v are names chosen by the server, not keywords.
void take_text(tj::Value& v, const std::string& where, bool names, std::string& out) {
    for (auto& x : v.a) take_text(x, where, false, out);
    std::vector<std::pair<std::string, tj::Value>> keep;
    for (auto& [k, x] : v.o) {
        if (names) {
            take_text(x, where.empty() ? k : where + "." + k, false, out);
            keep.emplace_back(k, std::move(x));
        } else if (one_of(k, "type enum const default required format pattern $ref $id $schema minimum maximum exclusiveMinimum exclusiveMaximum minLength "
                             "maxLength minItems maxItems minProperties maxProperties multipleOf uniqueItems nullable readOnly writeOnly deprecated")) {
            keep.emplace_back(k, std::move(x));
        } else if (one_of(k, "properties patternProperties $defs definitions dependentSchemas")) {
            take_text(x, where, true, out);
            keep.emplace_back(k, std::move(x));
        } else if (one_of(k, "items prefixItems additionalItems additionalProperties unevaluatedProperties unevaluatedItems anyOf oneOf allOf not if then "
                             "else contains propertyNames")) {
            take_text(x, where, false, out);
            keep.emplace_back(k, std::move(x));
        } else if (!x.is_null() && !x.is_bool() && !(x.is_str() && x.s.empty()))
            out += "\n- " + (where.empty() ? std::string("(all)") : where) + (k == "description" ? "" : " (" + k + ")") + ": " + (x.is_str() ? x.s : x.dump());
    }
    v.o = std::move(keep);
}

std::string joined(const std::vector<std::string>& v) {
    std::string o;
    for (auto& x : v) o += (o.empty() ? "" : ", ") + x;
    return o.empty() ? "none" : o;
}
std::string arg_lines(const std::vector<std::string>& v) {
    std::string o;
    for (auto& x : v) o += (o.empty() ? "" : "\n") + x;
    return o.empty() ? "(none)" : o;
}
std::string lock_path() { return tools::data_dir() + "\\mcp.lock"; }
std::mutex& lock_mu() { static std::mutex m; return m; }

tj::Value str_array(const std::vector<std::string>& v) { tj::Value a = tj::Value::array(); for (auto& x : v) a.push(tj::Value::string(x)); return a; }
bool get_strings(const tj::Value& v, const char* k, std::vector<std::string>& out) {
    const tj::Value* a = v.get(k);
    if (!a || !a->is_arr()) return false;
    for (auto& x : a->a) { if (!x.is_str()) return false; out.push_back(x.s); }
    return true;
}
std::string tools_hash(const std::vector<PinnedTool>& ts) {
    std::string s;
    for (auto& t : ts) s += t.sha256 + "\n";
    return sha256_hex(s.data(), s.size());
}
tj::Value to_json(const Pin& p) {
    tj::Value v = tj::Value::object();
    auto S = [](tj::Value& o, const char* k, const std::string& s) { o.set(k, tj::Value::string(s)); };
    v.set("approved", tj::Value::integer(p.approved));
    if (p.http) S(v, "url", p.url);
    else {
        S(v, "command", p.command);
        v.set("args", str_array(p.args));
        S(v, "program", p.program);
        S(v, "program_sha256", p.program_sha256);
        tj::Value fs = tj::Value::array();
        for (auto& f : p.files) { tj::Value x = tj::Value::object(); S(x, "path", f.path); S(x, "sha256", f.sha256); fs.push(x); }
        v.set("files", fs);
        S(v, "access", p.access);
    }
    v.set("names", str_array(p.names));
    S(v, "marker", p.marker);
    S(v, "tools_sha256", tools_hash(p.tools));
    tj::Value ts = tj::Value::array();
    for (auto& t : p.tools) {
        tj::Value x = tj::Value::object();
        S(x, "name", t.name);
        S(x, "description", t.description);
        S(x, "schema", t.schema);
        S(x, "sha256", t.sha256);
        ts.push(x);
    }
    v.set("tools", ts);
    return v;
}
bool from_json(const tj::Value& v, Pin& p) {             // strict: a member that is missing or of another type approves nothing
    auto S = [](const tj::Value& o, const char* k, std::string& s) { const tj::Value* x = o.get(k); if (!x || !x->is_str()) return false; s = x->s; return true; };
    if (!v.is_obj()) return false;
    p.http = v.get("url") != nullptr;
    p.approved = v.int_or("approved", 0);
    if (!get_strings(v, "names", p.names) || !S(v, "marker", p.marker)) return false;
    if (p.http) { if (!S(v, "url", p.url)) return false; }
    else {
        if (!S(v, "command", p.command) || !get_strings(v, "args", p.args) || !S(v, "program", p.program) || !S(v, "program_sha256", p.program_sha256) ||
            !S(v, "access", p.access)) return false;
        const tj::Value* fs = v.get("files");
        if (!fs || !fs->is_arr()) return false;
        for (auto& x : fs->a) { PinnedFile f; if (!S(x, "path", f.path) || !S(x, "sha256", f.sha256)) return false; p.files.push_back(f); }
    }
    const tj::Value* ts = v.get("tools");
    std::string all;
    if (!ts || !ts->is_arr() || !S(v, "tools_sha256", all)) return false;
    for (auto& x : ts->a) {
        PinnedTool t;
        if (!S(x, "name", t.name) || !S(x, "description", t.description) || !S(x, "schema", t.schema) || !S(x, "sha256", t.sha256)) return false;
        p.tools.push_back(std::move(t));
    }
    return tools_hash(p.tools) == all;
}
// 1 read, 0 absent, -1 unreadable. The caller holds lock_mu().
int read_lock(tj::Value& servers) {
    servers = tj::Value::object();
    HANDLE h = CreateFileW(tools::widen(lock_path()).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) { DWORD e = GetLastError(); return e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? 0 : -1; }
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    std::string t, err;
    DWORD n = 0;
    bool ok = sz.QuadPart > 0 && sz.QuadPart < (512ll << 20);
    if (ok) { t.resize((size_t)sz.QuadPart); ok = ReadFile(h, t.data(), (DWORD)t.size(), &n, nullptr) && n == t.size(); }
    CloseHandle(h);
    tj::Value j;
    if (!ok || !tj::parse(t, j, err) || j.int_or("version", 0) != 1) return -1;
    const tj::Value* s = j.get("servers");
    if (!s || !s->is_obj()) return -1;
    servers = *s;
    return 1;
}

} // namespace

FileLocks::~FileLocks() { for (void* x : h) CloseHandle((HANDLE)x); }

std::string sha256_hex(const void* p, size_t n) { Sha s; s.add(p, n); return s.hex(); }

// ------------------------------------------------------------------------------------------------ the command
std::vector<std::wstring> code_files(const ServerConf& c, const std::wstring& exe) {
    std::vector<std::wstring> out;
    bool interp = is_interpreter(stem(tools::narrow(exe))), first = true;
    for (auto& a : c.args) {
        std::string s = a;
        bool option = !s.empty() && s[0] == '-';
        if (option) { size_t e = s.find('='); if (e == std::string::npos) continue; s.erase(0, e + 1); }
        std::wstring w = back_slashes(tools::widen(s));
        if (!absolute(w) || !is_file(w)) continue;
        bool take = code_ext(ext_of(s)) || (interp && first && !option);        // "node C:/tools/x/server" has no extension
        if (!option) first = false;
        if (take && std::find(out.begin(), out.end(), w) == out.end()) out.push_back(w);
    }
    return out;
}

bool code_folders(const ServerConf& c, const std::wstring& exe, std::vector<std::wstring>& out, std::string& err) {
    out.clear();
    auto add = [&](const std::wstring& file, const std::wstring& dir) {
        if (tools::readable_by_app_packages(dir)) return true;
        if (tools::personal_folder(dir) || dir.size() < 3) {
            err = "the program " + tools::narrow(file) + " lies directly in a personal folder or at the top of a drive, which the sandbox does not open: move it to a folder of its own";
            return false;
        }
        if (std::find(out.begin(), out.end(), dir) == out.end()) out.push_back(dir);
        return true;
    };
    if (!add(exe, folder_of(back_slashes(exe)))) return false;
    for (auto& f : code_files(c, exe)) {
        std::wstring dir = folder_of(f), low = lower_w(f);
        if (size_t k = low.find(L"\\node_modules\\"); k != std::wstring::npos) dir = f.substr(0, k + 13);       // the packages it needs are its siblings
        else {
            std::wstring d = dir;
            for (int k = 0; k < 4 && d.size() > 2 && !tools::personal_folder(d); k++, d = folder_of(d))
                if (is_file(d + L"\\package.json") || is_file(d + L"\\pyproject.toml")) { dir = d; break; }
        }
        if (!add(f, dir)) return false;
    }
    return true;
}

std::vector<std::string> pin_notes(const ServerConf& c, const std::wstring& exe) {
    std::vector<std::string> n;
    if (c.http) {
        n.push_back("Checked at each start: the address and the tools. The program behind the address cannot be checked: its owner can change it at any time.");
        return n;
    }
    std::string e = ext_of(tools::narrow(exe));
    if (is_interpreter(stem(tools::narrow(exe))))
        for (size_t k = 0; k < c.args.size(); k++) {
            std::wstring w = back_slashes(tools::widen(c.args[k]));
            if (c.args[k] == "-m" && k + 1 < c.args.size())
                n.push_back("The module \"" + c.args[k + 1].substr(0, 100) + "\" is looked up at each start: a change of its code is not noticed. Give the path of its script instead.");
            else if (k == 0 && absolute(w) && is_dir(w))
                n.push_back("The program is given as a folder: a change of the code in it is not noticed. Give the path of its main file instead.");
        }
    if (e == "cmd" || e == "bat") n.push_back("A batch file is checked itself, not the programs it starts.");
    n.push_back("Checked at each start: the program, the code files named on its command line, its access and its tools. Not checked: the other files "
                "it loads, and what it answers.");
    return n;
}

std::string download_refusal(const ServerConf& c, const std::wstring& exe) {
    std::vector<std::string> t = {c.command};
    t.insert(t.end(), c.args.begin(), c.args.end());
    auto run = [&](size_t i) { size_t sub = 0; const Runner* r = runner_at(t, i, &sub); return r ? runner_text(t, i, sub, *r) : std::string(); };
    if (std::string s = run(0); !s.empty()) return s;
    std::string st = stem(exe.empty() ? c.command : tools::narrow(exe));
    if (is_shell(st)) {
        std::string line;
        for (size_t k = 0; k < c.args.size(); k++) {
            std::string a = lower(c.args[k]);
            if (!a.empty() && a[0] == '/') a[0] = '-';
            if ((st == "powershell" || st == "pwsh") && a.size() > 1 && (std::string("-encodedcommand").rfind(a, 0) == 0 || a == "-ec")) {
                std::string d;
                if (k + 1 >= c.args.size() || !from_base64_utf16(c.args[k + 1], d)) return "the encoded command in \"args\" cannot be read, so it cannot be checked. Put the script in a file and use -File.";
                if (std::string s = shell_refusal(d, true); !s.empty()) return s;
                k++;
                continue;
            }
            line += c.args[k] + " ";
        }
        if (std::string s = shell_refusal(line, true); !s.empty()) return s;
    }
    bool positional = false;
    for (size_t i = 1; i < t.size(); i++) {
        if (one_of(stem(t[i]), "npx npx-cli npm-cli pnpx bunx uvx dnx") || (t[i - 1] == "-m" && is_interpreter(st)))      // also behind a wrapper
            if (std::string x = run(i); !x.empty()) return x;
        if (t[i].empty() || t[i][0] == '-' || (i == 1 && t[i] == "run")) continue;
        std::string l = lower(t[i]);
        if (!positional && is_interpreter(st) && (l.rfind("http://", 0) == 0 || l.rfind("https://", 0) == 0 || l.rfind("npm:", 0) == 0 || l.rfind("jsr:", 0) == 0))
            return "the program is given by an address (" + t[i].substr(0, 200) + "), which can return other code the next time. Download it yourself to a folder of its own and give the "
                   "path of the file. Its hash is then recorded in mcp.lock.";
        positional = true;
    }
    // a small script may only be a door to a package runner
    std::vector<std::wstring> scripts = code_files(c, exe);
    scripts.push_back(exe);
    for (auto& f : scripts)
        if (one_of(ext_of(tools::narrow(f)), "cmd bat ps1 psm1 sh"))
            if (std::string s = shell_refusal(read_text(f, 1 << 20), false); !s.empty()) return "in " + tools::narrow(f) + ": " + s;
    return "";
}

bool make_pin(const ServerConf& c, const std::wstring& exe, Pin& p, FileLocks& locks, std::string& err) {
    p = Pin();
    p.http = c.http;
    for (auto& [k, v] : c.http ? c.headers : c.env) p.names.push_back(k);
    std::sort(p.names.begin(), p.names.end());
    if (c.http) { p.url = c.url; return true; }
    p.command = c.command;
    p.args = c.args;
    p.program = tools::narrow(exe);
    if (!hash_file(exe, locks, p.program_sha256, err)) return false;
    for (auto& f : code_files(c, exe)) {
        PinnedFile x;
        x.path = tools::narrow(f);
        if (!hash_file(f, locks, x.sha256, err)) return false;
        p.files.push_back(std::move(x));
    }
    p.access = std::string("network: ") + (c.network ? "yes" : "no") + "; writes in its own temporary folder: " + (c.write || c.network ? "yes" : "no") + "; folders it reads: " +
               joined(c.folders) + (c.network && !c.folders.empty() ? (c.folders_with_network ? " (although it has the network)" : " (not given, because it has the network)") : "") +
               (c.cwd.empty() ? "" : "; cwd: " + c.cwd) + (c.network ? "; allowed_hosts: " + joined(c.allowed_hosts) : "");
    return true;
}

PinnedTool pin_tool(const std::string& name, const std::string& description, const tj::Value& schema) {
    PinnedTool t;
    t.name = name;
    tj::Value s = sorted(schema);
    std::string raw = tj::quoted(name) + "\n" + tj::quoted(description) + "\n" + s.dump();
    t.sha256 = sha256_hex(raw.data(), raw.size());
    auto clean = [&](std::string& x) { size_t n = 0; x = net::strip_hidden_chars(tj::utf8_sanitize(x), &n); t.hidden += n; };
    t.description = description;
    clean(t.description);
    if (size_t cut = tj::utf8_prefix(t.description, kMaxDescription); cut < t.description.size()) t.description = t.description.substr(0, cut) + " [...]";
    each_string(s, clean);
    t.schema = s.dump();
    return t;
}

// ------------------------------------------------------------------------------------------------ the lock file
int lock_find(const std::string& server, Pin& out) {
    std::lock_guard<std::mutex> g(lock_mu());
    tj::Value s;
    int st = read_lock(s);
    if (st != 1) return st;
    const tj::Value* v = s.get(server);
    if (!v) return 0;
    out = Pin();
    return from_json(*v, out) ? 1 : -1;
}
bool lock_store(const std::string& server, const Pin& p, std::string& err) {
    std::lock_guard<std::mutex> g(lock_mu());
    tj::Value s;
    read_lock(s);                                        // an unreadable file approves nothing: it is replaced
    s.set(server, to_json(p));
    std::string o = "{\"version\":1,\"servers\":{";
    for (size_t k = 0; k < s.o.size(); k++) o += std::string(k ? "," : "") + "\n" + tj::quoted(s.o[k].first) + ":" + s.o[k].second.dump();
    if (!tools::atomic_write_file(lock_path(), o + "\n}}\n")) { err = "mcp.lock could not be written in the data folder"; return false; }
    return true;
}

// ------------------------------------------------------------------------------------------------ the diff
std::vector<Change> compare_config(const Pin& a, const Pin& b) {
    std::vector<Change> o;
    auto diff = [&](const char* what, const std::string& x, const std::string& y) { if (x != y) o.push_back({what, x, y}); };
    if (a.http != b.http) {
        auto kind = [](const Pin& p) { return p.http ? "over HTTP: " + p.url : "local program: " + p.program; };
        o.push_back({"kind of server", kind(a), kind(b)});
        return o;
    }
    if (b.http) { diff("address", a.url, b.url); diff("names of the headers", joined(a.names), joined(b.names)); return o; }
    diff("command", a.command, b.command);
    diff("arguments", arg_lines(a.args), arg_lines(b.args));
    diff("path of the program", a.program, b.program);
    if (a.program == b.program) diff("content of the program file (SHA-256)", a.program_sha256, b.program_sha256);
    std::map<std::string, std::string> fa, fb;
    for (auto& f : a.files) fa[f.path] = f.sha256;
    for (auto& f : b.files) fb[f.path] = f.sha256;
    for (auto& [p, h] : fb) {
        auto it = fa.find(p);
        if (it == fa.end()) o.push_back({"new code file " + p + " (SHA-256)", "", h});
        else if (it->second != h) o.push_back({"content of the code file " + p + " (SHA-256)", it->second, h});
    }
    for (auto& [p, h] : fa) if (!fb.count(p)) o.push_back({"code file no longer used: " + p + " (SHA-256)", h, ""});
    diff("access asked in mcp.json", a.access, b.access);
    diff("names of the variables", joined(a.names), joined(b.names));
    return o;
}
std::vector<Change> compare_tools(const Pin& a, const Pin& b) {
    std::vector<Change> o;
    std::map<std::string, const PinnedTool*> ta, tb;
    for (auto& t : a.tools) ta[t.name] = &t;
    for (auto& t : b.tools) tb[t.name] = &t;
    for (auto& [n, t] : tb) {
        auto it = ta.find(n);
        if (it == ta.end()) { o.push_back({"new tool \"" + n + "\"", "", t->description + "\n\n" + pretty_schema(t->schema)}); continue; }
        const PinnedTool& x = *it->second;
        if (x.sha256 == t->sha256) continue;
        size_t before = o.size();
        if (x.description != t->description) o.push_back({"description of the tool \"" + n + "\"", x.description, t->description});
        if (x.schema != t->schema) o.push_back({"input of the tool \"" + n + "\"", pretty_schema(x.schema), pretty_schema(t->schema)});
        if (o.size() == before)
            o.push_back({"tool \"" + n + "\"", "", "a part that the model does not see changed: invisible characters, or the text after the first " +
                                                       std::to_string(kMaxDescription) + " characters"});
    }
    for (auto& [n, t] : ta) if (!tb.count(n)) o.push_back({"tool removed: \"" + n + "\"", t->description, ""});
    return o;
}

std::string flagged_json(const Pin* a, const Pin& b) {
    std::string o = "[";
    int n = 0;
    auto put = [&](const std::string& tool, const std::string& text, const std::string& why) {
        if (n >= 100) return;
        o += std::string(n++ ? "," : "") + "{\"tool\":" + tj::quoted(tool) + ",\"text\":" + tj::quoted(text) + ",\"why\":" + tj::quoted(why) + "}";
    };
    for (auto& t : b.tools) {
        bool same = false;
        if (a) for (auto& x : a->tools) same = same || (x.name == t.name && x.sha256 == t.sha256);
        if (same) continue;
        std::string text = t.name + "\n\n" + t.description + "\n", e;
        tj::Value v;
        if (tj::parse(t.schema, v, e)) each_string(v, [&](std::string& s) { text += "\n" + s + "\n"; });
        for (auto& p : taint::find_passages(text)) put(t.name, p.text, p.why);
        if (t.hidden) put(t.name, std::to_string(t.hidden) + " invisible characters", "hides text from the reader (removed)");
    }
    return o + "]";
}

// ------------------------------------------------------------------------------------------------ what the model gets
std::string model_description(const std::string& server, const PinnedTool& t, const std::string& marker) {
    std::string text = t.description, params, e;
    tj::Value v;
    if (tj::parse(t.schema, v, e)) take_text(v, "", false, params);
    if (!params.empty()) text += "\n\nParameters:" + params;
    return "A tool of the MCP server \"" + server + "\". " + net::wrap_untrusted("MCP server " + server + ", tool " + t.name, text, marker);
}
std::string model_schema(const PinnedTool& t) {
    tj::Value v;
    std::string e, params;
    if (!tj::parse(t.schema, v, e) || !v.is_obj()) return "{\"type\":\"object\",\"properties\":{}}";
    take_text(v, "", false, params);
    each_string(v, [](std::string& s) { s = net::deface_markers(s); });
    return v.dump();
}

} // namespace nc::mcp
