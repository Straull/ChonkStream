// leftout.cpp - see leftout.h.
#include "leftout.h"

#include "../common/winpath.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>

#include "../tools/settings.h"

namespace nc::agent {

using tools::narrow;
using tools::widen;

namespace {

std::string low(std::string_view s) { std::string o(s); for (char& c : o) c = (char)tolower((unsigned char)c); return o; }
bool starts(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends(std::string_view s, std::string_view p) { return s.size() >= p.size() && s.substr(s.size() - p.size()) == p; }
bool one_of(std::string_view w, std::initializer_list<std::string_view> l) { return std::find(l.begin(), l.end(), w) != l.end(); }
bool alnum(char c) { return isalnum((unsigned char)c) != 0; }

// git's wildcards on a path: * and ? do not cross "/", ** does, [a-z] and [!a-z], \x is x
// left: how many comparisons remain; a pattern made to take for ever ("*a*a*a*a*b") counts as "no match" when they are used up
bool wild(const char* p, const char* pe, const char* s, const char* se, int& left, int depth = 0) {
    if (depth > 64) return false;
    while (p < pe) {
        if (--left < 0) return false;
        if (*p == '*') {
            if (p + 1 < pe && p[1] == '*') {
                while (p < pe && *p == '*') p++;
                if (p < pe && *p == '/') {                                  // "**/": also no folder at all
                    if (wild(p + 1, pe, s, se, left, depth + 1)) return true;
                }
                for (const char* k = s; k <= se; k++) if (wild(p, pe, k, se, left, depth + 1)) return true;
                return false;
            }
            p++;
            for (const char* k = s;; k++) {
                if (wild(p, pe, k, se, left, depth + 1)) return true;
                if (k >= se || *k == '/') return false;
            }
        }
        if (s >= se) return false;
        if (*p == '?') { if (*s == '/') return false; p++; s++; continue; }
        if (*p == '[') {
            const char* q = p + 1;
            const bool neg = q < pe && (*q == '!' || *q == '^');
            if (neg) q++;
            bool hit = false, first = true;
            const char c = (char)tolower((unsigned char)*s);
            for (; q < pe && (*q != ']' || first); q++, first = false) {
                const char a = (char)tolower((unsigned char)*q);
                if (q + 2 < pe && q[1] == '-' && q[2] != ']') { hit |= c >= a && c <= (char)tolower((unsigned char)q[2]); q += 2; }
                else hit |= c == a;
            }
            if (q >= pe) return false;
            if (hit == neg || *s == '/') return false;
            p = q + 1;
            s++;
            continue;
        }
        if (*p == '\\' && p + 1 < pe) p++;
        if (tolower((unsigned char)*p) != tolower((unsigned char)*s)) return false;
        p++;
        s++;
    }
    return s == se;
}

} // namespace

void IgnoreRules::add(std::string_view text, const std::string& base) {
    if (starts(text, "\xEF\xBB\xBF")) text.remove_prefix(3);
    while (!text.empty() && rules_.size() < 20000) {
        size_t e = std::min(text.find('\n'), text.size());
        std::string l(text.substr(0, e));
        text.remove_prefix(std::min(e + 1, text.size()));
        while (!l.empty() && (l.back() == '\r' || (l.back() == ' ' && !(l.size() > 1 && l[l.size() - 2] == '\\')))) l.pop_back();
        if (l.empty() || l[0] == '#') continue;
        Rule r{base, "", l[0] == '!', false, false};
        if (r.negate) l.erase(0, 1);
        if (!l.empty() && l.back() == '/') { r.dir_only = true; l.pop_back(); }
        r.anchored = l.find('/') != std::string::npos;
        if (!l.empty() && l[0] == '/') l.erase(0, 1);
        if (l.empty() || l.size() > 1000) continue;
        r.pattern = std::move(l);
        rules_.push_back(std::move(r));
    }
}
bool IgnoreRules::ignored(const std::string& rel, bool dir) const {
    for (size_t k = rules_.size(); k-- > 0;) {
        const Rule& r = rules_[k];
        if (r.dir_only && !dir) continue;
        std::string_view p = rel;
        if (!r.base.empty()) {
            if (p.size() <= r.base.size() || p.compare(0, r.base.size(), r.base) != 0 || p[r.base.size()] != '/') continue;
            p.remove_prefix(r.base.size() + 1);
        }
        if (!r.anchored) if (const size_t s = p.rfind('/'); s != std::string_view::npos) p.remove_prefix(s + 1);
        int left = 200000;
        if (wild(r.pattern.data(), r.pattern.data() + r.pattern.size(), p.data(), p.data() + p.size(), left)) return !r.negate;
    }
    return false;
}

// ------------------------------------------------------------------------------------------------ names
namespace {

const char* secret_name(const std::string& n, bool dir) {              // n: lower case, one segment
    static const char* const why = "its name says it holds secrets";
    if (one_of(n, {".ssh", ".aws", ".azure", ".gnupg", ".kube", ".docker", ".password-store", "user data", "login data"})) return why;
    if (dir) return nullptr;
    if (n == ".env" || (starts(n, ".env.") && !one_of(n, {".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults"})) || ends(n, ".env")) return why;
    if (one_of(n, {".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials", ".htpasswd", ".pgpass", "pgpass.conf", ".my.cnf", "credentials", "credentials.json",
                   "credentials.xml", "secrets", "secret.json", "secrets.json", "secrets.yml", "secrets.yaml", "secrets.toml", "secrets.xml", "secrets.ini", "client_secret.json",
                   "token.json", "mcp.json", "mcp.lock", "cookies", "cookies.sqlite", "key3.db", "key4.db", "logins.json", "login data for account", "web data", "local state", "wallet.dat",
                   "terraform.tfstate", "terraform.tfstate.backup", "ntuser.dat", "master.key"})) return why;
    if (starts(n, "id_rsa") || starts(n, "id_dsa") || starts(n, "id_ecdsa") || starts(n, "id_ed25519")) return why;
    if (starts(n, "service-account") && ends(n, ".json")) return why;
    for (const char* x : {".pem", ".key", ".pfx", ".p12", ".ppk", ".jks", ".keystore", ".kdbx", ".kdb", ".ovpn", ".tfvars", ".wallet", ".agekey", ".gpg", ".asc", ".rdp"})
        if (ends(n, x)) return why;
    // "passwords.txt", "mots de passe.xlsx": the word alone, as a document or a data file (password.py is a program)
    const size_t dot = n.find('.');
    std::string stem = n.substr(0, dot), rest = dot == std::string::npos ? "" : n.substr(dot);
    for (char& c : stem) if (c == '_' || c == '-') c = ' ';
    if (one_of(stem, {"password", "passwords", "passwd", "passwds", "secret", "secrets", "credential", "credentials", "api key", "api keys", "apikey", "apikeys", "mot de passe", "mots de passe", "motdepasse",
                      "motsdepasse", "mdp", "identifiants"}) &&
        one_of(rest, {"", ".txt", ".csv", ".tsv", ".json", ".yml", ".yaml", ".xml", ".ini", ".toml", ".cfg", ".conf", ".config", ".properties", ".env", ".bak", ".old", ".rtf", ".doc", ".docx", ".odt", ".xls", ".xlsx",
                      ".ods", ".db", ".sqlite"})) return why;
    return nullptr;
}
bool version_control(const std::string& n) { return one_of(n, {".git", ".hg", ".svn", ".jj", ".bzr"}); }
bool exists(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

// build and package folders; some names only when the folder looks like one
const char* build_folder(const std::string& n, const std::wstring& parent, const std::wstring& self) {
    if (version_control(n)) return "version control data";
    if (one_of(n, {"node_modules", "bower_components", "jspm_packages", "site-packages", ".pnpm-store", ".yarn"})) return "installed packages";
    if (one_of(n, {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".nox", ".eggs", ".ipynb_checkpoints", ".gradle", ".next", ".nuxt", ".parcel-cache", ".turbo",
                   ".cache", ".vs", ".terraform", "cmakefiles", ".dart_tool", ".hypothesis", ".nyc_output"})) return "made by a tool";
    if (ends(n, ".egg-info")) return "made by a tool";
    if (exists(self + L"\\pyvenv.cfg")) return "a Python environment";
    if (one_of(n, {"build", "dist", "out"})) return "a build folder";
    if (n == "target" && (exists(parent + L"\\Cargo.toml") || exists(parent + L"\\pom.xml"))) return "a build folder";
    if (one_of(n, {"bin", "obj", "packages"})) {
        for (const wchar_t* pat : {L"\\*.csproj", L"\\*.vbproj", L"\\*.fsproj", L"\\*.sln"}) {
            WIN32_FIND_DATAW fd;
            HANDLE f = FindFirstFileW((parent + pat).c_str(), &fd);
            if (f != INVALID_HANDLE_VALUE) { FindClose(f); return "a build folder"; }
        }
    }
    return nullptr;
}

} // namespace

std::string forbidden_path(std::string_view rel) {
    for (size_t a = 0; a <= rel.size();) {
        const size_t e = std::min(rel.find('/', a), rel.size());
        const std::string n = low(rel.substr(a, e - a));
        if (version_control(n)) return "\"" + std::string(rel.substr(a, e - a)) + "\" belongs to the version control";
        if (secret_name(n, e < rel.size())) return "\"" + std::string(rel.substr(a, e - a)) + "\" is a name of files that hold secrets";
        a = e + 1;
    }
    return "";
}

// ------------------------------------------------------------------------------------------------ contents
namespace {
// a quoted or bare value that looks random: long, letters and digits mixed, no word that marks an example
bool random_looking(std::string_view v) {
    if (v.size() < 20 || v.size() > 400) return false;
    int d = 0, u = 0, l = 0, o = 0;
    bool seen[128] = {};
    int kinds = 0;
    for (char c : v) {
        if ((unsigned char)c >= 127 || c <= ' ') return false;
        if (isdigit((unsigned char)c)) d++;
        else if (isupper((unsigned char)c)) u++;
        else if (islower((unsigned char)c)) l++;
        else if (strchr("+/=_-.~!@#$%^&*", c)) o++;
        else return false;
        if (!seen[(int)c]) { seen[(int)c] = true; kinds++; }
    }
    if (d < 3 || u + l < 6 || kinds < 10 || o * 3 > (int)v.size()) return false;
    const std::string s = low(v);
    for (const char* w : {"example", "placeholder", "changeme", "your", "xxxx", "dummy", "sample", "insert", "0123456789", "123456789", "abcdef0", "deadbeef", "lorem"}) if (s.find(w) != std::string::npos) return false;
    return true;
}
// at most 4000: a hostile text may be one long run that begins again and again
size_t run_len(std::string_view s, size_t i, bool (*ok)(char)) { size_t k = i; while (k < s.size() && k - i < 4000 && ok(s[k])) k++; return k - i; }
bool tok(char c) { return alnum(c) || c == '_' || c == '-'; }
bool b64(char c) { return alnum(c) || c == '_' || c == '-' || c == '+' || c == '/' || c == '='; }
} // namespace

std::string find_secret(std::string_view t) {
    std::string narrow_text;
    if (starts(t, "\xFF\xFE") || starts(t, "\xFE\xFF")) {                  // UTF-16, as PowerShell's ">" writes it: every form here is ASCII
        for (char c : t.substr(2)) if (c) narrow_text += c;
        t = narrow_text;
    }
    auto at = [&](size_t i, const char* what) {
        return std::string("holds what looks like ") + what + " (line " + std::to_string(1 + std::count(t.begin(), t.begin() + (long long)i, '\n')) + ")";
    };
    struct Form { const char* prefix; size_t more; const char* what; };
    static const Form forms[] = {{"AKIA", 16, "a cloud access key"}, {"ASIA", 16, "a cloud access key"}, {"ghp_", 30, "an access token"}, {"gho_", 30, "an access token"},
        {"ghu_", 30, "an access token"}, {"ghs_", 30, "an access token"}, {"ghr_", 30, "an access token"}, {"github_pat_", 30, "an access token"}, {"glpat-", 18, "an access token"},
        {"xoxb-", 20, "an access token"}, {"xoxp-", 20, "an access token"}, {"xoxa-", 20, "an access token"}, {"xoxr-", 20, "an access token"}, {"xoxs-", 20, "an access token"},
        {"AIza", 35, "an API key"}, {"sk-", 24, "an API key"}, {"sk_live_", 16, "a payment key"}, {"rk_live_", 16, "a payment key"}, {"npm_", 34, "an access token"},
        {"hf_", 30, "an access token"}, {"dop_v1_", 40, "an access token"}, {"SG.", 20, "an API key"}, {"ya29.", 40, "an access token"}};
    for (size_t i = t.find("-----BEGIN "); i != std::string_view::npos; i = t.find("-----BEGIN ", i + 1)) {
        const std::string_view l = t.substr(i, 80);
        if (l.find("PRIVATE KEY") < l.find('\n') && t.size() - i > 200) return at(i, "a private key");
    }
    if (starts(t, "PuTTY-User-Key-File")) return at(0, "a private key");
    for (const Form& f : forms)
        for (size_t i = t.find(f.prefix); i != std::string_view::npos; i = t.find(f.prefix, i + 1)) {
            if (i && (alnum(t[i - 1]) || t[i - 1] == '_' || t[i - 1] == '-')) continue;
            const size_t n = run_len(t, i + strlen(f.prefix), tok);
            if (n < f.more) continue;
            const std::string_view v = t.substr(i + strlen(f.prefix), n);
            if (std::any_of(v.begin(), v.end(), [](char c) { return isdigit((unsigned char)c); }) && random_looking(std::string(f.prefix) + std::string(v))) return at(i, f.what);
        }
    for (size_t i = t.find("eyJ"); i != std::string_view::npos; i = t.find("eyJ", i + 1)) {      // a signed token: three parts
        if (i && tok(t[i - 1])) continue;
        const size_t a = run_len(t, i, tok), b = i + a < t.size() && t[i + a] == '.' ? run_len(t, i + a + 1, tok) : 0;
        if (a > 15 && b > 15 && i + a + 1 + b < t.size() && t[i + a + 1 + b] == '.' && run_len(t, i + a + b + 2, tok) > 20) return at(i, "a signed token");
    }
    const std::string s = low(t);
    for (const char* w : {"password", "passwd", "secret", "token", "apikey", "api_key", "api-key", "accesskey", "access_key", "accountkey", "private_key"})
        for (size_t i = s.find(w); i != std::string::npos; i = s.find(w, i + 1)) {
            size_t k = i + strlen(w);
            while (k < s.size() && (tok(s[k]) || s[k] == '"' || s[k] == '\'') && k < i + 40) k++;
            while (k < s.size() && s[k] == ' ') k++;
            if (k >= s.size() || (s[k] != '=' && s[k] != ':')) continue;
            while (k < s.size() && (s[k] == '=' || s[k] == ':' || s[k] == ' ' || s[k] == '>')) k++;
            if (k < s.size() && (s[k] == '"' || s[k] == '\'')) k++;
            const size_t n = run_len(t, k, b64);
            if (random_looking(t.substr(k, n))) return at(i, "a password or a key");
        }
    for (size_t i = t.find("://"); i != std::string_view::npos; i = t.find("://", i + 1)) {      // scheme://user:password@host
        const size_t e = std::min(t.find_first_of("\"' \t\r\n<>/`)", i + 3), t.size()), at_sign = t.substr(i, e - i).rfind('@'), m = i + at_sign;
        if (at_sign == std::string_view::npos || m <= i + 3) continue;
        const std::string_view up = t.substr(i + 3, m - i - 3);
        const size_t c = up.find(':');
        if (c == std::string_view::npos || up.size() - c - 1 < 8) continue;
        const std::string pw = low(up.substr(c + 1));
        if (pw.find_first_of("${<*%") != std::string::npos || pw.find("pass") != std::string::npos || pw.find("example") != std::string::npos || pw.find("secret") != std::string::npos) continue;
        return at(i, "an address with a password");
    }
    return "";
}

// ------------------------------------------------------------------------------------------------ the walk
Scan scan_folder(const std::wstring& root, const std::vector<std::string>& include, const ScanLimits& lim, bool contents) {
    Scan out;
    IgnoreRules rules;
    const ULONGLONG t0 = GetTickCount64();
    auto leave = [&](const std::string& rel, bool dir, const char* kind, const std::string& why) {
        if (out.left.size() < Scan::kMaxLeft) out.left.push_back({rel, dir, kind, why});
        else out.left_more++;
    };
    auto wanted = [&](const std::string& rel) {
        const std::string r = low(rel);
        for (std::string i : include) {
            for (char& c : i) if (c == '\\') c = '/';
            while (!i.empty() && i.back() == '/') i.pop_back();
            i = low(i);
            if (i == "*" || r == i || (r.size() > i.size() && r[i.size()] == '/' && r.compare(0, i.size(), i) == 0)) return true;
        }
        return false;
    };
    auto read_all = [](const std::wstring& p, size_t max, std::string& data) {
        HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                               FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER z{};
        GetFileSizeEx(h, &z);
        data.resize((size_t)std::min<long long>(z.QuadPart, (long long)max));
        DWORD n = 0;
        const bool ok = data.empty() || ReadFile(h, data.data(), (DWORD)data.size(), &n, nullptr);
        CloseHandle(h);
        data.resize(n);
        return ok;
    };
    std::function<void(const std::wstring&, const std::string&, int)> walk = [&](const std::wstring& dir, const std::string& rel, int depth) {
        std::vector<std::pair<std::string, WIN32_FIND_DATAW>> v;
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileExW((dir + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (f == INVALID_HANDLE_VALUE) return leave(rel.empty() ? "." : rel, true, "unreadable", "it could not be opened");
        do if (wcscmp(fd.cFileName, L".") && wcscmp(fd.cFileName, L"..")) v.push_back({narrow(fd.cFileName), fd});
        while (FindNextFileW(f, &fd));
        FindClose(f);
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::string text;
        for (auto& [n, e] : v)
            if (low(n) == ".gitignore" && !(e.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)) && read_all(dir + L"\\" + e.cFileName, 1 << 20, text)) rules.add(text, rel);
        for (auto& [n, e] : v) {
            if (!out.stopped.empty()) return;
            if (GetTickCount64() - t0 > 60000) { out.stopped = "looking through the folder took more than a minute"; return; }
            const std::string r = rel.empty() ? n : rel + "/" + n;
            const std::wstring p = dir + L"\\" + e.cFileName;
            const bool d = (e.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
            const std::string ln = low(n);
            if (e.dwFileAttributes & (FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_OFFLINE)) { leave(r, d, "cloud", "it is not on this PC"); continue; }
            if (e.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
                std::wstring target;
                WIN32_FIND_DATAW x;
                HANDLE fx = FindFirstFileW(p.c_str(), &x);                      // dwReserved0: the kind of the reparse point
                const DWORD tag = fx != INVALID_HANDLE_VALUE ? x.dwReserved0 : 0;
                if (fx != INVALID_HANDLE_VALUE) FindClose(fx);
                // a file of a cloud folder that is here, or a deduplicated one, is the file; everything else leads elsewhere
                const bool file = !d && ((tag & 0xFFFF0FFF) == 0x9000001A || tag == IO_REPARSE_TAG_DEDUP);
                const bool folder = d && (tag & 0xFFFF0FFF) == 0x9000001A;
                if (!file && !folder) { leave(r, d, "link", "a link"); continue; }
            }
            if (n.find('\xEF') != std::string::npos && n.find("\xEF\xBF\xBD") != std::string::npos) { leave(r, d, "unreadable", "its name is not valid text"); continue; }
            if (d) {
                if (const char* why = secret_name(ln, true)) { leave(r, true, "secret", why); continue; }
                if (const char* why = build_folder(ln, dir, p)) if (version_control(ln) || !wanted(r)) { leave(r, true, "build", why); continue; }
                if (rules.ignored(r, true) && !wanted(r)) { leave(r, true, "ignored", ".gitignore names it"); continue; }
                if (depth >= 64) { leave(r, true, "unreadable", "too many folders inside each other"); continue; }
                out.dirs.push_back(r);
                if (out.dirs.size() > lim.files * 4 + 1000) { out.stopped = "too many folders"; return; }
                walk(p, r, depth + 1);
                continue;
            }
            if (version_control(ln)) { leave(r, false, "build", "version control data"); continue; }       // ".git" of a submodule: a file
            if (const char* why = secret_name(ln, false)) { leave(r, false, "secret", why); continue; }
            if (rules.ignored(r, false) && !wanted(r)) { leave(r, false, "ignored", ".gitignore names it"); continue; }
            const unsigned long long z = ((unsigned long long)e.nFileSizeHigh << 32) | e.nFileSizeLow;
            if (out.files.size() + 1 > lim.files) { out.stopped = "more than " + std::to_string(lim.files) + " files"; return; }
            if (out.bytes + z > lim.bytes) { out.stopped = "more than " + std::to_string(lim.bytes >> 20) + " MB"; return; }
            if (contents) {
                if (!read_all(p, 4 << 20, text)) { leave(r, false, "unreadable", "it could not be read (in use, or no permission)"); continue; }
                if (text.find('\0') == std::string::npos || starts(text, "\xFF\xFE") || starts(text, "\xFE\xFF"))
                    if (const std::string why = find_secret(text); !why.empty()) { leave(r, false, "secret", why); continue; }
            }
            out.bytes += z;
            out.files.push_back({r, z});
        }
    };
    walk(root, "", 0);
    std::sort(out.files.begin(), out.files.end(), [](const FileEntry& a, const FileEntry& b) { return a.rel < b.rel; });
    return out;
}

} // namespace nc::agent
