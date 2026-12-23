// config.cpp - nc.toml parser, profile resolution, `nc config show` (config.h).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "config.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../server/hooks.h"

namespace nc {
namespace config {

// ------------------------------------------------------------------------------------------------ parser
static bool key_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'; }
static bool space(char c) { return c == ' ' || c == '\t'; }

static void put_utf8(std::string& o, unsigned long cp) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
    else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 63)); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
}

// a "basic" or 'literal' string starting at s[i] (the quote); i ends after the closing quote
static std::string parse_string(const std::string& s, size_t& i, std::string& out) {
    const char q = s[i++];
    out.clear();
    while (i < s.size() && s[i] != q) {
        char c = s[i++];
        if (q == '"' && c == '\\') {
            if (i >= s.size()) break;
            const char e = s[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': case 'U': {
                    const size_t n = e == 'u' ? 4 : 8;
                    if (i + n > s.size()) return "bad \\" + std::string(1, e) + " escape";
                    unsigned long cp = 0;
                    for (size_t k = 0; k < n; k++) {
                        const char h = s[i + k];
                        const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
                        if (d < 0) return "bad \\" + std::string(1, e) + " escape";
                        cp = cp * 16 + (unsigned long)d;
                    }
                    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return "bad \\" + std::string(1, e) + " escape";
                    put_utf8(out, cp);
                    i += n;
                    break;
                }
                default: return std::string("unknown escape \\") + e + " (use \\\\ for a backslash, or a 'literal string')";
            }
        } else out += c;
    }
    if (i >= s.size()) return "unterminated string";
    i++;
    return "";
}

static std::string parse_value(const std::string& s, size_t& i, Value& v) {
    if (s[i] == '"' || s[i] == '\'') {
        if (i + 2 < s.size() && s[i + 1] == s[i] && s[i + 2] == s[i]) return "multi-line strings are not supported";
        v.kind = Value::STR;
        return parse_string(s, i, v.text);
    }
    if (s[i] == '[') {
        v.kind = Value::ARRAY;
        i++;
        for (;;) {
            while (i < s.size() && space(s[i])) i++;
            if (i >= s.size() || s[i] == '#') return "an array must close on the line it starts on";
            if (s[i] == ']') { i++; return ""; }
            if (s[i] != '"' && s[i] != '\'') return "arrays may hold strings only";
            std::string item;
            const std::string e = parse_string(s, i, item);
            if (!e.empty()) return e;
            v.items.push_back(item);
            while (i < s.size() && space(s[i])) i++;
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == ']') { i++; return ""; }
            return "expected , or ] in the array";
        }
    }
    size_t j = i;
    while (j < s.size() && !space(s[j]) && s[j] != '#') j++;
    const std::string w = s.substr(i, j - i);
    i = j;
    if (w == "true" || w == "false") { v.kind = Value::BOOL; v.text = w; return ""; }
    if (w.empty()) return "missing value";
    bool digits = false, other = false;
    for (size_t k = 0; k < w.size(); k++) {
        const char c = w[k];
        if (c >= '0' && c <= '9') digits = true;
        else if ((c == '+' || c == '-') && (k == 0 || w[k - 1] == 'e' || w[k - 1] == 'E')) {}
        else if (c == '.' || c == 'e' || c == 'E') other = true;
        else return "unsupported value \"" + w + "\" (strings need quotes)";
    }
    if (!digits) return "unsupported value \"" + w + "\"";
    char* end = nullptr;
    (void)strtod(w.c_str(), &end);
    if (!end || *end) return "bad number \"" + w + "\"";
    v.kind = other ? Value::FLOAT : Value::INT;
    v.text = w[0] == '+' ? w.substr(1) : w;
    return "";
}

static bool valid_table_name(const std::string& n) {
    if (n.empty()) return false;
    size_t start = 0;
    for (;;) {
        const size_t dot = n.find('.', start);
        const std::string seg = n.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
        if (seg.empty()) return false;
        for (char c : seg) if (!key_char(c)) return false;
        if (dot == std::string::npos) return true;
        start = dot + 1;
    }
}

std::string parse(const std::string& text, Doc& out) {
    out = Doc();
    out.tables[""];
    out.table_line[""] = 0;
    std::string cur;
    size_t pos = 0;
    int line = 0;
    while (pos <= text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        std::string s = text.substr(pos, nl - pos);
        pos = nl + 1;
        line++;
        if (!s.empty() && s.back() == '\r') s.pop_back();
        if (line == 1 && s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) s.erase(0, 3);
        auto fail = [&](const std::string& m) { return "line " + std::to_string(line) + ": " + m; };
        size_t i = 0;
        while (i < s.size() && space(s[i])) i++;
        if (i >= s.size() || s[i] == '#') { if (nl == text.size()) break; continue; }
        if (s[i] == '[') {
            if (i + 1 < s.size() && s[i + 1] == '[') return fail("arrays of tables ([[...]]) are not supported");
            const size_t close = s.find(']', i);
            if (close == std::string::npos) return fail("missing ] in the table header");
            std::string name = s.substr(i + 1, close - i - 1);
            while (!name.empty() && space(name.front())) name.erase(0, 1);
            while (!name.empty() && space(name.back())) name.pop_back();
            size_t k = close + 1;
            while (k < s.size() && space(s[k])) k++;
            if (k < s.size() && s[k] != '#') return fail("unexpected text after the table header");
            if (!valid_table_name(name)) return fail("bad table name [" + name + "] (letters, digits, - and _, parts joined by .)");
            if (out.table_line.count(name) && name != "") return fail("table [" + name + "] is defined twice");
            out.tables[name];
            out.table_line[name] = line;
            cur = name;
            if (nl == text.size()) break;
            continue;
        }
        const size_t k0 = i;
        while (i < s.size() && key_char(s[i])) i++;
        if (i == k0) return fail(s[i] == '"' || s[i] == '\'' ? "quoted keys are not supported" : "expected key = value");
        const std::string key = s.substr(k0, i - k0);
        while (i < s.size() && space(s[i])) i++;
        if (i < s.size() && s[i] == '.') return fail("dotted keys are not supported: use a [table]");
        if (i >= s.size() || s[i] != '=') return fail("expected = after \"" + key + "\"");
        i++;
        while (i < s.size() && space(s[i])) i++;
        if (i >= s.size()) return fail("missing value for \"" + key + "\"");
        Value v;
        v.line = line;
        const std::string e = parse_value(s, i, v);
        if (!e.empty()) return fail(e);
        while (i < s.size() && space(s[i])) i++;
        if (i < s.size() && s[i] != '#') return fail("unexpected text after the value of \"" + key + "\"");
        auto& t = out.tables[cur];
        if (t.count(key)) return fail("\"" + key + "\" is set twice in " + (cur.empty() ? std::string("the top level") : "[" + cur + "]"));
        t[key] = v;
        if (nl == text.size()) break;
    }
    return "";
}

// ------------------------------------------------------------------------------------------------ resolution
static const char* const kCommands[] = {"serve", "run", "bench"};
static bool is_command_table(const std::string& s) {
    for (const char* c : kCommands) if (s == c) return true;
    return false;
}

static std::string as_option_value(const std::string& key, const Value& v) {
    switch (v.kind) {
        case Value::BOOL: return v.text == "true" ? "on" : "off";
        case Value::ARRAY: {
            const char* sep = key == "allow-dir" ? ";" : ",";
            std::string o;
            for (size_t k = 0; k < v.items.size(); k++) { if (k) o += sep; o += v.items[k]; }
            return o;
        }
        default: return v.text;
    }
}

std::string resolve(const Doc& doc, const std::string& file_label, const std::string& cmd, const std::string& profile,
                    const std::map<std::string, std::string>& cli, const Options& opts,
                    std::map<std::string, Entry>& out, std::string& used_profile) {
    out.clear();
    used_profile.clear();
    const std::string where = file_label.empty() ? std::string("the configuration file") : file_label;
    std::set<std::string> profiles;
    // every table and key is checked, used or not: a typo is an error, never silently ignored
    for (const auto& [name, keys] : doc.tables) {
        const int tl = doc.table_line.count(name) ? doc.table_line.at(name) : 0;
        bool ok = name.empty() || is_command_table(name);
        if (!ok && name.rfind("profile.", 0) == 0) {
            const std::string rest = name.substr(8);
            const size_t dot = rest.find('.');
            const std::string pn = rest.substr(0, dot);
            if (dot == std::string::npos || is_command_table(rest.substr(dot + 1))) { ok = true; profiles.insert(pn); }
        }
        if (!ok)
            return where + ": line " + std::to_string(tl) + ": unknown table [" + name +
                   "] (tables: [serve] [run] [bench] [profile.NAME] [profile.NAME.serve|run|bench])";
        for (const auto& [key, v] : keys) {
            auto fail = [&](const std::string& m) { return where + ": line " + std::to_string(v.line) + ": " + m; };
            if (key == "default-profile") {
                if (!name.empty()) return fail("default-profile is allowed at the top level only");
                if (v.kind != Value::STR || v.text.empty()) return fail("default-profile must be a profile name in quotes");
                continue;
            }
            if (key == "config" || key == "profile" || key == "help" || key == "version")
                return fail("\"" + key + "\" cannot be set in the configuration file (command line only)");
            if (opts.flags.count(key)) {
                if (v.kind != Value::BOOL) return fail("\"" + key + "\" is a switch: write " + key + " = true or false");
                continue;
            }
            if (!opts.valued.count(key)) return fail("unknown option \"" + key + "\" (keys are the long option names without --)");
        }
    }
    std::string pn = profile;
    std::string from_default;
    if (pn.empty()) {
        auto it = doc.tables.at("").find("default-profile");
        if (it != doc.tables.at("").end()) pn = it->second.text;
    }
    if (!pn.empty() && !profiles.count(pn)) {
        std::string list;
        for (const auto& p : profiles) list += (list.empty() ? "" : ", ") + p;
        return "profile \"" + pn + "\" is not defined in " + where + " (profiles: " + (list.empty() ? std::string("none") : list) + ")";
    }
    used_profile = pn;
    // lowest to highest: top level, command table, profile, profile command table
    std::vector<std::pair<std::string, std::string>> layers;   // table, source
    layers.push_back({"", "file"});
    const bool ct = is_command_table(cmd);
    if (ct) layers.push_back({cmd, "file"});
    if (!pn.empty()) {
        layers.push_back({"profile." + pn, "profile:" + pn});
        if (ct) layers.push_back({"profile." + pn + "." + cmd, "profile:" + pn});
    }
    for (const auto& [table, src] : layers) {
        auto t = doc.tables.find(table);
        if (t == doc.tables.end()) continue;
        for (const auto& [key, v] : t->second) {
            if (key == "default-profile") continue;
            if (opts.flags.count(key)) {
                if (v.text == "true") out[key] = {"1", src};
                else out.erase(key);              // false: switches off what a lower layer switched on
                continue;
            }
            out[key] = {as_option_value(key, v), src};
        }
    }
    for (const auto& [k, v] : cli) if (k != "_args") out[k] = {v, "cli"};
    return "";
}

// ------------------------------------------------------------------------------------------------ files and state
static std::wstring widen(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}
static std::string narrow(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::string root_dir() {
    wchar_t buf[1024];
    const DWORD n = GetModuleFileNameW(nullptr, buf, 1024);
    std::wstring w(buf, n);
    size_t cut = w.find_last_of(L"\\/");
    if (cut != std::wstring::npos) w.resize(cut);
    cut = w.find_last_of(L"\\/");
    const std::wstring leaf = cut == std::wstring::npos ? w : w.substr(cut + 1);
    if (cut != std::wstring::npos && _wcsicmp(leaf.c_str(), L"build") == 0) w.resize(cut);
    return narrow(w);
}

static bool read_file(const std::string& path, std::string& out) {
    FILE* f = _wfopen(widen(path).c_str(), L"rb");
    if (!f) return false;
    char buf[65536];
    size_t n;
    out.clear();
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) {
        out.append(buf, n);
        if (out.size() > ((size_t)4 << 20)) { fclose(f); return false; }   // a configuration file is small
    }
    fclose(f);
    return true;
}

namespace {
struct State {
    bool applied = false;
    std::string file;              // in use, "" = none
    std::string looked;            // the default path looked for (when no --config)
    bool off = false;              // --config off
    std::string profile_arg;       // --profile
    std::string profile;           // in use
    std::string cmd;
    Doc doc;
    Options opts;
    std::map<std::string, std::string> cli;
};
State& state() { static State s; return s; }
}

std::string apply(const std::string& cmd, std::map<std::string, std::string>& kv, const Options& opts) {
    State& st = state();
    st = State();
    st.applied = true;
    st.cmd = cmd;
    st.opts = opts;
    st.cli = kv;
    st.cli.erase("_args");
    st.profile_arg = kv.count("profile") ? kv.at("profile") : std::string();
    if (kv.count("profile") && st.profile_arg.empty()) return "--profile needs a name";
    std::string path;
    if (kv.count("config")) {
        const std::string& v = kv.at("config");
        if (v == "off" || v == "OFF" || v == "Off") st.off = true;
        else {
            path = v;
            if (GetFileAttributesW(widen(path).c_str()) == INVALID_FILE_ATTRIBUTES) return "--config " + path + ": no such file";
        }
    } else {
        st.looked = root_dir() + "\\nc.toml";
        if (GetFileAttributesW(widen(st.looked).c_str()) != INVALID_FILE_ATTRIBUTES) path = st.looked;
    }
    if (path.empty()) {
        if (!st.profile_arg.empty())
            return "--profile " + st.profile_arg + " needs a configuration file (" +
                   (st.off ? std::string("--config off was given") : "none at " + st.looked) + ")";
        return "";
    }
    std::string text;
    if (!read_file(path, text)) return "cannot read the configuration file " + path;
    const std::string pe = parse(text, st.doc);
    if (!pe.empty()) return path + ": " + pe;
    st.file = path;
    std::map<std::string, Entry> eff;
    const std::string re = resolve(st.doc, path, cmd, st.profile_arg, st.cli, opts, eff, st.profile);
    if (!re.empty()) return re;
    for (const auto& [k, e] : eff)
        if (e.source != "cli" && !kv.count(k)) kv[k] = e.value;
    return "";
}

const std::string& file_path() { return state().file; }
const std::string& profile_name() { return state().profile; }

std::string json_object() {
    const State& st = state();
    std::string o = "{\"file\":";
    if (st.file.empty()) o += "null";
    else {
        const size_t cut = st.file.find_last_of("\\/");
        hooks::json_str(o, cut == std::string::npos ? st.file : st.file.substr(cut + 1));
    }
    o += ",\"profile\":";
    if (st.profile.empty()) o += "null"; else hooks::json_str(o, st.profile);
    o += "}";
    return o;
}

int command(const std::map<std::string, std::string>& kv) {
    std::vector<std::string> words;
    if (kv.count("_args")) {
        const std::string& a = kv.at("_args");
        size_t p = 0;
        while (p <= a.size()) {
            size_t q = a.find('\n', p);
            if (q == std::string::npos) q = a.size();
            if (q > p) words.push_back(a.substr(p, q - p));
            p = q + 1;
        }
    }
    const char* use = "usage: nc config [show] [serve|run|bench] [--config FILE|off] [--profile NAME] [other options]\n";
    if (!words.empty() && words[0] != "show") { fprintf(stderr, "nc config: unknown word \"%s\"\n%s", words[0].c_str(), use); return 2; }
    const std::string target = words.size() > 1 ? words[1] : "serve";
    if (!is_command_table(target) || words.size() > 2) { fprintf(stderr, "nc config: show takes one command name (serve, run or bench)\n%s", use); return 2; }
    State& st = state();
    std::map<std::string, Entry> eff;
    std::string used;
    if (!st.file.empty()) {
        const std::string re = resolve(st.doc, st.file, target, st.profile_arg, st.cli, st.opts, eff, used);
        if (!re.empty()) { fprintf(stderr, "nc config: %s\n", re.c_str()); return 1; }
    } else
        for (const auto& [k, v] : st.cli) eff[k] = {v, "cli"};
    if (!st.file.empty()) printf("config file: %s\n", st.file.c_str());
    else if (st.off) printf("config file: none (--config off)\n");
    else printf("config file: none (looked for %s)\n", st.looked.c_str());
    if (used.empty()) printf("profile: none\n");
    else printf("profile: %s (%s)\n", used.c_str(), st.profile_arg.empty() ? "default-profile of the file" : "--profile");
    printf("options for: nc %s\n", target.c_str());
    size_t w = 0;
    for (const auto& [k, e] : eff) w = std::max(w, k.size());
    for (const auto& [k, e] : eff) {
        const std::string v = st.opts.flags.count(k) ? std::string("true") : k == "api-key" ? std::string("(set; not shown)") : e.value;
        printf("  %-*s = %s   (%s)\n", (int)w, k.c_str(), v.c_str(), e.source.c_str());
    }
    if (eff.empty()) printf("  (none: every option has its built-in default)\n");
    const std::string root = root_dir();
    std::string data = root + "\\data", dsrc = "default";
    if (eff.count("data-dir")) { data = eff["data-dir"].value; dsrc = eff["data-dir"].source; }
    std::string ws = data + "\\workspace", wsrc = dsrc == "default" ? dsrc : "under data-dir";
    if (eff.count("workspace-dir")) { ws = eff["workspace-dir"].value; wsrc = eff["workspace-dir"].source; }
    printf("folders:\n");
    printf("  root          = %s\n", root.c_str());
    printf("  data-dir      = %s   (%s)\n", data.c_str(), dsrc.c_str());
    printf("  workspace     = %s   (%s)\n", ws.c_str(), wsrc.c_str());
    for (const char* sub : {"sessions", "prompt-cache", "tools", "retrieval", "logs"})
        printf("  %-13s = %s\\%s\n", sub, data.c_str(), sub);
    printf("  tools.json    = %s\\tools.json\n", data.c_str());
    printf("  mcp.json      = %s\\mcp.json\n", data.c_str());
    return 0;
}

[[maybe_unused]] static const bool kRegistered = hooks::add_command("config", command) &&
                                hooks::add_health([] { return std::string("\"config\":") + json_object(); });

} // namespace config
} // namespace nc
