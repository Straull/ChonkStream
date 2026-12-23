// freshness.cpp - see freshness.h.
#include "freshness.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <set>

#include "../mcp/pin.h"             // sha256_hex
#include "../tools/fstools.h"
#include "../tools/settings.h"
#include "../tools/tjson.h"
#include "hooks.h"

namespace nc {
namespace {

using hooks::HttpCall;
using hooks::HttpReply;
constexpr size_t kMaxFile = (size_t)32 << 20, kMaxFiles = 20000, kMaxRead = (size_t)32 << 20;

bool usable(const tools::Settings& s) { return tools::tools_switch() && s.enabled && !s.folders.empty(); }

struct Loaded { std::string path, sha; unsigned long long size = 0; };
std::string read_files(const tj::Value& j, std::vector<Loaded>& out) {
    const tj::Value* f = j.get("files");
    if (!f || !f->is_arr() || f->a.empty() || f->a.size() > kMaxFiles) return "'files' must be an array of 1 to 20000 files";
    for (const tj::Value& x : f->a) {
        Loaded l{x.str_or("path", ""), x.str_or("sha256", ""), (unsigned long long)std::max<int64_t>(0, x.int_or("size", 0))};
        if (l.path.empty() || l.path.size() > 2048 || l.sha.size() != 64) return "each file needs 'path', 'sha256' (64 hex digits) and 'size'";
        out.push_back(std::move(l));
    }
    return "";
}
std::string base_of(const tj::Value& j) {
    const std::string f = j.str_or("folder", ""), s = j.str_or("sub", "");
    return s.empty() ? f : f + "/" + s;
}
std::string sha(const std::string& b) { return mcp::sha256_hex(b.data(), b.size()); }

// "" = the same content, else "changed" | "missing" | "unreadable"
std::string compare(const tools::Settings& s, const std::string& base, const Loaded& f, std::string& now, unsigned long long& size) {
    std::string b;
    const std::string e = tools::fs_read_bytes(s, base + "/" + f.path, kMaxFile, b, size);
    if (e.rfind("not found", 0) == 0) return "missing";
    if (!e.empty()) return "unreadable";
    now = sha(b);
    return now == f.sha ? "" : "changed";
}

bool same_name(const std::string& a, const std::string& b) { return _stricmp(a.c_str(), b.c_str()) == 0; }

// Looks for a folder D below one of the tool folders such that D/<path> is there for the loaded files, with the same content.
// Breadth first, so that the copy nearest to the top wins; bounded in time and in folders.
std::string locate(const tools::Settings& s, const std::vector<Loaded>& files) {
    static const std::set<std::string> skip = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "$RECYCLE.BIN"};
    std::vector<const Loaded*> sample;
    const size_t step = std::max<size_t>(1, files.size() / 8);
    for (size_t i = 0; i < files.size() && sample.size() < 8; i += step) sample.push_back(&files[i]);
    const std::string first = sample[0]->path.substr(0, sample[0]->path.find('/'));
    const bool first_is_dir = sample[0]->path.find('/') != std::string::npos;
    const auto t0 = std::chrono::steady_clock::now();
    std::string best_folder, best_sub;
    size_t best = 0;
    for (const tools::Folder& f : s.folders) {
        std::deque<std::pair<std::string, int>> q{{f.name, 0}};
        for (int n = 0; !q.empty() && n < 20000 && best < sample.size(); n++) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(4)) break;
            const auto [dir, depth] = q.front();
            q.pop_front();
            bool here = false;
            for (const std::string& e : tools::fs_names(s, dir)) {
                const bool d = e.back() == '/';
                const std::string name = d ? e.substr(0, e.size() - 1) : e;
                here = here || (d == first_is_dir && same_name(name, first));
                if (d && depth < 12 && !skip.count(name)) q.push_back({dir + "/" + name, depth + 1});
            }
            if (!here) continue;
            size_t ok = 0;
            for (const Loaded* l : sample) {
                std::string now;
                unsigned long long size = 0;
                ok += compare(s, dir, *l, now, size).empty();
            }
            if (ok > best) {
                best = ok;
                best_folder = f.name;
                best_sub = dir.size() > f.name.size() ? dir.substr(f.name.size() + 1) : "";
            }
        }
    }
    if (best * 2 < sample.size() || !best) return "{\"folder\":null}";
    return "{\"folder\":" + tj::quoted(best_folder) + ",\"sub\":" + tj::quoted(best_sub) + ",\"matched\":" + std::to_string(best) + ",\"sampled\":" +
           std::to_string(sample.size()) + "}";
}

bool route(const HttpCall& c, HttpReply& r) {
    const std::string what = c.path.size() > 13 ? c.path.substr(13) : "";       // after "/api/context/"
    if (what != "locate" && what != "check" && what != "read") return false;
    if (c.method != "POST") { r = hooks::error_reply(405, "method not allowed (allowed: POST)"); r.headers.push_back({"Allow", "POST"}); return true; }
    tj::Value j;
    std::string err;
    if (!tj::parse(c.body, j, err) || !j.is_obj()) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return true; }
    const tools::Settings s = tools::settings_get();
    std::vector<Loaded> files;
    if (what != "read" && !(err = read_files(j, files)).empty()) { r = hooks::error_reply(400, err); return true; }
    if (what == "locate") {
        r.body = usable(s) ? locate(s, files) : "{\"folder\":null}";
        return true;
    }
    if (!usable(s)) { r = hooks::error_reply(403, "the tools are off, or no folder is listed in the tool settings", "path_not_allowed"); return true; }
    const std::string base = base_of(j);
    std::wstring dir, root;
    std::string shown;
    if (const std::string e = tools::fs_resolve_dir(s, base, dir, root, shown); !e.empty()) {
        r = hooks::error_reply(e.rfind("not found", 0) == 0 ? 404 : 403, e, e.rfind("not found", 0) == 0 ? "not_found" : "path_not_allowed");
        return true;
    }
    std::string o;
    if (what == "check") {
        for (const Loaded& f : files) {
            std::string now;
            unsigned long long size = 0;
            const std::string st = compare(s, base, f, now, size);
            if (st.empty()) continue;
            o += std::string(o.empty() ? "" : ",") + "{\"path\":" + tj::quoted(f.path) + ",\"state\":\"" + st + "\"" +
                 (st == "changed" ? ",\"sha256\":\"" + now + "\",\"size\":" + std::to_string(size) : std::string()) + "}";
        }
        r.body = "{\"checked\":" + std::to_string(files.size()) + ",\"files\":[" + o + "]}";
        return true;
    }
    const tj::Value* p = j.get("paths");
    if (!p || !p->is_arr() || p->a.empty() || p->a.size() > kMaxFiles) { r = hooks::error_reply(400, "'paths' must be an array of 1 to 20000 paths"); return true; }
    size_t total = 0;
    for (const tj::Value& x : p->a) {
        if (!x.is_str()) { r = hooks::error_reply(400, "'paths' must be an array of strings"); return true; }
        std::string b;
        unsigned long long size = 0;
        std::string e = tools::fs_read_bytes(s, base + "/" + x.s, kMaxFile, b, size);
        if (e.empty() && total + b.size() > kMaxRead) e = "more than 32 MB in one request";
        if (e.empty() && memchr(b.data(), 0, b.size())) e = "not a text file";
        o += std::string(o.empty() ? "" : ",") + "{\"path\":" + tj::quoted(x.s);
        if (!e.empty()) { o += ",\"error\":" + tj::quoted(e) + "}"; continue; }
        total += b.size();
        const std::string h = sha(b);
        if (b.compare(0, 3, "\xEF\xBB\xBF") == 0) b.erase(0, 3);
        o += ",\"sha256\":\"" + h + "\",\"size\":" + std::to_string(size) + ",\"text\":";
        const std::string clean = tj::utf8_sanitize(b);
        o += tj::quoted(clean);
        if (clean != b) {              // an older text file: the page finds out which table its letters use
            std::string l;
            for (unsigned char c : b) if (c < 0x80) l += (char)c; else { l += (char)(0xC0 | c >> 6); l += (char)(0x80 | (c & 0x3F)); }
            o += ",\"bytes\":" + tj::quoted(l);
        }
        o += "}";
    }
    r.body = "{\"files\":[" + o + "]}";
    return true;
}

[[maybe_unused]] const bool reg = hooks::add_route("/api/context", route);
[[maybe_unused]] const bool reg_feature = hooks::add_feature("context_check", [] { return usable(tools::settings_get()); });

} // namespace
} // namespace nc
