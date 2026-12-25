// store.cpp — see store.h.
#include "store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <set>
#include <thread>

#include "../net/egress_text.h"
#include "../tools/chat_permit.h"
#include "../tools/taint.h"
#include "../tools/web.h"
#include "../vision/img_decode.h"
#include "api.h"   // json_quote, api_utf8_sanitize
#include "hooks.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {

namespace {

inline i64 now_ms() {
    return (i64)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string jq(std::string_view s) {
    std::string r;
    json_quote(r, s);
    return r;
}

StoreResult err_res(int status, const std::string& msg, const char* code = "") {
    StoreResult r;
    r.status = status;
    r.body = "{\"error\":{\"message\":" + jq(msg) + ",\"type\":\"" +
             (status == 404 ? "not_found_error" : status >= 500 ? "server_error" : "invalid_request_error") +
             "\",\"code\":" + (code && *code ? jq(code) : std::string("null")) + "}}";
    return r;
}

// Serializes an arbitrary nc::Json tree back to compact RFC 8259 JSON.
void json_dump(const Json& j, std::string& out) {
    switch (j.type()) {
    case Json::NUL:
        out += "null";
        break;
    case Json::BOOL:
        out += j.as_bool() ? "true" : "false";
        break;
    case Json::NUM:
        if (j.is_int()) {
            out += strf("%lld", (long long)j.as_i64());
        } else {
            double d = j.as_double();
            if (!std::isfinite(d)) out += "null";
            else out += strf("%.17g", d);
        }
        break;
    case Json::STR:
        json_quote(out, j.as_string());
        break;
    case Json::ARR:
        out.push_back('[');
        for (size_t i = 0; i < j.size(); i++) {
            if (i) out.push_back(',');
            json_dump(j.at(i), out);
        }
        out.push_back(']');
        break;
    case Json::OBJ:
        out.push_back('{');
        for (size_t i = 0; i < j.size(); i++) {
            if (i) out.push_back(',');
            json_quote(out, j.key(i));
            out.push_back(':');
            json_dump(j.at(i), out);
        }
        out.push_back('}');
        break;
    }
}

std::string json_stringify(const Json& j) {
    std::string s;
    json_dump(j, s);
    return s;
}

bool safe_parse_json(const std::string& raw, Json& out) {
    if (!json_validate(raw, 64, WorkspaceStore::kStoredValues).empty()) return false;
    out = Json::parse(raw.data(), raw.size());
    return true;
}

// cut to n bytes, never inside a character
void cut_utf8(std::string& s, size_t n) {
    if (s.size() <= n) return;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;
    s.resize(n);
}

std::string sanitize_filename(std::string_view name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        unsigned char u = (unsigned char)c;
        if (u < 0x20 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|')
            out.push_back('_');
        else
            out.push_back(c);
    }
    // a long name keeps its extension: a download, and the choice of a reader, need it
    const size_t dot = out.rfind('.');
    const std::string ext = out.size() > 180 && dot != std::string::npos && dot > 0 && out.size() - dot <= 20 ? out.substr(dot) : "";
    if (out.size() > 180) {
        out.resize(out.size() - ext.size());
        cut_utf8(out, 180 - ext.size());
        while (!ext.empty() && !out.empty() && out.back() == ' ') out.pop_back();
        out += ext;
    }
    while (!out.empty() && (out.front() == '.' || out.front() == ' ')) out.erase(0, 1);
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.empty()) out = "file";
    return out;
}

bool is_safe_inline_image_mime(std::string_view mime) {
    return mime == "image/png" || mime == "image/jpeg" || mime == "image/webp" || mime == "image/gif" || mime == "image/bmp";
}

bool looks_like_text_mime(std::string_view mime, std::string_view name) {
    if (mime.compare(0, 5, "text/") == 0) return true;
    if (mime == "application/json" || mime == "application/xml" || mime == "application/javascript" ||
        mime == "application/x-javascript" || mime == "application/typescript" || mime == "application/x-yaml" ||
        mime == "application/toml" || mime == "application/sql" || mime == "application/x-sh")
        return true;
    size_t dot = name.rfind('.');
    if (dot != std::string_view::npos) {
        std::string ext;
        for (size_t i = dot + 1; i < name.size(); i++) {
            char c = name[i];
            ext.push_back((c >= 'A' && c <= 'Z') ? (char)(c + 32) : c);
        }
        static const char* const kTextExts[] = {
            "txt","md","markdown","csv","tsv","json","jsonl","yaml","yml","toml","ini","cfg","conf","log","xml","html","htm","css",
            "js","mjs","cjs","ts","tsx","jsx","py","c","h","cc","cpp","cxx","hpp","hh","cu","cuh","rs","go","java","kt","cs","rb",
            "php","sh","bash","zsh","ps1","bat","cmd","sql","r","lua","swift","zig","cmake","makefile","dockerfile","diff","patch","tex"
        };
        for (const char* e : kTextExts)
            if (ext == e) return true;
    }
    return false;
}

std::string build_preview(const Json& msgs) {
    if (!msgs.is_array()) return "";
    for (size_t i = 0; i < msgs.size(); i++) {
        const Json& m = msgs.at(i);
        if (!m.is_object()) continue;
        if (m.string_or("role", "") == "user") {
            std::string t = m.string_or("content", "");
            cut_utf8(t, 140);
            return t;
        }
    }
    return "";
}

#ifdef _WIN32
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
bool mkdir_p(const std::string& dir) {
    std::wstring w = widen(dir);
    if (w.empty()) return false;
    for (size_t i = 0; i < w.size(); i++) {
        if (w[i] == L'/') w[i] = L'\\';
    }
    for (size_t i = 1; i <= w.size(); i++) {
        if (i == w.size() || w[i] == L'\\') {
            std::wstring sub = w.substr(0, i);
            if (sub.empty() || (sub.size() == 2 && sub[1] == L':')) continue;
            DWORD attr = GetFileAttributesW(sub.c_str());
            if (attr == INVALID_FILE_ATTRIBUTES) {
                if (!CreateDirectoryW(sub.c_str(), nullptr)) {
                    if (GetLastError() != ERROR_ALREADY_EXISTS) return false;
                }
            } else if (!(attr & FILE_ATTRIBUTE_DIRECTORY)) {
                return false;
            }
        }
    }
    return true;
}
bool delete_file_path(const std::string& p) { return DeleteFileW(widen(p).c_str()) != 0; }
bool path_is_file(const std::string& p) {
    DWORD a = GetFileAttributesW(widen(p).c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
#else
bool mkdir_p(const std::string& dir) {
    std::string cur;
    for (size_t i = 0; i < dir.size(); i++) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (!cur.empty() && cur != "/") ::mkdir(cur.c_str(), 0755);
        }
    }
    struct stat st{};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool delete_file_path(const std::string& p) { return ::unlink(p.c_str()) == 0; }
bool path_is_file(const std::string& p) { struct stat st{}; return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode); }
#endif

} // namespace

// ================================================================================================ WorkspaceStore
std::string WorkspaceStore::json_text(const Json& j) { return json_stringify(j); }
WorkspaceStore::WorkspaceStore(const std::string& root_dir) : root_(root_dir) {
    while (!root_.empty() && (root_.back() == '/' || root_.back() == '\\')) root_.pop_back();
}

bool WorkspaceStore::valid_id(std::string_view id) {
    if (id.empty() || id.size() > 64) return false;
    for (char c : id) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

bool WorkspaceStore::ensure_dirs() {
    return mkdir_p(root_) &&
           mkdir_p(root_ + "/projects") &&
           mkdir_p(root_ + "/conversations") &&
           mkdir_p(root_ + "/files") &&
           mkdir_p(root_ + "/prompts") &&
           mkdir_p(root_ + "/presets");
}

std::string WorkspaceStore::new_id(const char* prefix) {
    u64 x = (u64)std::chrono::steady_clock::now().time_since_epoch().count() ^ (++seq_ * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return strf("%s_%012llx", prefix, (unsigned long long)(x & 0xFFFFFFFFFFFFull));
}

std::string WorkspaceStore::proj_path(std::string_view id) const { return root_ + "/projects/" + std::string(id) + ".json"; }
std::string WorkspaceStore::conv_path(std::string_view id) const { return root_ + "/conversations/" + std::string(id) + ".json"; }
std::string WorkspaceStore::file_meta_path(std::string_view id) const { return root_ + "/files/" + std::string(id) + ".meta.json"; }
std::string WorkspaceStore::file_bin_path(std::string_view id) const { return root_ + "/files/" + std::string(id) + ".bin"; }

bool WorkspaceStore::atomic_write(const std::string& path, const void* data, size_t len) {
    if (!ensure_dirs()) return false;
    std::string tmp = path + strf(".tmp.%llu", (unsigned long long)++seq_);
#ifdef _WIN32
    FILE* f = _wfopen(widen(tmp).c_str(), L"wb");
#else
    FILE* f = fopen(tmp.c_str(), "wb");
#endif
    if (!f) return false;
    bool ok = (len == 0) || (fwrite(data, 1, len, f) == len);
    if (ok) ok = fflush(f) == 0;
    fclose(f);
    if (!ok) { delete_file_path(tmp); return false; }
#ifdef _WIN32
    for (int k = 0; !MoveFileExW(widen(tmp).c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH); k++) {
        const DWORD e = GetLastError();              // a backup or a scan may hold the old file for a moment
        if (k < 8 && (e == ERROR_SHARING_VIOLATION || e == ERROR_ACCESS_DENIED || e == ERROR_LOCK_VIOLATION)) { Sleep(30); continue; }
        delete_file_path(tmp);
        return false;
    }
#else
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        delete_file_path(tmp);
        return false;
    }
#endif
    return true;
}

WorkspaceStore::Got WorkspaceStore::get(const std::string& path, std::string& out, int& waits) {
    for (;; waits--) {
#ifdef _WIN32
        FILE* f = _wfopen(widen(path).c_str(), L"rb");
        if (!f) {
            const DWORD a = GetFileAttributesW(widen(path).c_str()), e = a == INVALID_FILE_ATTRIBUTES ? GetLastError() : 0;
            if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return Got::Missing;
        }
#else
        FILE* f = fopen(path.c_str(), "rb");
        if (!f && !path_is_file(path)) return Got::Missing;
#endif
        if (f) {
            out.clear();
            char buf[65536];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
            const bool err = ferror(f) != 0;
            fclose(f);
            if (!err) return Got::Ok;
        }
        if (waits <= 0) return Got::Busy;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
}
bool WorkspaceStore::read_one(const std::string& path, std::string& out, const char* what, StoreResult& no) {
    int waits = 10;
    const Got g = get(path, out, waits);
    if (g == Got::Missing) no = err_res(404, std::string(what) + " not found", "not_found");
    if (g == Got::Busy) no = err_res(503, std::string("another program holds the file of this ") + what + ": try again in a moment", "file_busy");
    return g == Got::Ok;
}

std::vector<std::string> WorkspaceStore::list_json_ids(const std::string& subdir, const char* suffix) {
    std::vector<std::string> ids;
    const size_t slen = strlen(suffix);
    const std::string dir = root_ + "/" + subdir;
#ifdef _WIN32
    WIN32_FIND_DATAW fd{};
    HANDLE h = FindFirstFileW(widen(dir + "/*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return ids;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string name = narrow(fd.cFileName);
        if (name.size() > slen && name.compare(name.size() - slen, slen, suffix) == 0) {
            std::string id = name.substr(0, name.size() - slen);
            if (valid_id(id)) ids.push_back(std::move(id));
        }
    } while (FindNextFileW(h, &fd));
    FindClose(h);
#else
    DIR* d = ::opendir(dir.c_str());
    if (!d) return ids;
    while (struct dirent* e = ::readdir(d)) {
        std::string name = e->d_name;
        if (name.size() > slen && name.compare(name.size() - slen, slen, suffix) == 0) {
            std::string id = name.substr(0, name.size() - slen);
            if (valid_id(id)) ids.push_back(std::move(id));
        }
    }
    ::closedir(d);
#endif
    return ids;
}

// The revision number of a conversation, a project, a prompt or a preset: 1 when it is made, one more at every save (of a
// conversation: at every save that changes more than its name, star or project). 0: a file of 1.2 or before (projects, prompts and
// presets: of 1.3.1 or before), which has none. A save that says which revision it was made from ("rev") is refused when the file
// has moved on, so two open pages cannot overwrite each other.
static i64 stored_rev(const Json& j) {
    const Json* r = j.find("rev");
    return r && r->is_int() && r->as_i64() > 0 ? r->as_i64() : 0;
}
// false: the save is refused, and no says why
static bool rev_fits(const Json& body, i64 rev, const char* what, StoreResult& no) {
    const Json* r = body.find("rev");
    if (!r || r->is_null()) return true;
    if (!r->is_int() || r->as_i64() < 0) { no = err_res(400, "'rev' must be a whole number from 0"); return false; }
    if (r->as_i64() == rev) return true;
    no = err_res(409, strf("this %s was changed elsewhere: the save was made from revision %lld, the file is at %lld", what, (long long)r->as_i64(), (long long)rev),
                 "revision_conflict");
    return false;
}

// ================================================================================================ Projects
static std::string serialize_project(const std::string& id, i64 rev, const std::string& name, const std::string& desc,
                                     const std::string& sys, const std::string& color,
                                     const std::vector<std::string>& file_ids, i64 created_at, i64 updated_at) {
    std::string s = "{\"id\":" + jq(id) + ",\"rev\":" + std::to_string(rev) + ",\"name\":" + jq(name) + ",\"description\":" + jq(desc) +
                    ",\"system_prompt\":" + jq(sys) + ",\"color\":" + jq(color) + ",\"file_ids\":[";
    for (size_t i = 0; i < file_ids.size(); i++) {
        if (i) s.push_back(',');
        json_quote(s, file_ids[i]);
    }
    s += strf("],\"created_at\":%lld,\"updated_at\":%lld}", (long long)created_at, (long long)updated_at);
    return s;
}

static bool extract_string_array(const Json* arr, std::vector<std::string>& out) {
    if (!arr || !arr->is_array()) return false;
    out.clear();
    for (size_t i = 0; i < arr->size(); i++) {
        if (!arr->at(i).is_string()) return false;
        const std::string& v = arr->at(i).as_string();
        if (WorkspaceStore::valid_id(v)) out.push_back(v);
    }
    return true;
}

StoreResult WorkspaceStore::list_projects() {
    std::lock_guard<std::mutex> lk(mu_);
    struct Item { i64 updated; std::string raw; };
    std::vector<Item> items;
    for (const std::string& id : list_json_ids("projects")) {
        std::string raw;
        if (!read_all(proj_path(id), raw)) continue;
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        items.push_back({j.i64_or("updated_at", 0), std::move(raw)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.updated > b.updated; });
    std::string body = "{\"projects\":[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i) body.push_back(',');
        body += items[i].raw;
    }
    body += "]}";
    return {200, "application/json", std::move(body), ""};
}

StoreResult WorkspaceStore::get_project(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid project id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string raw;
    StoreResult no;
    if (!read_one(proj_path(id), raw, "project", no)) return no;
    return {200, "application/json", std::move(raw), ""};
}

// field caps of a project: every list call returns every project in full, so each one must stay small
static std::string project_limits(const std::string& desc, const std::string& sys, const std::string& color,
                                  const std::vector<std::string>& fids) {
    const size_t kText = (size_t)64 << 10;
    if (desc.size() > kText || sys.size() > kText) return "project 'description' and 'system_prompt' are limited to 64 KB each";
    if (color.size() > 64) return "project 'color' is limited to 64 bytes";
    if (fids.size() > 256) return "a project holds at most 256 files";
    return "";
}

StoreResult WorkspaceStore::create_project(const Json& body) {
    std::lock_guard<std::mutex> lk(mu_);
    const i64 ts = now_ms();
    return new_project(new_id("proj"), body, ts, ts);
}
StoreResult WorkspaceStore::new_project(const std::string& id, const Json& body, i64 created, i64 updated) {
    if (!body.is_object()) return err_res(400, "project body must be a JSON object");
    std::string name = body.string_or("name", "");
    if (name.empty()) return err_res(400, "project 'name' is required");
    cut_utf8(name, 160);
    std::string desc = body.string_or("description", "");
    std::string sys = body.string_or("system_prompt", "");
    std::string color = body.string_or("color", "");
    std::vector<std::string> fids;
    if (const Json* f = body.find("file_ids"); f && !f->is_null()) {
        if (!extract_string_array(f, fids)) return err_res(400, "'file_ids' must be an array of file ids");
    }
    if (std::string e = project_limits(desc, sys, color, fids); !e.empty()) return err_res(400, e);
    std::string raw = serialize_project(id, 1, name, desc, sys, color, fids, created, updated);
    if (!atomic_write(proj_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to write project to disk");
    return {201, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::update_project(std::string_view id, const Json& body) {
    if (!valid_id(id)) return err_res(400, "invalid project id");
    if (!body.is_object()) return err_res(400, "project body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    std::string cur_raw;
    StoreResult no;
    if (!read_one(proj_path(id), cur_raw, "project", no)) return no;
    Json cur;
    if (!safe_parse_json(cur_raw, cur) || !cur.is_object()) return err_res(500, "corrupted project file");
    const i64 rev = stored_rev(cur);
    if (!rev_fits(body, rev, "project", no)) return no;

    std::string name = body.has("name") ? body.string_or("name", "") : cur.string_or("name", "");
    if (name.empty()) return err_res(400, "project 'name' cannot be empty");
    cut_utf8(name, 160);
    std::string desc = body.has("description") ? body.string_or("description", "") : cur.string_or("description", "");
    std::string sys = body.has("system_prompt") ? body.string_or("system_prompt", "") : cur.string_or("system_prompt", "");
    std::string color = body.has("color") ? body.string_or("color", "") : cur.string_or("color", "");
    std::vector<std::string> fids;
    if (const Json* f = body.find("file_ids"); f && !f->is_null()) {
        if (!extract_string_array(f, fids)) return err_res(400, "'file_ids' must be an array of file ids");
    } else {
        extract_string_array(cur.find("file_ids"), fids);
    }
    if (std::string e = project_limits(desc, sys, color, fids); !e.empty()) return err_res(400, e);
    const i64 created_at = cur.i64_or("created_at", now_ms());
    const i64 updated_at = now_ms();
    std::string raw = serialize_project(std::string(id), rev + 1, name, desc, sys, color, fids, created_at, updated_at);
    std::vector<std::string> old_fids;
    extract_string_array(cur.find("file_ids"), old_fids);
    if (!atomic_write(proj_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to save project");
    std::vector<std::string> removed;
    for (const std::string& f : old_fids)
        if (std::find(fids.begin(), fids.end(), f) == fids.end()) removed.push_back(f);
    delete_orphan_files(removed);
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::delete_project(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid project id");
    std::lock_guard<std::mutex> lk(mu_);
    if (!path_is_file(proj_path(id))) return err_res(404, "project not found", "not_found");
    std::vector<std::string> cand;
    {
        std::string raw;
        Json j;
        if (read_all(proj_path(id), raw) && safe_parse_json(raw, j) && j.is_object()) file_refs_of(j, cand);
    }
    if (!delete_file_path(proj_path(id))) return err_res(500, "failed to delete project");
    // Unassign conversations belonging to this project (keep the conversations themselves safe!)
    int waits = 10;
    for (const std::string& cid : list_json_ids("conversations")) {
        std::string raw;
        if (get(conv_path(cid), raw, waits) != Got::Ok) continue;
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        if (j.string_or("project_id", "") == id) {
            std::string updated = "{";
            for (size_t i = 0; i < j.size(); i++) {
                if (i) updated.push_back(',');
                json_quote(updated, j.key(i));
                updated.push_back(':');
                if (j.key(i) == "project_id") updated += "\"\"";
                else json_dump(j.at(i), updated);
            }
            updated.push_back('}');
            atomic_write(conv_path(cid), updated.data(), updated.size());
        }
    }
    const int nf = delete_orphan_files(cand);
    return {200, "application/json", strf("{\"deleted\":true,\"files_deleted\":%d}", nf), ""};
}

// ================================================================================================ Conversations
static std::string serialize_conversation(const std::string& id, const std::string& title, const std::string& project_id,
                                          const std::string& system_prompt, const std::string& messages_json,
                                          const std::vector<std::string>& file_ids, const std::string& settings_json,
                                          const std::string& extra, i64 rev, i64 created_at, i64 updated_at) {
    std::string s = "{\"id\":" + jq(id) + ",\"rev\":" + std::to_string(rev) + ",\"title\":" + jq(title) + ",\"project_id\":" + jq(project_id) +
                    ",\"system_prompt\":" + jq(system_prompt) + ",\"messages\":" + messages_json + ",\"file_ids\":[";
    for (size_t i = 0; i < file_ids.size(); i++) {
        if (i) s.push_back(',');
        json_quote(s, file_ids[i]);
    }
    s += "],\"settings\":" + settings_json + extra +
         strf(",\"created_at\":%lld,\"updated_at\":%lld}", (long long)created_at, (long long)updated_at);
    return s;
}

// The name, the star and the project of a conversation never conflict: a request with only these needs no revision number (stored_rev)
// and leaves it as it is.
static bool only_labels(const Json& body) {
    for (size_t i = 0; i < body.size(); i++)
        if (body.key(i) != "title" && body.key(i) != "pinned" && body.key(i) != "project_id") return false;
    return true;
}

// Pass-through fields of a conversation (branch tree and flags): nodes (array), active_leaf and session (string or
// null), pinned (bool). A field absent from the body keeps its stored value. Returns "" or an error message.
static const size_t kConvLimit = (size_t)64 << 20;
// "" when the text of a conversation can be stored, and read again
static std::string too_large(const std::string& raw) {
    if (raw.size() > kConvLimit) return "conversation exceeds 64 MB limit";
    return json_validate(raw, 64, WorkspaceStore::kStoredValues).empty() ? "" : "this conversation cannot be saved: it holds too many JSON values, or they are nested too deep";
}
static std::string conv_extras(const Json& body, const Json* cur, std::string& out) {
    struct F { const char* key; int kind; };   // 0 array, 1 string or null, 2 bool
    static const F fields[] = {{"nodes", 0}, {"active_leaf", 1}, {"session", 1}, {"pinned", 2}};
    for (const F& f : fields) {
        const Json* v = body.find(f.key);
        if (!v && cur) v = cur->find(f.key);
        if (!v) continue;
        const bool ok = f.kind == 0 ? (v->is_array() || v->is_null())
                      : f.kind == 1 ? (v->is_string() || v->is_null())
                                    : (v->type() == Json::BOOL);
        if (!ok) return std::string("'") + f.key + (f.kind == 0 ? "' must be an array" : f.kind == 1 ? "' must be a string or null" : "' must be a boolean");
        if (v->is_string() && v->as_string().size() > 256) return std::string("'") + f.key + "' is limited to 256 bytes";
        out += ",\"";
        out += f.key;
        out += "\":";
        json_dump(*v, out);
    }
    return "";
}

// ---- text from outside (src/tools/taint.h). Every node of a stored conversation carries "untrusted":
// [{"kind","source"}] when it holds an attachment, a retrieved passage or a tool result, and the conversation lists every
// distinct source it has ever held ("untrusted"; it never shrinks, and forks, compact copies and imports pass theirs on).
// Saving a conversation records the same sources for the approval tier of the tools, and tells the exfiltration check what
// is private in it.
static void add_source(std::vector<taint::Source>& v, std::string kind, const std::string& source) {
    if (!taint::valid_kind(kind)) kind = "unknown";
    std::string s = net::clean_source(api_utf8_sanitize(source));
    for (auto& x : v) if (x.kind == kind && x.source == s) return;
    if (v.size() < 1000) v.push_back({std::move(kind), std::move(s)});
}
static void add_given(std::vector<taint::Source>& v, const Json* given) {
    if (!given || !given->is_array()) return;
    for (size_t i = 0; i < given->size(); i++)
        if (given->at(i).is_object()) add_source(v, given->at(i).string_or("kind", "unknown"), given->at(i).string_or("source", ""));
}
static std::string sources_text(const std::vector<taint::Source>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); i++) { if (i) o += ","; o += taint::source_json(v[i].kind, v[i].source); }
    return o + "]";
}

// kind and name of a stored file; "" when it is unknown. text receives its content when it is a text file.
std::string WorkspaceStore::file_source(const std::string& id, std::string& name, std::string* text) {
    std::string raw;
    Json j;
    if (!valid_id(id) || !read_all(file_meta_path(id), raw) || !safe_parse_json(raw, j) || !j.is_object()) return "";
    name = j.string_or("name", id);
    const bool img = j.bool_or("is_image", false);
    if (text && !img && j.bool_or("is_text", false)) read_all(file_bin_path(id), *text);
    return img ? "image" : "document";
}

std::vector<taint::Source> WorkspaceStore::node_sources(const Json& m, const std::string& conv) {
    std::vector<taint::Source> v;
    const std::string role = m.string_or("role", "");
    const Json* given = m.find("untrusted");
    add_given(v, given);
    std::string content = m.string_or("content", "");
    if (role == "tool" && !(given && given->is_array())) add_source(v, "tool", "tool " + m.string_or("name", "?"));
    // The text itself, scanned once per piece. A result of this conversation is known already (tool_call recorded it); it
    // is new in a fork. Of the other messages, only imported ones are outside text themselves.
    if (role == "tool" && !v.empty()) {
        const std::string text = net::unwrap_untrusted(content);
        taint::add(conv, v[0].kind, v[0].source, text, taint::result_key(content));
        if (v[0].kind != "web" && v[0].kind != "search") tools::private_context_add(conv, text);
    } else if (role != "tool") {
        for (auto& s : std::vector<taint::Source>(v)) if (s.kind == "import") taint::add(conv, s.kind, s.source, content);
    }
    if (role == "user") { tools::private_context_add(conv, content); tools::user_urls_add(conv, content); }
    if (const Json* at = m.find("attachments"); at && at->is_array())
        for (size_t k = 0; k < at->size(); k++) {
            if (!at->at(k).is_object()) continue;
            const std::string id = at->at(k).string_or("id", "");
            add_file(conv, id, at->at(k).string_or("name", id), v);
        }
    if (const Json* b = m.find("book"); b && b->is_object()) {                    // text of a book (reading.h)
        add_source(v, "document", "book: " + b->string_or("title", "?"));
        taint::add(conv, "document", v.back().source);
    }
    if (const Json* r = m.find("retrieval"); r && r->is_object() && r->find("context")) {
        const std::string ctx = r->string_or("context", ""), src = "index " + r->string_or("index", "?");
        add_source(v, "retrieval", src);
        taint::add(conv, "retrieval", v.back().source, ctx);
        tools::private_context_add(conv, ctx);
    }
    return v;
}

void WorkspaceStore::add_file(const std::string& conv, const std::string& id, std::string name, std::vector<taint::Source>& v) {
    const std::string key = "file:" + id;
    const bool seen = tools::private_file_seen(conv, id);        // text read at the first save of this process only
    std::string text, kind = file_source(id, name, seen ? nullptr : &text);
    if (kind.empty()) kind = "document";
    add_source(v, kind, name);
    taint::add(conv, kind, name, text, key);
    if (!text.empty()) tools::private_context_add(conv, text);
}

// messages or nodes with the "untrusted" member of each recomputed; every source found is added to all
std::string WorkspaceStore::mark_nodes(const Json& arr, const std::string& conv, std::vector<taint::Source>& all) {
    std::string out = "[";
    for (size_t i = 0; i < arr.size(); i++) {
        if (i) out += ",";
        const Json& m = arr.at(i);
        if (!m.is_object()) { json_dump(m, out); continue; }
        const std::vector<taint::Source> v = node_sources(m, conv);
        for (auto& s : v) add_source(all, s.kind, s.source);
        out += "{";
        bool first = true;
        for (size_t k = 0; k < m.size(); k++) {
            if (m.key(k) == "untrusted") continue;
            if (!first) out += ",";
            first = false;
            json_quote(out, m.key(k));
            out += ":";
            json_dump(m.at(k), out);
        }
        // a tool result keeps an empty list: the engine wrote it (a calculation, a refusal)
        if (!v.empty() || m.string_or("role", "") == "tool") out += std::string(first ? "" : ",") + "\"untrusted\":" + sources_text(v);
        out += "}";
    }
    return out + "]";
}

// the whole conversation: marks messages and nodes, then writes the "untrusted" member of the conversation into extra
void WorkspaceStore::mark_conversation(const std::string& conv, const std::string& project, const std::string& sys, const Json& body, const Json* cur,
                                       std::string& msgs_json, std::string& extra) {
    std::vector<taint::Source> all;
    if (cur) add_given(all, cur->find("untrusted"));
    add_given(all, body.find("untrusted"));
    Json msgs, ex;
    if (safe_parse_json(msgs_json, msgs) && msgs.is_array()) msgs_json = mark_nodes(msgs, conv, all);
    const std::string t = "{" + (extra.empty() ? extra : extra.substr(1)) + "}";
    if (safe_parse_json(t, ex) && ex.is_object()) {
        extra.clear();
        for (size_t k = 0; k < ex.size(); k++) {
            extra += ",";
            json_quote(extra, ex.key(k));
            extra += ":";
            if (ex.key(k) == "nodes" && ex.at(k).is_array()) extra += mark_nodes(ex.at(k), conv, all);
            else json_dump(ex.at(k), extra);
        }
        if (const Json* s = ex.find("session"); s && s->is_string() && !s->as_string().empty()) add_source(all, "library", s->as_string());
    }
    tools::private_context_add(conv, sys);
    if (!project.empty()) {
        std::string raw;
        Json p;
        std::vector<std::string> fids;
        if (read_all(proj_path(project), raw) && safe_parse_json(raw, p) && p.is_object()) {
            tools::private_context_add(conv, p.string_or("system_prompt", ""));
            extract_string_array(p.find("file_ids"), fids);
        }
        for (auto& id : fids) add_file(conv, id, id, all);
    }
    // sources known by name only (a fork, a compact copy, an import, a library document)
    const std::vector<taint::Source> have = taint::sources(conv);
    for (auto& s : all) {
        bool h = false;
        for (auto& x : have) h |= x.kind == s.kind && x.source == s.source;
        if (!h) taint::add(conv, s.kind, s.source);
    }
    for (auto& s : have) add_source(all, s.kind, s.source);
    if (!all.empty()) extra += ",\"untrusted\":" + sources_text(all);
}

void WorkspaceStore::file_refs_of(const Json& j, std::vector<std::string>& out) {
    if (const Json* f = j.find("file_ids"); f && f->is_array())
        for (size_t i = 0; i < f->size(); i++)
            if (f->at(i).is_string()) out.push_back(f->at(i).as_string());
    for (const char* list : {"messages", "nodes"}) {
        const Json* ms = j.find(list);
        if (!ms || !ms->is_array()) continue;
        for (size_t i = 0; i < ms->size(); i++) {
            const Json& m = ms->at(i);
            if (!m.is_object()) continue;
            const Json* at = m.find("attachments");
            if (!at || !at->is_array()) continue;
            for (size_t k = 0; k < at->size(); k++) {
                const Json& a = at->at(k);
                if (a.is_object() && a.find("id") && a.find("id")->is_string()) out.push_back(a.find("id")->as_string());
            }
        }
    }
}

bool WorkspaceStore::collect_file_refs(std::vector<std::string>& out, std::string_view except, std::vector<std::string>* mine) {
    int waits = 10;
    bool all = true;
    for (const char* sub : {"conversations", "projects"}) {
        for (const std::string& id : list_json_ids(sub)) {
            std::string raw;
            const Got g = get(root_ + "/" + sub + "/" + id + ".json", raw, waits);
            if (g == Got::Missing) continue;
            Json j;
            if (g == Got::Ok && safe_parse_json(raw, j) && j.is_object()) file_refs_of(j, mine && id == except ? *mine : out);
            else all = false;
        }
    }
    return all;
}

int WorkspaceStore::delete_orphan_files(const std::vector<std::string>& candidates) {
    if (candidates.empty()) return 0;
    std::vector<std::string> refs;
    if (!collect_file_refs(refs)) return 0;
    std::set<std::string> used(refs.begin(), refs.end());
    std::set<std::string> done;
    int n = 0;
    for (const std::string& id : candidates) {
        if (!valid_id(id) || used.count(id) || !done.insert(id).second) continue;
        bool any = false;
        if (path_is_file(file_meta_path(id))) any = delete_file_path(file_meta_path(id)) || any;
        if (path_is_file(file_bin_path(id))) any = delete_file_path(file_bin_path(id)) || any;
        if (any) n++;
    }
    return n;
}

StoreResult WorkspaceStore::list_conversations(std::string_view project_filter) {
    std::lock_guard<std::mutex> lk(mu_);
    struct Item { i64 updated; std::string summary; };
    std::vector<Item> items;
    int waits = 10;
    for (const std::string& id : list_json_ids("conversations")) {
        std::string raw;
        if (get(conv_path(id), raw, waits) != Got::Ok) continue;
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        std::string pid = j.string_or("project_id", "");
        if (!project_filter.empty()) {
            if (project_filter == "__none__") { if (!pid.empty()) continue; }
            else if (pid != project_filter) continue;
        }
        const Json* ms = j.find("messages");
        const size_t n_msgs = (ms && ms->is_array()) ? ms->size() : 0;
        const std::string preview = ms ? build_preview(*ms) : "";
        const i64 created_at = j.i64_or("created_at", 0);
        const i64 updated_at = j.i64_or("updated_at", 0);
        std::string sum = "{\"id\":" + jq(id) +
                          ",\"title\":" + jq(j.string_or("title", "New chat")) +
                          ",\"project_id\":" + jq(pid) +
                          ",\"message_count\":" + std::to_string(n_msgs) +
                          ",\"preview\":" + jq(preview) +
                          (j.bool_or("pinned", false) ? ",\"pinned\":true" : "") +
                          strf(",\"created_at\":%lld,\"updated_at\":%lld}", (long long)created_at, (long long)updated_at);
        items.push_back({updated_at, std::move(sum)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.updated > b.updated; });
    std::string body = "{\"conversations\":[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i) body.push_back(',');
        body += items[i].summary;
    }
    body += "]}";
    return {200, "application/json", std::move(body), ""};
}

StoreResult WorkspaceStore::get_conversation(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid conversation id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string raw;
    StoreResult no;
    if (!read_one(conv_path(id), raw, "conversation", no)) return no;
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::create_conversation(const Json& body) {
    std::lock_guard<std::mutex> lk(mu_);
    const i64 ts = now_ms();
    return new_conversation(new_id("conv"), body, ts, ts);
}
StoreResult WorkspaceStore::new_conversation(const std::string& id, const Json& body, i64 created, i64 updated) {
    if (!body.is_object()) return err_res(400, "conversation body must be a JSON object");
    std::string title = body.string_or("title", "New chat");
    if (title.empty()) title = "New chat";
    cut_utf8(title, 200);
    std::string pid = body.string_or("project_id", "");
    if (!pid.empty() && !valid_id(pid)) return err_res(400, "invalid project_id");
    std::string sys = body.string_or("system_prompt", "");
    std::string msgs_json = "[]";
    if (const Json* m = body.find("messages"); m && !m->is_null()) {
        if (!m->is_array()) return err_res(400, "'messages' must be an array");
        msgs_json = json_stringify(*m);
    }
    std::vector<std::string> fids;
    if (const Json* f = body.find("file_ids"); f && !f->is_null()) {
        if (!extract_string_array(f, fids)) return err_res(400, "'file_ids' must be an array of file ids");
    }
    std::string set_json = "{}";
    if (const Json* st = body.find("settings"); st && !st->is_null()) {
        if (!st->is_object()) return err_res(400, "'settings' must be an object");
        set_json = json_stringify(*st);
    }
    std::string extra;
    if (std::string e = conv_extras(body, nullptr, extra); !e.empty()) return err_res(400, e);
    mark_conversation(id, pid, sys, body, nullptr, msgs_json, extra);
    std::string raw = serialize_conversation(id, title, pid, sys, msgs_json, fids, set_json, extra, 1, created, updated);
    if (const std::string e = too_large(raw); !e.empty()) return err_res(413, e, "too_large");
    if (!atomic_write(conv_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to write conversation to disk");
    return {201, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::update_conversation(std::string_view id, const Json& body) {
    if (!valid_id(id)) return err_res(400, "invalid conversation id");
    if (!body.is_object()) return err_res(400, "conversation body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    std::string cur_raw;
    StoreResult no;
    if (!read_one(conv_path(id), cur_raw, "conversation", no)) return no;
    Json cur;
    if (!safe_parse_json(cur_raw, cur) || !cur.is_object()) return err_res(500, "corrupted conversation file");
    const i64 rev = stored_rev(cur);
    if (!rev_fits(body, rev, "conversation", no)) return no;

    std::string title = body.has("title") ? body.string_or("title", "") : cur.string_or("title", "New chat");
    if (title.empty()) title = "New chat";
    cut_utf8(title, 200);
    std::string pid = body.has("project_id") ? body.string_or("project_id", "") : cur.string_or("project_id", "");
    if (!pid.empty() && !valid_id(pid)) return err_res(400, "invalid project_id");
    std::string sys = body.has("system_prompt") ? body.string_or("system_prompt", "") : cur.string_or("system_prompt", "");

    std::string msgs_json = "[]";
    if (const Json* m = body.find("messages"); m && !m->is_null()) {
        if (!m->is_array()) return err_res(400, "'messages' must be an array");
        msgs_json = json_stringify(*m);
    } else if (const Json* cm = cur.find("messages"); cm && cm->is_array()) {
        msgs_json = json_stringify(*cm);
    }

    std::vector<std::string> fids;
    if (const Json* f = body.find("file_ids"); f && !f->is_null()) {
        if (!extract_string_array(f, fids)) return err_res(400, "'file_ids' must be an array of file ids");
    } else {
        extract_string_array(cur.find("file_ids"), fids);
    }

    std::string set_json = "{}";
    if (const Json* st = body.find("settings"); st && !st->is_null()) {
        if (!st->is_object()) return err_res(400, "'settings' must be an object");
        set_json = json_stringify(*st);
    } else if (const Json* cs = cur.find("settings"); cs && cs->is_object()) {
        set_json = json_stringify(*cs);
    }

    std::string extra;
    if (std::string e = conv_extras(body, &cur, extra); !e.empty()) return err_res(400, e);
    const i64 created_at = cur.i64_or("created_at", now_ms());
    const i64 updated_at = now_ms();
    mark_conversation(std::string(id), pid, sys, body, &cur, msgs_json, extra);
    std::string raw = serialize_conversation(std::string(id), title, pid, sys, msgs_json, fids, set_json, extra, only_labels(body) ? rev : rev + 1, created_at, updated_at);
    if (const std::string e = too_large(raw); !e.empty()) return err_res(413, e, "too_large");
    if (!atomic_write(conv_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to save conversation");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::delete_conversation(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid conversation id");
    std::lock_guard<std::mutex> lk(mu_);
    if (!path_is_file(conv_path(id))) return err_res(404, "conversation not found", "not_found");
    std::vector<std::string> cand;
    {
        std::string raw;
        Json j;
        StoreResult no;
        if (!read_one(conv_path(id), raw, "conversation", no)) return no;
        if (safe_parse_json(raw, j) && j.is_object()) file_refs_of(j, cand);
    }
    if (!delete_file_path(conv_path(id))) return err_res(500, "failed to delete conversation");
    taint::forget(std::string(id));
    permit::chat_deleted(std::string(id));
    tools::private_context_forget(std::string(id));
    // the conversation's attachments go with it, unless another conversation or a project still uses them
    const int nf = delete_orphan_files(cand);
    return {200, "application/json", strf("{\"deleted\":true,\"files_deleted\":%d}", nf), ""};
}

// ---- for privacy.h
std::vector<ConvFile> WorkspaceStore::conversation_files(std::string_view id) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ConvFile> out;
    std::vector<std::string> mine, refs;
    const bool all = collect_file_refs(refs, id, &mine);         // when one cannot be read, every file stays: it may need them
    const std::set<std::string> others(refs.begin(), refs.end());
    std::set<std::string> done;
    for (const std::string& f : mine) {
        std::string raw;
        Json j;
        if (!valid_id(f) || !done.insert(f).second || !read_all(file_meta_path(f), raw) || !safe_parse_json(raw, j) || !j.is_object()) continue;
        out.push_back({f, j.string_or("name", f), (u64)std::max<i64>(0, j.i64_or("size", 0)), !all || others.count(f) > 0});
    }
    return out;
}
std::vector<ConvCopy> WorkspaceStore::conversation_copies(std::string_view id, const std::set<std::string>& nodes) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ConvCopy> out;
    for (const std::string& x : list_json_ids("conversations")) {
        std::string raw;
        Json j;
        if (x == id || !read_all(conv_path(x), raw) || !safe_parse_json(raw, j) || !j.is_object()) continue;
        const Json* st = j.find("settings");
        bool hit = st && st->is_object() && st->string_or("copy_of", "") == id;
        for (const char* list : {"messages", "nodes"}) {
            const Json* ms = j.find(list);
            for (size_t i = 0; !hit && ms && ms->is_array() && i < ms->size(); i++)
                hit = ms->at(i).is_object() && nodes.count(ms->at(i).string_or("id", "")) > 0;
        }
        if (hit) out.push_back({x, j.string_or("title", "New chat"), raw.size()});
    }
    return out;
}
int WorkspaceStore::conversations_naming(const std::string& text, std::string_view except) {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (const std::string& x : list_json_ids("conversations")) {
        std::string raw;
        if (x != except && read_all(conv_path(x), raw) && raw.find(jq(text)) != std::string::npos) n++;
    }
    return n;
}
std::vector<ConvCopy> WorkspaceStore::old_conversations(i64 before_ms, bool keep_pinned) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ConvCopy> out;
    for (const std::string& x : list_json_ids("conversations")) {
        std::string raw;
        Json j;
        if (!read_all(conv_path(x), raw) || !safe_parse_json(raw, j) || !j.is_object()) continue;
        const i64 t = j.i64_or("updated_at", 0);
        if (t <= 0 || t >= before_ms || (keep_pinned && j.bool_or("pinned", false))) continue;
        out.push_back({x, j.string_or("title", "New chat"), raw.size()});
    }
    return out;
}
std::vector<ConvFile> WorkspaceStore::unused_files(i64 before_ms, bool& all) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> refs;
    std::vector<ConvFile> out;
    all = collect_file_refs(refs);
    if (!all) return out;
    const std::set<std::string> used(refs.begin(), refs.end());
    for (const std::string& f : list_json_ids("files", ".meta.json")) {
        std::string raw;
        Json j;
        if (used.count(f) || !read_all(file_meta_path(f), raw) || !safe_parse_json(raw, j) || !j.is_object()) continue;
        const i64 t = j.i64_or("created_at", 0);
        if (t > 0 && t < before_ms) out.push_back({f, j.string_or("name", f), (u64)std::max<i64>(0, j.i64_or("size", 0))});
    }
    return out;
}
bool WorkspaceStore::file_exists(std::string_view id) {
    return valid_id(id) && (path_is_file(file_meta_path(id)) || path_is_file(file_bin_path(id)));
}

// ================================================================================================ Files
StoreResult WorkspaceStore::list_files() {
    std::lock_guard<std::mutex> lk(mu_);
    struct Item { i64 created; std::string raw; };
    std::vector<Item> items;
    for (const std::string& id : list_json_ids("files", ".meta.json")) {
        std::string raw;
        if (!read_all(file_meta_path(id), raw)) continue;
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        items.push_back({j.i64_or("created_at", 0), std::move(raw)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.created > b.created; });
    std::string body = "{\"files\":[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i) body.push_back(',');
        body += items[i].raw;
    }
    body += "]}";
    return {200, "application/json", std::move(body), ""};
}

StoreResult WorkspaceStore::get_file_meta(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid file id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string raw;
    StoreResult no;
    if (!read_one(file_meta_path(id), raw, "file", no)) return no;
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::get_file_data(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid file id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string meta_raw, bin;
    StoreResult r;
    if (!read_one(file_meta_path(id), meta_raw, "file", r) || !read_one(file_bin_path(id), bin, "file", r)) return r;
    Json meta;
    std::string mime = "application/octet-stream";
    std::string name = std::string(id);
    if (safe_parse_json(meta_raw, meta) && meta.is_object()) {
        mime = meta.string_or("mime_type", mime);
        name = sanitize_filename(meta.string_or("name", name));
    }
    r.status = 200;
    if (is_safe_inline_image_mime(mime)) {
        r.content_type = mime;
    } else if (mime.compare(0, 5, "text/") == 0 || mime == "application/json") {
        r.content_type = "text/plain; charset=utf-8";
    } else {
        r.content_type = "application/octet-stream";
        r.content_disposition = "attachment; filename=\"" + name + "\"";
    }
    r.body = std::move(bin);
    return r;
}

StoreResult WorkspaceStore::upload_file(const Json& body) {
    if (!body.is_object()) return err_res(400, "file upload body must be a JSON object");
    std::string name = sanitize_filename(body.string_or("name", "attachment"));
    std::string mime = body.string_or("mime_type", "application/octet-stream");
    std::vector<u8> bytes;
    const Json* jtext = body.find("text");
    const Json* jb64 = body.find("data_base64");
    if (jtext && jtext->is_string()) {
        const std::string& t = jtext->as_string();
        bytes.assign(t.begin(), t.end());
        if (mime == "application/octet-stream") mime = "text/plain";
    } else if (jb64 && jb64->is_string()) {
        std::string err;
        if (!vision::base64_decode(jb64->as_string(), bytes, &err))
            return err_res(400, "invalid data_base64: " + err);
    } else {
        return err_res(400, "file upload requires 'text' or 'data_base64'");
    }
    std::lock_guard<std::mutex> lk(mu_);
    return new_file(new_id("file"), name, mime, bytes);
}
StoreResult WorkspaceStore::new_file(const std::string& id, const std::string& name, const std::string& mime, const std::vector<u8>& bytes) {
    if (bytes.size() > kFileLimit)
        return err_res(413, "file exceeds 32 MB upload limit");

    const bool is_img = is_safe_inline_image_mime(mime);
    const bool is_txt = !is_img && (looks_like_text_mime(mime, name) ||
                                    (bytes.size() <= ((size_t)4 << 20) &&
                                     utf8_valid(std::string_view((const char*)bytes.data(), bytes.size())) &&
                                     memchr(bytes.data(), 0, bytes.size()) == nullptr));
    const u64 h = vision::content_hash64(bytes.data(), bytes.size());

    const i64 ts = now_ms();
    if (!atomic_write(file_bin_path(id), bytes.data(), bytes.size()))
        return err_res(500, "failed to store file contents");

    std::string meta = "{\"id\":" + jq(id) +
                       ",\"name\":" + jq(name) +
                       ",\"mime_type\":" + jq(mime) +
                       strf(",\"size\":%zu", bytes.size()) +
                       ",\"is_image\":" + (is_img ? "true" : "false") +
                       ",\"is_text\":" + (is_txt ? "true" : "false") +
                       strf(",\"hash\":\"%016llx\",\"created_at\":%lld}", (unsigned long long)h, (long long)ts);
    if (!atomic_write(file_meta_path(id), meta.data(), meta.size())) {
        delete_file_path(file_bin_path(id));
        return err_res(500, "failed to store file metadata");
    }
    return {201, "application/json", std::move(meta), ""};
}

// ---- objects of a backup, already checked (backup.cpp)
static i64 past(i64 t) { const i64 now = now_ms(); return t > 0 && t < now ? t : now; }
StoreResult WorkspaceStore::restore_project(const std::string& id, const Json& body, i64 created, i64 updated) {
    std::lock_guard<std::mutex> lk(mu_);
    return new_project(id, body, past(created), past(updated));
}
StoreResult WorkspaceStore::restore_conversation(const std::string& id, const Json& body, i64 created, i64 updated) {
    std::lock_guard<std::mutex> lk(mu_);
    return new_conversation(id, body, past(created), past(updated));
}
StoreResult WorkspaceStore::restore_file(const std::string& id, const Json& meta, const std::string& b64) {
    std::vector<u8> bytes;
    if (!vision::base64_decode(b64, bytes)) return err_res(400, "the contents of an attachment are damaged");
    std::string mime = meta.string_or("mime_type", "");
    if (mime.empty() || mime.size() > 200) mime = "application/octet-stream";
    std::lock_guard<std::mutex> lk(mu_);
    return new_file(id, sanitize_filename(meta.string_or("name", "attachment")), mime, bytes);
}
bool WorkspaceStore::id_in_use(const std::string& id) const {
    return path_is_file(proj_path(id)) || path_is_file(conv_path(id)) || path_is_file(file_meta_path(id)) || path_is_file(file_bin_path(id));
}

StoreResult WorkspaceStore::delete_file(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid file id");
    std::lock_guard<std::mutex> lk(mu_);
    const bool had_meta = path_is_file(file_meta_path(id));
    const bool had_bin = path_is_file(file_bin_path(id));
    if (!had_meta && !had_bin) return err_res(404, "file not found", "not_found");
    if (had_meta) delete_file_path(file_meta_path(id));
    if (had_bin) delete_file_path(file_bin_path(id));
    return {200, "application/json", "{\"deleted\":true}", ""};
}

// ================================================================================================ Prompts and presets
std::string WorkspaceStore::item_path(const std::string& kind, std::string_view id) const {
    return root_ + "/" + kind + "/" + std::string(id) + ".json";
}

namespace {

bool valid_command(const std::string& c) {
    if (c.size() > 64) return false;
    for (char ch : c)
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-')) return false;
    return true;
}

// Builds the stored object of a prompt or preset from a request body (cur: the stored object on update, fields absent
// from the body are kept). Returns "" or an error message.
std::string build_item(const std::string& kind, const Json& body, const Json* cur, const std::string& id, i64 rev, i64 created,
                       i64 updated, std::string& out) {
    auto pick = [&](const char* k) -> const Json* {
        const Json* v = body.find(k);
        if (!v && cur) v = cur->find(k);
        return v;
    };
    const Json* nm = pick("name");
    if (!nm || !nm->is_string() || nm->as_string().empty()) return "'name' is required";
    if (nm->as_string().size() > 160) return "'name' is limited to 160 bytes";
    out = "{\"id\":" + jq(id) + ",\"rev\":" + std::to_string(rev) + ",\"name\":" + jq(nm->as_string());
    if (kind == "prompts") {
        const Json* cmd = pick("command");
        std::string c = cmd && cmd->is_string() ? cmd->as_string() : "";
        if (cmd && !cmd->is_null() && !cmd->is_string()) return "'command' must be a string";
        if (!valid_command(c)) return "'command' must match [A-Za-z0-9_-]{0,64}";
        const Json* tx = pick("text");
        if (!tx || !tx->is_string()) return "'text' is required";
        if (tx->as_string().size() > ((size_t)256 << 10)) return "'text' is limited to 256 KB";
        out += ",\"command\":" + jq(c) + ",\"text\":" + jq(tx->as_string());
    } else {
        struct N { const char* k; double lo, hi; bool integer, nullable; };
        static const N nums[] = {{"temperature", 0, 2, false, false}, {"top_p", 0, 1, false, false},
                                 {"min_p", 0, 1, false, false},       {"top_k", 0, 1 << 30, true, false},
                                 {"seed", -9007199254740991.0, 9007199254740991.0, true, true},
                                 {"max_tokens", 1, 1 << 30, true, false},
                                 {"max_reasoning_tokens", 1, 1 << 30, true, true}};
        for (const N& n : nums) {
            const Json* v = pick(n.k);
            if (!v || v->is_null()) {
                if (n.nullable) { out += ",\""; out += n.k; out += "\":null"; }
                continue;
            }
            if (!v->is_number() || (n.integer && !v->is_int())) return std::string("'") + n.k + "' must be a" + (n.integer ? "n integer" : " number");
            const double d = v->as_double();
            if (!(d >= n.lo && d <= n.hi)) return std::string("'") + n.k + "' is out of range";
            out += ",\"";
            out += n.k;
            out += "\":";
            json_dump(*v, out);
        }
        const Json* ef = pick("reasoning_effort");
        if (ef && !ef->is_null()) {
            if (!ef->is_string() || (ef->as_string() != "low" && ef->as_string() != "high" && ef->as_string() != "max"))
                return "'reasoning_effort' must be low, high or max";
            out += ",\"reasoning_effort\":" + jq(ef->as_string());
        }
        // max_tokens is a choice of the user: the page of 1.4.0 wrote 2048 into every preset, without this mark
        const Json* own = body.find("max_tokens") ? body.find("own_limit") : pick("own_limit");
        if (own && !own->is_null()) {
            if (!own->is_bool()) return "'own_limit' must be a boolean";
            if (own->as_bool()) out += ",\"own_limit\":true";
        }
    }
    out += strf(",\"created\":%lld,\"updated\":%lld}", (long long)created, (long long)updated);
    return "";
}

} // namespace

StoreResult WorkspaceStore::list_items(const std::string& kind) {
    std::lock_guard<std::mutex> lk(mu_);
    struct Item { std::string name; std::string raw; };
    std::vector<Item> items;
    for (const std::string& id : list_json_ids(kind)) {
        std::string raw;
        if (!read_all(item_path(kind, id), raw)) continue;
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        items.push_back({j.string_or("name", ""), std::move(raw)});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.name < b.name; });
    std::string body = "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i) body.push_back(',');
        body += items[i].raw;
    }
    body += "]}";
    return {200, "application/json", std::move(body), ""};
}

StoreResult WorkspaceStore::get_item(const std::string& kind, std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string raw;
    StoreResult no;
    if (!read_one(item_path(kind, id), raw, "entry", no)) return no;
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::create_item(const std::string& kind, const Json& body) {
    if (!body.is_object()) return err_res(400, "the body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    if (list_json_ids(kind).size() >= 4096) return err_res(400, "at most 4096 entries");
    const std::string id = new_id(kind == "prompts" ? "prompt" : "preset");
    const i64 ts = now_ms();
    std::string raw;
    if (std::string e = build_item(kind, body, nullptr, id, 1, ts, ts, raw); !e.empty()) return err_res(400, e);
    if (!atomic_write(item_path(kind, id), raw.data(), raw.size())) return err_res(500, "failed to write to disk");
    return {201, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::update_item(const std::string& kind, std::string_view id, const Json& body) {
    if (!valid_id(id)) return err_res(400, "invalid id");
    if (!body.is_object()) return err_res(400, "the body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    std::string cur_raw;
    StoreResult no;
    if (!read_one(item_path(kind, id), cur_raw, "entry", no)) return no;
    Json cur;
    if (!safe_parse_json(cur_raw, cur) || !cur.is_object()) return err_res(500, "corrupted file");
    const i64 rev = stored_rev(cur);
    if (!rev_fits(body, rev, kind == "prompts" ? "prompt" : "preset", no)) return no;
    std::string raw;
    if (std::string e = build_item(kind, body, &cur, std::string(id), rev + 1, cur.i64_or("created", now_ms()), now_ms(), raw); !e.empty())
        return err_res(400, e);
    if (!atomic_write(item_path(kind, id), raw.data(), raw.size())) return err_res(500, "failed to write to disk");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::delete_item(const std::string& kind, std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid id");
    std::lock_guard<std::mutex> lk(mu_);
    if (!path_is_file(item_path(kind, id))) return err_res(404, "not found", "not_found");
    if (!delete_file_path(item_path(kind, id))) return err_res(500, "failed to delete");
    return {200, "application/json", "{\"deleted\":true,\"id\":" + jq(id) + "}", ""};
}

// ================================================================================================ Search
namespace {

// Text as the search compares it: lower case, Latin letters without their accents, "oe" for the ligature, plain
// apostrophes and spaces. at: for each byte of the result, where its character starts in s; then s.size().
// Ends when the result is longer than stop; returns the offset in s of the character that did it, or s.size().
size_t fold(std::string_view s, std::string& o, std::vector<size_t>* at = nullptr, size_t stop = (size_t)-1) {
    static const char k[] = "aaaaaa1ceeeeiiiidnooooo.ouuuuy.3aaaaaa1ceeeeiiiidnooooo.ouuuuy.y"      // U+00C0 to U+017F; . = kept as it is
                            "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiii44jjkkkllllllllllnnnnnnnnnoooooo22rrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzzs";
    static_assert(sizeof k == 193, "one letter per code point");
    const auto u = [&](size_t i) { return i < s.size() ? (unsigned char)s[i] : 0u; };
    o.clear();
    size_t i = 0;
    while (i < s.size()) {
        const unsigned c = u(i), d = u(i + 1), e = u(i + 2);
        size_t n = 1;
        std::string_view r = s.substr(i, 1);
        char low;
        if (c >= 'A' && c <= 'Z') { low = (char)(c + 32); r = {&low, 1}; }
        else if (c >= 0xC3 && c <= 0xC5 && (d & 0xC0) == 0x80) {
            const char* q = &k[(c - 0xC3) * 64 + (d & 63)];
            n = 2;
            r = *q == '.' ? s.substr(i, 2) : *q == '1' ? "ae" : *q == '2' ? "oe" : *q == '3' ? "ss" : *q == '4' ? "ij" : std::string_view(q, 1);
        } else if ((c == 0xCC && (d & 0xC0) == 0x80) || (c == 0xCD && d >= 0x80 && d < 0xB0)) { n = 2; r = ""; }      // combining accents
        else if (c == 0xC2 && d == 0xA0) { n = 2; r = " "; }
        else if (c == 0xE2 && d == 0x80 && (e == 0x98 || e == 0x99 || e == 0xAF)) { n = 3; r = e == 0xAF ? " " : "'"; }
        o += r;
        if (at) at->insert(at->end(), r.size(), i);
        if (o.size() > stop) return i;
        i += n;
    }
    if (at) at->push_back(s.size());
    return s.size();
}

void html_escape_into(std::string& o, std::string_view s) {
    for (char c : s) {
        if (c == '<') o += "&lt;";
        else if (c == '>') o += "&gt;";
        else if (c == '&') o += "&amp;";
        else if (c == '\n' || c == '\r' || c == '\t') o += ' ';
        else o += c;
    }
}

// The words of a search. A text matches when it has them all, in any order.
struct Words {
    std::string all;                  // folded, one space between two words
    std::vector<std::string> w;
    explicit Words(const std::string& query) {
        std::string f, x;
        fold(query, f);
        for (char c : f + " ") {
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { x += c; continue; }
            if (!x.empty()) { all += (w.empty() ? "" : " ") + x; w.push_back(x); }
            x.clear();
        }
    }
    bool in(const std::string& folded) const {
        return std::all_of(w.begin(), w.end(), [&](const std::string& x) { return folded.find(x) != std::string::npos; });
    }
    // "" = no match; else the text around the words as they were typed, or else around the longest one: HTML-escaped,
    // the words in <mark>, cut on UTF-8 boundaries
    std::string snippet(std::string_view text) const {
        std::string f;
        fold(text, f);
        if (!in(f)) return "";
        std::vector<std::string> mark{all};
        size_t p = f.find(all);
        if (p == std::string::npos) {
            mark = w;
            p = f.find(*std::max_element(w.begin(), w.end(), [](const std::string& a, const std::string& b) { return a.size() < b.size(); }));
        }
        const size_t pos = fold(text, f, nullptr, p);
        size_t a = pos > 60 ? pos - 60 : 0, b = std::min(text.size(), pos + all.size() + 80);
        while (a > 0 && ((unsigned char)text[a] & 0xC0) == 0x80) a--;
        while (b < text.size() && ((unsigned char)text[b] & 0xC0) == 0x80) b++;
        const std::string_view win = text.substr(a, b - a);
        std::vector<size_t> at;
        fold(win, f, &at);
        std::vector<char> on(win.size() + 1, 0);
        for (const std::string& x : mark)
            for (size_t q = f.find(x); q != std::string::npos; q = f.find(x, q + x.size())) {
                size_t e = q + x.size();
                while (e < f.size() && at[e] == at[e - 1]) e++;       // the first half of a ligature: all of it
                std::fill(on.begin() + (long long)at[q], on.begin() + (long long)at[e], 1);
            }
        std::string o = a > 0 ? "..." : "";
        for (size_t i = 0; i < win.size();) {
            size_t e = i;
            while (e < win.size() && on[e] == on[i]) e++;
            if (on[i]) o += "<mark>";
            html_escape_into(o, win.substr(i, e - i));
            if (on[i]) o += "</mark>";
            i = e;
        }
        if (b < text.size()) o += "...";
        return api_utf8_sanitize(o);
    }
};

} // namespace

StoreResult WorkspaceStore::search(const std::string& query, int limit) {
    if (query.empty()) return err_res(400, "'q' is required");
    if (query.size() > 200) return err_res(400, "'q' is limited to 200 bytes");
    if (limit < 1) limit = 50;
    if (limit > 200) limit = 200;
    const Words q(query);
    if (q.w.empty()) return err_res(400, "'q' is required");
    Words raw_q = q;                      // the words as they are written in a JSON file
    for (std::string& x : raw_q.w) { x = jq(x); x = x.substr(1, x.size() - 2); }
    struct Hit { i64 updated; std::string json; };
    std::vector<Hit> hits;
    std::lock_guard<std::mutex> lk(mu_);
    for (const std::string& id : list_json_ids("conversations")) {
        std::string raw, low;
        if (!read_all(conv_path(id), raw)) continue;
        fold(raw, low);
        if (!raw_q.in(low)) continue;     // cheap filter
        Json j;
        if (!safe_parse_json(raw, j) || !j.is_object()) continue;
        const std::string title = j.string_or("title", "New chat");
        const i64 upd = j.i64_or("updated_at", 0);
        std::string node, snippet = q.snippet(title);
        for (const char* list : {"messages", "nodes"}) {
            if (!snippet.empty() && !node.empty()) break;
            const Json* ms = j.find(list);
            if (!ms || !ms->is_array()) continue;
            for (size_t i = 0; i < ms->size() && (snippet.empty() || node.empty()); i++) {
                const Json& m = ms->at(i);
                if (!m.is_object()) continue;
                for (const char* f : {"content", "reasoning"}) {
                    const std::string sn = q.snippet(m.string_or(f, ""));
                    if (sn.empty()) continue;
                    if (snippet.empty()) snippet = sn;
                    if (node.empty()) node = m.string_or("id", "");
                    break;
                }
            }
        }
        if (snippet.empty()) continue;
        std::string h = "{\"kind\":\"conversation\",\"id\":" + jq(id) + ",\"node\":" + (node.empty() ? std::string("null") : jq(node)) +
                        ",\"title\":" + jq(title) + ",\"snippet\":" + jq(snippet) + strf(",\"updated\":%lld}", (long long)upd);
        hits.push_back({upd, std::move(h)});
    }
    for (const std::string& id : list_json_ids("files", ".meta.json")) {
        std::string meta_raw;
        Json meta;
        if (!read_all(file_meta_path(id), meta_raw) || !safe_parse_json(meta_raw, meta) || !meta.is_object()) continue;
        if (!meta.bool_or("is_text", false)) continue;
        const std::string name = meta.string_or("name", id);
        std::string text, snippet = q.snippet(name);
        if (snippet.empty() && read_all(file_bin_path(id), text)) snippet = q.snippet(text);
        if (snippet.empty()) continue;
        const i64 upd = meta.i64_or("created_at", 0);
        hits.push_back({upd, "{\"kind\":\"file\",\"id\":" + jq(id) + ",\"node\":null,\"title\":" + jq(name) + ",\"snippet\":" + jq(snippet) +
                                 strf(",\"updated\":%lld}", (long long)upd)});
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.updated > b.updated; });
    std::string body = "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < hits.size() && (int)i < limit; i++) {
        if (i) body.push_back(',');
        body += hits[i].json;
    }
    body += "]}";
    return {200, "application/json", std::move(body), ""};
}

// ================================================================================================ Hook routes
namespace {

hooks::HttpReply to_reply(const StoreResult& r) {
    hooks::HttpReply h;
    h.status = r.status;
    h.content_type = r.content_type;
    h.body = r.body;
    h.headers.push_back({"Cache-Control", "no-store"});
    return h;
}

std::string url_decode(std::string_view s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '+') o += ' ';
        else if (c == '%' && i + 2 < s.size()) {
            auto hx = [](char x) { return x >= '0' && x <= '9' ? x - '0' : x >= 'a' && x <= 'f' ? x - 'a' + 10 : x >= 'A' && x <= 'F' ? x - 'A' + 10 : -1; };
            int h1 = hx(s[i + 1]), h2 = hx(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) { o += (char)(h1 * 16 + h2); i += 2; }
            else o += c;
        } else o += c;
    }
    return o;
}

std::string query_value(const std::string& query, const char* key) {
    const std::string k = std::string(key) + "=";
    size_t p = 0;
    while (p <= query.size()) {
        size_t e = query.find('&', p);
        if (e == std::string::npos) e = query.size();
        if (query.compare(p, k.size(), k) == 0) return url_decode(std::string_view(query).substr(p + k.size(), e - p - k.size()));
        p = e + 1;
    }
    return "";
}

bool collection_route(const std::string& kind, const hooks::HttpCall& c, hooks::HttpReply& out) {
    WorkspaceStore* st = hooks::workspace();
    if (!st) { out = hooks::error_reply(404, "the workspace store is off (--workspace-dir off)", "not_found"); return true; }
    const std::string base = "/api/" + kind;
    const bool get = c.method == "GET" || c.method == "HEAD";
    Json body;
    if (c.method == "POST" || c.method == "PUT") body = Json::parse(c.body.data(), c.body.size());
    if (c.path == base) {
        if (get) out = to_reply(st->list_items(kind));
        else if (c.method == "POST") out = to_reply(st->create_item(kind, body));
        else { out = hooks::error_reply(405, "method not allowed"); out.headers.push_back({"Allow", "GET, HEAD, POST"}); }
        return true;
    }
    const std::string id = c.path.substr(base.size() + 1);
    if (!WorkspaceStore::valid_id(id)) { out = hooks::error_reply(404, "not found", "not_found"); return true; }
    if (get) out = to_reply(st->get_item(kind, id));
    else if (c.method == "PUT") out = to_reply(st->update_item(kind, id, body));
    else if (c.method == "DELETE") out = to_reply(st->delete_item(kind, id));
    else { out = hooks::error_reply(405, "method not allowed"); out.headers.push_back({"Allow", "GET, HEAD, PUT, DELETE"}); }
    return true;
}

[[maybe_unused]] const bool reg_prompts = hooks::add_route("/api/prompts", [](const hooks::HttpCall& c, hooks::HttpReply& r) {
    return collection_route("prompts", c, r);
});
[[maybe_unused]] const bool reg_presets = hooks::add_route("/api/presets", [](const hooks::HttpCall& c, hooks::HttpReply& r) {
    return collection_route("presets", c, r);
});
[[maybe_unused]] const bool reg_search = hooks::add_route("/api/search", [](const hooks::HttpCall& c, hooks::HttpReply& r) {
    if (c.path != "/api/search") return false;
    WorkspaceStore* st = hooks::workspace();
    if (!st) { r = hooks::error_reply(404, "the workspace store is off (--workspace-dir off)", "not_found"); return true; }
    if (c.method != "GET" && c.method != "HEAD") { r = hooks::error_reply(405, "method not allowed"); r.headers.push_back({"Allow", "GET, HEAD"}); return true; }
    const std::string lim = query_value(c.query, "limit");
    r = to_reply(st->search(query_value(c.query, "q"), lim.empty() ? 50 : atoi(lim.c_str())));
    return true;
});

} // namespace

} // namespace nc
