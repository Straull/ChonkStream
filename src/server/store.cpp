// store.cpp — see store.h.
#include "store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "../vision/img_decode.h"
#include "api.h"   // json_quote, api_utf8_sanitize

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
    if (!json_validate(raw).empty()) return false;
    out = Json::parse(raw.data(), raw.size());
    return true;
}

std::string sanitize_filename(std::string_view name) {
    std::string out;
    out.reserve(std::min<size_t>(name.size(), 180));
    for (char c : name) {
        unsigned char u = (unsigned char)c;
        if (u < 0x20 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|')
            out.push_back('_');
        else
            out.push_back(c);
        if (out.size() >= 180) break;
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
            if (t.size() > 140) t = api_utf8_sanitize(t.substr(0, 140));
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
           mkdir_p(root_ + "/files");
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
    if (!MoveFileExW(widen(tmp).c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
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

bool WorkspaceStore::read_all(const std::string& path, std::string& out) {
#ifdef _WIN32
    FILE* f = _wfopen(widen(path).c_str(), L"rb");
#else
    FILE* f = fopen(path.c_str(), "rb");
#endif
    if (!f) return false;
    out.clear();
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    bool err = ferror(f) != 0;
    fclose(f);
    return !err;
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

// ================================================================================================ Projects
static std::string serialize_project(const std::string& id, const std::string& name, const std::string& desc,
                                     const std::string& sys, const std::string& color,
                                     const std::vector<std::string>& file_ids, i64 created_at, i64 updated_at) {
    std::string s = "{\"id\":" + jq(id) + ",\"name\":" + jq(name) + ",\"description\":" + jq(desc) +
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
    if (!read_all(proj_path(id), raw)) return err_res(404, "project not found", "not_found");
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
    if (!body.is_object()) return err_res(400, "project body must be a JSON object");
    std::string name = body.string_or("name", "");
    if (name.empty()) return err_res(400, "project 'name' is required");
    if (name.size() > 160) name.resize(160);
    std::string desc = body.string_or("description", "");
    std::string sys = body.string_or("system_prompt", "");
    std::string color = body.string_or("color", "");
    std::vector<std::string> fids;
    if (const Json* f = body.find("file_ids"); f && !f->is_null()) {
        if (!extract_string_array(f, fids)) return err_res(400, "'file_ids' must be an array of file ids");
    }
    if (std::string e = project_limits(desc, sys, color, fids); !e.empty()) return err_res(400, e);
    std::lock_guard<std::mutex> lk(mu_);
    const std::string id = new_id("proj");
    const i64 ts = now_ms();
    std::string raw = serialize_project(id, name, desc, sys, color, fids, ts, ts);
    if (!atomic_write(proj_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to write project to disk");
    return {201, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::update_project(std::string_view id, const Json& body) {
    if (!valid_id(id)) return err_res(400, "invalid project id");
    if (!body.is_object()) return err_res(400, "project body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    std::string cur_raw;
    if (!read_all(proj_path(id), cur_raw)) return err_res(404, "project not found", "not_found");
    Json cur;
    if (!safe_parse_json(cur_raw, cur) || !cur.is_object()) return err_res(500, "corrupted project file");

    std::string name = body.has("name") ? body.string_or("name", "") : cur.string_or("name", "");
    if (name.empty()) return err_res(400, "project 'name' cannot be empty");
    if (name.size() > 160) name.resize(160);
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
    std::string raw = serialize_project(std::string(id), name, desc, sys, color, fids, created_at, updated_at);
    if (!atomic_write(proj_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to save project");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::delete_project(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid project id");
    std::lock_guard<std::mutex> lk(mu_);
    if (!path_is_file(proj_path(id))) return err_res(404, "project not found", "not_found");
    if (!delete_file_path(proj_path(id))) return err_res(500, "failed to delete project");
    // Unassign conversations belonging to this project (keep the conversations themselves safe!)
    for (const std::string& cid : list_json_ids("conversations")) {
        std::string raw;
        if (!read_all(conv_path(cid), raw)) continue;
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
    return {200, "application/json", "{\"deleted\":true}", ""};
}

// ================================================================================================ Conversations
static std::string serialize_conversation(const std::string& id, const std::string& title, const std::string& project_id,
                                          const std::string& system_prompt, const std::string& messages_json,
                                          const std::vector<std::string>& file_ids, const std::string& settings_json,
                                          i64 created_at, i64 updated_at) {
    std::string s = "{\"id\":" + jq(id) + ",\"title\":" + jq(title) + ",\"project_id\":" + jq(project_id) +
                    ",\"system_prompt\":" + jq(system_prompt) + ",\"messages\":" + messages_json + ",\"file_ids\":[";
    for (size_t i = 0; i < file_ids.size(); i++) {
        if (i) s.push_back(',');
        json_quote(s, file_ids[i]);
    }
    s += "],\"settings\":" + settings_json +
         strf(",\"created_at\":%lld,\"updated_at\":%lld}", (long long)created_at, (long long)updated_at);
    return s;
}

StoreResult WorkspaceStore::list_conversations(std::string_view project_filter) {
    std::lock_guard<std::mutex> lk(mu_);
    struct Item { i64 updated; std::string summary; };
    std::vector<Item> items;
    for (const std::string& id : list_json_ids("conversations")) {
        std::string raw;
        if (!read_all(conv_path(id), raw)) continue;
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
    if (!read_all(conv_path(id), raw)) return err_res(404, "conversation not found", "not_found");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::create_conversation(const Json& body) {
    if (!body.is_object()) return err_res(400, "conversation body must be a JSON object");
    std::string title = body.string_or("title", "New chat");
    if (title.empty()) title = "New chat";
    if (title.size() > 200) title.resize(200);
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
    std::lock_guard<std::mutex> lk(mu_);
    const std::string id = new_id("conv");
    const i64 ts = now_ms();
    std::string raw = serialize_conversation(id, title, pid, sys, msgs_json, fids, set_json, ts, ts);
    if (raw.size() > ((size_t)16 << 20)) return err_res(413, "conversation exceeds 16 MB limit");
    if (!atomic_write(conv_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to write conversation to disk");
    return {201, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::update_conversation(std::string_view id, const Json& body) {
    if (!valid_id(id)) return err_res(400, "invalid conversation id");
    if (!body.is_object()) return err_res(400, "conversation body must be a JSON object");
    std::lock_guard<std::mutex> lk(mu_);
    std::string cur_raw;
    if (!read_all(conv_path(id), cur_raw)) return err_res(404, "conversation not found", "not_found");
    Json cur;
    if (!safe_parse_json(cur_raw, cur) || !cur.is_object()) return err_res(500, "corrupted conversation file");

    std::string title = body.has("title") ? body.string_or("title", "") : cur.string_or("title", "New chat");
    if (title.empty()) title = "New chat";
    if (title.size() > 200) title.resize(200);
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

    const i64 created_at = cur.i64_or("created_at", now_ms());
    const i64 updated_at = now_ms();
    std::string raw = serialize_conversation(std::string(id), title, pid, sys, msgs_json, fids, set_json, created_at, updated_at);
    if (raw.size() > ((size_t)16 << 20)) return err_res(413, "conversation exceeds 16 MB limit");
    if (!atomic_write(conv_path(id), raw.data(), raw.size()))
        return err_res(500, "failed to save conversation");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::delete_conversation(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid conversation id");
    std::lock_guard<std::mutex> lk(mu_);
    if (!path_is_file(conv_path(id))) return err_res(404, "conversation not found", "not_found");
    if (!delete_file_path(conv_path(id))) return err_res(500, "failed to delete conversation");
    return {200, "application/json", "{\"deleted\":true}", ""};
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
    if (!read_all(file_meta_path(id), raw)) return err_res(404, "file not found", "not_found");
    return {200, "application/json", std::move(raw), ""};
}

StoreResult WorkspaceStore::get_file_data(std::string_view id) {
    if (!valid_id(id)) return err_res(400, "invalid file id");
    std::lock_guard<std::mutex> lk(mu_);
    std::string meta_raw, bin;
    if (!read_all(file_meta_path(id), meta_raw) || !read_all(file_bin_path(id), bin))
        return err_res(404, "file not found", "not_found");
    Json meta;
    std::string mime = "application/octet-stream";
    std::string name = std::string(id);
    if (safe_parse_json(meta_raw, meta) && meta.is_object()) {
        mime = meta.string_or("mime_type", mime);
        name = sanitize_filename(meta.string_or("name", name));
    }
    StoreResult r;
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
    if (bytes.size() > ((size_t)32 << 20))
        return err_res(413, "file exceeds 32 MB upload limit");

    const bool is_img = is_safe_inline_image_mime(mime);
    const bool is_txt = !is_img && (looks_like_text_mime(mime, name) ||
                                    (bytes.size() <= ((size_t)4 << 20) &&
                                     utf8_valid(std::string_view((const char*)bytes.data(), bytes.size())) &&
                                     memchr(bytes.data(), 0, bytes.size()) == nullptr));
    const u64 h = vision::content_hash64(bytes.data(), bytes.size());

    std::lock_guard<std::mutex> lk(mu_);
    const std::string id = new_id("file");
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

} // namespace nc
