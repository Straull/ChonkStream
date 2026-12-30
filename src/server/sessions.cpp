// sessions.cpp — see sessions.h.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "sessions.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

#include "../load/json.h"
#include "api.h"      // json_quote, json_validate

namespace nc {

namespace {

std::string jq(std::string_view s) { std::string r; json_quote(r, s); return r; }
long long unix_ms() {
    return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct DirFile { std::string name; u64 size = 0; long long mtime = 0; };
std::vector<DirFile> list_dir(const std::string& dir) {
    std::vector<DirFile> out;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((widen_path(dir) + L"\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        char b[1024];
        const int n = WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, b, (int)sizeof b, nullptr, nullptr);
        if (n <= 1) continue;
        DirFile f;
        f.name.assign(b, (size_t)n - 1);
        f.size = ((u64)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        f.mtime = (long long)(((u64)fd.ftLastWriteTime.dwHighDateTime << 32) | fd.ftLastWriteTime.dwLowDateTime);
        out.push_back(std::move(f));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return out;
}
} // namespace
bool make_dirs(const std::string& dir) {
    const std::wstring w = widen_path(dir);
    for (size_t i = 3; i <= w.size(); i++)
        if (i == w.size() || w[i] == L'\\') CreateDirectoryW(w.substr(0, i).c_str(), nullptr);     // existing ones fail: fine
    const DWORD a = GetFileAttributesW(w.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}
namespace {
// true when the file is gone afterwards
bool erase_file(const std::string& path) {
    return DeleteFileW(widen_path(path).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND || GetLastError() == ERROR_PATH_NOT_FOUND;
}
bool ends_with(const std::string& s, const char* e) { const size_t n = strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }

bool parse_text(const std::vector<char>& b, Json& j) {
    if (b.empty() || !json_validate(std::string_view(b.data(), b.size()), 64, (size_t)4 << 20).empty()) return false;
    j = Json::parse(b.data(), b.size());
    return true;
}
std::string str_of(const Json& j, const char* k) { const Json* v = j.find(k); return v && v->is_string() ? v->as_string() : std::string(); }
long long int_of(const Json& j, const char* k) { const Json* v = j.find(k); return v && v->is_int() ? v->as_i64() : 0; }
bool bool_of(const Json& j, const char* k) { const Json* v = j.find(k); return v && v->is_bool() && v->as_bool(); }

void calls_json(std::string& o, const std::vector<ToolCall>& calls) {
    o += "[";
    for (size_t i = 0; i < calls.size(); i++)
        o += std::string(i ? "," : "") + "{\"type\":\"function\",\"function\":{\"name\":" + jq(calls[i].name) + ",\"arguments\":" + jq(calls[i].arguments) + "}}";
    o += "]";
}
void calls_parse(const Json* v, std::vector<ToolCall>& out) {
    if (!v || !v->is_array()) return;
    for (size_t i = 0; i < v->size(); i++)
        if (const Json* f = v->at(i).find("function")) out.push_back({str_of(*f, "name"), str_of(*f, "arguments")});
}

} // namespace
void messages_json(std::string& o, const std::vector<ChatMessage>& msgs) {
    o += "[";
    for (size_t i = 0; i < msgs.size(); i++) {
        const ChatMessage& m = msgs[i];
        o += std::string(i ? "," : "") + "{\"role\":" + jq(m.role) + ",\"content\":";
        if (m.parts.empty()) o += jq(m.content);
        else {
            o += "[";
            for (size_t k = 0; k < m.parts.size(); k++) {
                const ContentPart& p = m.parts[k];
                if (k) o += ",";
                if (p.kind == ContentPart::TEXT) { o += "{\"type\":\"text\",\"text\":" + jq(p.text) + "}"; continue; }
                const std::string size = p.image.empty() ? p.text : std::to_string(p.image.size());
                o += "{\"type\":\"image_url\",\"image_url\":{\"url\":\"\"},\"nc_image\":{\"hash\":\"" + strf("%016llx", (unsigned long long)p.hash) +
                     "\",\"mime\":" + jq(p.mime) + ",\"bytes\":" + jq(size) + "}}";
            }
            o += "]";
        }
        if (!m.reasoning.empty()) o += ",\"reasoning_content\":" + jq(m.reasoning);
        if (!m.tool_calls.empty()) { o += ",\"tool_calls\":"; calls_json(o, m.tool_calls); }
        o += "}";
    }
    o += "]";
}
namespace {
void messages_parse(const Json& v, std::vector<ChatMessage>& out) {
    for (size_t i = 0; v.is_array() && i < v.size(); i++) {
        const Json& x = v.at(i);
        ChatMessage m;
        m.role = str_of(x, "role");
        m.reasoning = str_of(x, "reasoning_content");
        calls_parse(x.find("tool_calls"), m.tool_calls);
        const Json* c = x.find("content");
        if (c && c->is_string()) m.content = c->as_string();
        bool any = false;
        for (size_t k = 0; c && c->is_array() && k < c->size(); k++) {      // as parse_chat builds it: content = the texts joined
            ContentPart p;
            if (const Json* im = c->at(k).find("nc_image")) {
                p.kind = ContentPart::IMAGE;
                p.hash = strtoull(str_of(*im, "hash").c_str(), nullptr, 16);
                p.mime = str_of(*im, "mime");
                p.text = str_of(*im, "bytes");
            } else {
                p.text = str_of(c->at(k), "text");
                if (any) m.content += "\n";
                m.content += p.text;
                any = true;
            }
            m.parts.push_back(std::move(p));
        }
        out.push_back(std::move(m));
    }
}
std::string build_text(const Json* b) {        // the fields of build_json (version.h), in its order
    if (!b || !b->is_object()) return "{}";
    return "{\"version\":" + jq(str_of(*b, "version")) + ",\"commit\":" + jq(str_of(*b, "commit")) + ",\"dirty\":" + (bool_of(*b, "dirty") ? "true" : "false") +
           ",\"kernel_hash\":" + jq(str_of(*b, "kernel_hash")) + ",\"checkpoint_id\":" + jq(str_of(*b, "checkpoint_id")) + ",\"kv\":" + jq(str_of(*b, "kv")) +
           ",\"system_fingerprint\":" + jq(str_of(*b, "system_fingerprint")) + "}";
}

} // namespace

u64 fnv64(const void* p, size_t n, u64 h) {
    for (size_t i = 0; i < n; i++) { h ^= ((const u8*)p)[i]; h *= 0x100000001B3ull; }
    return h;
}

size_t restore_point_to_drop(const std::vector<int>& at, int now) {
    size_t drop = 0;
    double least = INFINITY;
    for (size_t i = 0; i + 1 < at.size(); i++) {
        const double cost = (double)(at[i] - (i ? at[i - 1] : 0)) * std::log((double)(now - at[i]) / (double)std::max(1, now - at[i + 1]));
        if (cost < least) { least = cost; drop = i; }
    }
    return drop;
}

bool may_replace_parked(const SavedConv& now, long long now_tokens, const SavedConv* saved, long long saved_tokens) {
    if (!saved) return true;
    if (now_tokens < kParkMin) return false;
    if (now_tokens >= saved_tokens) return true;
    for (const ChatMessage& m : now.msgs) if (m.role == "assistant") return true;       // a conversation that goes on
    auto first = [](const SavedConv& c) -> const ChatMessage* {
        for (const ChatMessage& m : c.msgs) if (m.role == "user") return &m;
        return nullptr;
    };
    const ChatMessage *a = first(now), *b = first(*saved);
    if (!a || !b || a->content != b->content || a->parts.size() != b->parts.size()) return false;
    for (size_t i = 0; i < a->parts.size(); i++) if (a->parts[i].kind != b->parts[i].kind || a->parts[i].hash != b->parts[i].hash) return false;
    return true;
}

namespace {
// false: a number that a double cannot hold exactly enough to be compared
bool canonical_json(std::string& o, const Json& v) {
    switch (v.type()) {
        case Json::NUL: o += "null"; return true;
        case Json::BOOL: o += v.as_bool() ? "true" : "false"; return true;
        case Json::STR: json_quote(o, v.as_string()); return true;
        case Json::NUM: {
            if (v.is_int()) { o += strf("%lld", (long long)v.as_i64()); return true; }
            const double d = v.as_double();
            if (!(std::fabs(d) < 9007199254740992.0)) return false;        // 2^53: from here on two different numbers may be one double
            o += d == std::trunc(d) ? strf("%lld", (long long)d) : strf("%.17g", d);
            return true;
        }
        case Json::ARR:
            o += '[';
            for (size_t i = 0; i < v.size(); i++) {
                if (i) o += ',';
                if (!canonical_json(o, v.at(i))) return false;
            }
            o += ']';
            return true;
        case Json::OBJ: {
            std::vector<size_t> by(v.size());
            for (size_t i = 0; i < by.size(); i++) by[i] = i;
            std::sort(by.begin(), by.end(), [&](size_t x, size_t y) { return v.key(x) < v.key(y); });
            o += '{';
            for (size_t i = 0; i < by.size(); i++) {
                if (i) o += ',';
                json_quote(o, v.key(by[i]));
                o += ':';
                if (!canonical_json(o, v.at(by[i]))) return false;
            }
            o += '}';
            return true;
        }
    }
    return false;
}
} // namespace

std::string canonical_args(const std::string& args) {
    const std::string s = strip_space(args);
    if (s.empty()) return "{}";
    if (!json_validate(s).empty()) return s;
    try {
        SoftErrors soft;                   // whatever the validator lets through, a comparison never ends the server
        std::string o;
        if (canonical_json(o, Json::parse(s.data(), s.size()))) return o;
    } catch (const FatalError&) {}
    return s;
}
bool same_calls(const std::vector<ToolCall>& a, const std::vector<ToolCall>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (strip_space(a[i].name) != strip_space(b[i].name)) return false;
        if (strip_space(a[i].arguments) != strip_space(b[i].arguments) && canonical_args(a[i].arguments) != canonical_args(b[i].arguments)) return false;
    }
    return true;
}

std::vector<u64> conv_hashes(const std::string& effort, const std::string& tools_json, const std::vector<ChatMessage>& msgs) {
    u64 h = FNV64_INIT;
    auto num = [&](u64 v) { h = fnv64(&v, 8, h); };
    auto str = [&](const std::string& s) { num(s.size()); h = fnv64(s.data(), s.size(), h); };
    str(effort);
    str(tools_json);
    std::vector<u64> out{h};
    for (const ChatMessage& m : msgs) {
        str(m.role);
        str(m.content);
        str(m.reasoning);
        num(m.tool_calls.size());
        for (const ToolCall& c : m.tool_calls) { str(strip_space(c.name)); str(canonical_args(c.arguments)); }
        num(m.parts.size());
        for (const ContentPart& p : m.parts) {
            num((u64)p.kind);
            if (p.kind == ContentPart::TEXT) str(p.text);
            else { num(p.hash); str(p.mime); str(p.image.empty() ? p.text : std::to_string(p.image.size())); }
        }
        out.push_back(h);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ sidecars
std::string side_json(const SideInfo& s, bool with_messages) {
    std::string o = "{\"name\":" + jq(s.name) + ",\"title\":" + jq(s.title) +
                    strf(",\"created\":%lld,\"tokens\":%lld,\"bytes\":%llu", s.created, s.tokens, (unsigned long long)s.bytes) +
                    ",\"effort\":" + jq(s.effort) + ",\"tools_hash\":\"" +
                    strf("%016llx", (unsigned long long)(s.conv.tools_json.empty() ? 0 : fnv64(s.conv.tools_json.data(), s.conv.tools_json.size()))) +
                    "\",\"ids_hash\":" + jq(s.ids_hash) + ",\"key\":" + jq(s.key) + ",\"build\":" + (s.build.empty() ? "{}" : s.build);
    if (!s.conv.conv_id.empty()) o += ",\"conversation\":" + jq(s.conv.conv_id);
    if (with_messages) {
        if (!s.sources_json.empty()) o += ",\"sources_json\":" + jq(s.sources_json);
        if (!s.conv.tools_json.empty()) o += ",\"tools_json\":" + jq(s.conv.tools_json);
        o += ",\"messages\":";
        messages_json(o, s.conv.msgs);
    }
    o += ",\"last\":{\"content\":" + jq(s.conv.content) + ",\"reasoning\":" + jq(s.conv.reasoning) + ",\"tool_calls\":";
    calls_json(o, s.conv.calls);
    o += std::string(",\"eos\":") + (s.conv.eos ? "true" : "false") + (s.conv.hidden ? ",\"hidden\":true" : "") + "}}";
    return o;
}

bool side_read(const std::string& path, SideInfo& s, bool with_conv) {
    std::vector<char> b;
    Json j;
    if (!file_exists(path) || !read_file(path, b) || !parse_text(b, j) || !j.is_object()) return false;
    s = SideInfo();
    s.name = str_of(j, "name");
    s.title = str_of(j, "title");
    s.effort = str_of(j, "effort");
    s.ids_hash = str_of(j, "ids_hash");
    s.key = str_of(j, "key");
    s.build = build_text(j.find("build"));
    s.created = int_of(j, "created");
    s.tokens = int_of(j, "tokens");
    s.bytes = (u64)std::max(0ll, int_of(j, "bytes"));
    if (!with_conv) return true;
    s.sources_json = str_of(j, "sources_json");
    s.conv.conv_id = str_of(j, "conversation");
    s.conv.effort = s.effort;
    s.conv.tools_json = str_of(j, "tools_json");
    if (const Json* m = j.find("messages")) messages_parse(*m, s.conv.msgs);
    if (const Json* l = j.find("last"); l && l->is_object()) {
        s.conv.content = str_of(*l, "content");
        s.conv.reasoning = str_of(*l, "reasoning");
        calls_parse(l->find("tool_calls"), s.conv.calls);
        s.conv.eos = bool_of(*l, "eos");
        s.conv.hidden = bool_of(*l, "hidden");
    }
    return true;
}

std::string build_key(const std::string& build) {
    if (build.empty() || !json_validate(build).empty()) return "";
    const Json j = Json::parse(build.data(), build.size());
    if (!j.is_object() || str_of(j, "checkpoint_id").empty()) return "";
    std::string t;
    for (const char* k : {"version", "commit", "kernel_hash", "checkpoint_id", "kv"}) t += str_of(j, k) + "\n";
    return strf("%016llx", (unsigned long long)fnv64(t.data(), t.size()));
}
bool same_build(const std::string& a, const std::string& b) { const std::string k = build_key(a); return !k.empty() && k == build_key(b); }

bool write_file_atomic(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    FILE* f = _wfopen(widen_path(tmp).c_str(), L"wb");
    if (!f) return false;
    bool ok = fwrite(text.data(), 1, text.size(), f) == text.size();
    if (fclose(f) != 0) ok = false;
    if (ok && MoveFileExW(widen_path(tmp).c_str(), widen_path(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    erase_file(tmp);
    return false;
}

// ------------------------------------------------------------------------------------------------ the conversation put aside
void AsideFile::open(const std::string& path, bool on, long long limit_ms, long long look_ms) {
    close();
    path_ = path;
    on_ = on;
    limit_ = limit_ms;
    look_ = std::max(1ll, look_ms);
    stop_ = warned_ = false;
    { std::lock_guard<std::mutex> g(mu_); erase(); }
    th_ = std::thread([this] { run(); });
}
void AsideFile::close() {
    { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (!path_.empty()) drop();
    path_.clear();
    on_ = false;
}
bool AsideFile::look(const Test& f) const {
    std::lock_guard<std::mutex> g(mu_);
    return (state_ == WAITS || state_ == CLAIMED) && f(s_);
}
bool AsideFile::claim(SideInfo& out) {
    std::lock_guard<std::mutex> g(mu_);
    if (state_ != WAITS) return false;
    out = s_;
    state_ = CLAIMED;
    return true;
}
void AsideFile::begin() {
    std::lock_guard<std::mutex> g(mu_);
    state_ = WRITING;
    left_ = false;                       // the new file replaces it, or drop() follows
}
void AsideFile::written(SideInfo s) {
    {
        std::lock_guard<std::mutex> g(mu_);
        s_ = std::move(s);
        state_ = WAITS;
        since_ = (long long)GetTickCount64();                  // counts while the PC sleeps
    }
    cv_.notify_all();
}
void AsideFile::drop() {
    { std::lock_guard<std::mutex> g(mu_); erase(); }
    cv_.notify_all();
}
bool AsideFile::drop_waiting(const Test& f) {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (state_ != WAITS || !f(s_)) return false;
        erase();
    }
    cv_.notify_all();
    return true;
}
void AsideFile::erase() {
    state_ = NONE;
    s_ = SideInfo();
    left_ = false;
    for (const char* e : {"", ".json", ".tmp", ".json.tmp"}) if (!erase_file(path_ + e)) left_ = true;
    if (left_ && !warned_) fprintf(stderr, "warning: the file of the conversation put aside is in use and is still there (it is tried again): %s\n", path_.c_str());
    warned_ = left_;
}
void AsideFile::run() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        const bool timed = state_ == WAITS && limit_ > 0;
        const long long rest = timed ? limit_ - ((long long)GetTickCount64() - since_) : 0;
        if (timed && rest <= 0) {
            erase();
            fprintf(stderr, "serve: the conversation put aside was not needed for %g min: its file %s\n", limit_ / 60000.0, left_ ? "will be deleted" : "is deleted");
        } else if (timed) cv_.wait_for(lk, std::chrono::milliseconds(std::min(rest, look_)));
        else if (state_ == NONE && left_) {
            cv_.wait_for(lk, std::chrono::milliseconds(look_));
            if (state_ == NONE && left_) erase();
        } else cv_.wait(lk);
    }
}

u64 disk_free_bytes(const std::string& dir) {
    std::wstring w = widen_path(dir);
    while (!w.empty()) {
        ULARGE_INTEGER f;
        if (GetDiskFreeSpaceExW(w.c_str(), &f, nullptr, nullptr)) return f.QuadPart;
        const size_t c = w.find_last_of(L'\\', w.size() - 2);
        if (c == std::wstring::npos || w.size() < 2) break;
        w.resize(c == 2 ? 3 : c);
        if (w.size() == 3) return GetDiskFreeSpaceExW(w.c_str(), &f, nullptr, nullptr) ? f.QuadPart : 0;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ snapshots
bool SnapshotStore::valid_name(const std::string& n) {
    if (n.empty() || n.size() > 64) return false;
    for (char c : n)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) return false;
    std::string b = n.substr(0, n.find('.'));       // CON, NUL, COM1, ... name a device whatever follows the dot
    for (char& c : b) c = (char)(c >= 'a' && c <= 'z' ? c - 32 : c);
    if (b == "CON" || b == "PRN" || b == "AUX" || b == "NUL") return false;
    return !(b.size() == 4 && (b.compare(0, 3, "COM") == 0 || b.compare(0, 3, "LPT") == 0) && b[3] >= '0' && b[3] <= '9');
}
void SnapshotStore::open(const std::string& dir, u64 quota) {
    dir_ = dir;
    quota_ = quota;
    // as large as the snapshot it was to become. One that another server writes now is open without sharing: it stays
    for (const DirFile& f : list_dir(dir_))
        for (const char* e : {".ncsess.tmp", ".ncsess.json.tmp"})
            if (ends_with(f.name, e) && valid_name(f.name.substr(0, f.name.size() - strlen(e)))) erase_file(dir_ + "\\" + f.name);
}
bool SnapshotStore::make_dir() const { return make_dirs(dir_); }
bool SnapshotStore::exists(const std::string& name) const { return file_exists(path(name)); }
u64 SnapshotStore::used(const std::string& except) const {
    u64 n = 0;
    const std::string a = except + ".ncsess", b = a + ".json";
    for (const DirFile& f : list_dir(dir_))
        if ((ends_with(f.name, ".ncsess") || ends_with(f.name, ".ncsess.json")) &&
            (except.empty() || (_stricmp(f.name.c_str(), a.c_str()) != 0 && _stricmp(f.name.c_str(), b.c_str()) != 0))) n += f.size;
    return n;
}
std::string SnapshotStore::list_json(const std::string& build) {
    std::lock_guard<std::mutex> g(mu_);
    const std::vector<DirFile> files = list_dir(dir_);
    std::map<std::string, const DirFile*> by;
    for (const DirFile& f : files) by[f.name] = &f;
    const std::string mine = build_key(build);
    std::map<std::string, Cached> keep;
    std::string o = "{\"object\":\"list\",\"data\":[";
    bool any = false;
    u64 used = 0;
    for (const DirFile& f : files) {
        if (ends_with(f.name, ".ncsess") || ends_with(f.name, ".ncsess.json")) used += f.size;
        if (!ends_with(f.name, ".ncsess")) continue;
        const std::string name = f.name.substr(0, f.name.size() - 7);
        if (!valid_name(name)) continue;
        Cached c;
        if (auto it = by.find(f.name + ".json"); it != by.end()) {
            if (auto k = cache_.find(name); k != cache_.end() && k->second.mtime == it->second->mtime && k->second.size == it->second->size) c = k->second;
            else {
                side_read(path(name) + ".json", c.s, false);
                c.mtime = it->second->mtime;
                c.size = it->second->size;
            }
        }
        o += std::string(any ? "," : "") + "{\"name\":" + jq(name) + ",\"title\":" + jq(c.s.title.empty() ? name : c.s.title) +
             strf(",\"created\":%lld,\"tokens\":%lld,\"bytes\":%llu", c.s.created, c.s.tokens, (unsigned long long)f.size) + ",\"effort\":" + jq(c.s.effort) +
             ",\"compatible\":" + (mine.empty() ? "null" : build_key(c.s.build) == mine ? "true" : "false") + "}";
        any = true;
        keep[name] = std::move(c);
    }
    cache_.swap(keep);
    return o + strf("],\"quota_bytes\":%llu,\"used_bytes\":%llu}", (unsigned long long)quota_, (unsigned long long)used);
}
std::vector<std::string> SnapshotStore::names() const {
    std::vector<std::string> v;
    for (const DirFile& f : list_dir(dir_))
        if (ends_with(f.name, ".ncsess") && valid_name(f.name.substr(0, f.name.size() - 7))) v.push_back(f.name.substr(0, f.name.size() - 7));
    return v;
}
bool SnapshotStore::remove(const std::string& name, bool& existed) {
    existed = exists(name);
    if (!erase_file(path(name))) return false;
    erase_file(path(name) + ".tmp");
    erase_file(path(name) + ".json.tmp");
    return erase_file(path(name) + ".json");
}

// ------------------------------------------------------------------------------------------------ prompt cache
static bool is_key(const std::string& k) {
    if (k.size() != 16) return false;
    for (char c : k) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}
bool PromptCache::erase_files(const std::string& key) const {
    if (!erase_file(path(key))) return false;               // in use: the entry stays
    erase_file(path(key) + ".json");
    return true;
}
static std::string index_json(const std::vector<CacheEntry>& e) {
    std::string o = "[";
    for (size_t i = 0; i < e.size(); i++)
        o += std::string(i ? "," : "") + "{\"key\":" + jq(e[i].key) + strf(",\"tokens\":%lld,\"bytes\":%llu,\"last_used\":%lld", e[i].tokens,
             (unsigned long long)e[i].bytes, e[i].last_used) + ",\"build\":" + jq(e[i].build) + ",\"conv\":" + jq(e[i].conv) + strf(",\"n_msgs\":%d}", e[i].n_msgs);
    return o + "]";
}
void PromptCache::write_index() const {
    if (!write_file_atomic(dir_ + "\\index.json", index_json(e_))) fprintf(stderr, "warning: cannot write the prompt cache index in %s\n", dir_.c_str());
}
void PromptCache::open(const std::string& dir, u64 quota, int min_tokens) {
    std::lock_guard<std::mutex> g(mu_);
    dir_ = dir;
    quota_ = quota;
    min_ = min_tokens;
    e_.clear();
    std::map<std::string, u64> files;
    for (const DirFile& f : list_dir(dir_)) files[f.name] = f.size;
    if (files.empty()) return;
    std::vector<char> b;
    Json j;
    if (files.count("index.json") && read_file(dir_ + "\\index.json", b) && parse_text(b, j) && j.is_array())
        for (size_t i = 0; i < j.size(); i++) {
            CacheEntry e;
            e.key = str_of(j.at(i), "key");
            const auto st = files.find(e.key + ".ncsess"), sd = files.find(e.key + ".ncsess.json");
            if (!is_key(e.key) || st == files.end() || sd == files.end()) continue;
            e.tokens = int_of(j.at(i), "tokens");
            e.last_used = int_of(j.at(i), "last_used");
            e.bytes = st->second + sd->second;
            e.build = str_of(j.at(i), "build");
            e.conv = str_of(j.at(i), "conv");
            e.n_msgs = (int)int_of(j.at(i), "n_msgs");
            if (e.tokens > 0) e_.push_back(std::move(e));
        }
    // files that this cache names (16 hex digits) and the index does not know: a killed process left them
    std::set<std::string> known;
    for (const CacheEntry& e : e_) known.insert(e.key);
    for (const auto& f : files) {
        const std::string k = f.first.substr(0, 16), rest = f.first.size() > 16 ? f.first.substr(16) : "";
        const bool tmp = rest == ".ncsess.tmp" || rest == ".ncsess.json.tmp";
        if (is_key(k) && (tmp || ((rest == ".ncsess" || rest == ".ncsess.json") && !known.count(k)))) erase_file(dir_ + "\\" + f.first);
    }
}
std::vector<CacheEntry> PromptCache::entries() const { std::lock_guard<std::mutex> g(mu_); return e_; }
bool PromptCache::touch(const std::string& key) {
    std::lock_guard<std::mutex> g(mu_);
    for (CacheEntry& e : e_)
        if (e.key == key) { e.last_used = unix_ms(); write_index(); return true; }
    return false;
}
std::string PromptCache::make_room(u64 bytes) {
    std::lock_guard<std::mutex> g(mu_);
    if (!make_dirs(dir_)) return "cannot create " + dir_;
    if (bytes > quota_) return strf("%.2f GB is more than the quota", bytes / 1e9);
    u64 used = 0;
    for (const CacheEntry& e : e_) used += e.bytes;
    std::vector<CacheEntry> by = e_;
    std::sort(by.begin(), by.end(), [](const CacheEntry& a, const CacheEntry& b) { return a.last_used < b.last_used; });
    bool changed = false;
    for (const CacheEntry& x : by) {
        if (used + bytes <= quota_) break;
        if (!erase_files(x.key)) continue;
        used -= x.bytes;
        e_.erase(std::find_if(e_.begin(), e_.end(), [&](const CacheEntry& e) { return e.key == x.key; }));
        changed = true;
    }
    if (changed) write_index();
    if (used + bytes > quota_) return "the entries in use leave no room under the quota";
    const u64 fr = disk_free_bytes(dir_);
    if (fr && fr < bytes + ((u64)1 << 30)) return "less than 1 GB would stay free on the disk";
    return "";
}
void PromptCache::add(const CacheEntry& e) {
    std::lock_guard<std::mutex> g(mu_);
    e_.erase(std::remove_if(e_.begin(), e_.end(), [&](const CacheEntry& x) { return x.key == e.key; }), e_.end());
    e_.push_back(e);
    e_.back().last_used = unix_ms();
    write_index();
}
void PromptCache::drop(const std::string& key) {
    std::lock_guard<std::mutex> g(mu_);
    erase_files(key);
    e_.erase(std::remove_if(e_.begin(), e_.end(), [&](const CacheEntry& x) { return x.key == key; }), e_.end());
    write_index();
}
bool PromptCache::remove(const std::string& key) {
    std::lock_guard<std::mutex> g(mu_);
    if (!erase_files(key)) return false;
    e_.erase(std::remove_if(e_.begin(), e_.end(), [&](const CacheEntry& x) { return x.key == key; }), e_.end());
    write_index();
    return true;
}
int PromptCache::clear() {
    std::lock_guard<std::mutex> g(mu_);
    const size_t n = e_.size();
    e_.erase(std::remove_if(e_.begin(), e_.end(), [&](const CacheEntry& x) { return erase_files(x.key); }), e_.end());
    if (n) write_index();
    return (int)(n - e_.size());
}
std::string PromptCache::json() const {
    std::lock_guard<std::mutex> g(mu_);
    u64 used = 0;
    long long tokens = 0;
    for (const CacheEntry& e : e_) { used += e.bytes; tokens += e.tokens; }
    return std::string("{\"object\":\"list\",\"enabled\":") + (quota_ > 0 ? "true" : "false") + ",\"data\":" + index_json(e_) +
           strf(",\"entries\":%zu,\"tokens\":%lld,\"used_bytes\":%llu,\"quota_bytes\":%llu,\"min_tokens\":%d}", e_.size(), tokens, (unsigned long long)used,
                (unsigned long long)quota_, min_);
}

} // namespace nc
