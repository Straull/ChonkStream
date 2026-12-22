// internals.cpp - see internals.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "internals.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "../load/json.h"      // widen_path
#include "../common/jsonl.h"  // jsonl_has
#include "privacy.h"
#include "sessions.h"          // make_dirs, disk_free_bytes

namespace nc::internals {

static const char kMagic[] = "NCINTRN1";
static constexpr size_t kMaxPart = (size_t)16 << 20, kMaxHeader = 65536;

size_t Shape::max_record_bytes() const {
    const size_t mk = moe_blocks.size() * (size_t)top_k;
    size_t n = 32;
    if (parts & EXPERTS) n += (mk * 7 + 3) / 4 * 4;
    if (parts & ATTENTION) n += attn_blocks.size() * (size_t)attn_topk * 4;
    if (parts & HIDDEN) n += (size_t)dim * 4;
    if (parts & TOP_LOGITS) n += (size_t)n_top * 8;
    return n;
}

std::string header_json(const Shape& s, const std::string& id, long long created, const std::string& model, const std::string& build,
                        const std::string& conversation) {
    auto ints = [](const std::vector<int>& v) {
        std::string o = "[";
        for (size_t i = 0; i < v.size(); i++) o += (i ? "," : "") + std::to_string(v[i]);
        return o + "]";
    };
    std::string o = "{\"format\":\"chonkstream-internals\",\"version\":" + std::to_string(kVersion) + ",\"id\":";
    hooks::json_str(o, id);
    o += ",\"created\":" + std::to_string(created) + ",\"model\":";
    hooks::json_str(o, model);
    if (!conversation.empty()) { o += ",\"conversation\":"; hooks::json_str(o, conversation); }
    o += ",\"parts\":[";
    const char* names[4] = {"experts", "attention", "hidden", "top_logits"};
    bool any = false;
    for (int i = 0; i < 4; i++)
        if (s.parts & (1u << i)) { o += std::string(any ? ",\"" : "\"") + names[i] + "\""; any = true; }
    o += "],\"moe_blocks\":" + ints(s.moe_blocks) + ",\"top_k\":" + std::to_string(s.top_k) + ",\"n_experts\":" + std::to_string(s.n_experts) +
         ",\"attention_blocks\":" + ints(s.attn_blocks) + ",\"attention_top_k\":" + std::to_string(s.attn_topk) + ",\"dim\":" + std::to_string(s.dim) +
         ",\"vocab\":" + std::to_string(s.vocab) + ",\"top_logits\":" + std::to_string(s.n_top) +
         ",\"tiers\":[\"vram\",\"ram\",\"ssd\",\"unknown\"],\"max_record_bytes\":" + std::to_string(s.max_record_bytes());
    if (!build.empty()) o += ",\"build\":" + build;
    return o + "}";
}

std::string encode(const Shape& s, const Token& t) {
    const size_t mk = s.moe_blocks.size() * (size_t)s.top_k, A = s.attn_blocks.size();
    std::string o;
    o.reserve(s.max_record_bytes());
    auto put = [&](const void* p, size_t n) { o.append((const char*)p, n); };
    auto word = [&](u32 v) { put(&v, 4); };
    word(0);
    word((u32)t.index);
    word((u32)t.position);
    word((u32)t.input_id);
    word((u32)t.token_id);
    word(s.parts | (t.forced ? (u32)FORCED : 0u));
    word((s.parts & ATTENTION) ? (u32)t.n_attended : 0u);
    word((s.parts & TOP_LOGITS) ? (u32)s.n_top : 0u);
    if (s.parts & EXPERTS) {
        put(t.weight, mk * 4);
        put(t.expert, mk * 2);
        put(t.tier, mk);
        while (o.size() % 4) o += '\0';
    }
    if ((s.parts & ATTENTION) && t.n_attended > 0) put(t.attended, A * (size_t)t.n_attended * 4);
    if (s.parts & HIDDEN) put(t.hidden, (size_t)s.dim * 4);
    if (s.parts & TOP_LOGITS) { put(t.top_id, (size_t)s.n_top * 4); put(t.top_logit, (size_t)s.n_top * 4); }
    const u32 n = (u32)o.size();
    memcpy(o.data(), &n, 4);
    return o;
}

std::string base64(std::string_view b) {
    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o((b.size() + 2) / 3 * 4, '=');
    size_t k = 0;
    for (size_t i = 0; i < b.size(); i += 3) {
        const size_t n = std::min<size_t>(3, b.size() - i);
        const u32 v = (u32)(u8)b[i] << 16 | (n > 1 ? (u32)(u8)b[i + 1] << 8 : 0) | (n > 2 ? (u32)(u8)b[i + 2] : 0);
        o[k] = A[v >> 18];
        o[k + 1] = A[(v >> 12) & 63];
        if (n > 1) o[k + 2] = A[(v >> 6) & 63];
        if (n > 2) o[k + 3] = A[v & 63];
        k += 4;
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ files
// Only names that nc serve gives its requests: "chatcmpl-" and letters or digits (no path, no device name).
static bool valid_id(const std::string& id) {
    if (id.compare(0, 9, "chatcmpl-") != 0 || id.size() < 10 || id.size() > 64) return false;
    return std::all_of(id.begin() + 9, id.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); });
}

struct Entry { std::string id; u64 bytes; u64 mtime; };
static std::vector<Entry> list_files(const std::string& dir, u64* total) {
    std::vector<Entry> v;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(widen_path(dir + "\\chatcmpl-*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return v;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        std::string n;
        for (const wchar_t* p = fd.cFileName; *p; p++) n += *p < 128 ? (char)*p : '?';
        const u64 b = (u64)fd.nFileSizeHigh << 32 | fd.nFileSizeLow;
        if (total) *total += b;                      // .part files count too
        if (n.size() < 5 || n.compare(n.size() - 4, 4, ".nci") != 0) continue;
        n.resize(n.size() - 4);
        if (valid_id(n)) v.push_back({n, b, (u64)fd.ftLastWriteTime.dwHighDateTime << 32 | fd.ftLastWriteTime.dwLowDateTime});
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.mtime != b.mtime ? a.mtime > b.mtime : a.id < b.id; });
    return v;
}
void Store::open(const std::string& dir, u64 quota) {
    dir_ = dir;
    quota_ = quota;
    WIN32_FIND_DATAW fd;
    const std::wstring w = widen_path(dir_);
    HANDLE h = FindFirstFileW((w + L"\\chatcmpl-*.nci.part").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do DeleteFileW((w + L"\\" + fd.cFileName).c_str()); while (FindNextFileW(h, &fd));
    FindClose(h);
}
u64 Store::used() const { u64 t = 0; list_files(dir_, &t); return t; }

std::unique_ptr<Store::Writer> Store::create(const std::string& id, int& status, std::string& message) {
    status = 500;
    message = "cannot write the recording";
    if (!enabled()) { status = 501; message = "recordings to a file are off on this server (--internals-gb 0)"; return nullptr; }
    if (!valid_id(id) || !make_dirs(dir_)) return nullptr;
    const u64 u = used(), fr = disk_free_bytes(dir_), keep = (u64)1 << 30;
    u64 room = u < quota_ ? quota_ - u : 0;
    if (fr) room = std::min(room, fr > keep ? fr - keep : 0);
    if (room < ((u64)1 << 20)) {
        status = 507;
        message = "the recordings use up their quota (--internals-gb) or the disk is full: delete some (DELETE /api/internals/<id>)";
        return nullptr;
    }
    std::unique_ptr<Writer> w(new Writer);
    w->path_ = path(id);
    w->part_ = w->path_ + ".part";
    w->limit_ = room;
    w->f_ = _wfopen(widen_path(w->part_).c_str(), L"wb");
    if (!w->f_) return nullptr;
    setvbuf(w->f_, nullptr, _IOFBF, (size_t)1 << 18);
    return w;
}
Store::Writer::~Writer() {
    if (!f_) return;
    fclose(f_);
    DeleteFileW(widen_path(part_).c_str());
}
void Store::Writer::header(const std::string& json) {
    std::string h = json;
    while (h.size() % 4) h += ' ';
    const u32 n = (u32)h.size();
    ok_ = append(std::string_view(kMagic, 8)) && append(std::string_view((const char*)&n, 4)) && append(h);
}
bool Store::Writer::append(std::string_view r) {
    if (!f_ || !ok_ || n_ + r.size() > limit_) return ok_ = false;
    const long long at = (long long)n_;
    if (fwrite(r.data(), 1, r.size(), f_) != r.size()) {      // disk full: back to the last whole record
        clearerr(f_);
        _fseeki64(f_, at, SEEK_SET);
        return ok_ = false;
    }
    n_ += r.size();
    return true;
}
bool Store::Writer::finish() {
    if (!f_) return false;
    const bool ok = fclose(f_) == 0;
    f_ = nullptr;
    if (ok && MoveFileExW(widen_path(part_).c_str(), widen_path(path_).c_str(), MOVEFILE_REPLACE_EXISTING)) return true;
    DeleteFileW(widen_path(part_).c_str());
    return false;
}

static u64 query_num(const std::string& q, const char* key, u64 dflt) {
    const std::string k = std::string(key) + "=";
    for (size_t p = 0; p < q.size();) {
        const size_t e = std::min(q.find('&', p), q.size());
        if (q.compare(p, k.size(), k) == 0 && p + k.size() < e && q[p + k.size()] >= '0' && q[p + k.size()] <= '9') return strtoull(q.c_str() + p + k.size(), nullptr, 10);
        p = e + 1;
    }
    return dflt;
}
static bool read_at(const std::string& path, u64 off, size_t n, std::string& out) {
    FILE* f = _wfopen(widen_path(path).c_str(), L"rb");
    if (!f) return false;
    out.resize(n);
    const bool ok = _fseeki64(f, (long long)off, SEEK_SET) == 0;
    out.resize(ok ? fread(out.data(), 1, n, f) : 0);
    fclose(f);
    return ok;
}

static std::string read_header(const std::string& path) {       // "" = not a recording
    std::string h, j;
    if (!read_at(path, 0, 12, h) || h.size() != 12 || h.compare(0, 8, kMagic) != 0) return "";
    u32 n = 0;
    memcpy(&n, h.data() + 8, 4);
    if (n < 2 || n > kMaxHeader || !read_at(path, 12, n, j) || j.size() != n || j[0] != '{') return "";
    while (!j.empty() && j.back() == ' ') j.pop_back();
    return j;
}

void Store::add_keeper() {
    privacy::Keeper k;
    k.kind = "internals";
    k.find = [this](const privacy::Trace& t, std::vector<privacy::Item>& v) {
        for (const Entry& e : list_files(dir_, nullptr))
            if (jsonl_has(read_header(path(e.id)), "conversation", t.id)) v.push_back({"internals", e.id, e.id, 1, e.bytes});
    };
    k.erase = [this](const privacy::Trace&, const privacy::Item& i) -> std::string {
        return !valid_id(i.id) || DeleteFileW(widen_path(path(i.id)).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND ? "" : "the recording is being read";
    };
    k.expire = [this](long long before, bool dry) {
        privacy::Expired x;
        for (const Entry& e : list_files(dir_, nullptr)) {
            if ((long long)(e.mtime / 10000) - 11644473600000ll >= before) continue;
            if (!dry && !DeleteFileW(widen_path(path(e.id)).c_str())) { x.failed++; continue; }
            x.count++;
            x.bytes += e.bytes;
            if (x.names.size() < 20) x.names.push_back(e.id);
        }
        return x;
    };
    privacy::add_keeper(std::move(k));
}

bool Store::route(const hooks::HttpCall& c, hooks::HttpReply& r) const {
    static const std::string kRoute = "/api/internals";
    const bool get = c.method == "GET" || c.method == "HEAD";
    if (c.path == kRoute) {
        if (!get) { r = hooks::error_reply(405, "only GET here", "method_not_allowed"); return true; }
        u64 total = 0;
        std::string o = "{\"object\":\"list\",\"data\":[";
        bool any = false;
        for (const Entry& e : list_files(dir_, &total)) {
            const std::string j = read_header(path(e.id));
            if (j.empty()) continue;
            o += std::string(any ? "," : "") + "{\"id\":\"" + e.id + "\",\"bytes\":" + std::to_string(e.bytes) + ",\"header\":" + j + "}";
            any = true;
        }
        r.body = o + "],\"used_bytes\":" + std::to_string(total) + ",\"quota_bytes\":" + std::to_string(quota_) + "}";
        return true;
    }
    const std::string id = c.path.size() > kRoute.size() + 1 ? c.path.substr(kRoute.size() + 1) : "";
    if (!get && c.method != "DELETE") { r = hooks::error_reply(405, "only GET and DELETE here", "method_not_allowed"); return true; }
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!valid_id(id) || !GetFileAttributesExW(widen_path(path(id)).c_str(), GetFileExInfoStandard, &a)) {
        r = hooks::error_reply(404, "no recording has this id", "not_found");
        return true;
    }
    if (c.method == "DELETE") {
        if (DeleteFileW(widen_path(path(id)).c_str())) r.body = "{\"deleted\":true,\"id\":\"" + id + "\"}";
        else r = hooks::error_reply(409, "the recording is in use; retry in a moment", "busy");
        return true;
    }
    const u64 size = (u64)a.nFileSizeHigh << 32 | a.nFileSizeLow;
    const u64 off = std::min(query_num(c.query, "offset", 0), size);
    const size_t n = (size_t)std::min({query_num(c.query, "length", kMaxPart), size - off, (u64)kMaxPart});
    if (!read_at(path(id), off, n, r.body)) { r = hooks::error_reply(500, "the recording could not be read"); return true; }
    r.content_type = "application/octet-stream";
    r.headers = {{"X-Total-Bytes", std::to_string(size)}, {"Cache-Control", "no-store"}};
    return true;
}

} // namespace nc::internals
