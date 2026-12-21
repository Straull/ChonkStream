// index.cpp - see index.h.
#include "index.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "../server/hooks.h"
#include "../net/egress_text.h"
#include "../tools/fstools.h"

namespace nc::retrieval {

using tools::narrow;
using tools::widen;

namespace {

const size_t kMaxFiles = 200000;
const unsigned long long kMaxBytes = 2ull << 30;     // 2 GB of text per index
const unsigned long long kMaxFile = 64ull << 20;     // larger files are skipped
const double kK1 = 1.2, kB = 0.75;

// ------------------------------------------------------------------------------------------------ data
struct FileRec { std::string rel; unsigned long long size = 0, mtime = 0; };
struct Chunk { uint32_t file = 0; uint64_t off = 0; uint32_t len = 0, start_line = 1, end_line = 1, nterms = 0; };
struct Post { uint32_t chunk, tf; };
struct Data {
    std::vector<FileRec> files;
    std::vector<Chunk> chunks;
    std::unordered_map<std::string, std::vector<Post>> post;
    double avgdl = 1;
};

struct Index {
    std::string name, folder, sub;
    std::vector<std::string> globs;
    std::string state = "building", error;
    double progress = 0;
    unsigned long long files = 0, chunks = 0, bytes = 0, skipped = 0;
    long long built_at = 0;
    std::string snapshot;
    std::shared_ptr<const Data> data;      // null until built or loaded from index.bin
    std::atomic<bool> cancel{false};
};

struct Mgr {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, std::shared_ptr<Index>> idx;
    std::deque<std::shared_ptr<Index>> queue;
    bool worker = false, busy = false;
    std::shared_ptr<Index> current;     // the index being built
    bool scanned = false;
    std::string scanned_dir;
};
Mgr& mgr() { static Mgr* m = new Mgr; return *m; }     // never destroyed: the worker thread is detached

std::string root_dir() { return tools::data_dir() + "\\retrieval"; }
std::string index_dir(const std::string& name) { return root_dir() + "\\" + name; }

bool valid_name(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return false;
    return true;
}
std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

struct H {
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit H(HANDLE x) : h(x) {}
    ~H() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    bool ok() const { return h != INVALID_HANDLE_VALUE; }
};
std::wstring final_path(HANDLE h) {
    std::wstring buf(1024, L'\0');
    DWORD n = GetFinalPathNameByHandleW(h, buf.data(), (DWORD)buf.size(), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n >= buf.size()) {
        buf.assign(n + 1, L'\0');
        n = GetFinalPathNameByHandleW(h, buf.data(), (DWORD)buf.size(), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    return buf;
}
bool within(const std::wstring& child, const std::wstring& root) {
    if (child.empty() || root.empty()) return false;
    std::wstring r = root;
    if (r.back() != L'\\') r += L'\\';
    if (child.size() <= r.size()) return false;
    return CompareStringOrdinal(child.data(), (int)r.size(), r.data(), (int)r.size(), TRUE) == CSTR_EQUAL;
}

// Opens a file below dir, checks where it really is, reads it whole (at most kMaxFile). size/mtime from the handle.
bool read_checked(const std::wstring& dir, const std::string& rel, std::string& out, unsigned long long& size,
                  unsigned long long& mtime, std::string& err) {
    std::wstring p = dir;
    std::wstring wrel = widen(rel);
    for (auto& c : wrel) if (c == L'/') c = L'\\';
    if (p.back() != L'\\') p += L'\\';
    p += wrel;
    H h(CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                    FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    if (!h.ok()) { err = "cannot open"; return false; }
    if (!within(final_path(h.h), dir)) { err = "path_not_allowed: resolves outside the folder"; return false; }
    BY_HANDLE_FILE_INFORMATION bi{};
    if (!GetFileInformationByHandle(h.h, &bi) || (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) { err = "not a file"; return false; }
    size = ((unsigned long long)bi.nFileSizeHigh << 32) | bi.nFileSizeLow;
    mtime = ((unsigned long long)bi.ftLastWriteTime.dwHighDateTime << 32) | bi.ftLastWriteTime.dwLowDateTime;
    if (size > kMaxFile) { err = "too large"; return false; }
    out.resize((size_t)size);
    size_t got = 0;
    while (got < out.size()) {
        DWORD rd = 0;
        if (!ReadFile(h.h, out.data() + got, (DWORD)std::min<size_t>(out.size() - got, 1 << 24), &rd, nullptr)) { err = "read error"; return false; }
        if (rd == 0) break;
        got += rd;
    }
    out.resize(got);
    return true;
}
bool looks_binary(std::string_view s) {
    size_t n = std::min<size_t>(s.size(), 8192);
    return memchr(s.data(), 0, n) != nullptr;
}

// ------------------------------------------------------------------------------------------------ persistence
void put32(std::string& b, uint32_t v) { b.append((const char*)&v, 4); }
void put64(std::string& b, uint64_t v) { b.append((const char*)&v, 8); }
void putstr(std::string& b, const std::string& s) { put32(b, (uint32_t)s.size()); b += s; }

const char kMagic[8] = {'N', 'C', 'R', 'X', '0', '0', '0', '1'};

bool write_bin(const std::string& path, const Data& d) {
    std::string tmp = path + ".tmp";
    FILE* f = _wfopen(widen(tmp).c_str(), L"wb");
    if (!f) return false;
    std::string b;
    b.append(kMagic, 8);
    put32(b, (uint32_t)d.files.size());
    put32(b, (uint32_t)d.chunks.size());
    put32(b, (uint32_t)d.post.size());
    bool ok = true;
    auto flush = [&](bool force) {
        if (b.size() >= (8u << 20) || (force && !b.empty())) { ok = ok && fwrite(b.data(), 1, b.size(), f) == b.size(); b.clear(); }
    };
    for (auto& r : d.files) { putstr(b, r.rel); put64(b, r.size); put64(b, r.mtime); flush(false); }
    for (auto& c : d.chunks) {
        put32(b, c.file); put64(b, c.off); put32(b, c.len); put32(b, c.start_line); put32(b, c.end_line); put32(b, c.nterms);
        flush(false);
    }
    for (auto& [t, v] : d.post) {
        putstr(b, t);
        put32(b, (uint32_t)v.size());
        for (auto& p : v) { put32(b, p.chunk); put32(b, p.tf); }
        flush(false);
    }
    flush(true);
    ok = fflush(f) == 0 && ok;
    fclose(f);
    if (!ok) { DeleteFileW(widen(tmp).c_str()); return false; }
    return MoveFileExW(widen(tmp).c_str(), widen(path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

struct Reader {
    const std::string& b;
    size_t p = 0;
    bool bad = false;
    bool need(size_t n) { if (bad || b.size() - p < n) { bad = true; return false; } return true; }
    uint32_t u32() { uint32_t v = 0; if (need(4)) { memcpy(&v, b.data() + p, 4); p += 4; } return v; }
    uint64_t u64() { uint64_t v = 0; if (need(8)) { memcpy(&v, b.data() + p, 8); p += 8; } return v; }
    std::string str() { uint32_t n = u32(); if (!need(n)) return {}; std::string s = b.substr(p, n); p += n; return s; }
};

std::shared_ptr<Data> read_bin(const std::string& path, std::string& err) {
    FILE* f = _wfopen(widen(path).c_str(), L"rb");
    if (!f) { err = "index.bin is missing"; return nullptr; }
    std::string b;
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.append(buf, n);
    fclose(f);
    if (b.size() < 20 || memcmp(b.data(), kMagic, 8) != 0) { err = "index.bin has an unknown format"; return nullptr; }
    Reader r{b, 8};
    auto d = std::make_shared<Data>();
    uint32_t nf = r.u32(), nc = r.u32(), nt = r.u32();
    if (nf > kMaxFiles || (size_t)nc > b.size() / 28 || (size_t)nt > b.size() / 8) { err = "index.bin is damaged"; return nullptr; }
    d->files.resize(nf);
    for (auto& fr : d->files) { fr.rel = r.str(); fr.size = r.u64(); fr.mtime = r.u64(); }
    d->chunks.resize(nc);
    double tot = 0;
    for (auto& c : d->chunks) {
        c.file = r.u32(); c.off = r.u64(); c.len = r.u32(); c.start_line = r.u32(); c.end_line = r.u32(); c.nterms = r.u32();
        if (c.file >= nf) r.bad = true;
        tot += c.nterms;
    }
    d->post.reserve(nt);
    for (uint32_t k = 0; k < nt && !r.bad; k++) {
        std::string t = r.str();
        uint32_t m = r.u32();
        if (!r.need((size_t)m * 8)) break;
        std::vector<Post> v(m);
        for (auto& p : v) { p.chunk = r.u32(); p.tf = r.u32(); if (p.chunk >= nc) r.bad = true; }
        d->post.emplace(std::move(t), std::move(v));
    }
    if (r.bad) { err = "index.bin is damaged"; return nullptr; }
    d->avgdl = nc ? std::max(1.0, tot / nc) : 1.0;
    return d;
}

tj::Value meta_json(const Index& ix) {
    tj::Value m = tj::Value::object();
    m.set("version", tj::Value::integer(1));
    m.set("name", tj::Value::string(ix.name));
    m.set("folder", tj::Value::string(ix.folder));
    m.set("sub", tj::Value::string(ix.sub));
    tj::Value g = tj::Value::array();
    for (auto& s : ix.globs) g.push(tj::Value::string(s));
    m.set("globs", g);
    m.set("files", tj::Value::integer((int64_t)ix.files));
    m.set("chunks", tj::Value::integer((int64_t)ix.chunks));
    m.set("bytes", tj::Value::integer((int64_t)ix.bytes));
    m.set("skipped", tj::Value::integer((int64_t)ix.skipped));
    m.set("built_at", tj::Value::integer(ix.built_at));
    m.set("snapshot", tj::Value::string(ix.snapshot));
    return m;
}

// Reads <data>\retrieval\*\meta.json once per data folder (mgr().mu held).
void scan_locked() {
    Mgr& m = mgr();
    std::string root = root_dir();
    if (m.scanned && m.scanned_dir == root) return;
    m.scanned = true;
    m.scanned_dir = root;
    m.idx.clear();
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileExW(widen(root + "\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
    if (f == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        std::string name = narrow(fd.cFileName);
        if (!valid_name(name)) continue;
        auto ix = std::make_shared<Index>();
        ix->name = name;
        std::string text;
        FILE* mf = _wfopen(widen(index_dir(name) + "\\meta.json").c_str(), L"rb");
        if (mf) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, mf)) > 0 && text.size() < (1u << 20)) text.append(buf, n);
            fclose(mf);
        }
        tj::Value j;
        std::string err;
        if (!mf || !tj::parse(text, j, err) || !j.is_obj()) {
            ix->state = "failed";
            ix->error = "meta.json is missing or unreadable (delete and build the index again)";
        } else {
            ix->state = "ready";
            ix->progress = 1;
            ix->folder = j.str_or("folder", "");
            ix->sub = j.str_or("sub", "");
            if (const tj::Value* g = j.get("globs"); g && g->is_arr())
                for (auto& x : g->a) if (x.is_str()) ix->globs.push_back(x.s);
            ix->files = (unsigned long long)j.int_or("files", 0);
            ix->chunks = (unsigned long long)j.int_or("chunks", 0);
            ix->bytes = (unsigned long long)j.int_or("bytes", 0);
            ix->skipped = (unsigned long long)j.int_or("skipped", 0);
            ix->built_at = j.int_or("built_at", 0);
            ix->snapshot = j.str_or("snapshot", "");
        }
        m.idx[name] = ix;
    } while (FindNextFileW(f, &fd));
    FindClose(f);
}

void remove_files(const std::string& name) {
    std::string d = index_dir(name);
    DeleteFileW(widen(d + "\\index.bin").c_str());
    DeleteFileW(widen(d + "\\index.bin.tmp").c_str());
    DeleteFileW(widen(d + "\\meta.json").c_str());
    RemoveDirectoryW(widen(d).c_str());
}

std::string index_path(const Index& ix) {
    std::string p = ix.folder;
    std::string s = ix.sub;
    while (!s.empty() && (s.back() == '/' || s.back() == '\\')) s.pop_back();
    if (!s.empty()) p += "/" + s;
    return p;
}

bool glob_ok(const Index& ix, const std::string& rel, const std::string& name) {
    if (ix.globs.empty()) return true;
    for (auto& g : ix.globs) {
        bool path_glob = g.find('/') != std::string::npos;
        if (tools::glob_match(g, path_glob ? rel : name)) return true;
    }
    return false;
}

// ------------------------------------------------------------------------------------------------ build
void set_state(Index& ix, const std::function<void(Index&)>& f) {
    std::lock_guard<std::mutex> g(mgr().mu);
    f(ix);
}

void build(const std::shared_ptr<Index>& ixp) {
    Index& ix = *ixp;
    auto fail = [&](const std::string& e) { set_state(ix, [&](Index& x) { x.state = "failed"; x.error = e; x.progress = 0; }); };
    tools::Settings s = tools::settings_get();
    if (!tools::tools_switch() || !s.enabled) return fail("the tools are turned off");
    std::wstring dir, root;
    std::string display;
    std::string err = tools::fs_resolve_dir(s, index_path(ix), dir, root, display);
    if (!err.empty()) return fail(err);

    // 1. the file list (links are never followed)
    struct Cand { std::string rel; unsigned long long size; };
    std::vector<Cand> cands;
    unsigned long long total = 0, skipped = 0;
    std::string stop;
    std::function<void(const std::wstring&, const std::string&)> walk = [&](const std::wstring& d, const std::string& rel) {
        WIN32_FIND_DATAW fd;
        std::wstring pat = d;
        if (pat.back() != L'\\') pat += L'\\';
        HANDLE f = FindFirstFileExW((pat + L"*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (f == INVALID_HANDLE_VALUE) return;
        std::vector<std::pair<std::string, bool>> subdirs;
        do {
            if (!stop.empty() || ix.cancel) break;
            std::wstring wn = fd.cFileName;
            if (wn == L"." || wn == L"..") continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            std::string n = narrow(wn);
            std::string r = rel.empty() ? n : rel + "/" + n;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { subdirs.push_back({n, true}); continue; }
            if (!is_text_name(n) || !glob_ok(ix, r, n)) continue;
            unsigned long long sz = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            if (sz > kMaxFile) { skipped++; continue; }
            if (cands.size() >= kMaxFiles) { stop = "the folder has more than 200,000 text files"; break; }
            total += sz;
            if (total > kMaxBytes) { stop = "the folder has more than 2 GB of text"; break; }
            cands.push_back({r, sz});
        } while (FindNextFileW(f, &fd));
        FindClose(f);
        for (auto& sd : subdirs) {
            if (!stop.empty() || ix.cancel) return;
            walk(pat + widen(sd.first), rel.empty() ? sd.first : rel + "/" + sd.first);
        }
    };
    walk(dir, "");
    if (ix.cancel) return;
    if (!stop.empty()) return fail(stop + " (narrow it with \"sub\" or \"globs\")");
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.rel < b.rel; });

    // 2. read, chunk and count terms
    auto d = std::make_shared<Data>();
    unsigned long long done = 0, bytes = 0;
    double tot_terms = 0;
    std::vector<std::string> terms;
    std::unordered_map<std::string, uint32_t> tf;
    for (auto& c : cands) {
        if (ix.cancel) return;
        std::string text;
        FileRec fr;
        fr.rel = c.rel;
        std::string rerr;
        if (!read_checked(dir, c.rel, text, fr.size, fr.mtime, rerr) || looks_binary(text)) { skipped++; done += c.size; continue; }
        uint32_t fi = (uint32_t)d->files.size();
        d->files.push_back(fr);
        bytes += text.size();
        for (const Span& sp : chunk_text(text)) {
            terms.clear();
            split_terms(std::string_view(text).substr(sp.off, sp.len), terms);
            tf.clear();
            for (auto& t : terms) tf[t]++;
            Chunk ch;
            ch.file = fi; ch.off = sp.off; ch.len = (uint32_t)sp.len;
            ch.start_line = (uint32_t)sp.start_line; ch.end_line = (uint32_t)sp.end_line;
            ch.nterms = (uint32_t)terms.size();
            uint32_t ci = (uint32_t)d->chunks.size();
            d->chunks.push_back(ch);
            tot_terms += ch.nterms;
            for (auto& [t, n] : tf) d->post[t].push_back({ci, n});
        }
        done += c.size;
        double pr = total ? (double)done / (double)total : 1.0;
        set_state(ix, [&](Index& x) { x.progress = std::min(0.99, pr); });
    }
    d->avgdl = d->chunks.empty() ? 1.0 : std::max(1.0, tot_terms / (double)d->chunks.size());

    // 3. snapshot: paths, sizes and modification times
    unsigned long long hsh = 0xCBF29CE484222325ull;
    auto mix = [&](const void* p, size_t n) {
        const unsigned char* b = (const unsigned char*)p;
        for (size_t k = 0; k < n; k++) { hsh ^= b[k]; hsh *= 0x100000001B3ull; }
    };
    for (auto& fr : d->files) { mix(fr.rel.data(), fr.rel.size()); mix("\0", 1); mix(&fr.size, 8); mix(&fr.mtime, 8); }

    // 4. store
    std::string idir = index_dir(ix.name);
    if (!tools::make_dirs(idir)) return fail("cannot create " + std::string("<data>\\retrieval\\") + ix.name);
    if (ix.cancel) return;
    if (!write_bin(idir + "\\index.bin", *d)) return fail("cannot write index.bin");
    long long now = (long long)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    set_state(ix, [&](Index& x) {
        x.files = d->files.size();
        x.chunks = d->chunks.size();
        x.bytes = bytes;
        x.skipped = skipped;
        x.built_at = now;
        x.snapshot = tools::hex64(hsh);
    });
    tj::Value meta;
    { std::lock_guard<std::mutex> g(mgr().mu); meta = meta_json(ix); }
    if (!tools::atomic_write_file(idir + "\\meta.json", meta.dump())) return fail("cannot write meta.json");
    set_state(ix, [&](Index& x) { x.data = d; x.state = "ready"; x.progress = 1; x.error.clear(); });
}

void worker() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    Mgr& m = mgr();
    for (;;) {
        std::shared_ptr<Index> ix;
        {
            std::unique_lock<std::mutex> g(m.mu);
            m.cv.wait(g, [&] { return !m.queue.empty(); });
            ix = m.queue.front();
            m.queue.pop_front();
            m.busy = true;
            m.current = ix;
        }
        try { build(ix); }
        catch (const std::exception& e) { set_state(*ix, [&](Index& x) { x.state = "failed"; x.error = std::string("build error: ") + e.what(); }); }
        {
            std::lock_guard<std::mutex> g(m.mu);
            m.busy = false;
            m.current.reset();
        }
        m.cv.notify_all();
    }
}

std::string index_json_locked(const Index& ix) {
    tj::Value m = meta_json(ix);
    m.set("state", tj::Value::string(ix.state));
    m.set("progress", ix.state == "failed" ? tj::Value::null() : tj::Value::number(ix.progress));
    m.set("error", ix.error.empty() ? tj::Value::null() : tj::Value::string(ix.error));
    return m.dump();
}

std::string err_body(int status, int& out_status, const std::string& msg, const std::string& code = "") {
    out_status = status;
    return hooks::error_reply(status, msg, code).body;
}

size_t count_tokens(std::string_view s) {
    auto& tk = hooks::tokenize();
    if (tk) return tk(s).size();
    return (size_t)std::ceil((double)s.size() / 3.5);
}

std::string attr(std::string_view s) {
    std::string o;
    for (char c : s) {
        if (c == '"') o += "&quot;";
        else if (c == '&') o += "&amp;";
        else if (c == '<') o += "&lt;";
        else if (c == '>') o += "&gt;";
        else if ((unsigned char)c < 0x20) o += ' ';
        else o += c;
    }
    return o;
}
// a source never closes the block early: "</source" inside a file becomes "<\/source"
std::string body_text(std::string_view s) {
    std::string t = tj::utf8_sanitize(s);
    size_t p = 0;
    while ((p = t.find("</source", p)) != std::string::npos) { t.replace(p, 2, "<\\/"); p += 3; }
    return t;
}

const char* const kCite = "Cite the sources you use as [1], [2].";      // the engine's words, after the untrusted block

struct QueryOut {
    std::string error, code;
    int status = 200;
    std::string results, context, snapshot;
    size_t tokens = 0;
    int stale = 0, omitted = 0;
};

QueryOut run_query(const std::string& name, const std::string& query, int k, size_t max_tokens) {
    QueryOut q;
    auto fail = [&](int st, const std::string& e, const std::string& code) { q.status = st; q.error = e; q.code = code; return q; };
    std::shared_ptr<Index> ix;
    std::shared_ptr<const Data> d;
    {
        std::lock_guard<std::mutex> g(mgr().mu);
        scan_locked();
        auto it = mgr().idx.find(name);
        if (it == mgr().idx.end()) return fail(404, "no index named \"" + name + "\"", "not_found");
        ix = it->second;
        if (ix->state == "building") return fail(409, "the index \"" + name + "\" is still being built", "index_building");
        if (ix->state != "ready") return fail(409, "the index \"" + name + "\" failed: " + ix->error, "index_failed");
        d = ix->data;
    }
    if (!d) {
        std::string err;
        auto loaded = read_bin(index_dir(name) + "\\index.bin", err);
        if (!loaded) return fail(500, err + " (delete and build the index again)", "index_failed");
        std::lock_guard<std::mutex> g(mgr().mu);
        if (!ix->data) ix->data = loaded;
        d = ix->data;
    }
    // the folder must still be allowed
    tools::Settings s = tools::settings_get();
    if (!tools::tools_switch() || !s.enabled) return fail(403, "the tools are turned off", "tools_disabled");
    std::wstring dir, root;
    std::string display;
    std::string err = tools::fs_resolve_dir(s, index_path(*ix), dir, root, display);
    if (!err.empty()) return fail(403, err, "path_not_allowed");

    // BM25
    std::vector<std::string> qt;
    split_terms(query, qt);
    std::sort(qt.begin(), qt.end());
    qt.erase(std::unique(qt.begin(), qt.end()), qt.end());
    std::unordered_map<uint32_t, double> score;
    const double N = (double)d->chunks.size();
    for (auto& t : qt) {
        auto it = d->post.find(t);
        if (it == d->post.end()) continue;
        double df = (double)it->second.size();
        double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
        for (const Post& p : it->second) {
            double dl = (double)d->chunks[p.chunk].nterms;
            double tf = (double)p.tf;
            score[p.chunk] += idf * tf * (kK1 + 1) / (tf + kK1 * (1 - kB + kB * dl / d->avgdl));
        }
    }
    std::vector<std::pair<double, uint32_t>> ranked;
    ranked.reserve(score.size());
    for (auto& [c, sc] : score) ranked.push_back({sc, c});
    std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    if ((int)ranked.size() > k) ranked.resize((size_t)k);

    // the passages are text from files: marked as untrusted, with the engine's own line after the closing marker
    const std::string head = "<sources>\n", tail = "</sources>\n";
    size_t used = count_tokens(net::wrap_untrusted("index " + name, head + tail)) + count_tokens(kCite);
    std::string blocks, results = "[";
    int id = 0;
    std::map<uint32_t, std::string> cache;     // file index -> its text (read once per query)
    for (auto& [sc, ci] : ranked) {
        const Chunk& c = d->chunks[ci];
        const FileRec& fr = d->files[c.file];
        auto ct = cache.find(c.file);
        if (ct == cache.end()) {
            std::string text, rerr;
            unsigned long long sz = 0, mt = 0;
            if (!read_checked(dir, fr.rel, text, sz, mt, rerr) || sz != fr.size || mt != fr.mtime) text = std::string("\x01stale");
            ct = cache.emplace(c.file, std::move(text)).first;
        }
        if (ct->second == "\x01stale" || c.off + c.len > ct->second.size()) { q.stale++; continue; }
        std::string path = display + "/" + fr.rel;
        std::string lines = std::to_string(c.start_line) + "-" + std::to_string(c.end_line);
        std::string body = body_text(std::string_view(ct->second).substr((size_t)c.off, c.len));
        if (body.empty() || body.back() != '\n') body += '\n';
        std::string blk = "<source id=\"" + std::to_string(id + 1) + "\" path=\"" + attr(path) + "\" lines=\"" + lines + "\">\n" + body + "</source>\n";
        size_t bt = count_tokens(blk);
        if (used + bt > max_tokens) { q.omitted++; continue; }
        used += bt;
        id++;
        blocks += blk;
        if (id > 1) results += ",";
        char scs[32];
        snprintf(scs, sizeof scs, "%.4f", sc);
        results += "{\"id\":" + std::to_string(id) + ",\"path\":" + tj::quoted(path) + ",\"start_line\":" + std::to_string(c.start_line) +
                   ",\"end_line\":" + std::to_string(c.end_line) + ",\"score\":" + scs + "}";
    }
    results += "]";
    q.results = results;
    if (id > 0) { q.context = head + blocks + tail; q.tokens = used; }
    {
        std::lock_guard<std::mutex> g(mgr().mu);
        q.snapshot = ix->snapshot;
    }
    return q;
}

} // namespace

// ------------------------------------------------------------------------------------------------ building blocks
void split_terms(std::string_view text, std::vector<std::string>& out) {
    auto word = [](unsigned char c) { return isalnum(c) || c == '_' || c >= 0x80; };
    size_t i = 0, n = text.size();
    while (i < n) {
        while (i < n && !word((unsigned char)text[i])) i++;
        size_t a = i;
        while (i < n && word((unsigned char)text[i])) i++;
        size_t len = i - a;
        if (len == 0 || len > 64) continue;
        std::string_view w = text.substr(a, len);
        std::string full(w);
        for (auto& c : full) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
        out.push_back(full);
        // parts: '_' separators, lower->Upper, UPPER->Upper+lower ("HTTPRequest"), letter<->digit
        std::vector<std::string> parts;
        std::string cur;
        auto cls = [](unsigned char c) { return isdigit(c) ? 1 : (c >= 'A' && c <= 'Z') ? 2 : 3; };   // 3: lower / non-ASCII
        for (size_t k = 0; k < w.size(); k++) {
            unsigned char c = (unsigned char)w[k];
            if (c == '_') { if (!cur.empty()) parts.push_back(cur); cur.clear(); continue; }
            if (!cur.empty()) {
                unsigned char p = (unsigned char)w[k - 1];
                int pc = cls(p), cc = cls(c);
                bool cut = (pc == 3 && cc == 2) || (pc != 1 && cc == 1 && p != '_') || (pc == 1 && cc != 1);
                if (pc == 2 && cc == 2 && k + 1 < w.size() && cls((unsigned char)w[k + 1]) == 3 && c < 0x80 && w[k + 1] >= 'a' && w[k + 1] <= 'z') cut = true;
                if (cut) { parts.push_back(cur); cur.clear(); }
            }
            cur += (c >= 'A' && c <= 'Z') ? (char)(c + 32) : (char)c;
        }
        if (!cur.empty()) parts.push_back(cur);
        if (parts.size() > 1)
            for (auto& p : parts) if (!p.empty() && p != full) out.push_back(p);
    }
}

std::vector<Span> chunk_text(std::string_view t, size_t target) {
    std::vector<Span> v;
    const size_t n = t.size();
    std::vector<size_t> starts{0};
    for (size_t k = 0; k < n; k++) if (t[k] == '\n' && k + 1 < n) starts.push_back(k + 1);
    auto line_of = [&](size_t p) { return (int)(std::upper_bound(starts.begin(), starts.end(), p) - starts.begin()); };
    if (n == 0) return v;
    if (n <= target) { v.push_back({0, n, 1, line_of(n - 1)}); return v; }
    size_t pos = 0;
    while (pos < n) {
        size_t cs = pos, end = pos;
        while (end < n) {
            size_t nl = t.find('\n', end);
            size_t le = nl == std::string_view::npos ? n : nl + 1;
            if (le - cs > target) {
                if (end == cs) {      // one line longer than the target: a hard cut at a UTF-8 boundary
                    end = cs + target;
                    while (end > cs + 1 && (((unsigned char)t[end]) & 0xC0) == 0x80) end--;
                }
                break;
            }
            end = le;
        }
        v.push_back({cs, end - cs, line_of(cs), line_of(end - 1)});
        if (end >= n) break;
        size_t last_start = starts[(size_t)line_of(end - 1) - 1];
        pos = (t[end - 1] == '\n' && last_start > cs) ? last_start : end;     // one line of overlap
    }
    return v;
}

bool is_text_name(std::string_view name) {
    std::string n = lower(std::string(name));
    if (n == "makefile" || n == "dockerfile" || n == "readme" || n == "license") return true;
    size_t dot = n.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = n.substr(dot + 1);
    // the store's text-file list (src/server/store.cpp)
    static const char* const kTextExts[] = {
        "txt","md","markdown","csv","tsv","json","jsonl","yaml","yml","toml","ini","cfg","conf","log","xml","html","htm","css",
        "js","mjs","cjs","ts","tsx","jsx","py","c","h","cc","cpp","cxx","hpp","hh","cu","cuh","rs","go","java","kt","cs","rb",
        "php","sh","bash","zsh","ps1","bat","cmd","sql","r","lua","swift","zig","cmake","makefile","dockerfile","diff","patch","tex"
    };
    for (const char* e : kTextExts) if (ext == e) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ routes
std::string create_index(const tj::Value& b, int& status) {
    std::string name = b.str_or("name", "");
    if (!valid_name(name)) return err_body(400, status, "\"name\" must match ^[A-Za-z0-9_-]{1,64}$");
    std::string folder = b.str_or("folder", "");
    if (folder.empty()) return err_body(400, status, "\"folder\" must be a folder name of the tool settings");
    std::string sub = b.str_or("sub", "");
    if (sub.size() > 1024) return err_body(400, status, "\"sub\" is too long");
    std::vector<std::string> globs;
    if (const tj::Value* g = b.get("globs"); g && !g->is_null()) {
        if (!g->is_arr() || g->a.size() > 32) return err_body(400, status, "\"globs\" must be an array of at most 32 patterns");
        for (auto& x : g->a) {
            if (!x.is_str() || x.s.empty() || x.s.size() > 128) return err_body(400, status, "each glob must be a string of 1..128 characters");
            globs.push_back(x.s);
        }
    }
    tools::Settings s = tools::settings_get();
    if (!tools::tools_switch() || !s.enabled) return err_body(403, status, "the tools are turned off", "tools_disabled");
    auto ix = std::make_shared<Index>();
    ix->name = name; ix->folder = folder; ix->sub = sub; ix->globs = globs;
    std::wstring dir, root;
    std::string display;
    std::string err = tools::fs_resolve_dir(s, index_path(*ix), dir, root, display);
    if (!err.empty()) {
        bool deny = err.rfind("path_not_allowed", 0) == 0 || err.find("not allowed") != std::string::npos;
        return err_body(deny ? 403 : 400, status, err, deny ? "path_not_allowed" : "");
    }
    Mgr& m = mgr();
    {
        std::lock_guard<std::mutex> g(m.mu);
        scan_locked();
        auto it = m.idx.find(name);
        if (it != m.idx.end() && it->second->state == "building")
            return err_body(409, status, "the index \"" + name + "\" is being built", "index_busy");
        remove_files(name);           // a rebuild replaces the stored index
        m.idx[name] = ix;
        m.queue.push_back(ix);
        if (!m.worker) { m.worker = true; std::thread(worker).detach(); }
    }
    m.cv.notify_all();
    status = 202;
    return "{\"name\":" + tj::quoted(name) + ",\"state\":\"building\"}";
}

std::string list_indexes() {
    std::lock_guard<std::mutex> g(mgr().mu);
    scan_locked();
    std::string o = "{\"data\":[";
    bool first = true;
    for (auto& [n, ix] : mgr().idx) {
        if (!first) o += ",";
        first = false;
        o += index_json_locked(*ix);
    }
    return o + "]}";
}

std::string get_index(const std::string& name, int& status) {
    std::lock_guard<std::mutex> g(mgr().mu);
    scan_locked();
    auto it = mgr().idx.find(name);
    if (!valid_name(name) || it == mgr().idx.end()) return err_body(404, status, "no index named \"" + name + "\"", "not_found");
    status = 200;
    return index_json_locked(*it->second);
}

std::string delete_index(const std::string& name, int& status) {
    Mgr& m = mgr();
    std::shared_ptr<Index> ix;
    {
        std::lock_guard<std::mutex> g(m.mu);
        scan_locked();
        auto it = m.idx.find(name);
        if (!valid_name(name) || it == m.idx.end()) return err_body(404, status, "no index named \"" + name + "\"", "not_found");
        ix = it->second;
        ix->cancel = true;
        m.idx.erase(it);
        m.queue.erase(std::remove(m.queue.begin(), m.queue.end(), ix), m.queue.end());
    }
    // a running build stops at its next file; wait for it so that it writes nothing after the delete
    {
        std::unique_lock<std::mutex> g(m.mu);
        m.cv.wait_for(g, std::chrono::seconds(60), [&] { return m.current != ix; });
    }
    remove_files(name);
    status = 200;
    return "{\"name\":" + tj::quoted(name) + ",\"deleted\":true}";
}

std::string query_index(const std::string& name, const tj::Value& b, int& status) {
    if (!valid_name(name)) return err_body(404, status, "no index named \"" + name + "\"", "not_found");
    std::string query = b.str_or("query", "");
    if (query.empty() || query.size() > 4000) return err_body(400, status, "\"query\" must be 1..4000 characters");
    int k = (int)std::clamp<int64_t>(b.int_or("k", 8), 1, 50);
    size_t mt = (size_t)std::clamp<int64_t>(b.int_or("max_tokens", 24000), 200, 1000000);
    QueryOut q = run_query(name, query, k, mt);
    if (!q.error.empty()) return err_body(q.status, status, q.error, q.code);
    status = 200;
    std::string o = "{\"results\":" + q.results + ",\"context\":" +
                    tj::quoted(q.context.empty() ? q.context : net::wrap_untrusted("index " + name, q.context) + kCite) + ",\"tokens\":" + std::to_string(q.tokens) +
                    ",\"snapshot\":" + tj::quoted(q.snapshot);
    if (q.omitted) o += ",\"omitted\":" + std::to_string(q.omitted);
    if (q.stale) o += ",\"stale\":" + std::to_string(q.stale);
    return o + "}";
}

tools::ToolOut search_tool(const tools::Settings&, const tj::Value& a) {
    std::string name = a.str_or("index", "");
    std::string query = a.str_or("query", "");
    if (query.empty() || query.size() > 4000) return tools::ToolOut::error("\"query\" must be 1..4000 characters");
    if (name.empty()) {
        auto r = ready_names();
        if (r.size() != 1) return tools::ToolOut::error("\"index\" is required (ready indexes: " + (r.empty() ? std::string("none") : [&] {
            std::string t; for (auto& x : r) { if (!t.empty()) t += ", "; t += x; } return t; }()) + ")");
        name = r[0];
    }
    if (!valid_name(name)) return tools::ToolOut::error("no index named \"" + name + "\"");
    int k = (int)std::clamp<int64_t>(a.int_or("k", 8), 1, 50);
    QueryOut q = run_query(name, query, k, 24000);
    if (!q.error.empty()) return tools::ToolOut::error(q.error, q.code == "path_not_allowed" ? "path_not_allowed" : "");
    if (q.context.empty()) {
        tools::ToolOut o = tools::ToolOut::ok("No passage of the index \"" + name + "\" matches this query." +
                                              (q.stale ? " Some files changed since the index was built: rebuild it." : ""));
        o.own_text = true;
        return o;
    }
    tools::ToolOut o = tools::ToolOut::ok(q.context);        // marked as untrusted by toolbox.cpp
    o.source = "index " + name;
    o.after = kCite;
    if (q.stale) o.after += "\n(" + std::to_string(q.stale) + " passage(s) skipped: their files changed since the index was built.)";
    return o;
}

std::vector<std::string> ready_names() {
    std::lock_guard<std::mutex> g(mgr().mu);
    scan_locked();
    std::vector<std::string> v;
    for (auto& [n, ix] : mgr().idx) if (ix->state == "ready") v.push_back(n);
    return v;
}

bool wait_idle(int timeout_ms) {
    std::unique_lock<std::mutex> g(mgr().mu);
    return mgr().cv.wait_for(g, std::chrono::milliseconds(timeout_ms), [] { return mgr().queue.empty() && !mgr().busy; });
}

void reset_for_tests() {
    std::lock_guard<std::mutex> g(mgr().mu);
    mgr().scanned = false;
    mgr().idx.clear();
}

} // namespace nc::retrieval
