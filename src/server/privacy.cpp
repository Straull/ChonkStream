// privacy.cpp - see privacy.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "privacy.h"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <thread>

#include "../common/jsonl.h"
#include "../net/egress.h"
#include "../tools/settings.h"
#include "../tools/taint.h"
#include "../tools/tjson.h"
#include "../tools/toolbox.h"
#include "../tools/web.h"
#include "hooks.h"
#include "reading.h"
#include "reqlog.h"
#include "sessions.h"
#include "store.h"

namespace nc::privacy {
namespace {

constexpr size_t kLong = 40;                 // a text of that many bytes identifies a conversation
u64 text_hash(const std::string& a) { return fnv64(a.data(), a.size()); }
long long now_ms() { return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }

std::mutex g_mu;                              // the list and the settings
std::mutex g_run_mu;                          // one deletion at a time
std::vector<Keeper>& keepers() { static std::vector<Keeper> v; return v; }
std::vector<Keeper> list() { std::lock_guard<std::mutex> g(g_mu); return keepers(); }

struct File { std::string rel; unsigned long long size = 0; long long mtime_ms = 0; };
// every file below dir ("a\\b.json"), links not followed
void walk(const std::string& dir, const std::string& rel, std::vector<File>& out, int depth = 0) {
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(tools::widen(dir + (rel.empty() ? "" : "\\" + rel) + "\\*").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const std::string n = tools::narrow(fd.cFileName);
        if (n == "." || n == ".." || (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        const std::string r = rel.empty() ? n : rel + "\\" + n;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) { if (depth < 8) walk(dir, r, out, depth + 1); continue; }
        File f;
        f.rel = r;
        f.size = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        f.mtime_ms = (long long)((((unsigned long long)fd.ftLastWriteTime.dwHighDateTime << 32) | fd.ftLastWriteTime.dwLowDateTime) / 10000ull) - 11644473600000ll;
        out.push_back(std::move(f));
    } while (FindNextFileW(h, &fd));
    FindClose(h);
}
std::string read_all(const std::string& path) {
    std::string t;
    HANDLE h = CreateFileW(tools::widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return t;
    char b[65536];
    DWORD n = 0;
    while (ReadFile(h, b, sizeof b, &n, nullptr) && n) t.append(b, n);
    CloseHandle(h);
    return t;
}
bool erase_file(const std::string& path) {
    return DeleteFileW(tools::widen(path).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND || GetLastError() == ERROR_PATH_NOT_FOUND;
}
void note(Expired& e, const std::string& name) { if (e.names.size() < 20) e.names.push_back(name); }
bool age_ok(long long t, long long before) { return t > 0 && t < before; }

// ------------------------------------------------------------------------------------------------ one conversation
struct Conv { Trace t; std::string session, book, index; std::vector<std::string> written; std::set<std::string> nodes; bool ok = false, busy = false; };
Conv read_conv(const std::string& id) {
    Conv c;
    c.t.id = id;
    WorkspaceStore* st = hooks::workspace();
    if (!st) return c;
    const StoreResult r = st->get_conversation(id);
    tj::Value j;
    std::string err;
    c.busy = r.status == 503;
    if (r.status != 200 || !tj::parse(r.body, j, err) || !j.is_obj()) return c;
    c.ok = true;
    c.t.title = j.str_or("title", "");
    c.session = j.str_or("session", "");
    if (const tj::Value* s = j.get("settings"); s && s->is_obj())
        if (const tj::Value* b = s->get("book"); b && b->is_obj()) c.book = b->str_or("id", "");
    for (const char* k : {"messages", "nodes"}) {
        const tj::Value* ms = j.get(k);
        if (!ms || !ms->is_arr()) continue;
        for (const tj::Value& m : ms->a) {
            if (!m.is_obj()) continue;
            const std::string role = m.str_or("role", ""), text = m.str_or("content", ""), rs = m.str_or("reasoning", "");
            if (const std::string n = m.str_or("id", ""); n.size() > 6) c.nodes.insert(n);
            if (role == "assistant") {
                if (text.size() >= kLong) c.t.answers.insert(text_hash(text));
                if (rs.size() >= kLong) c.t.answers.insert(text_hash(rs));
            } else if (role == "user" && text.size() >= kLong && std::find(c.t.questions.begin(), c.t.questions.end(), text) == c.t.questions.end())
                c.t.questions.push_back(text);
            if (const tj::Value* rc = m.get("recipe"); rc && rc->is_obj())
                if (const std::string h = rc->str_or("output_ids_hash", ""); !h.empty()) c.t.output_hashes.insert(h);
            if (const tj::Value* tc = m.get("tool_calls"); tc && tc->is_arr())
                for (const tj::Value& x : tc->a) {
                    if (!x.is_obj()) continue;
                    if (const std::string cid = x.str_or("id", ""); !cid.empty()) c.t.calls.insert(cid);
                    const tj::Value* f = x.get("function");
                    tj::Value a;
                    if (f && f->is_obj() && f->str_or("name", "") == "fs_write" && tj::parse(f->str_or("arguments", ""), a, err) && a.is_obj())
                        if (const std::string p = a.str_or("path", ""); !p.empty() && std::find(c.written.begin(), c.written.end(), p) == c.written.end())
                            c.written.push_back(p);
                }
            if (const tj::Value* rt = m.get("retrieval"); rt && rt->is_obj()) c.index = rt->str_or("index", c.index);
        }
    }
    return c;
}

std::string key_of(const Item& i) { return i.kind + ":" + i.id; }
std::string json_of(const Item& i, const std::string& reason = "") {
    std::string o = "{\"key\":" + tj::quoted(key_of(i)) + ",\"kind\":" + tj::quoted(i.kind) + ",\"label\":" + tj::quoted(i.label) + ",\"count\":" +
                    std::to_string(i.count) + ",\"bytes\":" + std::to_string(i.bytes) + ",\"optional\":" + (i.optional ? "true" : "false") +
                    ",\"selected\":" + (i.selected ? "true" : "false") + ",\"others\":" + std::to_string(i.others);
    if (!reason.empty()) o += ",\"reason\":" + tj::quoted(reason);
    return o + "}";
}

struct Outcome { std::vector<Item> done; std::vector<std::pair<Item, std::string>> failed; };

// Deletes a conversation and the chosen items. A store may be busy for a moment (a snapshot that is being read): one retry.
Outcome forget(const Conv& c, const std::set<std::string>& skip, const std::set<std::string>& also) {
    Outcome out;
    for (const Keeper& k : list()) {
        if (!k.find || !k.erase) continue;
        std::vector<Item> items;
        k.find(c.t, items);
        for (const Item& i : items) {
            const std::string key = key_of(i);
            if (i.optional && (i.selected ? skip.count(key) > 0 : also.count(key) == 0)) continue;
            std::string why = k.erase(c.t, i);
            if (!why.empty() && i.kind != "engine") { Sleep(700); why = k.erase(c.t, i); }
            if (why.empty()) out.done.push_back(i); else out.failed.push_back({i, why});
        }
    }
    return out;
}

// What another conversation needs too. A retention rule leaves it, because nobody has seen the list: that other one, which may be starred,
// could not go on without it.
std::set<std::string> needed_elsewhere(const Trace& t) {
    std::set<std::string> keys;
    for (const Keeper& k : list()) {
        std::vector<Item> items;
        if (k.find && k.erase) k.find(t, items);
        for (const Item& i : items) if (i.optional && i.others > 0) keys.insert(key_of(i));
    }
    return keys;
}

// files of the data folder that still name the conversation: a store that nobody registered, a copy, a file in use
std::vector<std::string> still_named(const std::string& id) {
    std::vector<std::string> left;
    auto scan = [&](const std::string& dir, const std::string& shown) {
        std::vector<File> fs;
        walk(dir, "", fs);
        for (const File& f : fs) {
            const size_t dot = f.rel.rfind('.');
            const std::string ext = dot == std::string::npos ? "" : f.rel.substr(dot);
            const bool text = ext == ".json" || ext == ".jsonl" || ext == ".txt" || ext == ".log" || ext == ".md" || (ext.size() == 2 && isdigit((unsigned char)ext[1]));
            if (f.rel.find(id) != std::string::npos || (text && f.size < (64ull << 20) && read_all(dir + "\\" + f.rel).find(id) != std::string::npos))
                left.push_back(shown + f.rel);
        }
    };
    const std::string data = tools::data_dir();
    scan(data, "");
    if (WorkspaceStore* st = hooks::workspace(); st && _strnicmp(st->root().c_str(), data.c_str(), data.size()) != 0) scan(st->root(), "workspace\\");
    return left;
}

// what is not deleted, for the list the user sees
std::string stays_json(const Conv& c) {
    std::string o;
    auto add = [&](const char* kind, const std::string& d) { o += std::string(o.empty() ? "" : ",") + "{\"kind\":\"" + kind + "\",\"detail\":" + tj::quoted(d) + "}"; };
    if (!c.session.empty()) add("library", c.session);
    if (WorkspaceStore* st = hooks::workspace())
        for (const ConvFile& f : st->conversation_files(c.t.id)) if (f.shared) add("shared_file", f.name);
    for (const std::string& p : c.written) add("written_file", p);
    if (!c.index.empty()) add("index", c.index);
    add("exports", "");
    add("usage", "");
    return "[" + o + "]";
}

// ------------------------------------------------------------------------------------------------ the stores every server has
Keeper engine_keeper() {
    Keeper k;
    k.kind = "engine";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        if (engine().holds && engine().holds([&t](const SavedConv& c, bool incognito) { return !incognito && t.owns(c); })) v.push_back({"engine", "memory", ""});
    };
    k.erase = [](const Trace& t, const Item&) {
        return engine().drop ? engine().drop([t](const SavedConv& c, bool incognito) { return !incognito && t.owns(c); }) : std::string();
    };
    return k;
}

std::string call_id_of(std::string_view l) {
    const size_t p = l.find("\"call_id\":\"");
    return p == std::string_view::npos ? std::string() : std::string(l.substr(p + 11, l.find('"', p + 11) - p - 11));
}
JsonlCount tool_lines(const Trace& t, bool dry) {
    auto mine = [&t](std::string_view l) { return jsonl_has(l, "conversation_id", t.id); };
    std::set<std::string> calls = t.calls;                 // and the calls of messages that were deleted earlier
    tools::audit_remove([&](std::string_view l) { if (mine(l)) calls.insert(call_id_of(l)); return false; }, true);
    calls.erase("");
    JsonlCount n = tools::audit_remove(mine, dry);
    n.add(tools::egress_ledger().remove([&t](std::string_view l) { return jsonl_has(l, "conversation", t.id); }, dry));
    n.add(jsonl_remove(tools::data_dir() + "\\tools\\sandbox.jsonl", [&](std::string_view l) { return calls.count(call_id_of(l)) > 0; }, dry));
    return n;
}
Keeper tool_log_keeper() {
    Keeper k;
    k.kind = "tool_log";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        const JsonlCount n = tool_lines(t, true);
        if (n.lines) v.push_back({"tool_log", "lines", "", n.lines, n.bytes});
    };
    k.erase = [](const Trace& t, const Item&) -> std::string { return tool_lines(t, false).ok ? "" : "a log file is in use"; };
    k.expire = [](long long before, bool dry) {
        auto old = [before](std::string_view l) { return age_ok(jsonl_time_ms(l), before); };
        JsonlCount n = tools::audit_remove(old, dry);
        n.add(tools::egress_ledger().remove(old, dry));
        n.add(jsonl_remove(tools::data_dir() + "\\tools\\sandbox.jsonl", old, dry));
        return Expired{n.lines, n.ok ? 0 : 1, n.bytes, {}};
    };
    return k;
}

// The record of the outside text of a conversation (taint.h). WorkspaceStore::delete_conversation() deletes it: until then the
// approvals stay strict.
Keeper taint_keeper() {
    Keeper k;
    k.kind = "outside_text";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        if (const size_t n = taint::sources(t.id).size()) v.push_back({"outside_text", "record", "", (long long)n});
    };
    k.erase = [](const Trace&, const Item&) { return std::string(); };
    return k;
}

Keeper copy_keeper() {
    Keeper k;
    k.kind = "copy";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        if (WorkspaceStore* st = hooks::workspace())
            for (const ConvCopy& c : st->conversation_copies(t.id, read_conv(t.id).nodes)) v.push_back({"copy", c.id, c.title, 1, c.bytes, true, false});
    };
    k.erase = [](const Trace&, const Item& i) {
        const Conv c = read_conv(i.id);
        if (!c.ok) return std::string();
        const Outcome o = forget(c, {}, {});
        return o.failed.empty() ? std::string() : o.failed[0].first.kind + ": " + o.failed[0].second;
    };
    return k;
}

Keeper book_keeper() {
    Keeper k;
    k.kind = "book";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        const std::string id = read_conv(t.id).book;
        unsigned long long bytes = 0;
        const std::string title = id.empty() ? "" : reading::book_title(id, bytes);
        if (!title.empty()) v.push_back({"book", id, title, 1, bytes, true, false, hooks::workspace()->conversations_naming(id, t.id)});
    };
    k.erase = [](const Trace&, const Item& i) { return reading::book_delete(i.id); };
    return k;
}

// of the rules in use on this thread (retention)
thread_local bool t_keep_pinned = true;

// The conversation itself: the last one, so that a failure before it can be tried again. Its attachments go with it.
Keeper conversation_keeper() {
    Keeper k;
    k.kind = "conversation";
    k.find = [](const Trace& t, std::vector<Item>& v) {
        WorkspaceStore* st = hooks::workspace();
        if (!st) return;
        const StoreResult r = st->get_conversation(t.id);
        if (r.status != 200) return;
        v.push_back({"conversation", t.id, t.title, 1, r.body.size()});
        for (const ConvFile& f : st->conversation_files(t.id)) if (!f.shared) v.push_back({"file", f.id, f.name, 1, f.bytes});
    };
    k.erase = [](const Trace& t, const Item& i) -> std::string {
        WorkspaceStore* st = hooks::workspace();
        if (i.kind == "file") return st->file_exists(i.id) ? "the file is in use" : "";
        const StoreResult r = st->delete_conversation(t.id);
        return r.status == 200 || r.status == 404 ? "" : "the file of the conversation is in use";
    };
    k.expire = [](long long before, bool dry) {
        Expired e;
        WorkspaceStore* st = hooks::workspace();
        if (!st) return e;
        // first what each one leaves for others, then the deletions: one that goes earlier in the same run counts too
        const std::vector<ConvCopy> old = st->old_conversations(before, t_keep_pinned);
        std::vector<std::set<std::string>> stays;
        for (const ConvCopy& c : old) stays.push_back(needed_elsewhere(read_conv(c.id).t));
        for (size_t n = 0; n < old.size(); n++) {
            const Conv v = read_conv(old[n].id);
            std::vector<Item> gone;
            if (dry) {
                for (const Keeper& x : list()) if (x.kind == "snapshot" && x.find) x.find(v.t, gone);
            } else {
                if (!v.ok) { e.failed++; continue; }
                Outcome o = forget(v, stays[n], {});
                gone = std::move(o.done);
                if (!o.failed.empty()) { e.failed++; continue; }
            }
            for (const Item& i : gone) if (i.kind == "snapshot" && i.selected && !stays[n].count(key_of(i))) e.with.push_back(i);
            e.count++;
            e.bytes += old[n].bytes;
            note(e, old[n].title);
        }
        return e;
    };
    return k;
}

Keeper unused_file_keeper() {
    Keeper k;
    k.kind = "unused_file";
    k.expire = [](long long before, bool dry) {
        Expired e;
        if (WorkspaceStore* st = hooks::workspace()) {
            bool all = true;
            for (const ConvFile& f : st->unused_files(before, all)) {
                if (!dry && st->delete_file(f.id).status != 200) { e.failed++; continue; }
                e.count++;
                e.bytes += f.bytes;
                note(e, f.name);
            }
            if (!all) e.failed++;                  // a chat could not be read: nobody knows which files it needs
        }
        return e;
    };
    return k;
}

// ------------------------------------------------------------------------------------------------ the stores of nc serve
Keeper snapshot_keeper(SnapshotStore* s) {
    Keeper k;
    k.kind = "snapshot";
    k.find = [s](const Trace& t, std::vector<Item>& v) {
        for (const std::string& n : s->names()) {
            SideInfo si;
            if (!side_read(s->path(n) + ".json", si, true) || !t.owns(si.conv)) continue;
            v.push_back({"snapshot", n, si.title.empty() ? n : si.title, 1, si.bytes, true, true, hooks::workspace() ? hooks::workspace()->conversations_naming(n, t.id) : 0});
        }
    };
    k.erase = [s](const Trace&, const Item& i) -> std::string { bool existed = false; return s->remove(i.id, existed) ? "" : "the snapshot is being read"; };
    k.expire = [s](long long before, bool dry) {
        Expired e;
        for (const std::string& n : s->names()) {
            SideInfo si;
            if (!side_read(s->path(n) + ".json", si, false) || !age_ok(si.created * 1000, before)) continue;
            bool existed = false;
            if (!dry && !s->remove(n, existed)) { e.failed++; continue; }
            e.count++;
            e.bytes += si.bytes;
            note(e, si.title.empty() ? n : si.title);
        }
        return e;
    };
    return k;
}
Keeper cache_keeper(PromptCache* c) {
    Keeper k;
    k.kind = "prompt_cache";
    k.find = [c](const Trace& t, std::vector<Item>& v) {
        for (const CacheEntry& e : c->entries()) {
            SideInfo si;
            if (side_read(c->path(e.key) + ".json", si, true) && t.owns(si.conv)) v.push_back({"prompt_cache", e.key, std::to_string(e.tokens), 1, e.bytes});
        }
    };
    k.erase = [c](const Trace&, const Item& i) -> std::string { return c->remove(i.id) ? "" : "the entry is being read"; };
    k.expire = [c](long long before, bool dry) {
        Expired r;
        for (const CacheEntry& e : c->entries()) {
            if (!age_ok(e.last_used, before)) continue;
            if (!dry && !c->remove(e.key)) { r.failed++; continue; }
            r.count++;
            r.bytes += e.bytes;
        }
        return r;
    };
    return k;
}
JsonlCount request_lines(RequestLog* l, const Trace& t, bool dry) {
    return l->remove([&t](std::string_view x) {
        if (jsonl_has(x, "conversation", t.id)) return true;
        const size_t p = x.find("\"output_ids_hash\":\"");
        return p != std::string_view::npos && t.output_hashes.count(std::string(x.substr(p + 19, 16))) > 0;
    }, dry);
}
Keeper request_log_keeper(RequestLog* l) {
    Keeper k;
    k.kind = "request_log";
    k.find = [l](const Trace& t, std::vector<Item>& v) {
        const JsonlCount n = request_lines(l, t, true);
        if (n.lines) v.push_back({"request_log", "lines", "", n.lines, n.bytes});
    };
    k.erase = [l](const Trace& t, const Item&) -> std::string { return request_lines(l, t, false).ok ? "" : "the log is in use"; };
    k.expire = [l](long long before, bool dry) {
        const JsonlCount n = l->remove([before](std::string_view x) { return age_ok(jsonl_time_ms(x), before); }, dry);
        return Expired{n.lines, n.ok ? 0 : 1, n.bytes, {}};
    };
    return k;
}

// ------------------------------------------------------------------------------------------------ retention
struct Rules { std::map<std::string, int> days; bool keep_pinned = true; long long last_run = 0; };
Rules g_rules;
bool g_loaded = false;
bool g_unread = false;                        // retention.json is there and could not be read: its rules are not known, nothing is deleted or saved
std::string rules_path() { return tools::data_dir() + "\\retention.json"; }

std::string rules_from(const tj::Value& j, Rules& r, bool from_file = false) {
    if (const tj::Value* d = j.get("days"); d && !d->is_null()) {
        if (!d->is_obj()) return "'days' must be an object";
        const std::vector<Keeper> ks = list();
        r.days.clear();
        for (const auto& [kind, v] : d->o) {
            const std::string name = kind;
            if (!from_file && std::none_of(ks.begin(), ks.end(), [&](const Keeper& k) { return k.expire && k.kind == name; })) return "'" + name + "' is not a kind of data with a rule";
            if (!v.is_int || v.i < 0 || v.i > 36500) return "'days." + name + "' must be a number of days, 0 (keep for ever) to 36500";
            if (v.i) r.days[name] = (int)v.i;
        }
    }
    if (const tj::Value* p = j.get("keep_pinned"); p && !p->is_null()) {
        if (!p->is_bool()) return "'keep_pinned' must be a boolean";
        r.keep_pinned = p->b;
    }
    return "";
}
Rules rules() {
    {
        std::lock_guard<std::mutex> g(g_mu);
        if (g_loaded) return g_rules;
    }
    Rules r;
    tj::Value j;
    std::string err, t;
    bool missing = false;
    if (!tools::read_whole_file(rules_path(), t, missing) && !missing) {        // asked again at the next use
        std::lock_guard<std::mutex> g(g_mu);
        if (!g_unread) fprintf(stderr, "warning: retention.json is held by another program: no rule is applied until it can be read\n");
        g_unread = true;
        return r;
    }
    if (t.compare(0, 3, "\xEF\xBB\xBF") == 0) t.erase(0, 3);        // saved by an editor as "UTF-8 with BOM"
    if (!t.empty() && tj::parse(t, j, err) && j.is_obj()) {
        if (!rules_from(j, r, true).empty()) r = Rules();             // not understood: nothing is deleted
        r.last_run = j.int_or("last_run", 0);
    }
    std::lock_guard<std::mutex> g(g_mu);
    g_rules = r;
    g_loaded = true;
    g_unread = false;
    return r;
}
bool rules_unread() { std::lock_guard<std::mutex> g(g_mu); return !g_loaded && g_unread; }       // after rules()
// all_kinds: also the kinds without a rule (0)
std::string rules_json(const Rules& r, bool all_kinds) {
    std::map<std::string, int> m = r.days;
    if (all_kinds) for (const Keeper& k : list()) if (k.expire) m.emplace(k.kind, 0);
    std::string d;
    for (const auto& [k, v] : m) d += (d.empty() ? "" : ",") + tj::quoted(k) + ":" + std::to_string(v);
    return "{\"days\":{" + d + "},\"keep_pinned\":" + (r.keep_pinned ? "true" : "false") + ",\"last_run\":" + std::to_string(r.last_run) + "}";
}
bool save_rules(const Rules& r) {
    tools::make_dirs(tools::data_dir());
    if (!tools::atomic_write_file(rules_path(), rules_json(r, false) + "\n")) return false;
    std::lock_guard<std::mutex> g(g_mu);
    g_rules = r;
    g_loaded = true;
    return true;
}

std::string apply_rules(const Rules& r, bool dry) {
    std::lock_guard<std::mutex> one(g_run_mu);
    t_keep_pinned = r.keep_pinned;
    std::string o;
    auto add = [&](const std::string& kind, const Expired& e) {
        o += (o.empty() ? "" : ",") + std::string("{\"kind\":") + tj::quoted(kind) + ",\"count\":" + std::to_string(e.count) + ",\"bytes\":" + std::to_string(e.bytes) +
             ",\"failed\":" + std::to_string(e.failed) + ",\"names\":[";
        for (size_t i = 0; i < e.names.size(); i++) o += (i ? "," : "") + tj::quoted(e.names[i]);
        o += "]}";
        if (!dry && (e.count || e.failed))
            fprintf(stderr, "retention: %s: %lld deleted (%.1f MB), %lld could not be\n", kind.c_str(), e.count, e.bytes / 1048576.0, e.failed);
    };
    for (const Keeper& k : list()) {
        const auto it = r.days.find(k.kind);
        if (!k.expire || it == r.days.end() || it->second <= 0) continue;
        const Expired e = k.expire(now_ms() - (long long)it->second * 86400000ll, dry);
        add(k.kind, e);
        Expired with;                         // the library documents that go with their chats have a line of their own, whatever their own rule says
        for (const Item& i : e.with) { with.count++; with.bytes += i.bytes; note(with, i.label); }
        if (with.count) add("snapshot", with);
    }
    return "{\"dry_run\":" + std::string(dry ? "true" : "false") + ",\"kinds\":[" + o + "]}";
}

std::thread* g_thread = nullptr;             // not a static object: its destructor would end a process that exits early
std::condition_variable g_cv;
bool g_stop = false;
void retention_loop() {
    std::unique_lock<std::mutex> lk(g_mu);
    for (std::chrono::minutes wait(1); !g_cv.wait_for(lk, wait, [] { return g_stop; });) {
        lk.unlock();
        Rules r = rules();
        wait = std::chrono::minutes(rules_unread() ? 1 : 360);
        if (!r.days.empty()) {
            apply_rules(r, false);
            r = rules();
            r.last_run = now_ms();
            save_rules(r);
        }
        lk.lock();
    }
}

// ------------------------------------------------------------------------------------------------ routes
std::set<std::string> keys(const tj::Value& j, const char* k) {
    std::set<std::string> s;
    if (const tj::Value* v = j.get(k); v && v->is_arr()) for (const tj::Value& x : v->a) if (x.is_str()) s.insert(x.s);
    return s;
}
// What deletes for good must not guess: a member of another type (null too) is a mistake, not an absent one. "" or the answer.
std::string wrong_type(const tj::Value& j, std::initializer_list<const char*> flags, std::initializer_list<const char*> lists) {
    for (const char* k : flags) if (const tj::Value* v = j.get(k); v && !v->is_bool()) return std::string("'") + k + "' must be true or false";
    for (const char* k : lists)
        if (const tj::Value* v = j.get(k); v && (!v->is_arr() || !std::all_of(v->a.begin(), v->a.end(), [](const tj::Value& x) { return x.is_str(); })))
            return std::string("'") + k + "' must be a list of strings";
    return "";
}
bool route(const hooks::HttpCall& c, hooks::HttpReply& r) {
    const std::string what = c.path.size() > 13 ? c.path.substr(13) : "";       // after "/api/privacy/"
    const bool get = c.method == "GET" || c.method == "HEAD";
    auto not_allowed = [&](const char* a) {
        r = hooks::error_reply(405, std::string("method not allowed (allowed: ") + a + ")");
        r.headers.push_back({"Allow", a});
        return true;
    };
    auto bad = [&](const std::string& m) { r = hooks::error_reply(400, m); return true; };
    tj::Value j;
    std::string err;
    if ((c.method == "POST" || c.method == "PUT") && (!tj::parse(c.body, j, err) || !j.is_obj())) return bad("the body must be a JSON object");
    if (what == "release") {
        if (c.method != "POST") return not_allowed("POST");
        const auto match = [](const SavedConv&, bool incognito) { return incognito; };
        const bool had = engine().holds && engine().holds(match);
        const std::string why = engine().drop ? engine().drop(match) : std::string();
        r.body = std::string("{\"released\":") + (had && why.empty() ? "true" : "false") + ",\"pending\":" + (why.empty() ? "null" : tj::quoted(why)) + "}";
        return true;
    }
    auto unread = [&] {
        if (!rules_unread()) return false;
        r = hooks::error_reply(503, "another program holds retention.json: try again in a moment", "file_busy");
        return true;
    };
    if (what == "retention") {
        if (get) { r.body = rules_json(rules(), true); return unread() || true; }
        if (c.method != "PUT") return not_allowed("GET, PUT");
        Rules n = rules();
        if (unread()) return true;
        if (const std::string e = rules_from(j, n); !e.empty()) return bad(e);
        if (!save_rules(n)) { r = hooks::error_reply(500, "retention.json could not be written"); return true; }
        r.body = rules_json(n, true);
        return true;
    }
    if (what == "retention/run") {
        if (c.method != "POST") return not_allowed("POST");
        if (const std::string e = wrong_type(j, {"dry_run"}, {}); !e.empty()) return bad(e);
        const bool dry = j.bool_or("dry_run", false);
        Rules n = rules();
        if (unread()) return true;
        if (dry) { if (const std::string e = rules_from(j, n); !e.empty()) return bad(e); }
        else if (j.get("days")) return bad("rules are stored with PUT before they are applied; 'days' is only for a dry run");
        r.body = apply_rules(n, dry);
        if (!dry) { n = rules(); n.last_run = now_ms(); if (!n.days.empty()) save_rules(n); }       // (without rules nothing ran: a file with a mistake in it stays as it is)
        return true;
    }
    if (what != "forget") return false;
    if (c.method != "POST") return not_allowed("POST");
    if (const std::string e = wrong_type(j, {"delete"}, {"skip", "also"}); !e.empty()) return bad(e);
    const std::string id = j.str_or("conversation", "");
    if (!hooks::workspace()) { r = hooks::error_reply(404, "the workspace store is off (--workspace-dir off)", "not_found"); return true; }
    if (!WorkspaceStore::valid_id(id)) return bad("'conversation' must be the id of a conversation");
    const Conv v = read_conv(id);
    if (!v.ok) { r = v.busy ? hooks::error_reply(503, "another program holds the file of this conversation: try again in a moment", "file_busy") : hooks::error_reply(404, "conversation not found", "not_found"); return true; }
    const std::string head = "{\"conversation\":{\"id\":" + tj::quoted(id) + ",\"title\":" + tj::quoted(v.t.title) + "},", stays = stays_json(v);
    std::string o;
    if (!j.bool_or("delete", false)) {
        for (const Keeper& k : list()) {
            std::vector<Item> items;
            if (k.find) k.find(v.t, items);
            for (const Item& i : items) o += (o.empty() ? "" : ",") + json_of(i);
        }
        r.body = head + "\"items\":[" + o + "],\"stays\":" + stays + "}";
        return true;
    }
    std::lock_guard<std::mutex> one(g_run_mu);
    const Outcome out = forget(v, keys(j, "skip"), keys(j, "also"));
    std::string f, l;
    for (const Item& i : out.done) o += (o.empty() ? "" : ",") + json_of(i);
    for (const auto& [i, why] : out.failed) f += (f.empty() ? "" : ",") + json_of(i, why);
    for (const std::string& p : still_named(id)) l += (l.empty() ? "" : ",") + tj::quoted(p);
    r.body = head + "\"deleted\":[" + o + "],\"failed\":[" + f + "],\"left\":[" + l + "],\"stays\":" + stays + "}";
    return true;
}

[[maybe_unused]] const bool reg = [] {
    // the order of deletion: the engine first (it saves its state when it is idle), the conversation last
    for (Keeper k : {engine_keeper(), copy_keeper(), tool_log_keeper(), taint_keeper(), book_keeper(), unused_file_keeper(), conversation_keeper()})
        add_keeper(std::move(k));
    hooks::add_route("/api/privacy", route);
    return hooks::add_feature("privacy", [] { return hooks::workspace() != nullptr; });
}();

} // namespace

bool Trace::owns(const SavedConv& c) const {
    if (!c.conv_id.empty()) return c.conv_id == id;
    auto known = [&](const std::string& s) { return s.size() >= kLong && answers.count(text_hash(s)) > 0; };
    if (known(c.content) || known(c.reasoning)) return true;
    for (const ChatMessage& m : c.msgs) {
        if (m.role == "assistant" && (known(m.content) || known(m.reasoning))) return true;
        if (m.role != "user") continue;
        for (const std::string& q : questions)
            if (m.content.size() >= q.size() && m.content.compare(m.content.size() - q.size(), q.size(), q) == 0) return true;
    }
    return false;
}

void add_keeper(Keeper k) {
    std::lock_guard<std::mutex> g(g_mu);
    std::vector<Keeper>& v = keepers();
    for (Keeper& x : v) if (x.kind == k.kind) { x = std::move(k); return; }
    if (!v.empty() && v.back().kind == "conversation") v.insert(v.end() - 1, std::move(k)); else v.push_back(std::move(k));
}
std::string erase_log_lines(const std::string& conversation) {
    Trace t;
    t.id = conversation;
    std::string why;
    for (const Keeper& k : list()) if (k.kind == "tool_log" || k.kind == "request_log") if (const std::string e = k.erase(t, {}); !e.empty()) why = e;
    return why;
}
EngineSlot& engine() { static EngineSlot s; return s; }

void start(SnapshotStore* snaps, PromptCache* cache, RequestLog* log) {
    if (snaps) add_keeper(snapshot_keeper(snaps));
    if (cache) add_keeper(cache_keeper(cache));
    if (log) add_keeper(request_log_keeper(log));
    g_stop = false;
    g_thread = new std::thread(retention_loop);
}
void stop() {
    { std::lock_guard<std::mutex> g(g_mu); g_stop = true; }
    g_cv.notify_all();
    if (!g_thread) return;
    g_thread->join();
    delete g_thread;
    g_thread = nullptr;
}

} // namespace nc::privacy
