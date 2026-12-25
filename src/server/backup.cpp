// backup.cpp - see backup.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>

#include "backup.h"

#include <chrono>
#include <initializer_list>
#include <map>
#include <set>
#include <vector>

#include "../tools/chat_permit.h"
#include "../tools/taint.h"
#include "../tools/web.h"
#include "../vision/img_decode.h"
#include "api.h"      // json_quote, json_validate
#include "guard.h"    // random_secret
#include "hooks.h"

namespace nc {

namespace {

const char kFormat[] = "chonkstream-backup";
const int kVersion = 1;
const size_t kPart = (size_t)16 << 20;
const int kDepth = 70;                      // a stored object has at most 64 levels and kStoredValues values, plus the line around it
const size_t kValues = WorkspaceStore::kStoredValues + 1000;

struct Sha256 {
    BCRYPT_ALG_HANDLE a = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    bool ok = false;
    Sha256() {
        ok = BCryptOpenAlgorithmProvider(&a, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 && BCryptCreateHash(a, &h, nullptr, 0, nullptr, 0, 0) == 0;
    }
    ~Sha256() {
        if (h) BCryptDestroyHash(h);
        if (a) BCryptCloseAlgorithmProvider(a, 0);
    }
    Sha256(const Sha256&) = delete;
    void add(std::string_view s) { ok = ok && BCryptHashData(h, (PUCHAR)s.data(), (ULONG)s.size(), 0) == 0; }        // a line: far below 4 GB
    std::string hex() {
        unsigned char d[32];
        if (!ok || BCryptFinishHash(h, d, sizeof d, 0) != 0) return "";
        std::string s;
        for (unsigned char c : d) s += strf("%02x", c);
        return s;
    }
};

std::string jq(std::string_view s) { std::string r; json_quote(r, s); return r; }

std::string base64(std::string_view s) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    o.reserve((s.size() + 2) / 3 * 4);
    for (size_t i = 0; i < s.size(); i += 3) {
        const size_t n = std::min<size_t>(3, s.size() - i);
        const u32 v = (u32)(u8)s[i] << 16 | (n > 1 ? (u32)(u8)s[i + 1] << 8 : 0) | (n > 2 ? (u32)(u8)s[i + 2] : 0);
        o += t[v >> 18];
        o += t[v >> 12 & 63];
        o += n > 1 ? t[v >> 6 & 63] : '=';
        o += n > 2 ? t[v & 63] : '=';
    }
    return o;
}

StoreResult error(int status, const std::string& msg, const char* code) {
    StoreResult r;
    r.status = status;
    r.body = hooks::error_reply(status, msg, code).body;
    return r;
}

// ---- the types of a stored object. The store and the page read these members without checking them again (a wrong type is
// fatal in nc::Json), so an object from a file must have them right. Each returns "" or what is wrong.
std::string texts(const Json& o, std::initializer_list<const char*> keys) {
    for (const char* k : keys)
        if (const Json* v = o.find(k); v && !v->is_null() && !v->is_string()) return std::string("'") + k + "' is not a text";
    return "";
}
std::string lists(const Json& o, std::initializer_list<const char*> keys) {
    for (const char* k : keys)
        if (const Json* v = o.find(k); v && !v->is_null() && !v->is_array()) return std::string("'") + k + "' is not a list";
    return "";
}
std::string objects(const Json& o, std::initializer_list<const char*> keys) {
    for (const char* k : keys)
        if (const Json* v = o.find(k); v && !v->is_null() && !v->is_object()) return std::string("'") + k + "' is not an object";
    return "";
}
std::string times(const Json& o) {
    for (const char* k : {"created_at", "updated_at"})
        if (const Json* v = o.find(k); v && !v->is_null() && (!v->is_int() || v->as_i64() < 0)) return std::string("'") + k + "' is not a time";
    return "";
}
// a list whose entries the page reads as objects
std::string object_list(const Json& o, const char* k) {
    if (std::string e = lists(o, {k}); !e.empty()) return e;
    if (const Json* v = o.find(k); v && v->is_array())
        for (size_t i = 0; i < v->size(); i++)
            if (!v->at(i).is_object()) return std::string("'") + k + "' holds a bad entry";
    return "";
}
std::string file_ids(const Json& o) {
    if (std::string e = lists(o, {"file_ids"}); !e.empty()) return e;
    if (const Json* v = o.find("file_ids"))
        for (size_t i = 0; i < v->size(); i++)
            if (!v->at(i).is_string() || !WorkspaceStore::valid_id(v->at(i).as_string())) return "'file_ids' holds a bad id";
    return "";
}
std::string sources(const Json& o) {
    if (std::string e = lists(o, {"untrusted"}); !e.empty()) return e;
    if (const Json* v = o.find("untrusted"))
        for (size_t i = 0; i < v->size(); i++) {
            if (!v->at(i).is_object()) return "'untrusted' holds a bad entry";
            if (std::string e = texts(v->at(i), {"kind", "source"}); !e.empty()) return e;
        }
    return "";
}
std::string check_message(const Json& m) {
    if (!m.is_object()) return "a message is not an object";
    if (std::string e = texts(m, {"id", "parent", "role", "name", "content", "reasoning", "tool_call_id", "stats", "note", "finish"}); !e.empty()) return e;
    if (std::string e = lists(m, {"attachments", "tool_calls"}); !e.empty()) return e;
    if (std::string e = objects(m, {"book", "retrieval", "recipe", "review"}); !e.empty()) return e;
    for (const char* k : {"id", "parent"})
        if (const std::string v = m.string_or(k, ""); !v.empty() && !WorkspaceStore::valid_id(v)) return std::string("a message has a bad '") + k + "'";
    if (std::string e = sources(m); !e.empty()) return e;
    if (const Json* a = m.find("attachments"))
        for (size_t i = 0; i < a->size(); i++) {
            const Json& x = a->at(i);
            const Json* id = x.is_object() ? x.find("id") : nullptr;
            if (!id || !id->is_string() || !WorkspaceStore::valid_id(id->as_string())) return "an attachment has a bad id";
            if (std::string e = texts(x, {"name", "mime_type"}); !e.empty()) return e;
        }
    if (const Json* c = m.find("tool_calls"))
        for (size_t i = 0; i < c->size(); i++)
            if (!c->at(i).is_object() && !c->at(i).is_null()) return "a tool call is not an object";
    if (const Json* b = m.find("book"); b && b->is_object()) {
        if (std::string e = texts(*b, {"id", "title", "place"}); !e.empty()) return e;
        const Json* s = b->find("slices");
        if (!s || !s->is_array()) return "a part of a book has no positions";
        for (size_t i = 0; i < s->size(); i++)
            if (!s->at(i).is_array() || s->at(i).size() != 2 || !s->at(i).at(0).is_int() || !s->at(i).at(1).is_int()) return "a part of a book has a bad position";
    }
    if (const Json* b = m.find("retrieval"); b && b->is_object()) {
        if (std::string e = texts(*b, {"index", "context", "snapshot"}); !e.empty()) return e;
        if (std::string e = object_list(*b, "results"); !e.empty()) return e;
    }
    if (const Json* r = m.find("review"); r && r->is_object())
        if (std::string e = texts(*r, {"content", "error", "finish"}); !e.empty()) return e;
    if (std::string e = object_list(m, "logprobs"); !e.empty()) return e;
    return "";
}
std::string check_conversation(const Json& c) {
    if (std::string e = texts(c, {"title", "project_id", "system_prompt", "active_leaf", "session"}); !e.empty()) return e;
    if (std::string e = lists(c, {"messages", "nodes"}); !e.empty()) return e;
    if (std::string e = objects(c, {"settings"}); !e.empty()) return e;
    if (std::string e = times(c); !e.empty()) return e;
    if (std::string e = file_ids(c); !e.empty()) return e;
    if (std::string e = sources(c); !e.empty()) return e;
    if (const std::string p = c.string_or("project_id", ""); !p.empty() && !WorkspaceStore::valid_id(p)) return "the id of its project is bad";
    if (const Json* p = c.find("pinned"); p && !p->is_bool()) return "'pinned' is not true or false";
    if (const Json* s = c.find("settings"); s && s->is_object()) {
        if (std::string e = texts(*s, {"copy_of"}); !e.empty()) return e;
        if (std::string e = objects(*s, {"book"}); !e.empty()) return e;
        if (const Json* b = s->find("book"); b && b->is_object())
            if (std::string e = texts(*b, {"id", "title"}); !e.empty()) return e;
    }
    if (const Json* ms = c.find("messages"))
        for (size_t i = 0; i < ms->size(); i++) if (std::string e = check_message(ms->at(i)); !e.empty()) return e;
    const Json* ns = c.find("nodes");
    if (!ns) return "";
    std::map<std::string, std::string> parent;               // a tree: unique ids, no circle
    for (size_t i = 0; i < ns->size(); i++) {
        if (std::string e = check_message(ns->at(i)); !e.empty()) return e;
        const std::string id = ns->at(i).string_or("id", "");
        if (id.empty()) return "a message of the tree has no id";
        if (!parent.emplace(id, ns->at(i).string_or("parent", "")).second) return "two messages have the same id";
    }
    std::set<std::string> good;                              // their way to the root is known to end
    for (const auto& [id, up] : parent) {
        std::vector<std::string> way;
        for (std::string n = id; !good.count(n);) {
            const auto it = parent.find(n);
            if (it == parent.end()) break;                   // the root, or a parent that is not there
            if (way.size() > parent.size()) return "its messages form a circle";
            way.push_back(n);
            n = it->second;
        }
        good.insert(way.begin(), way.end());
    }
    return "";
}
std::string check_project(const Json& p) {
    if (std::string e = texts(p, {"name", "description", "system_prompt", "color"}); !e.empty()) return e;
    if (std::string e = times(p); !e.empty()) return e;
    if (p.string_or("name", "").empty()) return "a project has no name";
    return file_ids(p);
}
std::string check_file(const Json& f) {
    if (std::string e = texts(f, {"name", "mime_type"}); !e.empty()) return e;
    return times(f);
}

} // namespace

std::string workspace_body_error(std::string_view path, const Json& b) {
    if (!b.is_object()) return "the body must be a JSON object";
    if (path.substr(0, 18) == "/api/conversations") return check_conversation(b);
    if (path.substr(0, 10) == "/api/files") return check_file(b);
    const std::string e = texts(b, {"name", "description", "system_prompt", "color"});
    return e.empty() ? file_ids(b) : e;
}

// ================================================================================================ backup
WorkspaceBackup::WorkspaceBackup(WorkspaceStore& st) : st_(st) { DeleteFileW(widen_path(staged()).c_str()); }       // left by a server that was killed
WorkspaceBackup::~WorkspaceBackup() { close_staged(); }

void WorkspaceBackup::close_staged() {
    if (f_) fclose(f_);
    f_ = nullptr;
    if (!id_.empty()) DeleteFileW(widen_path(staged()).c_str());
    id_.clear();
    want_ = have_ = 0;
}

bool WorkspaceBackup::write(const std::function<bool(std::string_view)>& sink) {
    Sha256 sha;
    auto line = [&](std::string s) { s += "\n"; sha.add(s); return sink(s); };
    std::string left;
    auto leave = [&](const char* kind, const std::string& id, const std::string& why) {
        left += std::string(left.empty() ? "" : ",") + "{\"kind\":\"" + kind + "\",\"id\":" + jq(id) + ",\"reason\":" + jq(why) + "}";
    };
    const i64 now = (i64)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (!line(strf("{\"format\":\"%s\",\"version\":%d,\"created_at\":%lld}", kFormat, kVersion, (long long)now))) return false;

    // Each object is read under the lock of the store, and sent without it. What a restore would refuse does not go in: one bad
    // object must not make the whole file useless.
    std::vector<std::string> refs;
    size_t n[3] = {0, 0, 0};
    struct Kind { const char *sub, *kind; std::string (*check)(const Json&); };
    static const Kind kinds[2] = {{"projects", "project", check_project}, {"conversations", "conversation", check_conversation}};
    for (int k = 0; k < 2; k++) {
        std::vector<std::string> ids;
        { std::lock_guard<std::mutex> g(st_.mu_); ids = st_.list_json_ids(kinds[k].sub); }
        for (const std::string& id : ids) {
            std::string raw, why;
            {
                std::lock_guard<std::mutex> g(st_.mu_);
                int waits = 10;
                const auto got = st_.get(st_.root_ + "/" + kinds[k].sub + "/" + id + ".json", raw, waits);
                if (got == WorkspaceStore::Got::Missing) continue;                                            // deleted meanwhile
                if (got == WorkspaceStore::Got::Busy) why = "another program holds the file";
            }
            if (!why.empty()) { leave(kinds[k].kind, id, why); continue; }
            if (!json_validate(raw, 64, WorkspaceStore::kStoredValues).empty()) { leave(kinds[k].kind, id, "the file is damaged"); continue; }
            const Json j = Json::parse(raw.data(), raw.size());
            if (!j.is_object() || !j.find("id") || !j.find("id")->is_string() || j.find("id")->as_string() != id) why = "the file is damaged";
            else why = kinds[k].check(j);
            if (!why.empty()) { leave(kinds[k].kind, id, why); continue; }
            WorkspaceStore::file_refs_of(j, refs);
            if (!line(std::string("{\"kind\":\"") + kinds[k].kind + "\",\"data\":" + WorkspaceStore::json_text(j) + "}")) return false;
            n[k]++;
        }
    }
    // the attachments that these name
    std::set<std::string> done;
    for (const std::string& id : refs) {
        if (!WorkspaceStore::valid_id(id) || !done.insert(id).second) continue;
        std::string meta, bin, why;
        {
            std::lock_guard<std::mutex> g(st_.mu_);
            int waits = 10;
            const auto got = st_.get(st_.file_meta_path(id), meta, waits);
            if (got == WorkspaceStore::Got::Missing) continue;                                               // deleted before
            const auto data = got == WorkspaceStore::Got::Ok ? st_.get(st_.file_bin_path(id), bin, waits) : got;
            if (data != WorkspaceStore::Got::Ok) why = data == WorkspaceStore::Got::Busy ? "another program holds the file" : "the contents are missing";
        }
        if (why.empty() && !json_validate(meta).empty()) why = "the description is damaged";
        if (why.empty()) {
            const Json j = Json::parse(meta.data(), meta.size());
            if (!j.is_object() || !j.find("id") || !j.find("id")->is_string() || j.find("id")->as_string() != id) why = "the description is damaged";
            else why = check_file(j);
            meta = WorkspaceStore::json_text(j);
        }
        if (why.empty() && bin.size() > WorkspaceStore::kFileLimit) why = "it is larger than 32 MB";
        if (!why.empty()) { leave("file", id, why); continue; }
        if (!line("{\"kind\":\"file\",\"data\":" + meta + ",\"base64\":\"" + base64(bin) + "\"}")) return false;
        n[2]++;
    }
    const std::string h = sha.hex();
    if (h.empty()) return false;                             // no last line: the file counts as incomplete
    return sink(strf("{\"kind\":\"end\",\"projects\":%zu,\"conversations\":%zu,\"files\":%zu,\"left_out\":[", n[0], n[1], n[2]) + left + "],\"sha256\":\"" + h + "\"}\n");
}

// ================================================================================================ restore
// the lines of the collected file
struct WorkspaceBackup::Reader {
    FILE* f = nullptr;
    size_t limit;
    std::vector<char> buf;
    size_t pos = 0, len = 0;
    Reader(const std::string& path, size_t line_limit) : limit(line_limit), buf((size_t)1 << 20) { f = _wfopen(widen_path(path).c_str(), L"rb"); }
    ~Reader() { if (f) fclose(f); }
    Reader(const Reader&) = delete;
    // 1 a whole line (without its end), 0 the end of the file, -1 a last line without its end, -2 a line over the limit
    int next(std::string& line) {
        line.clear();
        for (;;) {
            if (pos == len) {
                len = fread(buf.data(), 1, buf.size(), f);
                pos = 0;
                if (!len) return line.empty() ? 0 : -1;
            }
            const char* a = buf.data() + pos;
            const char* e = (const char*)memchr(a, '\n', len - pos);
            const size_t n = e ? (size_t)(e - a) : len - pos;
            if (line.size() + n > limit) return -2;
            line.append(a, n);
            pos += n;
            if (e) { pos++; return 1; }
        }
    }
};
struct WorkspaceBackup::Checked { std::map<std::string, std::string> projects, conversations, files; };     // id in the file -> new id

// Reads the whole file. Returns "" when all of it can be restored; nothing is written.
std::string WorkspaceBackup::check(Reader& r, Checked& c) {
    Sha256 sha;
    std::string line;
    const char* const cut = "the file is incomplete";
    const char* const foreign = "this is not a backup of ChonkStream";
    for (size_t k = 1;; k++) {
        const int s = r.next(line);
        if (s == -2) return "it has a line that is too long";
        if (s != 1) return k > 1 ? cut : foreign;
        if (!json_validate(line, kDepth, kValues).empty()) return k > 1 ? strf("line %zu is damaged", k) : foreign;
        const Json j = Json::parse(line.data(), line.size());
        if (k == 1) {
            const Json* f = j.is_object() ? j.find("format") : nullptr;
            const Json* v = f ? j.find("version") : nullptr;
            if (!f || !f->is_string() || f->as_string() != kFormat || !v || !v->is_int()) return foreign;
            if (v->as_i64() != kVersion) return "it was made by another version of ChonkStream (format " + std::to_string(v->as_i64()) + ")";
            sha.add(line);
            sha.add("\n");
            continue;
        }
        auto bad = [&](const std::string& why) { return strf("line %zu: ", k) + why; };
        const Json* kind = j.is_object() ? j.find("kind") : nullptr;
        if (!kind || !kind->is_string()) return bad("not an entry of a backup");
        const std::string& what = kind->as_string();
        if (what == "end") {
            const Json* h = j.find("sha256");
            if (!h || !h->is_string() || h->as_string() != sha.hex()) return "its checksum is wrong: the file was changed or damaged";
            const std::pair<const char*, size_t> n[] = {{"projects", c.projects.size()}, {"conversations", c.conversations.size()}, {"files", c.files.size()}};
            for (auto& [key, have] : n)
                if (const Json* v = j.find(key); !v || !v->is_int() || v->as_i64() != (i64)have) return cut;
            return r.next(line) == 0 ? "" : "there is something after its end";
        }
        sha.add(line);
        sha.add("\n");
        const Json* d = j.find("data");
        const Json* id = d && d->is_object() ? d->find("id") : nullptr;
        if (!id || !id->is_string() || !WorkspaceStore::valid_id(id->as_string())) return bad("a bad id");
        std::map<std::string, std::string>* into = nullptr;
        size_t most = 0;
        std::string why;
        if (what == "project") { into = &c.projects; most = limits.projects; why = check_project(*d); }
        else if (what == "conversation") { into = &c.conversations; most = limits.conversations; why = check_conversation(*d); }
        else if (what == "file") {
            into = &c.files;
            most = limits.files;
            why = check_file(*d);
            const Json* b = j.find("base64");
            std::vector<u8> bytes;
            if (why.empty() && (!b || !b->is_string() || !vision::base64_decode(b->as_string(), bytes))) why = "the contents of an attachment are damaged";
            if (why.empty() && bytes.size() > WorkspaceStore::kFileLimit) why = "an attachment is larger than 32 MB";
        } else return bad("an unknown kind of entry");
        if (!why.empty()) return bad(why);
        if (into->size() >= most) return strf("it has more than %zu entries of the kind ", most) + what;
        if (!into->emplace(id->as_string(), "").second) return bad("the same id twice");
    }
}

// The file was checked. Writes every object under a new id: attachments, then projects, then the conversations that name them.
std::string WorkspaceBackup::commit(Reader& r, Checked& c) {
    {
        std::lock_guard<std::mutex> g(st_.mu_);
        const std::pair<const char*, std::map<std::string, std::string>*> all[] = {{"proj", &c.projects}, {"conv", &c.conversations}, {"file", &c.files}};
        std::set<std::string> used;
        for (auto& [prefix, m] : all)
            for (auto& entry : *m) do entry.second = st_.new_id(prefix); while (!used.insert(entry.second).second || st_.id_in_use(entry.second));
    }
    using Ids = std::map<std::string, std::string>;
    auto mapped = [](const Ids& m, const std::string& id) { const auto it = m.find(id); return it == m.end() ? std::string() : it->second; };
    auto list_ids = [&](const Json& o, std::string& b) {
        b += ",\"file_ids\":[";
        bool first = true;
        if (const Json* a = o.find("file_ids"))
            for (size_t i = 0; i < a->size(); i++)
                if (const std::string v = mapped(c.files, a->at(i).as_string()); !v.empty()) { b += (first ? "" : ",") + jq(v); first = false; }
        b += "]";
    };
    // an object with one member replaced
    auto with = [](const Json& o, std::string_view key, const std::string& value, std::string& b) {
        b += "{";
        for (size_t k = 0; k < o.size(); k++) b += (k ? "," : "") + jq(o.key(k)) + ":" + (o.key(k) == key ? value : WorkspaceStore::json_text(o.at(k)));
        b += "}";
    };
    auto messages = [&](const Json& a, std::string& b) {
        b += "[";
        for (size_t i = 0; i < a.size(); i++) {
            std::string at = "[";
            if (const Json* l = a.at(i).find("attachments"))
                for (size_t x = 0; x < l->size(); x++) {
                    // one that is not in the file (deleted before the backup) must not find a file of this workspace by its old id
                    const std::string id = mapped(c.files, l->at(x).at("id").as_string());
                    if (x) at += ",";
                    with(l->at(x), "id", jq(id.empty() ? "file_missing" : id), at);
                }
            if (i) b += ",";
            with(a.at(i), "attachments", at + "]", b);
        }
        b += "]";
    };

    std::vector<std::string> conversations;
    std::string err, line;
    // one pass over the file per kind, so that an object is written after everything it names
    for (const std::string pass : {"file", "project", "conversation"}) {
        if (_fseeki64(r.f, 0, SEEK_SET) != 0) { err = "the file could not be read again"; break; }
        r.pos = r.len = 0;
        while (err.empty() && r.next(line) == 1) {
            if (line.compare(0, 9, "{\"kind\":\"") == 0 && line.compare(9, pass.size(), pass) != 0) continue;          // of another pass: not parsed
            if (!json_validate(line, kDepth, kValues).empty()) { err = "the file changed while it was read"; break; }
            const Json j = Json::parse(line.data(), line.size());
            const Json* kind = j.find("kind");
            if (!kind || kind->as_string() != pass) continue;
            const Json& d = j.at("data");
            const std::string old = d.at("id").as_string();
            const i64 made = d.i64_or("created_at", 0), changed = d.i64_or("updated_at", 0);
            StoreResult w;
            if (pass == "file") w = st_.restore_file(mapped(c.files, old), d, j.at("base64").as_string());
            else if (pass == "project") {
                std::string b = "{\"name\":" + jq(d.string_or("name", ""));
                for (const char* k : {"description", "system_prompt", "color"}) b += std::string(",\"") + k + "\":" + jq(d.string_or(k, ""));
                list_ids(d, b);
                b += "}";
                w = st_.restore_project(mapped(c.projects, old), Json::parse(b.data(), b.size()), made, changed);
            } else {
                std::string b = "{\"title\":" + jq(d.string_or("title", "New chat")) + ",\"project_id\":" + jq(mapped(c.projects, d.string_or("project_id", ""))) + ",\"system_prompt\":" +
                                jq(d.string_or("system_prompt", ""));
                for (const char* k : {"messages", "nodes"})
                    if (const Json* v = d.find(k); v && v->is_array()) { b += std::string(",\"") + k + "\":"; messages(*v, b); }
                for (const char* k : {"active_leaf", "session", "pinned"})
                    if (const Json* v = d.find(k)) b += std::string(",\"") + k + "\":" + WorkspaceStore::json_text(*v);
                list_ids(d, b);
                if (const Json* s = d.find("settings"); s && s->is_object()) {
                    b += ",\"settings\":";                                    // copy_of: the chat in the file, else none (not one of this workspace)
                    with(*s, "copy_of", jq(mapped(c.conversations, s->string_or("copy_of", ""))), b);
                }
                b += ",\"untrusted\":[";
                if (const Json* u = d.find("untrusted"))
                    for (size_t k = 0; k < u->size(); k++) b += WorkspaceStore::json_text(u->at(k)) + ",";
                b += taint::source_json("import", "backup file") + "]}";
                conversations.push_back(mapped(c.conversations, old));
                w = st_.restore_conversation(conversations.back(), Json::parse(b.data(), b.size()), made, changed);
            }
            if (w.status >= 400) {
                const Json e = Json::parse(w.body.data(), w.body.size());
                err = e.at("error").string_or("message", "an object could not be written");
            }
        }
        if (!err.empty()) break;
    }
    if (err.empty()) return "";
    // back to how it was
    std::lock_guard<std::mutex> g(st_.mu_);
    auto erase = [](const std::string& path) { DeleteFileW(widen_path(path).c_str()); };
    for (const std::string& id : conversations) {
        erase(st_.conv_path(id));
        taint::forget(id);
        permit::chat_deleted(id);
        tools::private_context_forget(id);
    }
    for (auto& [old, id] : c.projects) erase(st_.proj_path(id));
    for (auto& [old, id] : c.files) { erase(st_.file_bin_path(id)); erase(st_.file_meta_path(id)); }
    return err;
}

StoreResult WorkspaceBackup::begin(const Json& body) {
    const Json* n = body.is_object() ? body.find("bytes") : nullptr;
    if (!n || !n->is_int() || n->as_i64() < 1) return error(400, "'bytes' must be the size of the file", "");
    const u64 want = (u64)n->as_i64();
    if (want > limits.file) return error(413, strf("the file is larger than the limit of %llu MB", (unsigned long long)(limits.file >> 20)), "too_large");
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g) return error(409, "another restore is running", "restore_running");
    close_staged();
    {
        std::lock_guard<std::mutex> l(st_.mu_);
        if (!st_.ensure_dirs()) return error(500, "the workspace folder cannot be written", "");
    }
    // the file itself and what is made from it
    ULARGE_INTEGER space;
    if (GetDiskFreeSpaceExW(widen_path(st_.root()).c_str(), &space, nullptr, nullptr) && space.QuadPart < 2 * want + ((u64)64 << 20))
        return error(413, strf("not enough free space on the disk: about %llu MB are needed", (unsigned long long)((2 * want >> 20) + 64)), "no_space");
    f_ = _wfopen(widen_path(staged()).c_str(), L"wb");
    if (!f_) return error(500, "the workspace folder cannot be written", "");
    id_ = guard::random_secret(12);
    want_ = want;
    StoreResult r;
    r.status = 201;
    r.body = "{\"id\":\"" + id_ + "\",\"part_bytes\":" + std::to_string(kPart) + "}";
    return r;
}

StoreResult WorkspaceBackup::part(std::string_view id, u64 offset, std::string_view data) {
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g) return error(409, "another restore is running", "restore_running");
    if (id_.empty() || id != id_) return error(404, "no such restore", "not_found");
    if (offset != have_ || data.size() > want_ - have_)
        return error(400, strf("the next part starts at %llu of %llu", (unsigned long long)have_, (unsigned long long)want_), "bad_part");
    if (fwrite(data.data(), 1, data.size(), f_) != data.size()) { close_staged(); return error(500, "the part could not be written: is the disk full?", ""); }
    have_ += data.size();
    StoreResult r;
    r.body = "{\"bytes\":" + std::to_string(have_) + "}";
    return r;
}

StoreResult WorkspaceBackup::finish(std::string_view id) {
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g) return error(409, "another restore is running", "restore_running");
    if (id_.empty() || id != id_) return error(404, "no such restore", "not_found");
    struct Close { WorkspaceBackup& b; ~Close() { b.close_staged(); } } close{*this};       // the collected file goes, whatever happens
    const bool flushed = fclose(f_) == 0;
    f_ = nullptr;
    if (!flushed) return error(500, "the file could not be written: is the disk full?", "");
    if (have_ != want_) return error(400, "nothing was restored: the file is incomplete", "bad_backup");
    Checked c;
    {
        Reader r(staged(), limits.line);
        if (!r.f) return error(500, "the file could not be read", "");
        if (const std::string e = check(r, c); !e.empty()) return error(400, "nothing was restored: " + e, "bad_backup");
        if (const std::string e = commit(r, c); !e.empty()) return error(500, "nothing was restored: " + e, "restore_failed");
    }
    StoreResult r;
    r.body = strf("{\"projects\":%zu,\"conversations\":%zu,\"files\":%zu}", c.projects.size(), c.conversations.size(), c.files.size());
    return r;
}

StoreResult WorkspaceBackup::drop(std::string_view id) {
    std::unique_lock<std::mutex> g(mu_, std::try_to_lock);
    if (!g) return error(409, "another restore is running", "restore_running");
    if (id_.empty() || id != id_) return error(404, "no such restore", "not_found");
    close_staged();
    StoreResult r;
    r.body = "{\"dropped\":true}";
    return r;
}

[[maybe_unused]] static const bool reg_feature = hooks::add_feature("backup", [] { return hooks::workspace() != nullptr; });

} // namespace nc
