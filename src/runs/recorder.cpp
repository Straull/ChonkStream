// recorder.cpp - see recorder.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "recorder.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../load/json.h"            // file_exists, widen_path
#include "../server/sessions.h"      // messages_json, write_file_atomic, make_dirs, fnv64
#include "../tools/settings.h"       // random_id, hex64

namespace nc::runs {

using tj::Value;

Recorder& recorder() { static Recorder r; return r; }

static double now_s() {
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    const unsigned long long t = ((unsigned long long)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    return (double)(t - 116444736000000000ull) / 1e7;
}
static std::string num(double v) { return strf("%.3f", v); }

std::vector<unsigned long long> link_hashes(const std::vector<ChatMessage>& msgs) {
    u64 h = FNV64_INIT;
    std::vector<unsigned long long> out{h};
    auto str = [&](const std::string& s) { const u64 n = s.size(); h = fnv64(&n, 8, h); h = fnv64(s.data(), s.size(), h); };
    for (const ChatMessage& m : msgs) {
        str(m.role);
        str(strip_space(m.content));
        for (const ToolCall& c : m.tool_calls) { str(strip_space(c.name)); str(strip_space(c.arguments)); }
        for (const ContentPart& p : m.parts) if (p.kind == ContentPart::IMAGE) h = fnv64(&p.hash, 8, h);
        out.push_back(h);
    }
    return out;
}

bool Recorder::valid_id(const std::string& id) {
    if (id.size() < 5 || id.size() > 64 || id.compare(0, 4, "run_") != 0) return false;
    for (char c : id) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '_')) return false;
    return true;
}

// ------------------------------------------------------------------------------------------------ files
bool Recorder::append(Info& r, const std::string& lines) {
    HANDLE h;
    for (int k = 0;; k++) {                                  // another program (a backup, a scan) may hold the file for a moment
        h = CreateFileW(widen_path(path(r.id)).c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) break;
        if (k >= 10 || GetLastError() != ERROR_SHARING_VIOLATION) return false;
        Sleep(20);
    }
    LARGE_INTEGER end{};                                     // (this class alone writes the file)
    bool ok = SetFilePointerEx(h, {}, &end, FILE_END);
    for (size_t at = 0; at < lines.size() && ok;) {
        DWORD n = 0;
        ok = WriteFile(h, lines.data() + at, (DWORD)std::min<size_t>(lines.size() - at, (size_t)64 << 20), &n, nullptr) && n > 0;
        at += n;
    }
    if (!ok && SetFilePointerEx(h, end, nullptr, FILE_BEGIN)) SetEndOfFile(h);      // a full disk: no half line, or the next one would be lost too
    CloseHandle(h);
    if (!ok) return false;
    r.bytes += lines.size();
    r.updated = now_s();
    return true;
}

void Recorder::save_index() {
    std::string o = "{\"version\":1,\"runs\":[";
    bool first = true;
    for (auto& [id, r] : runs_) {
        o += std::string(first ? "\n" : ",\n") + "{\"id\":\"" + id + "\",\"title\":" + tj::quoted(r.title) + ",\"source\":" + tj::quoted(r.source) + ",\"parent\":" +
             tj::quoted(r.parent) + ",\"parent_step\":" + std::to_string(r.parent_step) + ",\"job\":" + tj::quoted(r.job) + ",\"conversation\":" + tj::quoted(r.conversation) +
             ",\"fingerprint\":" + tj::quoted(r.fingerprint) + ",\"created\":" + num(r.created) + ",\"updated\":" + num(r.updated) + ",\"steps\":" + std::to_string(r.steps) +
             ",\"tools\":" + std::to_string(r.tools) + ",\"bytes\":" + std::to_string(r.bytes) + ",\"links\":\"";
        for (auto l : r.links) o += tools::hex64(l);
        o += "\"}";
        first = false;
    }
    write_file_atomic(dir_ + "\\index.json", o + "]}\n");
}

// Shares everything: a step can be appended while the file is read, and a run that is read can be read while it is written.
static bool read_text(const std::string& p, std::string& out) {
    HANDLE h = CreateFileW(widen_path(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    out.clear();
    std::vector<char> b((size_t)1 << 20);
    DWORD n = 0;
    bool ok;
    while ((ok = ReadFile(h, b.data(), (DWORD)b.size(), &n, nullptr) != 0) && n) out.append(b.data(), n);
    CloseHandle(h);
    return ok;
}

void Recorder::open(const std::string& data_dir, bool on, double quota_gb) {
    std::lock_guard<std::mutex> g(mu_);
    dir_ = data_dir + "\\runs";
    for (char& c : dir_) if (c == '/') c = '\\';
    on_ = on;
    quota_ = (unsigned long long)(std::max(quota_gb, 0.0) * 1073741824.0);
    runs_.clear();
    std::string t, err;
    Value v;
    if (read_text(dir_ + "\\index.json", t) && tj::parse(t, v, err) && v.get("runs") && v.get("runs")->is_arr())
        for (const Value& x : v.get("runs")->a) {
            Info r;
            r.id = x.str_or("id", "");
            if (!valid_id(r.id)) continue;
            r.title = x.str_or("title", "");
            r.source = x.str_or("source", "");
            r.parent = x.str_or("parent", "");
            r.parent_step = (int)x.int_or("parent_step", 0);
            r.job = x.str_or("job", "");
            r.conversation = x.str_or("conversation", "");
            r.fingerprint = x.str_or("fingerprint", "");
            r.created = x.num_or("created", 0);
            r.updated = x.num_or("updated", 0);
            r.steps = (int)x.int_or("steps", 0);
            r.bytes = (unsigned long long)x.int_or("bytes", 0);
            r.tools = (int)x.int_or("tools", 0);
            const std::string l = x.str_or("links", "");
            for (size_t i = 0; i + 16 <= l.size(); i += 16) r.links.push_back(strtoull(l.substr(i, 16).c_str(), nullptr, 16));
            runs_[r.id] = std::move(r);
        }
    // the files decide: an entry without a file goes, a file without an entry (or with another size) is read again
    std::map<std::string, Info> have;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((widen_path(dir_) + L"\\run_*.jsonl").c_str(), &fd);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            std::string n;
            for (const wchar_t* c = fd.cFileName; *c; c++) n += *c < 128 ? (char)*c : '?';
            const std::string id = n.substr(0, n.size() - 6);
            if (!valid_id(id)) continue;
            const unsigned long long sz = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            auto it = runs_.find(id);
            if (it != runs_.end() && it->second.bytes == sz) { have[id] = it->second; continue; }
            Run run;
            if (!load(id, run, false)) continue;
            Info r;
            r.id = id;
            r.title = run.title;
            r.source = run.source;
            r.parent = run.parent;
            r.parent_step = run.parent_step;
            r.job = run.job;
            r.conversation = run.conversation;
            r.created = r.updated = run.created;
            r.steps = (int)run.steps.size();
            for (const Step& s : run.steps) { r.tools += (int)s.events.size(); r.updated = s.ts; r.fingerprint = s.build.str_or("system_fingerprint", ""); }
            r.links.assign(run.steps.size(), 0);       // the conversation is not continued in this file
            r.bytes = sz;
            have[id] = std::move(r);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    runs_.swap(have);
}

// ------------------------------------------------------------------------------------------------ recording
Recorder::Tail& Recorder::tail(const std::string& run) {
    for (size_t i = 0; i < tails_.size(); i++)
        if (tails_[i].run == run) { std::rotate(tails_.begin() + (long long)i, tails_.begin() + (long long)i + 1, tails_.end()); return tails_.back(); }
    if (tails_.size() >= 4) tails_.erase(tails_.begin());
    tails_.push_back({run, {}, {}});
    return tails_.back();
}

void Recorder::trim(const std::string& keep) {
    unsigned long long n = 0;
    for (auto& [id, r] : runs_) n += r.bytes;
    while (n > quota_) {
        auto old = runs_.end();
        for (auto it = runs_.begin(); it != runs_.end(); ++it)
            if (it->first != keep && std::find(pins_.begin(), pins_.end(), it->first) == pins_.end() && (old == runs_.end() || it->second.updated < old->second.updated)) old = it;
        if (old == runs_.end() || !DeleteFileW(widen_path(path(old->first)).c_str())) return;
        n -= std::min(n, old->second.bytes);
        runs_.erase(old);
    }
}

std::string Recorder::create(const std::string& source, const std::string& title, const std::string& job, const std::string& parent, int parent_step) {
    Info r;
    r.id = tools::random_id("run_");
    r.title = title;
    r.source = source;
    r.job = job;
    r.parent = parent;
    r.parent_step = parent_step;
    r.created = now_s();
    std::string l = "{\"t\":\"run\",\"id\":\"" + r.id + "\",\"created\":" + num(r.created) + ",\"source\":" + tj::quoted(source) + ",\"title\":" + tj::quoted(title);
    if (!parent.empty()) l += ",\"parent\":" + tj::quoted(parent) + ",\"parent_step\":" + std::to_string(parent_step);
    if (!job.empty()) l += ",\"job\":" + tj::quoted(job);
    if (!make_dirs(dir_) || !append(r, l + "}\n")) {
        fprintf(stderr, "warning: flight recorder: cannot write in %s\n", dir_.c_str());
        return "";
    }
    const std::string id = r.id;
    runs_[id] = std::move(r);
    return id;
}
std::string Recorder::new_run(const std::string& source, const std::string& title, const std::string& job, const std::string& parent, int parent_step) {
    std::lock_guard<std::mutex> g(mu_);
    return on_ ? create(source, title, job, parent, parent_step) : std::string();
}
void Recorder::pin(const std::string& run, bool keep) {
    std::lock_guard<std::mutex> g(mu_);
    pins_.erase(std::remove(pins_.begin(), pins_.end(), run), pins_.end());
    if (keep && !run.empty()) pins_.push_back(run);
}

static std::string title_of(const std::vector<ChatMessage>& msgs) {
    for (const ChatMessage& m : msgs) {
        if (m.role != "user") continue;
        std::string t;
        for (char c : m.content) { if (t.size() >= 400) break; t += (unsigned char)c < 0x20 ? ' ' : c; }
        t = strip_space(tj::utf8_sanitize(t));
        const size_t cut = tj::utf8_prefix(t, 90);
        return cut < t.size() ? t.substr(0, cut) + "..." : t;
    }
    return "";
}
static std::string calls_json(const std::vector<StepCall>& calls) {
    std::string o = "[";
    for (size_t i = 0; i < calls.size(); i++)
        o += (i ? ",{\"id\":" : "{\"id\":") + tj::quoted(calls[i].id) + ",\"type\":\"function\",\"function\":{\"name\":" + tj::quoted(calls[i].name) + ",\"arguments\":" +
             tj::quoted(calls[i].arguments) + "}}";
    return o + "]";
}
static std::string ids_text(const int* p, size_t n) {
    std::string o;
    o.reserve(n * 6);
    for (size_t i = 0; i < n; i++) { if (i) o += ','; o += std::to_string(p[i]); }
    return o;
}
static bool ids_parse(const std::string& s, std::vector<int>& out) {
    for (size_t i = 0; i < s.size();) {
        int v = 0;
        const size_t a = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9' && i - a < 9) v = v * 10 + (s[i++] - '0');
        if (i == a || (i < s.size() && s[i] != ',')) return false;
        out.push_back(v);
        i++;
    }
    return true;
}

void Recorder::step(const StepRecord& s) {
    // the texts first, outside the lock
    std::vector<std::string> mj(s.req.messages.size()), mh(s.req.messages.size());
    for (size_t i = 0; i < mj.size(); i++) {
        std::string a;
        messages_json(a, {s.req.messages[i]});
        mj[i] = a.substr(1, a.size() - 2);
        mh[i] = tools::hex64(fnv64(mj[i].data(), mj[i].size()));
    }
    std::vector<unsigned long long> links = link_hashes(s.req.messages);
    ChatMessage ans;
    ans.role = "assistant";
    ans.content = s.content;
    for (const StepCall& c : s.calls) ans.tool_calls.push_back({c.name, c.arguments});
    std::vector<ChatMessage> with = s.req.messages;
    if (s.req.cont && !with.empty()) { with.back().content += s.content; } else with.push_back(ans);
    const unsigned long long after = link_hashes(with).back();

    std::lock_guard<std::mutex> g(mu_);
    if (!on_) return;
    std::string run = s.run;
    if (run.empty()) {
        // the longest beginning of this request that is a step with its answer
        std::string parent;
        int at = 0;
        bool goes_on = false;             // ... the last one of its run, and not of a job: the same run
        for (size_t k = s.req.messages.size(); k-- > 1 && parent.empty();)
            for (auto& [id, r] : runs_)
                for (size_t i = r.links.size(); i-- > 0 && !goes_on;) {
                    if (r.links[i] != links[k]) continue;
                    const bool last = i + 1 == r.links.size() && r.job.empty() &&
                                      (r.conversation.empty() || s.req.conversation.empty() || r.conversation == s.req.conversation);
                    if (!parent.empty() && !last) continue;
                    parent = id;
                    at = (int)i + 1;
                    goes_on = last;
                }
        if (goes_on) run = parent;
        else run = create("chat", title_of(s.req.messages), "", parent, at);
    }
    auto it = runs_.find(run);
    if (it == runs_.end()) return;
    Info& r = it->second;
    if (r.conversation.empty()) r.conversation = s.req.conversation;
    Tail& tl = tail(run);
    std::string o;
    auto once = [&](const std::string& h) {
        if (std::find(tl.known.begin(), tl.known.end(), h) != tl.known.end()) return false;
        tl.known.push_back(h);
        return true;
    };
    for (size_t i = 0; i < mj.size(); i++) if (once(mh[i])) o += "{\"t\":\"msg\",\"h\":\"" + mh[i] + "\",\"m\":" + mj[i] + "}\n";
    std::string th;
    if (!s.req.tools_json.empty()) {
        th = tools::hex64(fnv64(s.req.tools_json.data(), s.req.tools_json.size()));
        if (once("t" + th)) o += "{\"t\":\"tools\",\"h\":\"" + th + "\",\"j\":" + tj::quoted(s.req.tools_json) + "}\n";
    }
    o += "{\"t\":\"step\",\"n\":" + std::to_string(r.steps + 1) + ",\"ts\":" + num(now_s()) + ",\"id\":" + tj::quoted(s.id) +
         (r.conversation.empty() ? std::string() : ",\"conversation\":" + tj::quoted(r.conversation)) + ",\"kind\":" + tj::quoted(s.kind) + ",\"outcome\":" +
         tj::quoted(s.outcome) + ",\"build\":" + s.build_json + ",\"params\":" + s.params_json + ",\"tools\":\"" + th + "\",\"messages\":[";
    for (size_t i = 0; i < mh.size(); i++) o += (i ? ",\"" : "\"") + mh[i] + "\"";
    o += "],\"content\":" + tj::quoted(s.content) + ",\"reasoning\":" + tj::quoted(s.reasoning) + ",\"calls\":" + calls_json(s.calls) + ",\"finish\":" + tj::quoted(s.finish);
    if (!s.stop_hit.empty()) o += ",\"stop_hit\":" + tj::quoted(s.stop_hit);
    const RunTrace* t = s.usage ? s.usage->trace.get() : nullptr;
    if (t) {
        size_t keep = 0;
        while (keep < tl.ids.size() && keep < t->prompt.size() && tl.ids[keep] == t->prompt[keep]) keep++;
        const char* why = t->images ? "the prompt has images, and their contents are not recorded"
                        : t->penalties_carried ? "the answer went on with the penalty counts of an earlier request"
                        : std::any_of(t->feed.begin(), t->feed.end(), [](const FeedSeg& f) { return f.how == '?'; }) ? "the state came from a snapshot of an older build" : "";
        o += ",\"prompt_tokens\":" + std::to_string(t->prompt.size()) + ",\"cached\":" + std::to_string(t->cached) + ",\"keep\":" + std::to_string(keep) + ",\"ids\":\"" +
             ids_text(t->prompt.data() + keep, t->prompt.size() - keep) + "\",\"out\":\"" + ids_text(t->output.data(), t->output.size()) + "\",\"feed\":\"" + feed_text(t->feed) +
             "\",\"rng\":[";
        for (int k = 0; k < 4; k++) o += std::string(k ? "," : "") + "\"" + tools::hex64(t->rng[k]) + "\"";
        o += "],\"parser\":" + std::to_string(t->parser_state) + ",\"reasoning_base\":" + std::to_string(t->reasoning_base) + ",\"exact\":" + (*why ? "false" : "true") + ",\"why\":\"" + why + "\"";
        o += ",\"prompt_ids_hash\":\"" + s.usage->prompt_ids_hash + "\",\"output_ids_hash\":\"" + s.usage->output_ids_hash + "\"";
        tl.ids = t->prompt;
        tl.ids.insert(tl.ids.end(), t->output.begin(), t->output.end());
    } else o += ",\"exact\":false,\"why\":\"the answer was stopped before its end\"";
    o += "}\n";
    if (!append(r, o)) {
        fprintf(stderr, "warning: flight recorder: a step could not be written (%s)\n", run.c_str());
        tails_.pop_back();                     // its messages and ids are not in the file: the next step writes all of its own
        return;
    }
    r.steps++;
    r.links.push_back(t ? after : 0);
    Value b;
    std::string err;
    if (tj::parse(s.build_json, b, err)) r.fingerprint = b.str_or("system_fingerprint", "");
    if (calls_.size() > 20000) calls_.clear();
    for (const StepCall& c : s.calls) calls_[c.id] = run;
    trim(run);
    save_index();
}

void Recorder::tool(const tools::ToolEvent& e) {
    std::lock_guard<std::mutex> g(mu_);
    auto c = calls_.find(e.call_id);
    if (!on_ || c == calls_.end()) return;
    auto it = runs_.find(c->second);
    if (it == runs_.end()) return;
    Info& r = it->second;
    if (r.conversation.empty()) r.conversation = e.conversation_id;
    std::string o = "{\"t\":\"tool\",\"ts\":" + num(now_s()) + ",\"call_id\":" + tj::quoted(e.call_id) + ",\"name\":" + tj::quoted(e.name) + ",\"arguments\":" + tj::quoted(e.arguments);
    if (!e.decision.empty()) o += ",\"decision\":" + tj::quoted(e.decision);
    if (!append(r, o + ",\"body\":" + e.body + "}\n")) return;
    r.tools++;
    save_index();
}

// ------------------------------------------------------------------------------------------------ reading
bool Recorder::load(const std::string& id, Run& out, bool with_ids) {      // no lock: files are only appended to
    out = Run();
    std::string text;
    if (!valid_id(id) || !read_text(path(id), text)) return false;
    std::map<std::string, Value> msgs;
    std::map<std::string, std::string> tools_of;
    std::vector<int> last;
    bool last_ok = true;
    for (size_t a = 0; a < text.size();) {
        size_t e = text.find('\n', a);
        if (e == std::string::npos) break;                   // the line of a crash
        Value v;
        std::string err;
        const bool ok = tj::parse(std::string_view(text).substr(a, e - a), v, err);
        a = e + 1;
        if (!ok) continue;
        const std::string t = v.str_or("t", "");
        if (t == "run") {
            out.id = id;
            out.title = v.str_or("title", "");
            out.source = v.str_or("source", "");
            out.parent = v.str_or("parent", "");
            out.parent_step = (int)v.int_or("parent_step", 0);
            out.job = v.str_or("job", "");
            out.created = v.num_or("created", 0);
        } else if (t == "msg") { if (Value* m = v.get("m")) msgs[v.str_or("h", "")] = std::move(*m); }
        else if (t == "tools") tools_of[v.str_or("h", "")] = v.str_or("j", "");
        else if (t == "tool") { if (!out.steps.empty()) out.steps.back().events.push_back(std::move(v)); }
        else if (t == "step") {
            Step s;
            s.n = (int)out.steps.size() + 1;
            s.ts = v.num_or("ts", 0);
            s.id = v.str_or("id", "");
            if (out.conversation.empty()) out.conversation = v.str_or("conversation", "");
            s.outcome = v.str_or("outcome", "");
            s.finish = v.str_or("finish", "");
            s.content = v.str_or("content", "");
            s.reasoning = v.str_or("reasoning", "");
            s.why = v.str_or("why", "");
            s.exact = v.bool_or("exact", false);
            s.prompt_tokens = (int)v.int_or("prompt_tokens", 0);
            if (Value* x = v.get("build")) s.build = std::move(*x);
            if (Value* x = v.get("params")) s.params = std::move(*x);
            if (Value* x = v.get("calls")) s.calls = std::move(*x);
            s.tools_json = tools_of[v.str_or("tools", "")];
            if (const Value* m = v.get("messages")) for (const Value& h : m->a) {
                auto it = msgs.find(h.s);
                if (it == msgs.end()) { s.exact = false; s.holes = true; s.why = "a message is missing in the file"; continue; }
                s.messages.push_back(it->second);
                s.hashes.push_back(h.s);
            }
            {   // which tool a result came from: by its place after the calls
                std::vector<std::string> names;
                size_t at = 0;
                for (Value& m : s.messages) {
                    if (m.str_or("role", "") == "tool") { if (at < names.size()) m.set("name", Value::string(names[at])); at++; continue; }
                    names.clear();
                    at = 0;
                    if (const Value* cs = m.get("tool_calls")) for (const Value& c : cs->a) if (const Value* f = c.get("function")) names.push_back(f->str_or("name", ""));
                }
            }
            if (const std::string out_ids = v.str_or("out", ""); !out_ids.empty()) s.output_tokens = 1 + (int)std::count(out_ids.begin(), out_ids.end(), ',');
            if (with_ids && v.get("ids")) {
                auto tr = std::make_shared<RunTrace>();
                const size_t keep = (size_t)std::max<int64_t>(0, v.int_or("keep", 0));
                bool good = (last_ok || !keep) && keep <= last.size();
                if (good) tr->prompt.assign(last.begin(), last.begin() + (long long)keep);
                good = good && ids_parse(v.str_or("ids", ""), tr->prompt) && ids_parse(v.str_or("out", ""), tr->output) && feed_parse(v.str_or("feed", ""), tr->feed) &&
                       (int)tr->prompt.size() == s.prompt_tokens;
                tr->cached = (int)v.int_or("cached", 0);
                tr->parser_state = (int)v.int_or("parser", 0);
                tr->reasoning_base = (int)v.int_or("reasoning_base", 0);
                if (const Value* q = v.get("rng"); q && q->a.size() == 4) for (int k = 0; k < 4; k++) tr->rng[k] = strtoull(q->a[(size_t)k].s.c_str(), nullptr, 16);
                last_ok = good;
                if (good) {
                    last = tr->prompt;
                    last.insert(last.end(), tr->output.begin(), tr->output.end());
                    s.trace = tr;
                } else { s.exact = false; if (!s.holes) s.why = "the token ids in the file are damaged"; }
            }
            out.steps.push_back(std::move(s));
        }
    }
    return !out.id.empty();
}

std::string Recorder::list_json(const std::set<std::string>& without) {
    std::lock_guard<std::mutex> g(mu_);
    std::vector<const Info*> v;
    unsigned long long used = 0;
    for (auto& [id, r] : runs_) if (!without.count(id)) { v.push_back(&r); used += r.bytes; }
    std::sort(v.begin(), v.end(), [](const Info* a, const Info* b) { return a->updated > b->updated; });
    std::string o = "{\"recording\":" + std::string(on_ ? "true" : "false") + ",\"quota_bytes\":" + std::to_string(quota_) + ",\"used_bytes\":" + std::to_string(used) + ",\"data\":[";
    for (size_t i = 0; i < v.size(); i++) {
        const Info& r = *v[i];
        o += std::string(i ? "," : "") + "{\"id\":\"" + r.id + "\",\"title\":" + tj::quoted(r.title) + ",\"source\":" + tj::quoted(r.source) + ",\"parent\":" +
             (r.parent.empty() ? "null" : tj::quoted(r.parent)) + ",\"parent_step\":" + std::to_string(r.parent_step) + ",\"job\":" + (r.job.empty() ? "null" : tj::quoted(r.job)) +
             ",\"conversation\":" + (r.conversation.empty() ? "null" : tj::quoted(r.conversation)) + ",\"system_fingerprint\":" + tj::quoted(r.fingerprint) + ",\"created\":" + num(r.created) +
             ",\"updated\":" + num(r.updated) + ",\"steps\":" + std::to_string(r.steps) + ",\"tool_events\":" + std::to_string(r.tools) + ",\"bytes\":" + std::to_string(r.bytes) + "}";
    }
    return o + "]}";
}

std::vector<RunBrief> Recorder::briefs() {
    std::lock_guard<std::mutex> g(mu_);
    std::vector<RunBrief> v;
    for (auto& [id, r] : runs_)
        v.push_back({id, r.title, r.source, r.parent, r.job, r.conversation, r.updated, r.bytes, std::find(pins_.begin(), pins_.end(), id) != pins_.end()});
    return v;
}
bool Recorder::remove(const std::string& id) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = runs_.find(id);
    if (it == runs_.end()) return false;
    if (!DeleteFileW(widen_path(path(id)).c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) return false;
    runs_.erase(it);
    tails_.erase(std::remove_if(tails_.begin(), tails_.end(), [&](const Tail& t) { return t.run == id; }), tails_.end());
    save_index();
    return true;
}
int Recorder::clear() {
    std::lock_guard<std::mutex> g(mu_);
    int n = 0;
    for (auto it = runs_.begin(); it != runs_.end();) {
        if (!DeleteFileW(widen_path(path(it->first)).c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) { ++it; continue; }
        it = runs_.erase(it);
        n++;
    }
    tails_.clear();
    save_index();
    return n;
}

} // namespace nc::runs
