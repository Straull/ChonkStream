// jobs.cpp - see jobs.h. The routes are in routes.inc, included at the end.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "jobs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include "../agent/workcopy.h"
#include "../load/json.h"
#include "../server/hooks.h"
#include "../server/privacy.h"
#include "../server/sessions.h"
#include "../tools/taint.h"
#include "../tools/toolbox.h"
#include "../tools/web.h"
#include "recorder.h"

namespace nc::runs {

using tj::Value;

// ------------------------------------------------------------------------------------------------ work windows
bool parse_hours(const std::string& s, Window& w) {
    w.from = w.to = -1;
    if (s.empty()) return true;
    int a, b, c, d, n = 0;
    if (sscanf(s.c_str(), "%2d:%2d-%2d:%2d%n", &a, &b, &c, &d, &n) != 4 || n != (int)s.size() || a < 0 || a > 23 || b < 0 || b > 59 || c < 0 || c > 24 || d < 0 || d > 59 ||
        c * 60 + d > 1440 || a * 60 + b == (c * 60 + d) % 1440) return false;
    w.from = a * 60 + b;
    w.to = (c * 60 + d) % 1440;
    return true;
}
std::string hours_text(const Window& w) { return w.from < 0 ? "" : strf("%02d:%02d-%02d:%02d", w.from / 60, w.from % 60, w.to / 60, w.to % 60); }
std::string window_closed(const Window& w, const Now& n) {
    if (w.from >= 0 && !(w.from < w.to ? n.minute >= w.from && n.minute < w.to : n.minute >= w.from || n.minute < w.to)) return "outside its hours (" + hours_text(w) + ")";
    if (w.not_in_game && n.game) return "a full-screen program or the game mode is on";
    if (w.idle_minutes > 0 && n.idle_ms < (long long)w.idle_minutes * 60000) return strf("the PC is in use (it waits for %d min without keyboard and mouse)", w.idle_minutes);
    return "";
}

namespace {

long long ticks() { return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double now_s() { return (double)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() / 1e3; }

bool game_mode_on() {
    for (const auto& h : hooks::health()) {
        const std::string m = h ? h() : std::string();
        const size_t p = m.find("\"vram\":{\"mode\":\"");
        if (p != std::string::npos) return m.compare(p + 16, 6, "normal") != 0;
    }
    return false;
}
Now ask_windows() {                                     // not with g_mu held: it asks the hooks of /health
    Now r;
    SYSTEMTIME st;
    GetLocalTime(&st);
    r.minute = st.wHour * 60 + st.wMinute;
    LASTINPUTINFO li{sizeof li, 0};
    r.idle_ms = GetLastInputInfo(&li) ? (long long)(DWORD)(GetTickCount() - li.dwTime) : 0;
    static std::atomic<long long> asked{0};
    static std::atomic<bool> full{false};
    if (ticks() - asked.load() >= 1000) {
        typedef HRESULT(WINAPI * Fn)(int*);
        static const Fn quns = [] {
            HMODULE sh = LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            return sh ? (Fn)(void*)GetProcAddress(sh, "SHQueryUserNotificationState") : (Fn) nullptr;
        }();
        int s = 0;
        full = quns && SUCCEEDED(quns(&s)) && (s == 3 || s == 2);      // QUNS_RUNNING_D3D_FULL_SCREEN, QUNS_BUSY
        asked = ticks();
    }
    r.game = full.load() || game_mode_on();
    return r;
}

// ------------------------------------------------------------------------------------------------ jobs
struct Call {                      // a tool call that has no result yet
    std::string id, name, arguments;
    bool started = false, interrupted = false, denied = false;
    std::vector<std::string> cards, hosts, urls;       // the questions answered with yes
    Value question;                                     // the needs_approval body the user has to answer
};
struct Served { std::string name, arguments, content; bool is_error = false, used = false, known = false; Value untrusted; };   // a recorded result (fork)

struct Job {
    std::string id, title, group, run, parent;
    int parent_step = 0;
    double created = 0, updated = 0;
    // queued | running (has begun) | waiting (a question) | paused | stopped (a limit) | done | failed | cancelled
    std::string state = "queued", reason;
    Value params = Value::object();                     // sampling fields of the chat requests, without the seed
    long long seed = 0;                                 // of the first step; the next ones count up
    std::vector<long long> seeds;                       // fork: the seeds of the recorded steps come first
    std::string tools_json;                             // offered to the model, fixed when the job was made
    std::vector<Value> messages;
    std::vector<tools::Grant> grants;
    Window window;
    int max_steps = 30, max_minutes = 0;
    int steps = 0, attempts = 0;
    long long active_ms = 0;
    std::string snapshot, finish;
    std::vector<Call> calls;
    std::vector<Served> serve;
    std::vector<std::string> notes;
    std::string want;                                   // "pause" | "cancel" | "stop" (agent mode), from a route, until the thread has done it
    Value agent;                                        // agent mode (../agent/flow.inc): its own state; null for other jobs
    // not stored
    std::shared_ptr<nc::agent::Work> work;              // agent mode: the copy
    std::string blocked;
    bool busy = false;                                  // the thread works on it
    long long not_before = 0, wait_ms = 0;              // other programs hold the VRAM: when the step is tried again (ticks), and the last pause
    int p_prompt = 0, p_fed = 0, p_generated = 0;
};

// agent mode, in ../agent/flow.inc
Value agent_brief(const Job& j);
void agent_before_step(Job& j), agent_tool(Job& j), agent_orphans(), agent_sweep();
bool agent_open(Job& j);                                // false: another program holds a file of the task, nothing was changed
void agent_answer(Job& j, const LocalAnswer& a);
bool agent_error(Job& j, const LocalAnswer& a);

std::mutex g_mu;                                        // jobs, replay state
std::condition_variable g_cv;
std::map<std::string, std::shared_ptr<Job>> g_jobs;
std::string g_dir;                                      // <data>\runs
std::vector<std::string> g_held;                        // job files that could not be opened yet, or whose task could not: read again
long long g_held_next = 0;                              // ... at this time (ticks)
Host g_host;                                            // set before the thread starts
std::thread g_thread;
std::atomic<bool> g_stop{false}, g_started{false}, g_open{false};

struct Replay {
    std::string run, title, state = "none", message;    // none | running | done | failed | stopped
    int from = 1, to = 0, step = 0, p_prompt = 0, p_fed = 0, p_generated = 0;
    bool wanted = false, cancel = false, same_build = true;
    std::vector<std::string> results;                   // JSON objects
    std::string divergence;                             // JSON object or ""
} g_replay;

std::string job_path(const std::string& id) { return g_dir + "\\jobs\\" + id + ".json"; }
std::string state_path(const std::string& name) { return g_dir + "\\state\\" + name; }
void drop_state_file(const std::string& name) {
    if (name.empty()) return;
    for (const char* e : {"", ".json"}) DeleteFileW(widen_path(state_path(name) + e).c_str());
}
const char* const kNoVram = "other programs use the graphics memory; the step is done again when there is room";
bool finished(const Job& j) { return j.state == "done" || j.state == "failed" || j.state == "cancelled"; }

Value str(const std::string& s) { return Value::string(s); }
Value strings(const std::vector<std::string>& v) { Value a = Value::array(); for (auto& s : v) a.push(str(s)); return a; }
std::vector<std::string> to_strings(const Value* v) { std::vector<std::string> o; if (v) for (auto& x : v->a) o.push_back(x.s); return o; }

Value grants_value(const Job& j) {
    Value a = Value::array();
    for (auto& g : j.grants) {
        Value o = Value::object();
        o.set("tool", str(g.tool));
        if (!g.path.empty()) { o.set("path", str(g.path)); o.set("overwrite", Value::boolean(g.overwrite)); }
        if (!g.host.empty()) o.set("host", str(g.host));
        a.push(std::move(o));
    }
    return a;
}
Value window_value(const Window& w) {
    Value o = Value::object();
    o.set("hours", str(hours_text(w)));
    o.set("idle_minutes", Value::integer(w.idle_minutes));
    o.set("not_in_game", Value::boolean(w.not_in_game));
    return o;
}
// full: everything (the job file, GET /api/jobs/{id}); file: also what only the job file holds
Value job_value(const Job& j, bool full, bool file) {
    Value o = Value::object();
    o.set("id", str(j.id));
    o.set("title", str(j.title));
    o.set("group", str(j.group));
    o.set("created", Value::number(j.created));
    o.set("updated", Value::number(j.updated));
    o.set("state", str(j.state));
    o.set("reason", str(j.reason));
    o.set("steps", Value::integer(j.steps));
    o.set("active_ms", Value::integer(j.active_ms));
    o.set("run", str(j.run));
    o.set("parent", str(j.parent));
    o.set("parent_step", Value::integer(j.parent_step));
    o.set("finish", str(j.finish));
    o.set("window", window_value(j.window));
    Value l = Value::object();
    l.set("steps", Value::integer(j.max_steps));
    l.set("minutes", Value::integer(j.max_minutes));
    o.set("limits", std::move(l));
    if (!file) {
        o.set("blocked", str(j.blocked));
        o.set("busy", Value::boolean(j.busy));
        Value p = Value::object();
        p.set("prompt", Value::integer(j.p_prompt));
        p.set("read", Value::integer(j.p_fed));
        p.set("generated", Value::integer(j.p_generated));
        o.set("progress", std::move(p));
        o.set("question", j.state == "waiting" && !j.calls.empty() ? j.calls[0].question : Value::null());
    }
    if (j.agent.is_obj()) o.set("agent", file ? j.agent : agent_brief(j));
    if (!full) return o;
    o.set("params", j.params);
    o.set("seed", Value::integer(j.seed));
    o.set("allow", grants_value(j));
    o.set("notes", strings(j.notes));
    Value m = Value::array();
    m.a = j.messages;
    o.set("messages", std::move(m));
    if (!file) {
        Value names = Value::array(), t;
        std::string err;
        if (tj::parse(j.tools_json.empty() ? "[]" : j.tools_json, t, err))
            for (auto& x : t.a) if (const Value* f = x.get("function")) names.push(str(f->str_or("name", "")));
        o.set("tools", std::move(names));
        return o;
    }
    Value sd = Value::array();
    for (long long s : j.seeds) sd.push(Value::integer(s));
    o.set("seeds", std::move(sd));
    o.set("tools_json", str(j.tools_json));
    o.set("attempts", Value::integer(j.attempts));
    if (!j.want.empty()) o.set("want", str(j.want));
    o.set("snapshot", str(j.snapshot));
    Value cs = Value::array();
    for (auto& c : j.calls) {
        Value x = Value::object();
        x.set("id", str(c.id));
        x.set("name", str(c.name));
        x.set("arguments", str(c.arguments));
        x.set("started", Value::boolean(c.started));
        x.set("interrupted", Value::boolean(c.interrupted));
        x.set("denied", Value::boolean(c.denied));
        x.set("cards", strings(c.cards));
        x.set("hosts", strings(c.hosts));
        x.set("urls", strings(c.urls));
        x.set("question", c.question);
        cs.push(std::move(x));
    }
    o.set("calls", std::move(cs));
    Value sv = Value::array();
    for (auto& s : j.serve) {
        Value x = Value::object();
        x.set("name", str(s.name));
        x.set("arguments", str(s.arguments));
        x.set("content", str(s.content));
        x.set("is_error", Value::boolean(s.is_error));
        x.set("used", Value::boolean(s.used));
        x.set("known", Value::boolean(s.known));
        x.set("untrusted", s.untrusted);
        sv.push(std::move(x));
    }
    o.set("serve", std::move(sv));
    return o;
}
bool job_read(const Value& v, Job& j) {
    j.id = v.str_or("id", "");
    j.title = v.str_or("title", "");
    j.group = v.str_or("group", "");
    j.created = v.num_or("created", 0);
    j.updated = v.num_or("updated", 0);
    j.state = v.str_or("state", "failed");
    j.reason = v.str_or("reason", "");
    j.steps = (int)v.int_or("steps", 0);
    j.active_ms = v.int_or("active_ms", 0);
    j.run = v.str_or("run", "");
    j.parent = v.str_or("parent", "");
    j.parent_step = (int)v.int_or("parent_step", 0);
    j.finish = v.str_or("finish", "");
    if (const Value* w = v.get("window")) {
        parse_hours(w->str_or("hours", ""), j.window);
        j.window.idle_minutes = (int)w->int_or("idle_minutes", 0);
        j.window.not_in_game = w->bool_or("not_in_game", true);
    }
    if (const Value* l = v.get("limits")) { j.max_steps = (int)l->int_or("steps", 30); j.max_minutes = (int)l->int_or("minutes", 0); }
    if (const Value* p = v.get("params"); p && p->is_obj()) j.params = *p;
    j.seed = v.int_or("seed", 0);
    if (const Value* a = v.get("allow"))
        for (auto& g : a->a) j.grants.push_back({g.str_or("tool", ""), g.str_or("path", ""), g.bool_or("overwrite", false), g.str_or("host", "")});
    j.notes = to_strings(v.get("notes"));
    if (const Value* a = v.get("agent"); a && a->is_obj()) j.agent = *a;
    if (const Value* m = v.get("messages")) j.messages = m->a;
    if (const Value* s = v.get("seeds")) for (auto& x : s->a) j.seeds.push_back(x.i);
    j.tools_json = v.str_or("tools_json", "");
    j.attempts = (int)v.int_or("attempts", 0);
    j.want = v.str_or("want", "");
    j.snapshot = v.str_or("snapshot", "");
    if (const Value* cs = v.get("calls")) for (auto& x : cs->a) {
        Call c;
        c.id = x.str_or("id", "");
        c.name = x.str_or("name", "");
        c.arguments = x.str_or("arguments", "");
        c.denied = x.bool_or("denied", false);
        c.interrupted = x.bool_or("interrupted", false) || x.bool_or("started", false);      // begun, and its end was never written
        c.cards = to_strings(x.get("cards"));
        c.hosts = to_strings(x.get("hosts"));
        c.urls = to_strings(x.get("urls"));
        if (const Value* q = x.get("question")) c.question = *q;
        j.calls.push_back(std::move(c));
    }
    if (const Value* sv = v.get("serve")) for (auto& x : sv->a) {
        Served s;
        s.name = x.str_or("name", "");
        s.arguments = x.str_or("arguments", "");
        s.content = x.str_or("content", "");
        s.is_error = x.bool_or("is_error", false);
        s.used = x.bool_or("used", false);
        s.known = x.bool_or("known", false);
        if (const Value* u = x.get("untrusted")) s.untrusted = *u;
        j.serve.push_back(std::move(s));
    }
    return !j.id.empty() && !j.messages.empty();
}
// g_mu held
void save(Job& j) {
    j.updated = now_s();
    if (!write_file_atomic(job_path(j.id), job_value(j, true, true).dump() + "\n")) fprintf(stderr, "warning: job %s could not be written\n", j.id.c_str());
}
void set_state(Job& j, const char* st, const std::string& reason = "") {
    if (j.state != st) fprintf(stderr, "%s %s%s%s\n", j.id.c_str(), st, reason.empty() ? "" : ": ", reason.c_str());
    j.state = st;
    j.reason = reason;
    j.blocked.clear();
    if (finished(j)) {
        drop_state_file(j.snapshot);
        j.snapshot.clear();
        if (j.state != "failed") j.calls.clear();
        recorder().pin(j.run, false);
    }
    save(j);
}
// g_mu held. The person asked for it while the thread works on the job; written at once, because the server may end before the step does.
void ask_for(Job& j, const std::string& want) { j.want = want; save(j); }
void do_as_asked(Job& j) {
    if (j.want.empty()) return;
    const std::string want = std::move(j.want);
    j.want.clear();
    if (want == "cancel" && !finished(j)) set_state(j, "cancelled");
    else if (want == "stop" && !finished(j)) set_state(j, "stopped", "by you");
    else if (want == "pause" && (j.state == "queued" || j.state == "running")) set_state(j, "paused", "by you");
    else save(j);
}
void note(Job& j, const std::string& s) { if (j.notes.size() < 50 && (j.notes.empty() || j.notes.back() != s)) j.notes.push_back(s); }

// What the tools know about the conversation of a job: its text may not leave by accident, and results are outside text.
void remember_texts(const Job& j) {
    for (const Value& m : j.messages) {
        const std::string role = m.str_or("role", ""), text = m.str_or("content", "");
        if (role == "user" || role == "system" || role == "tool") tools::private_context_add(j.id, text);
        if (role == "user") tools::user_urls_add(j.id, text);
    }
}
void taint_result(const std::string& job, const std::string& tool, const std::string& text, const Value& untrusted, bool known) {
    if (untrusted.is_arr()) for (auto& u : untrusted.a) taint::add(job, u.str_or("kind", "unknown"), u.str_or("source", ""), text);
    if (!known) taint::add(job, "tool", "recorded result of " + tool, text);
}

Now look() { return g_host.now ? g_host.now() : ask_windows(); }
void pause_ms(int ms) {
    std::unique_lock<std::mutex> lk(g_mu);
    if (!g_stop) g_cv.wait_for(lk, std::chrono::milliseconds(ms));
}

// ---- one tool call of a job. The lock is free while the tool runs.
void step_tool(Job& j) {
    if (j.agent.is_obj()) return agent_tool(j);
    tools::JobCall jc;
    std::string id, name, args, body;
    {
        std::lock_guard<std::mutex> g(g_mu);
        Call& c = j.calls[0];
        id = c.id;
        name = c.name;
        args = c.arguments;
        const std::string risk = tools::tool_risk(name);
        if (c.denied) {
            tools::audit_event(name, risk, "user_deny", args);
            body = "{\"status\":\"denied\",\"content\":\"The user denied this tool call.\",\"is_error\":true,\"untrusted\":[],\"by\":\"user_deny\"}";
        } else for (Served& s : j.serve) {
            if (s.used || s.name != name || strip_space(s.arguments) != strip_space(args)) continue;
            s.used = true;
            taint_result(j.id, name, s.content, s.untrusted, s.known);
            body = "{\"status\":\"done\",\"content\":" + tj::quoted(s.content) + ",\"is_error\":" + (s.is_error ? "true" : "false") + ",\"untrusted\":" +
                   (s.untrusted.is_arr() ? s.untrusted.dump() : std::string("[]")) + ",\"by\":\"recorded\"}";
            break;
        }
        if (body.empty()) {
            if (c.interrupted && risk != "none" && risk != "read")
                jc.warning = "The server stopped while this call was running. It may already have been done, in whole or in part. Yes runs it again.";
            jc.grants = j.grants;
            jc.cards = c.cards;
            jc.hosts = c.hosts;
            jc.urls = c.urls;
            c.started = true;                       // written before the call: a crash during it is noticed
            save(j);
        }
    }
    const long long t0 = ticks();
    // a cancel and the end of the server end a program that runs; a pause lets it come to its result
    jc.stop = [&] { std::lock_guard<std::mutex> g(g_mu); return g_stop || j.want == "cancel"; };
    if (!body.empty()) recorder().tool({id, j.id, name, args, "", body});
    else body = tools::tool_call(id, name, args, j.id, "", nullptr, &jc);
    Value v;
    std::string err;
    if (!tj::parse(body, v, err)) v = Value::object();
    std::lock_guard<std::mutex> g(g_mu);
    j.active_ms += ticks() - t0;
    Call& c = j.calls[0];
    c.started = false;
    if (v.str_or("status", "") == "stopped") {      // asked again, with the warning, if the job goes on
        c.interrupted = true;
        return save(j);
    }
    if (v.str_or("status", "") == "needs_approval") {
        c.question = v;
        return set_state(j, "waiting", "your answer is needed for the tool " + name);
    }
    Value m = Value::object();
    m.set("role", str("tool"));
    m.set("tool_call_id", str(id));
    m.set("name", str(name));
    m.set("content", str(v.str_or("content", "The tool call failed.")));
    j.messages.push_back(std::move(m));
    j.calls.erase(j.calls.begin());
    save(j);
}

std::string body_of(const std::vector<Value>& messages, const Value& params, const std::string& tools_json, const std::string& more = "") {
    std::string b = "{\"messages\":[";
    for (size_t i = 0; i < messages.size(); i++) b += (i ? "," : "") + messages[i].dump();
    b += "]" + more;
    for (auto& [k, v] : params.o) b += "," + tj::quoted(k) + ":" + v.dump();
    if (!tools_json.empty()) b += ",\"tools\":" + tools_json;
    return b + "}";
}

// ---- one answer of the model. Returns false when nothing could be done now (another request has the engine).
bool step_model(Job& j) {
    LocalChat q;
    std::string next, used;
    Window w;
    long long left;
    {
        std::lock_guard<std::mutex> g(g_mu);
        if (j.run.empty()) {
            j.run = recorder().new_run(j.agent.is_obj() ? "agent" : j.parent.empty() ? "job" : "fork", j.title, j.id, j.parent, j.parent_step);
            recorder().pin(j.run, true);
            save(j);
        }
        if (j.agent.is_obj()) agent_before_step(j);
        const long long seed = j.steps < (int)j.seeds.size() ? j.seeds[(size_t)j.steps] : j.seed + j.steps;
        // (clean: a tool result of 1.5.0 and before may hold a broken character, which the server refuses again and again)
        q.body = tj::utf8_sanitize(body_of(j.messages, j.params, j.tools_json, ",\"seed\":" + std::to_string(seed)));
        q.run = j.run;
        q.conversation = j.id;
        q.record = !j.run.empty();
        used = j.snapshot;
        if (!used.empty() && file_exists(state_path(used))) q.state_file = state_path(used);
        next = j.id + "-" + std::to_string(j.steps + 1) + ".ncsess";
        q.save_to = state_path(next);
        j.p_prompt = j.p_fed = j.p_generated = 0;
        w = j.window;
        w.from = w.to = -1;                 // a step that has begun is finished after the hours
        left = j.max_minutes > 0 ? (long long)j.max_minutes * 60000 - j.active_ms : -1;
    }
    q.quiet_ms = 15000;                     // the user is probably writing the next message
    const long long t0 = ticks();
    std::string why;
    q.stop = [&] {
        if (g_stop || (left >= 0 && ticks() - t0 > left)) return true;
        if (!(why = window_closed(w, look())).empty()) return true;
        std::lock_guard<std::mutex> g(g_mu);
        return !j.want.empty();
    };
    bool begun = false;
    q.progress = [&](int prompt, int fed, int generated) {
        std::lock_guard<std::mutex> g(g_mu);
        j.p_prompt = prompt;
        j.p_fed = fed;
        j.p_generated = generated;
        if (begun || prompt <= 0) return;
        begun = true;
        j.blocked.clear();
        j.attempts++;                       // written once it works: a step that ends the process every time is found
        save(j);
    };
    const LocalAnswer a = g_host.chat(q);
    std::lock_guard<std::mutex> g(g_mu);
    if (a.outcome == "busy") { j.blocked = "another request has the engine"; return false; }
    j.active_ms += ticks() - t0;
    // Cut, or refused, because other programs hold the VRAM: half an answer is no result. The step is done again later, after 1 minute,
    // then 2, 4, ... at most 15; a job with a limit of minutes counts what it worked.
    if ((a.outcome == "completed" && a.usage.stopped_by == "vram") || (a.outcome == "error" && a.code == "context_vram_unavailable")) {
        if (j.blocked != kNoVram) fprintf(stderr, "%s waits: %s\n", j.id.c_str(), kNoVram);
        j.wait_ms = std::min(900000ll, std::max(60000ll, j.wait_ms * 2));
        j.not_before = ticks() + (g_host.now ? 100 : j.wait_ms);        // (the tests give the time themselves)
        j.blocked = kNoVram;
        j.attempts = 0;
        if (a.outcome == "completed" && a.usage.trace && a.usage.trace->saved) drop_state_file(next);
        save(j);
        return false;
    }
    j.wait_ms = 0;
    if (a.outcome == "completed") {
        Value m = Value::object();
        m.set("role", str("assistant"));
        m.set("content", str(a.content));
        if (!a.reasoning.empty()) m.set("reasoning_content", str(a.reasoning));
        if (!a.calls.empty()) {
            Value cs = Value::array();
            for (const StepCall& c : a.calls) {
                Value f = Value::object(), x = Value::object();
                f.set("name", str(c.name));
                f.set("arguments", str(c.arguments));
                x.set("id", str(c.id));
                x.set("type", str("function"));
                x.set("function", std::move(f));
                cs.push(std::move(x));
            }
            m.set("tool_calls", std::move(cs));
        }
        j.messages.push_back(std::move(m));
        j.steps++;
        j.attempts = 0;
        j.finish = a.finish;
        const bool saved = a.usage.trace && a.usage.trace->saved;
        if (!saved && a.finish == "tool_calls" && a.usage.trace) note(j, "the state after step " + std::to_string(j.steps) + " was not saved: " + a.usage.trace->note);
        j.snapshot = saved ? next : "";
        const bool calls = a.finish == "tool_calls" && !a.calls.empty();
        if (j.agent.is_obj() && !calls) agent_answer(j, a);
        else if (calls) {
            for (const StepCall& c : a.calls) { Call x; x.id = c.id; x.name = c.name; x.arguments = c.arguments; j.calls.push_back(std::move(x)); }
            save(j);
        } else set_state(j, "done", a.finish != "length" ? "" : a.usage.stopped_by == "context" ? "the conversation fills the context" : "the answer reached max_tokens");
        if (used != j.snapshot) drop_state_file(used);
        return true;
    }
    if (a.outcome == "error") {
        if (!q.state_file.empty() && (a.code == "session_incompatible" || a.code == "session_mismatch" || a.code == "not_found" || a.status == 500)) {
            note(j, "the saved state after step " + std::to_string(j.steps) + " could not be used (" + a.message + "): the conversation is read again");
            drop_state_file(j.snapshot);
            j.snapshot.clear();
            save(j);
        } else if (j.agent.is_obj() && agent_error(j, a)) return true;
        else if (a.code != "device_lost") set_state(j, "failed", a.message);
        return true;
    }
    if (hooks::device_lost().load()) return false;      // counted as an attempt: three in a row pause the job
    if (j.attempts > 0) j.attempts--;
    if (a.outcome == "cancelled") { set_state(j, "paused", "its request was cancelled"); return true; }
    if (a.outcome == "yielded") j.blocked = "it gave way to a request of a client; the step is done again";
    else if (!why.empty()) j.blocked = why;
    save(j);                                            // a clean stop of the server too: the step is done again at the next start
    return a.outcome == "stopped" && !g_stop;
}

// ------------------------------------------------------------------------------------------------ replay
std::string token_text(const std::vector<int>& v, size_t a, size_t b) {
    a = std::min(a, v.size());
    b = std::min(b, v.size());
    return g_host.detokenize ? tj::utf8_sanitize(g_host.detokenize(std::vector<int>(v.begin() + (long long)a, v.begin() + (long long)b))) : "";
}
void do_replay() {
    std::string id;
    int from, to;
    {
        std::lock_guard<std::mutex> g(g_mu);
        id = g_replay.run;
        from = g_replay.from;
        to = g_replay.to;
    }
    auto end = [&](const char* st, const std::string& msg) {
        std::lock_guard<std::mutex> g(g_mu);
        g_replay.state = st;
        g_replay.message = msg;
        g_replay.wanted = false;
    };
    Run run;
    if (!recorder().load(id, run, true)) return end("failed", "the run could not be read");
    to = std::min(to, (int)run.steps.size());
    for (int n = from; n <= to; n++) {
        const Step& s = run.steps[(size_t)n - 1];
        {
            std::lock_guard<std::mutex> g(g_mu);
            g_replay.step = n;
            if (!same_build(s.build.dump(), g_host.build())) g_replay.same_build = false;
            if (!s.exact || !s.trace) {
                g_replay.results.push_back("{\"step\":" + std::to_string(n) + ",\"result\":\"skipped\",\"why\":" + tj::quoted(s.why) + "}");
                continue;
            }
        }
        LocalChat q;
        q.body = body_of(s.messages, s.params, s.tools_json);
        q.kind = "replay";
        q.record = false;
        q.forced = s.trace;
        q.stop = [] { std::lock_guard<std::mutex> g(g_mu); return g_stop || g_replay.cancel; };
        q.progress = [](int p, int f, int gen) { std::lock_guard<std::mutex> g(g_mu); g_replay.p_prompt = p; g_replay.p_fed = f; g_replay.p_generated = gen; };
        LocalAnswer a;
        while (!q.stop()) {
            a = g_host.chat(q);
            if (a.outcome != "busy" && a.outcome != "yielded") break;
            pause_ms(500);
        }
        if (a.outcome == "error") return end("failed", "step " + std::to_string(n) + ": " + a.message);
        if (a.outcome != "completed" || !a.usage.trace) return end("stopped", "");
        const std::vector<int>&want = s.trace->output, &got = a.usage.trace->output;
        size_t k = 0;
        while (k < want.size() && k < got.size() && want[k] == got[k]) k++;
        const bool same = k == want.size() && k == got.size();
        std::string r = "{\"step\":" + std::to_string(n) + ",\"result\":\"" + (same ? "identical" : "different") + "\",\"tokens\":" + std::to_string(want.size()) + ",\"prompt_tokens\":" +
                        std::to_string(s.trace->prompt.size()) + ",\"read\":" + std::to_string(a.usage.prompt_tokens - a.usage.cached_tokens);
        if (!a.usage.trace->note.empty()) r += ",\"note\":" + tj::quoted(a.usage.trace->note);
        std::lock_guard<std::mutex> g(g_mu);
        g_replay.results.push_back(r + "}");
        if (same) continue;
        auto one = [&](const std::vector<int>& v) {
            return k < v.size() ? "{\"id\":" + std::to_string(v[k]) + ",\"text\":" + tj::quoted(token_text(v, k, k + 1)) + "}" : std::string("null");
        };
        g_replay.divergence = "{\"step\":" + std::to_string(n) + ",\"token\":" + std::to_string(k + 1) + ",\"recorded\":" + one(want) + ",\"now\":" + one(got) + ",\"before\":" +
                              tj::quoted(token_text(want, k > 24 ? k - 24 : 0, k)) + "}";
        break;                                  // what follows was built on other tokens
    }
    end("done", "");
}

// ------------------------------------------------------------------------------------------------ the files of the jobs
// g_mu held. Reads <data>\runs\jobs\<name>. false: another program holds it, or a file of its task.
bool load_job(const std::string& name) {
    std::string text, err;
    bool missing = false;
    if (!tools::read_whole_file(g_dir + "\\jobs\\" + name, text, missing)) return missing;
    Value v;
    auto j = std::make_shared<Job>();
    if (!tj::parse(text, v, err) || !job_read(v, *j) || name != j->id + ".json") {
        fprintf(stderr, "warning: the job file %s cannot be read and is left alone\n", name.c_str());
        return true;
    }
    if (j->agent.is_obj() && !agent_open(*j)) return false;
    if (!finished(*j)) { remember_texts(*j); recorder().pin(j->run, true); }
    do_as_asked(*j);
    g_jobs[j->id] = std::move(j);
    return true;
}
// g_mu held. A job is not in the list until its files could be read: nobody can decide anything about what is not known.
void load_held() {
    if (g_held.empty() || ticks() < g_held_next) return;
    g_held_next = ticks() + 2000;
    std::vector<std::string> still;
    for (const std::string& n : g_held) if (!load_job(n)) still.push_back(n);
    g_held.swap(still);
}

// ------------------------------------------------------------------------------------------------ the thread
void work() {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    while (!g_stop) {
        agent_sweep();
        bool replay, any = false;
        {
            std::lock_guard<std::mutex> g(g_mu);
            load_held();
            replay = g_replay.wanted;
            for (auto& [id, x] : g_jobs) any = any || x->state == "queued" || x->state == "running" || !x->want.empty();
        }
        if (replay) { do_replay(); continue; }
        if (!any) { pause_ms(1000); continue; }
        const Now now = look();
        std::shared_ptr<Job> j;
        {
            std::lock_guard<std::mutex> g(g_mu);
            std::vector<std::shared_ptr<Job>> v;
            for (auto& [id, x] : g_jobs) {
                do_as_asked(*x);
                if (x->state == "queued" || x->state == "running") v.push_back(x);
            }
            // one that has begun first, then in the order they were made
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                const bool ra = a->state == "running", rb = b->state == "running";
                return ra != rb ? ra : a->created != b->created ? a->created < b->created : a->id < b->id;
            });
            for (auto& x : v) {
                x->blocked = window_closed(x->window, now);
                if (x->blocked.empty() && ticks() < x->not_before) x->blocked = kNoVram;
                if (x->blocked.empty()) { j = x; break; }
            }
            if (j) {
                if (j->calls.empty() && j->steps >= j->max_steps) { set_state(*j, "stopped", "the limit of " + std::to_string(j->max_steps) + " steps is reached"); continue; }
                if (j->max_minutes > 0 && j->active_ms >= (long long)j->max_minutes * 60000) {
                    set_state(*j, "stopped", "the limit of " + std::to_string(j->max_minutes) + " minutes of work is reached");
                    continue;
                }
                if (j->attempts >= 3) { j->attempts = 0; set_state(*j, "paused", "the server ended three times during this step"); continue; }
                if (j->state != "running") set_state(*j, "running");
                j->busy = true;
            }
        }
        if (!j) { pause_ms(1000); continue; }
        bool did = true;
        try {
            bool tool;
            { std::lock_guard<std::mutex> g(g_mu); tool = !j->calls.empty(); }
            if (tool) step_tool(*j);
            else did = step_model(*j);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> g(g_mu);
            set_state(*j, "failed", e.what());
        }
        { std::lock_guard<std::mutex> g(g_mu); j->busy = false; }
        if (!did) pause_ms(500);
    }
}

} // namespace
} // namespace nc::runs

#include "routes.inc"
#include "../agent/flow.inc"

namespace nc::runs {

static std::vector<std::string> list_files(const std::string& dir, const wchar_t* pattern) {
    std::vector<std::string> v;
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW((widen_path(dir) + pattern).c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return v;
    do {
        std::string n;
        for (const wchar_t* c = fd.cFileName; *c; c++) n += *c < 128 ? (char)*c : '?';
        v.push_back(n);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    return v;
}

void open(const std::string& data_dir, bool record, double record_gb) {
    (void)registered;
    std::string d = data_dir;
    for (char& c : d) if (c == '/') c = '\\';
    recorder().open(d, record, record_gb);
    tools::set_tool_observer([](const tools::ToolEvent& e) { recorder().tool(e); });
    std::lock_guard<std::mutex> g(g_mu);
    g_dir = d + "\\runs";
    make_dirs(g_dir + "\\jobs");
    make_dirs(g_dir + "\\state");
    g_jobs.clear();
    g_held.clear();
    g_held_next = 0;
    for (const std::string& n : list_files(g_dir + "\\jobs", L"\\job_*.json")) {
        if (load_job(n)) continue;
        fprintf(stderr, "warning: the job %s is held by another program: it is listed as soon as it can be read\n", n.c_str());
        g_held.push_back(n);
    }
    std::set<std::string> keep;
    for (auto& [id, j] : g_jobs) keep.insert(j->snapshot);
    for (const std::string& n : list_files(g_dir + "\\state", L"\\job_*")) {        // states that no job needs (a crash between two writes)
        const size_t e = n.find(".ncsess");
        const bool held = std::find(g_held.begin(), g_held.end(), n.substr(0, n.find('-')) + ".json") != g_held.end();
        if (e != std::string::npos && !held && !keep.count(n.substr(0, e + 7))) DeleteFileW(widen_path(g_dir + "\\state\\" + n).c_str());
    }
    agent_orphans();
    add_keepers();
    g_open = true;
}
void start(Host h) {
    if (g_started.exchange(true)) return;
    g_host = std::move(h);
    g_stop = false;
    g_thread = std::thread(work);
}
void stop() {
    { std::lock_guard<std::mutex> g(g_mu); g_stop = true; }
    g_cv.notify_all();
    if (g_thread.joinable()) g_thread.join();
    g_started = false;
}

} // namespace nc::runs
