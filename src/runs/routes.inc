// routes.inc - the routes of jobs.cpp (included there, once).
//
//   GET    /api/runs                       the recorded runs, newest first; DELETE removes all of them
//   GET    /api/runs/{id}                  one run: its steps with what was new in each; DELETE removes it
//   GET    /api/runs/{id}/steps/{n}        one step with all its messages
//   POST   /api/runs/{id}/fork             {"step":n,"edits":[{"index":i,"content":".."}],"seed"?,"title"?,"serve"?} -> 201, a job
//   GET    /api/replay                     the replay in progress or the last one; DELETE stops it
//   POST   /api/replay                     {"run":"run_..","from"?:1,"to"?:N} -> 202
//   GET    /api/jobs                       the jobs
//   POST   /api/jobs                       one job, or {"prompts":[..], ...}: one job per prompt -> 201
//   GET    /api/jobs/{id}                  one job with its messages and its open question; DELETE removes it
//   POST   /api/jobs/{id}/{action}         pause | resume {"steps"?,"minutes"?} | cancel | decide {"call_id","card","decision"}

namespace nc::runs {
namespace {

using hooks::HttpCall;
using hooks::HttpReply;

// ------------------------------------------------------------------------------------------------ new jobs
// Each returns "" or the reason; a field that is absent keeps its default.
std::string read_settings(const Value& b, Job& j) {
    if (const Value* w = b.get("window"); w && !w->is_null()) {
        if (!w->is_obj() || !parse_hours(w->str_or("hours", ""), j.window)) return "\"window.hours\" must look like \"22:00-07:00\"";
        const int64_t im = w->int_or("idle_minutes", 0);
        if (im < 0 || im > 1440) return "\"window.idle_minutes\" must be 0 to 1440";
        j.window.idle_minutes = (int)im;
        j.window.not_in_game = w->bool_or("not_in_game", true);
    }
    if (const Value* l = b.get("limits"); l && !l->is_null()) {
        const int64_t s = l->int_or("steps", j.max_steps), m = l->int_or("minutes", j.max_minutes);
        if (s < 1 || s > 1000 || m < 0 || m > 100000) return "\"limits\": steps 1 to 1000, minutes 0 (none) to 100000";
        j.max_steps = (int)s;
        j.max_minutes = (int)m;
    }
    if (const Value* a = b.get("allow"); a && !a->is_null()) {
        if (!a->is_arr() || a->a.size() > 64) return "\"allow\" must be a list of at most 64 permissions";
        for (auto& g : a->a) {
            tools::Grant x{g.str_or("tool", ""), g.str_or("path", ""), g.bool_or("overwrite", false), g.str_or("host", "")};
            if (const std::string e = tools::grant_error(x); !e.empty()) return e;
            j.grants.push_back(x);
        }
    }
    return "";
}
std::string read_params(const Value& b, Job& j) {
    // the ranges are checked by the server when the first step runs; only known fields are passed on
    for (const char* k : {"reasoning_effort", "temperature", "top_p", "min_p", "top_k", "max_tokens", "max_reasoning_tokens"})
        if (const Value* v = b.get(k); v && !v->is_null()) {
            if (std::string(k) == "reasoning_effort" ? !v->is_str() : !v->is_num()) return std::string("\"") + k + "\" has the wrong type";
            j.params.set(k, *v);
        }
    if (!j.params.get("max_tokens")) j.params.set("max_tokens", Value::integer(4096));
    if (const Value* s = b.get("seed"); s && !s->is_null()) {
        if (!s->is_int) return "\"seed\" must be an integer";
        j.seed = s->i;
    } else j.seed = (long long)(strtoull(tools::random_id("").substr(0, 16).c_str(), nullptr, 16) & ((1ull << 50) - 1));
    return "";
}
// the tools offered to the model: the named ones and those that are allowed, as the server describes them now
std::string read_tools(const Value& b, Job& j, unsigned closed) {
    std::set<std::string> want;
    if (const Value* t = b.get("tools"); t && !t->is_null()) {
        if (!t->is_arr()) return "\"tools\" must be a list of tool names";
        for (auto& x : t->a) want.insert(x.s);
    }
    for (auto& g : j.grants) want.insert(g.tool);
    if (want.empty()) return "";
    unsigned need = guard::F_Tools;                       // of a visitor from another computer (remote.h)
    for (auto& n : want) need |= tools::tool_reach(n);
    if (need & closed) return "closed to other computers: " + remote::names(need & closed);
    Value all;
    std::string err, o;
    if (!tj::parse(tools::tools_list_json(), all, err) || !all.get("tools")) return "the tool list could not be read";
    for (auto& t : all.get("tools")->a) {
        const Value* f = t.get("function");
        if (f && want.erase(f->str_or("name", ""))) o += (o.empty() ? "" : ",") + t.dump();
    }
    if (!want.empty()) return "the tool " + *want.begin() + " is not enabled";
    j.tools_json = "[" + o + "]";
    return "";
}
Value message(const char* role, const std::string& text) {
    Value m = Value::object();
    m.set("role", str(role));
    m.set("content", str(text));
    return m;
}
std::string short_title(const std::string& s) {
    std::string t;
    for (char c : s.substr(0, tj::utf8_prefix(s, 200))) t += (unsigned char)c < 0x20 ? ' ' : c;
    const size_t cut = tj::utf8_prefix(t, 80);
    return cut < t.size() ? t.substr(0, cut) + "..." : t;
}
void add_job(const std::shared_ptr<Job>& j, double created) {      // g_mu held
    if (j->id.empty()) j->id = tools::random_id("job_");
    j->created = created;
    remember_texts(*j);
    save(*j);
    g_jobs[j->id] = j;
}

// g_mu held; not for a job the thread works on. false: its file is in use.
bool remove_job(Job& j) {
    if (!DeleteFileW(widen_path(job_path(j.id)).c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND) return false;
    drop_state_file(j.snapshot);
    if (j.work) j.work->remove();                      // agent mode: the copy and the backups
    recorder().pin(j.run, false);
    taint::forget(j.id);
    tools::private_context_forget(j.id);
    g_jobs.erase(std::string(j.id));
    return true;
}

// ------------------------------------------------------------------------------------------------ "forget this", retention
// The recorded runs of a conversation; and, for the user to choose like other copies, the forks made from them: a job, or
// what is left of one (its run), with the recorded run and the log lines of that job.
std::vector<RunBrief> forks_of(const std::string& conversation, const std::vector<RunBrief>& runs) {
    std::set<std::string> from;
    for (auto& r : runs) if (r.conversation == conversation) from.insert(r.id);
    std::vector<RunBrief> v;
    if (from.empty()) return v;
    std::lock_guard<std::mutex> g(g_mu);
    for (bool more = true; more;) {                       // forks of forks
        more = false;
        for (auto& r : runs) if (!r.job.empty() && from.count(r.parent) && from.insert(r.id).second) { more = true; v.push_back(r); }
        for (auto& [id, j] : g_jobs)                      // a fork that has not begun has no run
            if (from.count(j->parent) && from.insert("job " + id).second && std::none_of(v.begin(), v.end(), [&](const RunBrief& r) { return r.job == id; }))
                v.push_back({"", j->title, "fork", j->parent, id, "", j->updated, 0, false});
    }
    return v;
}
void add_keepers() {
    privacy::Keeper f;
    f.kind = "job";
    f.find = [](const privacy::Trace& t, std::vector<privacy::Item>& v) {
        for (const RunBrief& r : forks_of(t.id, recorder().briefs())) v.push_back({"job", r.job, r.title, 1, r.bytes, true, false});
    };
    f.erase = [](const privacy::Trace&, const privacy::Item& i) -> std::string {
        std::vector<std::string> runs;
        for (const RunBrief& r : recorder().briefs()) if (r.job == i.id) runs.push_back(r.id);
        {
            std::lock_guard<std::mutex> g(g_mu);
            if (auto it = g_jobs.find(i.id); it != g_jobs.end()) {
                const std::shared_ptr<Job> hold = it->second;
                if (hold->busy) { ask_for(*hold, "cancel"); return "the job is working: it is being cancelled"; }
                if (!remove_job(*hold)) return "the file of the job is in use";
            }
        }
        for (const std::string& r : runs) if (!recorder().remove(r)) return "its recorded run is in use";
        return privacy::erase_log_lines(i.id);
    };
    // Jobs that ended; their recorded runs have a rule of their own. A task of the agent mode ends with its review, not with its work:
    // until then the 14 days of agent_sweep() count alone, and changes that can be undone keep it, with its backups, for the 30 days
    // that the page promises.
    f.expire = [](long long before, bool dry) {
        const double undo_until = (now_s() - nc::agent::kBackupDays * 86400.0) * 1e3;
        auto due = [&](Job& j) {
            if (!finished(j) || j.busy || j.updated * 1e3 >= (double)before) return false;
            if (!j.agent.is_obj()) return true;
            if (j.agent.str_or("phase", "") != "closed") return false;
            return j.updated * 1e3 < undo_until || (j.work && !j.work->can_undo());
        };
        privacy::Expired e;
        std::lock_guard<std::mutex> g(g_mu);
        std::vector<std::shared_ptr<Job>> old;
        for (auto& [id, j] : g_jobs) if (due(*j)) old.push_back(j);
        for (auto& j : old) {
            if (e.names.size() < 20) e.names.push_back(j->title);
            if (!dry && !remove_job(*j)) { e.failed++; continue; }
            e.count++;
        }
        return e;
    };
    privacy::add_keeper(std::move(f));
    privacy::Keeper k;
    k.kind = "recorder";
    k.find = [](const privacy::Trace& t, std::vector<privacy::Item>& v) {
        for (const RunBrief& r : recorder().briefs()) if (r.conversation == t.id) v.push_back({"recorder", r.id, r.title, 1, r.bytes});
    };
    k.erase = [](const privacy::Trace&, const privacy::Item& i) -> std::string {
        if (recorder().remove(i.id)) return "";
        for (const RunBrief& r : recorder().briefs()) if (r.id == i.id) return "the file is in use";
        return "";
    };
    k.expire = [](long long before, bool dry) {
        privacy::Expired e;
        for (const RunBrief& r : recorder().briefs()) {
            if (r.pinned || r.updated * 1e3 >= (double)before) continue;
            if (!dry && !recorder().remove(r.id)) { e.failed++; continue; }
            e.count++;
            e.bytes += r.bytes;
            if (e.names.size() < 20) e.names.push_back(r.title.empty() ? r.id : r.title);
        }
        return e;
    };
    privacy::add_keeper(std::move(k));
}

// ------------------------------------------------------------------------------------------------ helpers
void reply(HttpReply& r, int status, const std::string& body) { r.status = status; r.body = body; r.headers.push_back({"Cache-Control", "no-store"}); }
bool refuse(HttpReply& r, int status, const std::string& msg, const char* code = "") { r = hooks::error_reply(status, msg, code); return true; }
bool wrong_method(HttpReply& r, const char* allow) {
    r = hooks::error_reply(405, std::string("method not allowed (allowed: ") + allow + ")");
    r.headers.push_back({"Allow", allow});
    return true;
}
bool is_get(const HttpCall& c) { return c.method == "GET" || c.method == "HEAD"; }
// The agent mode is for this computer only (guard.cpp: F_Never), and so are its tasks and recorded runs when jobs or runs are opened
// to visitors from other computers: they hold the texts of a folder. A fork of such a run counts as one.
bool visitor(const HttpCall& c) { return (c.closed & guard::F_Never) != 0; }
std::set<std::string> agent_runs() {
    const std::vector<RunBrief> v = recorder().briefs();
    std::set<std::string> s;
    for (bool more = true; more;) {
        more = false;
        for (const RunBrief& r : v) if ((r.source == "agent" || s.count(r.parent)) && s.insert(r.id).second) more = true;
    }
    return s;
}
bool hidden_run(const HttpCall& c, const std::string& run) { return visitor(c) && agent_runs().count(run) > 0; }
bool hidden_job(const HttpCall& c, const Job& j) { return visitor(c) && (j.agent.is_obj() || (!j.parent.empty() && agent_runs().count(j.parent))); }
std::vector<std::string> parts(const std::string& path, size_t prefix) {      // the segments after the prefix
    std::vector<std::string> v;
    for (size_t a = prefix; a < path.size();) {
        const size_t e = std::min(path.find('/', a + 1), path.size());
        v.push_back(path.substr(a + 1, e - a - 1));
        a = e;
    }
    return v;
}
bool read_body(const HttpCall& c, HttpReply& r, Value& v) {
    std::string err;
    if (tj::parse(c.body, v, err) && v.is_obj()) return true;
    refuse(r, 400, "the body must be a JSON object", "invalid_json");
    return false;
}

// ------------------------------------------------------------------------------------------------ /api/runs
Value step_value(const Run& run, size_t i, bool all) {
    const Step& s = run.steps[i];
    Value o = Value::object();
    o.set("n", Value::integer(s.n));
    o.set("ts", Value::number(s.ts));
    o.set("id", str(s.id));
    o.set("outcome", str(s.outcome));
    o.set("finish", str(s.finish));
    o.set("replayable", Value::boolean(s.exact));
    o.set("why_not", str(s.why));
    o.set("system_fingerprint", str(s.build.str_or("system_fingerprint", "")));
    o.set("params", s.params);
    o.set("prompt_tokens", Value::integer(s.prompt_tokens));
    o.set("output_tokens", Value::integer(s.output_tokens));
    o.set("content", str(s.content));
    o.set("reasoning", str(s.reasoning));
    o.set("tool_calls", s.calls);
    // what is new since the step before (its messages, then its answer)
    size_t from = 0;
    if (!all && i > 0) {
        const Step& p = run.steps[i - 1];
        if (p.hashes.size() < s.hashes.size() && std::equal(p.hashes.begin(), p.hashes.end(), s.hashes.begin())) from = p.hashes.size() + (p.outcome == "completed" ? 1 : 0);
    }
    Value ms = Value::array();
    for (size_t k = from; k < s.messages.size(); k++) {
        Value m = s.messages[k];
        m.set("index", Value::integer((int64_t)k));
        const std::string t = m.str_or("content", "");
        if (!all && t.size() > 20000) { m.set("content", str(t.substr(0, tj::utf8_prefix(t, 20000)))); m.set("truncated", Value::boolean(true)); }
        ms.push(std::move(m));
    }
    o.set("messages", std::move(ms));
    Value ev = Value::array();
    for (const Value& e : s.events) {
        Value x = Value::object();
        for (const char* k : {"ts", "call_id", "name", "arguments", "decision"}) if (const Value* v = e.get(k)) x.set(k, *v);
        if (const Value* b = e.get("body"))
            for (const char* k : {"status", "by", "risk", "tier", "summary", "warnings", "is_error", "duration_ms", "untrusted"}) if (const Value* v = b->get(k)) x.set(k, *v);
        ev.push(std::move(x));
    }
    o.set("tools", std::move(ev));
    return o;
}

bool fork_run(const std::string& id, const HttpCall& c, HttpReply& r) {
    Value b;
    if (!read_body(c, r, b)) return true;
    Run run;
    if (!recorder().load(id, run, false)) return refuse(r, 404, "no such run", "not_found");
    if (agent_runs().count(id)) return refuse(r, 409, "a run of the agent mode cannot be forked: its tools work only in the private copy of its task. It can be replayed; for other work start a new task");
    const int64_t n = b.int_or("step", 0);
    if (n < 1 || n > (int64_t)run.steps.size()) return refuse(r, 400, "\"step\" must be a step of the run (1 to " + std::to_string(run.steps.size()) + ")");
    const Step& s = run.steps[(size_t)n - 1];
    if (!s.tools_json.empty() && (c.closed & (guard::F_Tools | guard::F_Mcp | guard::F_Folders)))
        return refuse(r, 403, "closed to other computers: this step offers tools, and a fork of it needs tools, mcp and folders to be open", "closed_to_remote");
    if (s.holes) return refuse(r, 409, "the file of this run lacks some messages of this step: take an earlier step");
    if (s.params.get("continue")) return refuse(r, 409, "a continued answer cannot be forked; take the step before");
    auto j = std::make_shared<Job>();
    j->messages = s.messages;
    j->tools_json = s.tools_json;
    for (auto& [k, v] : s.params.o) if (k != "seed") j->params.set(k, v);
    for (size_t i = (size_t)n - 1; i < run.steps.size(); i++) j->seeds.push_back(run.steps[i].params.int_or("seed", 0));
    j->seed = (j->seeds[0] & ((1ll << 50) - 1)) + 1000003;      // steps after the recorded ones
    if (const Value* sd = b.get("seed"); sd && !sd->is_null()) {
        if (!sd->is_int) return refuse(r, 400, "\"seed\" must be an integer");
        j->seeds.clear();
        j->seed = sd->i;
    }
    std::set<size_t> edited;
    if (const Value* e = b.get("edits"); e && !e->is_null())
        for (auto& x : e->a) {
            const int64_t i = x.int_or("index", -1);
            const Value* t = x.get("content");
            if (i < 0 || i >= (int64_t)j->messages.size() || !t || !t->is_str()) return refuse(r, 400, "each edit needs the \"index\" of a message of the step and its new \"content\"");
            j->messages[(size_t)i].set("content", *t);
            edited.insert((size_t)i);
        }
    for (const Value& m : j->messages)
        if (const Value* t = m.get("content"); t && t->is_arr())
            for (auto& p : t->a) if (p.get("nc_image")) return refuse(r, 409, "the conversation has images, and their contents are not recorded");
    // recorded results: served when the model makes the same call again. By call id, else by their place after the answer.
    std::map<std::string, const Value*> body_by_id, body_by_text;
    for (const Step& x : run.steps)
        for (const Value& e : x.events)
            if (const Value* y = e.get("body"); y && (y->str_or("status", "") == "done" || y->str_or("status", "") == "denied")) {
                body_by_id[e.str_or("call_id", "")] = y;
                body_by_text[y->str_or("content", "")] = y;
            }
    if (b.bool_or("serve", true))
        for (size_t i = (size_t)n - 1; i < run.steps.size(); i++) {
            const Step& x = run.steps[i];
            for (size_t k = 0; k < x.calls.a.size(); k++) {
                const Value* f = x.calls.a[k].get("function");
                if (!f) continue;
                Served v;
                v.name = f->str_or("name", "");
                v.arguments = f->str_or("arguments", "");
                const size_t at = x.messages.size() + 1 + k;
                auto y = body_by_id.find(x.calls.a[k].str_or("id", ""));
                if (y != body_by_id.end()) {
                    v.content = y->second->str_or("content", "");
                    v.is_error = y->second->bool_or("is_error", false);
                    if (const Value* u = y->second->get("untrusted")) v.untrusted = *u;
                    v.known = true;
                } else if (i + 1 < run.steps.size() && at < run.steps[i + 1].messages.size() && run.steps[i + 1].messages[at].str_or("role", "") == "tool")
                    v.content = run.steps[i + 1].messages[at].str_or("content", "");
                else continue;
                j->serve.push_back(std::move(v));
            }
        }
    j->window.not_in_game = false;                        // asked for by the user, now
    if (const std::string e = read_settings(b, *j); !e.empty()) return refuse(r, 400, e);
    j->parent = id;
    j->parent_step = (int)n;
    j->title = short_title(b.str_or("title", ""));
    if (j->title.empty()) j->title = short_title("Fork at step " + std::to_string(n) + ": " + run.title);
    std::lock_guard<std::mutex> g(g_mu);
    if (g_jobs.size() >= 1000) return refuse(r, 409, "at most 1000 jobs are kept: remove some first");
    add_job(j, now_s());
    for (size_t i = 0; i < j->messages.size(); i++) {
        if (j->messages[i].str_or("role", "") != "tool") continue;
        const std::string t = j->messages[i].str_or("content", "");
        auto m = body_by_text.find(t);
        const Value* u = m == body_by_text.end() || edited.count(i) ? nullptr : m->second->get("untrusted");
        taint_result(j->id, j->messages[i].str_or("name", "a tool"), t, u ? *u : Value(), u != nullptr);
    }
    g_cv.notify_all();
    reply(r, 201, job_value(*j, false, false).dump());
    return true;
}

bool runs_route(const HttpCall& c, HttpReply& r) {
    const std::vector<std::string> p = parts(c.path, 9);
    if (p.empty()) {
        if (is_get(c)) { reply(r, 200, recorder().list_json(visitor(c) ? agent_runs() : std::set<std::string>())); return true; }
        if (c.method != "DELETE") return wrong_method(r, "GET, DELETE");
        int n = 0;
        if (!visitor(c)) n = recorder().clear();
        else {
            const std::set<std::string> keep = agent_runs();
            for (const RunBrief& b : recorder().briefs()) n += !keep.count(b.id) && recorder().remove(b.id);
        }
        reply(r, 200, "{\"deleted\":" + std::to_string(n) + "}");
        return true;
    }
    if (!Recorder::valid_id(p[0]) || hidden_run(c, p[0])) return refuse(r, 404, "no such run", "not_found");
    if (p.size() == 2 && p[1] == "fork") return c.method == "POST" ? fork_run(p[0], c, r) : wrong_method(r, "POST");
    if (p.size() == 1 && c.method == "DELETE") {
        if (!recorder().remove(p[0])) return refuse(r, 404, "no such run", "not_found");
        reply(r, 200, "{\"deleted\":true}");
        return true;
    }
    if (!(p.size() == 1 || (p.size() == 3 && p[1] == "steps"))) return refuse(r, 404, "unknown route", "not_found");
    if (!is_get(c)) return wrong_method(r, p.size() == 1 ? "GET, DELETE" : "GET");
    Run run;
    if (!recorder().load(p[0], run, false)) return refuse(r, 404, "no such run", "not_found");
    if (p.size() == 3) {
        const int n = atoi(p[2].c_str());
        if (n < 1 || n > (int)run.steps.size()) return refuse(r, 404, "no such step", "not_found");
        reply(r, 200, step_value(run, (size_t)n - 1, true).dump());
        return true;
    }
    std::string o = "{\"id\":" + tj::quoted(run.id) + ",\"title\":" + tj::quoted(run.title) + ",\"source\":" + tj::quoted(run.source) + ",\"parent\":" + tj::quoted(run.parent) +
                    ",\"parent_step\":" + std::to_string(run.parent_step) + ",\"job\":" + tj::quoted(run.job) + strf(",\"created\":%.3f,\"steps\":[", run.created);
    for (size_t i = 0; i < run.steps.size(); i++) o += (i ? "," : "") + step_value(run, i, false).dump();
    reply(r, 200, o + "]}");
    return true;
}

// ------------------------------------------------------------------------------------------------ /api/replay
bool replay_route(const HttpCall& c, HttpReply& r) {
    if (c.path != "/api/replay") return refuse(r, 404, "unknown route", "not_found");
    int status = 200;
    if (c.method == "POST") {
        Value b;
        if (!read_body(c, r, b)) return true;
        const std::string id = b.str_or("run", "");
        Run run;
        if (!g_started) return refuse(r, 503, "the model is still loading", "model_loading");
        if (hidden_run(c, id) || !recorder().load(id, run, false) || run.steps.empty()) return refuse(r, 404, "no such run", "not_found");
        const int64_t n = (int64_t)run.steps.size(), from = b.int_or("from", 1), to = b.int_or("to", n);
        if (from < 1 || to > n || from > to) return refuse(r, 400, "\"from\" and \"to\" must be steps of the run (1 to " + std::to_string(n) + ")");
        std::lock_guard<std::mutex> g(g_mu);
        if (g_replay.wanted) return refuse(r, 409, "a replay is running", "busy");
        g_replay = Replay();
        g_replay.run = id;
        g_replay.title = run.title;
        g_replay.from = g_replay.step = (int)from;
        g_replay.to = (int)to;
        g_replay.state = "running";
        g_replay.wanted = true;
        g_cv.notify_all();
        status = 202;
    } else if (c.method == "DELETE") {
        std::lock_guard<std::mutex> g(g_mu);
        g_replay.cancel = true;
    } else if (!is_get(c)) return wrong_method(r, "GET, POST, DELETE");
    std::lock_guard<std::mutex> g(g_mu);
    const Replay none, &p = hidden_run(c, g_replay.run) ? none : g_replay;
    std::string o = "{\"state\":\"" + p.state + "\",\"run\":" + tj::quoted(p.run) + ",\"title\":" + tj::quoted(p.title) + ",\"from\":" + std::to_string(p.from) + ",\"to\":" +
                    std::to_string(p.to) + ",\"step\":" + std::to_string(p.step) + ",\"message\":" + tj::quoted(p.message) + ",\"same_build\":" + (p.same_build ? "true" : "false") +
                    ",\"progress\":{\"prompt\":" + std::to_string(p.p_prompt) + ",\"read\":" + std::to_string(p.p_fed) + ",\"generated\":" + std::to_string(p.p_generated) + "},\"steps\":[";
    for (size_t i = 0; i < p.results.size(); i++) o += (i ? "," : "") + p.results[i];
    reply(r, status, o + "],\"first_divergence\":" + (p.divergence.empty() ? "null" : p.divergence) + "}");
    return true;
}

// ------------------------------------------------------------------------------------------------ /api/jobs
bool create_jobs(const HttpCall& c, HttpReply& r) {
    Value b;
    if (!read_body(c, r, b)) return true;
    Job base;
    std::string e = read_settings(b, base);
    if (e.empty()) e = read_params(b, base);
    if (e.empty()) e = read_tools(b, base, c.closed);
    if (e.rfind("closed to other computers", 0) == 0) return refuse(r, 403, e, "closed_to_remote");
    if (!e.empty()) return refuse(r, 400, e);
    std::vector<std::vector<Value>> convs;
    const std::string sys = b.str_or("system", "");
    if (const Value* m = b.get("messages"); m && m->is_arr() && !m->a.empty()) {
        for (auto& x : m->a) if (!x.is_obj() || !x.get("content") || !x.get("content")->is_str()) return refuse(r, 400, "each message needs a role and a text");
        convs.push_back(m->a);
    } else {
        std::vector<std::string> ps;
        if (const Value* p = b.get("prompts"); p && p->is_arr()) { for (auto& x : p->a) ps.push_back(x.is_str() ? x.s : ""); }
        else ps.push_back(b.str_or("prompt", ""));
        for (auto& p : ps) {
            if (strip_space(p).empty()) return refuse(r, 400, "give a \"prompt\", a list of \"prompts\" or \"messages\"");
            std::vector<Value> v;
            if (!sys.empty()) v.push_back(message("system", sys));
            v.push_back(message("user", p));
            convs.push_back(std::move(v));
        }
    }
    if (convs.empty() || convs.size() > 500) return refuse(r, 400, "1 to 500 jobs at a time");
    const std::string group = convs.size() > 1 ? tools::random_id("batch_") : "", title = b.str_or("title", "");
    std::lock_guard<std::mutex> g(g_mu);
    if (g_jobs.size() + convs.size() > 1000) return refuse(r, 409, "at most 1000 jobs are kept: remove some first");
    const double t = now_s();
    std::string o;
    for (size_t i = 0; i < convs.size(); i++) {
        auto j = std::make_shared<Job>(base);
        j->messages = std::move(convs[i]);
        j->group = group;
        j->title = short_title(title.empty() ? j->messages.back().str_or("content", "") : group.empty() ? title : title + " (" + std::to_string(i + 1) + ")");
        add_job(j, t + (double)i * 1e-3);                  // the order of the list
        for (auto& m : j->messages) if (m.str_or("role", "") == "tool") taint_result(j->id, "a tool", m.str_or("content", ""), Value(), false);
        o += (i ? "," : "") + job_value(*j, false, false).dump();
    }
    g_cv.notify_all();
    reply(r, 201, "{\"data\":[" + o + "]}");
    return true;
}

bool jobs_route(const HttpCall& c, HttpReply& r) {
    const std::vector<std::string> p = parts(c.path, 9);
    if (p.empty()) {
        if (c.method == "POST") return create_jobs(c, r);
        if (!is_get(c)) return wrong_method(r, "GET, POST");
        std::lock_guard<std::mutex> g(g_mu);
        load_held();
        std::vector<Job*> v;
        for (auto& [id, j] : g_jobs) v.push_back(j.get());
        std::sort(v.begin(), v.end(), [](Job* a, Job* b) { return a->created < b->created; });
        std::string o;
        for (Job* j : v) if (!hidden_job(c, *j)) o += (o.empty() ? "" : ",") + job_value(*j, false, false).dump();
        reply(r, 200, "{\"data\":[" + o + "]}");
        return true;
    }
    Value b;
    if (c.method == "POST" && !read_body(c, r, b)) return true;
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_jobs.find(p[0]);
    if (it == g_jobs.end() || p.size() > 2 || hidden_job(c, *it->second)) return refuse(r, 404, "no such job", "not_found");
    const std::shared_ptr<Job> hold = it->second;
    Job& j = *hold;
    if (p.size() == 1) {
        if (is_get(c)) { reply(r, 200, job_value(j, true, false).dump()); return true; }
        if (c.method != "DELETE") return wrong_method(r, "GET, DELETE");
        if (j.busy) { ask_for(j, "cancel"); return refuse(r, 409, "the job is working: it is being cancelled, remove it in a moment", "busy"); }
        if (!remove_job(j)) return refuse(r, 409, "the file of the job is in use, remove it in a moment", "busy");
        reply(r, 200, "{\"deleted\":true}");
        return true;
    }
    if (c.method != "POST") return wrong_method(r, "POST");
    const std::string& act = p[1];
    if (j.agent.is_obj() && act != "pause" && act != "cancel") return refuse(r, 409, "this job is a task of the agent mode: use /api/agent/tasks", "agent_task");
    if (act == "pause" || act == "cancel") {
        if (finished(j)) return refuse(r, 409, "the job has ended");
        if (act == "pause" && j.state == "waiting") return refuse(r, 409, "the job waits for your answer already");
        if (j.busy) ask_for(j, act);                      // the thread stops the step
        else if (act == "cancel") set_state(j, "cancelled");
        else if (j.state == "queued" || j.state == "running") set_state(j, "paused", "by you");
    } else if (act == "resume") {
        if (j.state != "paused" && j.state != "stopped" && j.state != "failed") return refuse(r, 409, "only a paused, stopped or failed job can go on");
        const int64_t st = b.int_or("steps", j.steps >= j.max_steps ? j.steps + 10 : j.max_steps);
        const int64_t mi = b.int_or("minutes", j.max_minutes > 0 && j.active_ms >= (long long)j.max_minutes * 60000 ? j.active_ms / 60000 + 1 + j.max_minutes : j.max_minutes);
        if (st < 1 || st > 1000 || mi < 0 || mi > 100000) return refuse(r, 400, "steps 1 to 1000, minutes 0 (none) to 100000");
        j.max_steps = (int)st;
        j.max_minutes = (int)mi;
        j.attempts = 0;
        j.not_before = j.wait_ms = 0;
        if (!j.run.empty()) recorder().pin(j.run, true);
        set_state(j, "queued");
    } else if (act == "decide") {
        const std::string d = b.str_or("decision", ""), card = b.str_or("card", "");
        if (d != "allow_once" && d != "allow_job" && d != "deny") return refuse(r, 400, "decision must be allow_once, allow_job or deny");
        if (j.state != "waiting" || j.calls.empty() || j.calls[0].id != b.str_or("call_id", "") || card.empty() || j.calls[0].question.str_or("card", "") != card)
            return refuse(r, 409, "this question is not open any more: read the job again", "approval_not_found");
        Call& k = j.calls[0];
        if (const unsigned shut = (guard::F_Tools | tools::tool_reach(k.name)) & c.closed)
            return refuse(r, 403, "closed to other computers: " + remote::names(shut), "closed_to_remote");
        if (d == "allow_job") {
            const tools::Grant gr{k.name, "", false, k.name == "web_fetch" ? k.question.str_or("host", "") : ""};
            const std::string e = k.name == "fs_write" ? "writes are allowed one by one" : tools::grant_error(gr);
            if (!e.empty()) return refuse(r, 400, e);
            j.grants.push_back(gr);
        }
        if (d == "deny") k.denied = true;
        else {
            k.cards.push_back(card);
            if (const std::string h = k.question.str_or("reask_host", ""); !h.empty()) k.hosts.push_back(h);
            if (const std::string u = k.question.str_or("reask_url", ""); !u.empty()) k.urls.push_back(u);
        }
        k.question = Value();
        set_state(j, "queued");
    } else return refuse(r, 404, "unknown action (pause, resume, cancel, decide)", "not_found");
    g_cv.notify_all();
    reply(r, 200, job_value(j, false, false).dump());
    return true;
}

std::string health_text() {
    if (!g_open) return "";
    int q = 0, run = 0, wait = 0;
    std::lock_guard<std::mutex> g(g_mu);
    for (auto& [id, j] : g_jobs)
        if (!j->agent.is_obj()) { q += j->state == "queued"; run += j->state == "running"; wait += j->state == "waiting"; }      // the agent mode counts its own
    return strf("\"jobs\":{\"queued\":%d,\"running\":%d,\"waiting\":%d,\"replay\":%s}", q, run, wait, g_replay.wanted ? "true" : "false");
}

const bool registered = hooks::add_route("/api/runs", runs_route) && hooks::add_route("/api/jobs", jobs_route) && hooks::add_route("/api/replay", replay_route) &&
                        hooks::add_health(health_text) && hooks::add_feature("runs", [] { return g_open.load(); }) &&
                        hooks::add_feature("recorder", [] { return recorder().on(); });

} // namespace
} // namespace nc::runs
