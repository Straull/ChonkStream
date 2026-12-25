// flow.inc - the agent mode on top of the jobs (included once by src/runs/jobs.cpp, after routes.inc): a task is a job whose tools
// are those of a work copy (workcopy.h), with a plan that the person approves before anything can be changed, and a review of the
// changes at the end. Steps, limits, pauses, the restart of the server and the recorded run are those of every job.
//
//   phase   plan     the model reads the copy and answers with a plan (its first answer without a tool call)
//           approve  the plan waits for the person
//           work     the permission was given: tools, tests, messages of the person in between two steps
//           review   the model called "finish" (or stopped calling tools): the person looks at the changes
//           closed   the review ended; the copy is gone, the backups stay for kBackupDays
//
//   GET    /api/agent                          what is possible, defaults, limits, the rule of deletion
//   POST   /api/agent/preview                  {"folder","limits"?,"include"?}: what would be copied; writes nothing
//   GET    /api/agent/tasks                    the tasks, newest first
//   POST   /api/agent/tasks                    {"goal","folder","test"?,"programs"?,"include"?,"limits"?,...} -> 201
//   GET    /api/agent/tasks/{id}               one task with its messages; DELETE removes it with its copy and its backups
//   GET    /api/agent/tasks/{id}/changes       the changes in hunks
//   POST   /api/agent/tasks/{id}/{action}      approve {"plan","text"?,..} | message {"text"} | pause | stop | resume {"steps"?,"minutes"?} |
//                                              accept {"changes":[{"id","after","hunks"?}]} | refuse | undo {"changes":[{"id"}]} | finish
//
// Every step, permission and decision is a line of the audit log, under the id of the task.
#include "../agent/texts.h"
#include "../agent/workcopy.h"
#include "../net/egress_text.h"
#include "../tools/exec.h"

namespace nc::runs {
namespace {

namespace ag = nc::agent;

std::string agent_phase(const Job& j) { return j.agent.str_or("phase", ""); }
void agent_log(const std::string& task, const char* what, const char* decision, const std::string& detail, bool error = false) {
    tools::audit_call(tools::random_id("evt_"), task, what, "agent", decision, detail, 0, error, 0);
}
std::string agent_stage(const Job& j) {
    const std::string p = agent_phase(j);
    if (p == "closed") return "closed";
    if (j.state == "waiting") return "approve";
    if (j.state == "queued" || j.state == "running") return p == "plan" ? "planning" : "working";
    if (j.state == "paused") return "paused";
    return j.state == "done" ? "review" : "stopped";
}
std::string agent_reason_code(const Job& j) {
    const std::string c = j.agent.str_or("reason_code", ""), &r = j.reason;
    if (r.empty()) return "";
    if (r == "by you") return "by_you";
    if (r.compare(0, 12, "the limit of") == 0) return r.find("steps") != std::string::npos ? "steps" : "minutes";
    return c.empty() ? "error" : c;
}
Value agent_brief(const Job& j) {
    Value o = Value::object();
    o.set("stage", str(agent_stage(j)));
    return o;
}
size_t inbox_size(const Job& j) { const Value* v = j.agent.get("inbox"); return v ? v->a.size() : 0; }

Value not_run(const Value& call) {                                 // the result of a call that will not run any more
    Value m = Value::object();
    const Value* f = call.get("function");
    m.set("role", str("tool"));
    m.set("tool_call_id", str(call.str_or("id", "")));
    m.set("name", str(f ? f->str_or("name", "") : ""));
    m.set("content", str("This call was not run."));
    return m;
}
// Adds words of the server or of the person to the conversation. The chat format wants the roles user and assistant in turn;
// after tool results the words go to the end of the last one, outside its markers; "words_at" says where they begin, because they stay
// when the result is left out later (agent_error).
void agent_say(Job& j, const std::string& text) {
    const std::string role = j.messages.back().str_or("role", "");
    if (role == "assistant" && !j.messages.back().get("tool_calls")) return j.messages.push_back(message("user", text));
    if (role == "assistant") {                                    // calls that will not run any more still need a result
        const std::vector<Value> calls = j.messages.back().get("tool_calls")->a;
        for (const Value& c : calls) j.messages.push_back(not_run(c));
    }
    Value& last = j.messages.back();
    const std::string t = last.str_or("content", "");
    if (last.str_or("role", "") == "tool" && !last.get("words_at")) last.set("words_at", Value::integer((int64_t)t.size()));
    last.set("content", str(t + "\n" + text));
}
// Was a plan of this task ever approved? Only then a message in the review gives the same permission again.
bool agent_approved(const Job& j) {
    if (j.agent.bool_or("approved", false)) return true;
    for (const Value& m : j.messages) {                            // a task of 1.3.0 has no such mark, but it has the words of the server
        const std::string t = m.str_or("role", "") == "user" ? m.str_or("content", "") : "";
        for (const char* k : {ag::texts::kApproved, ag::texts::kApprovedEdited}) if (t.compare(0, strlen(k), k) == 0) return true;
    }
    return false;
}
// A task that was cancelled or stopped inside a tool call lost its calls: those without a result get one, or the model would go on
// from a conversation that ends with its own call.
void agent_close_calls(Job& j) {
    size_t i = j.messages.size(), done = 0;
    while (i > 0 && j.messages[i - 1].str_or("role", "") == "tool") { i--; done++; }
    const Value* cs = i > 0 && j.messages[i - 1].str_or("role", "") == "assistant" ? j.messages[i - 1].get("tool_calls") : nullptr;
    if (!cs) return;
    const std::vector<Value> calls = cs->a;                    // the results stand in the order of the calls
    for (size_t k = done; k < calls.size(); k++) j.messages.push_back(not_run(calls[k]));
}
// g_mu held, before a step of the model: what the person wrote meanwhile
void agent_before_step(Job& j) {
    agent_close_calls(j);
    if (agent_phase(j) == "approve") j.agent.set("phase", str("plan"));      // the model works again: what it answers is a new plan, and a question
    const bool last_part = (j.max_steps >= 15 && j.max_steps - j.steps <= 5) || j.active_ms > (long long)j.max_minutes * 54000;
    if (last_part && agent_phase(j) == "work" && !j.agent.bool_or("warned", false)) {
        j.agent.set("warned", Value::boolean(true));
        agent_say(j, ag::texts::kNearEnd);
    }
    if (!inbox_size(j)) {
        // stopped after an answer that was cut or empty, then "go on": the chat format wants a word of the person first
        if (j.messages.back().str_or("role", "") == "assistant" && !j.messages.back().get("tool_calls"))
            agent_say(j, agent_phase(j) == "plan" ? "Answer with the plan as plain text." : ag::texts::kNudge);
        return;
    }
    std::string t;
    for (const Value& m : j.agent.get("inbox")->a) t += (t.empty() ? "" : "\n\n") + m.s;
    const bool mid = j.messages.back().str_or("role", "") != "assistant" || j.messages.back().get("tool_calls");
    agent_say(j, mid ? ag::texts::kPerson + t : t);
    j.agent.set("inbox", Value::array());
    tools::private_context_add(j.id, t);
}
void agent_reset_loops(Job& j) {
    j.agent.set("seen", Value::array());
    for (const char* k : {"repeats", "repeats_all", "nudged", "cuts"}) j.agent.set(k, Value::integer(0));
    j.agent.set("warned", Value::boolean(false));
}
void agent_stop(Job& j, const char* code, const std::string& why) {
    j.agent.set("reason_code", str(code));
    set_state(j, "stopped", why);
}
void agent_end(Job& j, const std::string& status, const std::string& report) {
    j.agent.set("phase", str("review"));
    j.agent.set("status", str(status));
    j.agent.set("report", str(report));
    j.work->end_grant();
    set_state(j, "done");
}

// g_mu held: the model answered without a tool call (its message is in the conversation already)
void agent_answer(Job& j, const LocalAnswer& a) {
    const std::string phase = agent_phase(j);
    if (a.finish == "length") {
        const int64_t n = j.agent.int_or("cuts", 0) + 1;
        j.agent.set("cuts", Value::integer(n));
        if (n > 3) return agent_stop(j, "cut", "the answers of the model reach the length limit again and again");
        agent_say(j, ag::texts::kCut);
        return save(j);
    }
    if (inbox_size(j)) return save(j);                             // a message came in: it is answered first
    if (phase == "plan" && !strip_space(a.content).empty()) {
        const std::string plan = tj::utf8_sanitize(strip_space(a.content));
        j.agent.set("plan", str(plan));
        j.agent.set("plan_id", str(ag::sha(j.id + "\n" + std::to_string(j.steps) + "\n" + plan).substr(0, 16)));
        j.agent.set("plans", Value::integer(j.agent.int_or("plans", 0) + 1));
        j.agent.set("plan_edited", Value::boolean(false));
        j.agent.set("phase", str("approve"));
        agent_log(j.id, "agent_plan", "asked", "{\"plan\":" + tj::quoted(j.agent.str_or("plan_id", "")) + "}");
        return set_state(j, "waiting", "the plan waits for you");
    }
    if (j.agent.int_or("nudged", 0) < 1) {
        j.agent.set("nudged", Value::integer(1));
        agent_say(j, phase == "plan" ? "Answer with the plan as plain text." : ag::texts::kNudge);
        return save(j);
    }
    if (phase == "plan") return agent_stop(j, "error", "the model gave no plan");
    agent_end(j, "done", strip_space(a.content));
}
// g_mu held: the request of the step was refused. true: the step is made again.
bool agent_error(Job& j, const LocalAnswer& a) {
    if (a.code != "context_length_exceeded") return false;
    size_t saved = 0;
    for (size_t i = 0; i + 6 < j.messages.size(); i++) {           // the results of old tool calls go first
        Value& m = j.messages[i];
        const std::string t = m.str_or("content", "");
        const size_t own = std::min(t.size(), (size_t)m.int_or("words_at", (int64_t)t.size()));      // the result; behind it the words of the person
        if (m.str_or("role", "") != "tool" || own < 600) continue;
        saved += own;
        m.set("content", str(ag::texts::kShortened + t.substr(own)));
        if (own < t.size()) m.set("words_at", Value::integer((int64_t)strlen(ag::texts::kShortened)));
    }
    if (saved < 4000) { agent_stop(j, "context", "the conversation does not fit into the context any more"); return true; }
    drop_state_file(j.snapshot);
    j.snapshot.clear();
    j.agent.set("seen", Value::array());                           // it may read again what was left out
    note(j, "old tool results were left out after step " + std::to_string(j.steps) + ": the context was full");
    save(j);
    return true;
}

// One tool call of a task. The lock is free while the tool works.
void agent_tool(Job& j) {
    std::string id, name, args, phase;
    long long left;
    {
        std::lock_guard<std::mutex> g(g_mu);
        Call& c = j.calls[0];
        id = c.id;
        name = c.name;
        args = c.arguments;
        phase = agent_phase(j);
        left = j.max_minutes > 0 ? (long long)j.max_minutes * 60000 - j.active_ms : -1;
        c.started = true;
        save(j);
    }
    const long long t0 = ticks();
    const std::string sig = tools::hex64(j.work->version()) + ":" + ag::sha(phase + "\n" + name + "\n" + strip_space(args)).substr(0, 16);
    bool seen = false;
    { std::lock_guard<std::mutex> g(g_mu); if (const Value* s = j.agent.get("seen")) for (auto& x : s->a) seen |= x.s == sig; }
    ag::ToolReply r;
    if (seen && name != "finish") { r.content = std::string("Error: ") + ag::texts::kRepeat; r.is_error = true; }
    else r = j.work->tool(j.id, name, args, [&] {
        if (g_stop || (left >= 0 && ticks() - t0 > left)) return true;
        std::lock_guard<std::mutex> g(g_mu);
        return !j.want.empty();
    });
    const long long ms = ticks() - t0;
    if (r.stopped) {                                               // paused, stopped, or the server ends: the same call again later
        std::lock_guard<std::mutex> g(g_mu);
        j.active_ms += ms;
        j.calls[0].started = false;
        save(j);
        return;
    }
    const bool reads = ag::Work::reads_only(name) || name == "finish", program = name == "run_tests" || name == "run_command";
    const bool covered = reads || (j.work->granted() && !seen);
    tools::audit_call(id, j.id, name, reads ? "read" : program ? "exec" : "write", !covered ? "refused" : reads ? "policy" : "agent_grant", args, r.content.size(), r.is_error, (double)ms);
    std::string outside;
    if (!r.source.empty()) outside = taint::source_json(r.kind, r.source, taint::add(j.id, r.kind, r.source, r.outside, taint::result_key(r.content)));
    recorder().tool({id, j.id, name, args, "", "{\"status\":\"done\",\"content\":" + tj::quoted(r.content) + ",\"is_error\":" + (r.is_error ? "true" : "false") + ",\"untrusted\":[" + outside +
                     "],\"by\":\"" + (covered && !reads ? "agent_grant" : "policy") + "\",\"duration_ms\":" + std::to_string(ms) + "}"});
    std::lock_guard<std::mutex> g(g_mu);
    j.active_ms += ms;
    if (r.finished && inbox_size(j)) { r.finished = false; r.content = "Not yet: there is a new message from the person."; }
    Value m = Value::object();
    m.set("role", str("tool"));
    m.set("tool_call_id", str(id));
    m.set("name", str(name));
    m.set("content", str(r.content));
    j.messages.push_back(std::move(m));
    j.calls.erase(j.calls.begin());
    j.agent.set("nudged", Value::integer(0));
    const int64_t reps = seen ? j.agent.int_or("repeats", 0) + 1 : 0, all = j.agent.int_or("repeats_all", 0) + (seen ? 1 : 0);
    j.agent.set("repeats", Value::integer(reps));
    j.agent.set("repeats_all", Value::integer(all));
    if (!seen) {
        Value s = j.agent.get("seen") ? *j.agent.get("seen") : Value::array();
        s.push(str(sig));
        if (s.a.size() > 400) s.a.erase(s.a.begin());
        j.agent.set("seen", std::move(s));
    }
    if (r.finished) {
        Value a;
        std::string err;
        tj::parse(args, a, err);
        while (!j.calls.empty()) {                                 // calls after "finish" in the same answer
            Value x = Value::object();
            x.set("role", str("tool"));
            x.set("tool_call_id", str(j.calls[0].id));
            x.set("name", str(j.calls[0].name));
            x.set("content", str("This call was not run."));
            j.messages.push_back(std::move(x));
            j.calls.erase(j.calls.begin());
        }
        if (phase == "plan") {                                     // it cannot be done, or there is nothing to do: that is its answer
            j.agent.set("plan", str(""));
            j.agent.set("plan_id", str(""));
        }
        return agent_end(j, a.str_or("status", ""), tj::utf8_sanitize(strip_space(a.str_or("report", ""))));
    }
    if (reps >= 5 || all >= 20) return agent_stop(j, "repeats", "the model repeats the same calls");
    save(j);
}

// ------------------------------------------------------------------------------------------------ start, clean-up
bool agent_open(Job& j) {                                          // g_mu held, at the start of the server
    std::string err;
    bool busy = false;
    j.work = ag::Work::open(j.id, err, &busy);
    if (busy) return false;                                        // not "gone": closing it now would delete work that nobody has reviewed
    if (j.work && j.work->closed() == (agent_phase(j) == "closed")) return true;
    if (j.work) j.work->close();
    j.agent.set("phase", str("closed"));
    j.agent.set("reason_code", str("error"));
    if (!finished(j)) set_state(j, "failed", err.empty() ? "the copy of this task is gone" : err);
    else save(j);
    return true;
}
void agent_orphans() {                                             // g_mu held; a job file that cannot be read keeps its folder
    ag::sweep_orphans([](const std::string& id) { return g_jobs.count(id) || file_exists(job_path(id)); });
}
// The rule that the page shows: old copies and old backups go.
std::atomic<long long> g_next_sweep{0};
void agent_sweep() {
    if (ticks() < g_next_sweep) return;
    g_next_sweep = ticks() + 3600000;
    const double now = now_s();
    std::vector<std::shared_ptr<Job>> v;
    { std::lock_guard<std::mutex> g(g_mu); for (auto& [id, j] : g_jobs) if (j->work) v.push_back(j); }
    for (auto& j : v) {
        j->work->drop_backups(now - ag::kBackupDays * 86400.0);
        std::lock_guard<std::mutex> g(g_mu);
        if (j->busy || agent_phase(*j) == "closed" || j->state == "queued" || j->state == "running" || now - j->updated < ag::kCopyDays * 86400.0) continue;
        j->work->close();
        j->agent.set("phase", str("closed"));
        j->agent.set("reason_code", str("rule"));
        agent_log(j->id, "agent_close", "policy", "{\"rule\":\"" + std::to_string(ag::kCopyDays) + " days\"}");
        set_state(*j, "cancelled", "the copy was deleted after " + std::to_string(ag::kCopyDays) + " days without activity");
    }
}

// ------------------------------------------------------------------------------------------------ the view
bool tool_failed(const std::string& t) {
    if (t.compare(0, 7, "Error: ") == 0) return true;
    const size_t p = t.rfind("\n[exit code ");
    return p != std::string::npos && t.compare(p, 14, "\n[exit code 0]") != 0;
}
Value agent_view(Job& j, bool full) {                              // without g_mu
    ag::Work& w = *j.work;
    Value grant = w.grant_value(), copy = w.copy_value(), counts = w.counts_value(), test = w.last_test_value(), lim = Value::object();
    ag::limits_value(w.limits(), lim);
    const std::string cmd = w.test(), prog = w.programs();
    std::lock_guard<std::mutex> g(g_mu);
    const std::string stage = agent_stage(j);
    const Value b = job_value(j, full, false);
    Value o = Value::object();
    for (const char* k : {"id", "title"}) o.set(k, *b.get(k));
    o.set("goal", str(j.agent.str_or("goal", "")));
    o.set("folder", str(w.folder()));
    for (const char* k : {"created", "updated"}) o.set(k, *b.get(k));
    o.set("stage", str(stage));
    o.set("reason", str(j.reason));
    o.set("reason_code", str(agent_reason_code(j)));
    o.set("blocked", str(j.blocked));
    o.set("busy", Value::boolean(j.busy));
    o.set("plan", str(j.agent.str_or("plan", "")));
    o.set("plan_id", str(j.agent.str_or("plan_id", "")));
    o.set("plans", Value::integer(j.agent.int_or("plans", 0)));
    o.set("plan_edited", Value::boolean(j.agent.bool_or("plan_edited", false)));
    o.set("status", str(j.agent.str_or("status", "")));
    o.set("report", str(j.agent.str_or("report", "")));
    o.set("test", str(cmd));
    o.set("programs", str(prog));
    o.set("grant", std::move(grant));
    o.set("copy", std::move(copy));
    o.set("changes", std::move(counts));
    o.set("last_test", std::move(test));
    o.set("steps", Value::integer(j.steps));
    o.set("active_ms", Value::integer(j.active_ms));
    lim.set("steps", Value::integer(j.max_steps));
    lim.set("minutes", Value::integer(j.max_minutes));
    o.set("limits", std::move(lim));
    o.set("progress", *b.get("progress"));
    o.set("window", *b.get("window"));
    Value now = Value::null();
    if (j.busy && !j.calls.empty()) {
        Value a;
        std::string err;
        tj::parse(j.calls[0].arguments, a, err);
        std::string d;
        for (const char* k : {"path", "command", "text"}) if (d.empty() && a.is_obj()) d = a.str_or(k, "");
        now = Value::object();
        now.set("tool", str(j.calls[0].name));
        now.set("detail", str(d.substr(0, tj::utf8_prefix(d, 200))));
    }
    o.set("now", std::move(now));
    o.set("inbox", Value::integer((int64_t)inbox_size(j)));
    o.set("delete_after", stage == "closed" || stage == "working" || stage == "planning" ? Value::null() : Value::number(j.updated + ag::kCopyDays * 86400.0));
    o.set("run", str(j.run));
    if (!full) return o;
    o.set("notes", *b.get("notes"));
    o.set("left_out", ag::left_out_value(w.left_out()));
    o.set("left_out_more", Value::integer((int64_t)w.left_more()));
    Value ms = Value::array();
    for (const Value& m : j.messages) {
        Value x = m;
        if (m.str_or("role", "") == "tool") x.set("is_error", Value::boolean(tool_failed(m.str_or("content", ""))));
        ms.push(std::move(x));
    }
    o.set("messages", std::move(ms));
    return o;
}

// ------------------------------------------------------------------------------------------------ the routes
std::string one_line(const std::string& s) { std::string t = strip_space(s); return t.find_first_of("\r\n") != std::string::npos || t.size() > 6000 ? std::string("\n") : t; }

// test, programs and the limits of the copy and of the programs; steps and minutes are read by read_settings()
std::string read_terms(const Value& b, std::string& test, std::string& programs, ag::Limits& l) {
    if (const Value* t = b.get("test"); t && !t->is_null()) {
        if (!t->is_str() || (test = one_line(t->s)) == "\n") return "\"test\" must be one command line";
    }
    if (const Value* p = b.get("programs"); p && !p->is_null()) {
        if (!p->is_str() || (p->s != "all" && p->s != "test" && p->s != "none")) return "\"programs\" must be all, test or none";
        programs = p->s;
    }
    return ag::read_limits(b.get("limits"), l);
}
std::string read_include(const Value& b, std::vector<std::string>& v) {
    const Value* i = b.get("include");
    if (!i || i->is_null()) return "";
    if (!i->is_arr() || i->a.size() > 200) return "\"include\" must be a list of at most 200 paths";
    for (auto& x : i->a) { if (!x.is_str() || strip_space(x.s).empty() || x.s == "*") return "\"include\" must be a list of paths"; v.push_back(x.s); }
    return "";
}

bool agent_info(HttpReply& r) {
    const std::string why = ag::unavailable();
    Value o = Value::object(), p = Value::object(), l = Value::object(), m = Value::object(), u = Value::object();
    o.set("available", Value::boolean(why.empty()));
    o.set("why", str(why));
    p.set("python", Value::boolean(!ag::python_folders().empty()));
    p.set("powershell", Value::boolean(!tools::powershell_path().empty()));
    o.set("programs", std::move(p));
    ag::limits_value(ag::Limits(), l);
    l.set("steps", Value::integer(60));
    l.set("minutes", Value::integer(60));
    ag::limits_value(ag::max_limits(), m);
    m.set("steps", Value::integer(1000));
    m.set("minutes", Value::integer(1440));
    o.set("limits", std::move(l));
    o.set("max", std::move(m));
    u.set("copy_days", Value::integer(ag::kCopyDays));
    u.set("backup_days", Value::integer(ag::kBackupDays));
    o.set("rule", std::move(u));
    reply(r, 200, o.dump());
    return true;
}
bool agent_preview(const HttpCall& c, HttpReply& r) {
    Value b;
    if (!read_body(c, r, b)) return true;
    ag::Limits l;
    std::vector<std::string> inc;
    std::string e = ag::read_limits(b.get("limits"), l);
    if (e.empty()) e = read_include(b, inc);
    if (!e.empty()) return refuse(r, 400, e);
    const ag::Preview p = ag::preview(b.str_or("folder", ""), inc, l, true);
    Value o = Value::object(), lim = Value::object();
    o.set("folder", str(p.folder));
    o.set("ok", Value::boolean(p.refused.empty() && p.scan.stopped.empty() && !p.scan.files.empty()));
    o.set("why", str(!p.refused.empty() ? p.refused : !p.scan.stopped.empty() ? p.scan.stopped : p.scan.files.empty() ? "there is nothing in this folder that can be copied" : ""));
    o.set("files", Value::integer((int64_t)p.scan.files.size()));
    o.set("bytes", Value::integer((int64_t)p.scan.bytes));
    ag::limits_value(l, lim);
    o.set("limits", std::move(lim));
    o.set("left_out", ag::left_out_value(p.scan.left));
    o.set("left_out_more", Value::integer((int64_t)p.scan.left_more));
    reply(r, 200, o.dump());
    return true;
}
bool agent_create(const HttpCall& c, HttpReply& r) {
    Value b;
    if (!read_body(c, r, b)) return true;
    if (const std::string why = ag::unavailable(); !why.empty()) return refuse(r, 409, why, "agent_unavailable");
    auto j = std::make_shared<Job>();
    j->max_steps = j->max_minutes = 60;
    j->params.set("max_tokens", Value::integer(8192));             // the settings of the trial in bench/agent; the request can change them
    j->params.set("max_reasoning_tokens", Value::integer(2000));
    j->params.set("temperature", Value::number(0.3));
    j->params.set("reasoning_effort", str("high"));
    const std::string goal = tj::utf8_sanitize(strip_space(b.str_or("goal", "")));
    std::string test, programs = "all", err, code, e;
    ag::Limits l;
    std::vector<std::string> inc;
    if (goal.empty() || goal.size() > 200000) e = "give a \"goal\"";
    for (const char* k : {"allow", "tools", "messages", "system", "prompt"}) if (b.get(k)) e = std::string("\"") + k + "\" does not exist in this mode: a task has its own tools and one permission, given with the plan";
    if (e.empty()) e = read_settings(b, *j);
    if (e.empty() && (j->max_minutes < 1 || j->max_minutes > 1440)) e = "\"limits.minutes\" must be 1 to 1440";
    if (e.empty()) e = read_params(b, *j);
    if (e.empty()) e = read_terms(b, test, programs, l);
    if (e.empty()) e = read_include(b, inc);
    if (!e.empty()) return refuse(r, 400, e);
    { std::lock_guard<std::mutex> g(g_mu); if (g_jobs.size() >= 1000) return refuse(r, 409, "at most 1000 jobs are kept: remove some first"); }
    j->id = tools::random_id("job_");
    j->work = ag::Work::create(j->id, b.str_or("folder", ""), inc, l, test, programs, err, code);
    if (!j->work) return refuse(r, code == "copy_failed" ? 500 : 400, err, code.c_str());
    j->title = short_title(b.str_or("title", ""));
    if (j->title.empty()) j->title = short_title(goal);
    j->agent = Value::object();
    j->agent.set("phase", str("plan"));
    j->agent.set("goal", str(goal));
    j->agent.set("inbox", Value::array());
    agent_reset_loops(*j);
    j->tools_json = j->work->tools_json();
    std::string sys = ag::texts::kSystem;
    for (auto& [k, v] : {std::pair<std::string, int>{"{steps}", j->max_steps}, {"{minutes}", j->max_minutes}}) if (const size_t p = sys.find(k); p != std::string::npos) sys.replace(p, k.size(), std::to_string(v));
    std::string left;
    for (auto& x : j->work->left_out()) if (left.size() < 2000) left += x.path + (x.dir ? "/" : "") + "  (left out of the copy: " + x.why + ")\n";
    const std::string files = j->work->listing("", 200) + left;
    const bool runs = programs != "none" && !test.empty();
    j->messages.push_back(message("system", sys));
    j->messages.push_back(message("user", "Goal: " + goal + "\n\nTest command: " + (runs ? test : "none was given") + "\n\nFiles in the folder:\n" + net::wrap_untrusted("list of the folder", files)));
    agent_log(j->id, "agent_copy", "user_allow_once", "{\"folder\":" + tj::quoted(j->work->folder()) + ",\"files\":" + std::to_string(j->work->copy_value().int_or("files", 0)) + "}");
    {
        std::lock_guard<std::mutex> g(g_mu);
        add_job(j, now_s());
        taint::add(j->id, "file", "list of the folder", files);
        g_cv.notify_all();
    }
    reply(r, 201, agent_view(*j, true).dump());
    return true;
}

// g_mu held
bool agent_go_on(Job& j, HttpReply& r, int64_t steps, int64_t minutes) {
    if (steps < 1 || steps > 1000 || minutes < 1 || minutes > 1440) return refuse(r, 400, "steps 1 to 1000, minutes 1 to 1440");
    j.max_steps = (int)steps;
    j.max_minutes = (int)minutes;
    j.attempts = 0;
    j.not_before = j.wait_ms = 0;
    agent_reset_loops(j);
    j.agent.set("reason_code", str(""));
    if (!j.run.empty()) recorder().pin(j.run, true);
    set_state(j, "queued");
    g_cv.notify_all();
    return false;
}
int64_t more_steps(const Job& j) { return j.steps >= j.max_steps ? std::min(1000, j.steps + 20) : j.max_steps; }
int64_t more_minutes(const Job& j) { return j.active_ms >= (long long)j.max_minutes * 60000 ? std::min<int64_t>(1440, j.active_ms / 60000 + 31) : j.max_minutes; }

bool agent_review(const std::shared_ptr<Job>& j, const std::string& act, const Value& b, HttpReply& r) {
    const Value* cs = b.get("changes");
    if (act != "finish" && (!cs || !cs->is_arr() || cs->a.empty() || cs->a.size() > 20000)) return refuse(r, 400, "\"changes\" must be a list of changes");
    {
        std::lock_guard<std::mutex> g(g_mu);
        const std::string s = agent_stage(*j);
        if (j->busy || s == "planning" || s == "working") return refuse(r, 409, "the task is working: pause or stop it first", "busy");
        if (s == "closed" && act != "undo") return refuse(r, 409, "the review of this task has ended", "closed");
        j->busy = true;                                            // nothing else touches the task while files are written
    }
    Value res = Value::array();
    if (act == "finish") j->work->close();
    else for (const Value& x : cs->a) {
        const std::string id = x.str_or("id", "");
        Value v;
        if (act == "accept") {
            ag::Work::Pick p;
            p.id = id;
            p.after = x.str_or("after", "-");
            if (const Value* h = x.get("hunks"); h && !h->is_null()) { p.all = false; for (auto& n : h->a) p.hunks.push_back(n.is_int && n.i > 0 && n.i < 1000000 ? (int)n.i : 0); }
            v = j->work->accept(p);
        } else v = act == "refuse" ? j->work->refuse(id) : j->work->undo(id);
        const bool ok = v.bool_or("ok", false);
        agent_log(j->id, ("agent_" + act).c_str(), ok ? "user_allow_once" : "refused", v.dump(), !ok);
        res.push(std::move(v));
    }
    {
        std::lock_guard<std::mutex> g(g_mu);
        j->busy = false;
        if (act == "finish") {
            agent_log(j->id, "agent_finish", "user_allow_once", j->work->counts_value().dump());
            j->calls.clear();
            j->agent.set("phase", str("closed"));
            j->agent.set("reason_code", str(""));
            set_state(*j, "done");
        } else save(*j);
    }
    Value o = Value::object();
    if (act != "finish") o.set("results", std::move(res));
    o.set("task", agent_view(*j, false));
    reply(r, 200, o.dump());
    return true;
}
bool agent_action(const std::shared_ptr<Job>& hold, const std::string& act, const Value& b, HttpReply& r) {
    if (act == "accept" || act == "refuse" || act == "undo" || act == "finish") return agent_review(hold, act, b, r);
    Job& j = *hold;
    const bool decided = j.work->decided();
    if (act == "approve") {
        std::string test = j.work->test(), programs = j.work->programs();
        ag::Limits l = j.work->limits();
        const ag::Limits was = l;
        std::string e = read_terms(b, test, programs, l);
        if (l.files != was.files || l.mb != was.mb) e = "the limits of the copy were set when it was made";
        Job terms;
        terms.max_steps = j.max_steps;
        terms.max_minutes = j.max_minutes;
        Value only = Value::object();
        if (const Value* x = b.get("limits")) only.set("limits", *x);
        if (e.empty()) e = read_settings(only, terms);
        if (e.empty() && (terms.max_minutes < 1 || terms.max_minutes > 1440)) e = "\"limits.minutes\" must be 1 to 1440";
        if (!e.empty()) return refuse(r, 400, e);
        std::lock_guard<std::mutex> g(g_mu);
        if (agent_stage(j) != "approve") return refuse(r, 409, "there is no plan that waits", "not_waiting");
        if (b.str_or("plan", "").empty() || b.str_or("plan", "") != j.agent.str_or("plan_id", "")) return refuse(r, 409, "this is not the plan that waits now: read the task again", "plan_changed");
        const std::string note = tj::utf8_sanitize(strip_space(b.str_or("note", ""))), text = tj::utf8_sanitize(strip_space(b.str_or("text", "")));
        if (text.size() > 200000) return refuse(r, 400, "the plan is too long");
        const bool edited = !text.empty() && text != j.agent.str_or("plan", "");
        if (edited) {                                              // the plan as the person wrote it: it has its own number
            j.agent.set("plan", str(text));
            j.agent.set("plan_id", str(ag::sha(j.id + "\nperson\n" + text).substr(0, 16)));
            j.agent.set("plan_edited", Value::boolean(true));
            tools::private_context_add(j.id, text);
        }
        j.work->approve(j.agent.str_or("plan_id", ""), l, test, programs);
        agent_log(j.id, "agent_approve", "user_allow_once", j.work->grant_value().dump());
        j.max_steps = terms.max_steps;
        j.max_minutes = terms.max_minutes;
        std::string say = edited ? ag::texts::kApprovedEdited + text + ag::texts::kCarryOut : ag::texts::kApproved;
        if (const std::string t = j.work->tools_json(); t != j.tools_json) {          // the tools stand at the head of the prompt: it is read again
            j.tools_json = t;
            drop_state_file(j.snapshot);
            j.snapshot.clear();
            say += test.empty() || programs == "none" ? "\nThe test command can not be run." : "\nTest command: " + test;
        }
        agent_say(j, say + (note.empty() ? "" : "\n\n" + note));
        j.agent.set("phase", str("work"));
        j.agent.set("approved", Value::boolean(true));
        agent_reset_loops(j);
        set_state(j, "queued");
        g_cv.notify_all();
        return false;
    }
    std::lock_guard<std::mutex> g(g_mu);
    const std::string stage = agent_stage(j);
    if (stage == "closed") return refuse(r, 409, "this task has ended", "closed");
    const bool going = stage == "planning" || stage == "working";
    if (act == "pause" || act == "stop") {
        if (act == "pause" ? !going : stage == "stopped" || stage == "review") return refuse(r, 409, act == "pause" ? "the task is not working" : "the task has stopped already");
        if (j.busy) ask_for(j, act);                               // the thread ends the step, and a program that runs
        else set_state(j, act == "pause" ? "paused" : "stopped", "by you");
    } else if (act == "message") {
        const std::string t = tj::utf8_sanitize(strip_space(b.str_or("text", "")));
        if (t.empty() || t.size() > 200000) return refuse(r, 400, "give a \"text\"");
        if (j.busy && !going) return refuse(r, 409, "the changes are being written, try again in a moment", "busy");
        if (!going && decided) return refuse(r, 409, "changes were accepted or refused already: start a new task for more work", "review_begun");
        Value in = j.agent.get("inbox") ? *j.agent.get("inbox") : Value::array();
        if (in.a.size() >= 20) return refuse(r, 409, "20 messages are waiting already");
        in.push(str(t));
        j.agent.set("inbox", std::move(in));
        agent_log(j.id, "agent_message", "user_allow_once", "{\"characters\":" + std::to_string(tj::utf8_length(t)) + "}");
        if (agent_phase(j) == "approve") j.agent.set("phase", str("plan"));      // also after a stop: the answer is a new plan
        if (stage == "review") {                                   // the same terms as before, given again with this message
            const bool planned = !j.agent.str_or("plan_id", "").empty() && agent_approved(j);
            j.agent.set("phase", str(planned ? "work" : "plan"));
            if (planned) j.work->approve(j.agent.str_or("plan_id", ""), j.work->limits(), j.work->test(), j.work->programs());
        }
        if (going) save(j);
        else if (agent_go_on(j, r, more_steps(j), more_minutes(j))) return true;
    } else if (act == "resume") {
        if (stage != "paused" && stage != "stopped") return refuse(r, 409, "only a paused or stopped task can go on");
        if (j.busy) return refuse(r, 409, "the changes are being written, try again in a moment", "busy");
        if (decided) return refuse(r, 409, "changes were accepted or refused already: start a new task for more work", "review_begun");
        const bool asks = agent_phase(j) == "approve";             // stopped while its plan waited: the question comes back
        if (agent_go_on(j, r, b.int_or("steps", more_steps(j)), b.int_or("minutes", more_minutes(j)))) return true;
        if (asks) set_state(j, "waiting", "the plan waits for you");
    } else return refuse(r, 404, "unknown action", "not_found");
    return false;
}

bool agent_route(const HttpCall& c, HttpReply& r) {
    const std::vector<std::string> p = parts(c.path, 10);
    if (p.empty()) return is_get(c) ? agent_info(r) : wrong_method(r, "GET");
    if (p[0] == "preview" && p.size() == 1) return c.method == "POST" ? agent_preview(c, r) : wrong_method(r, "POST");
    if (p[0] != "tasks" || p.size() > 3) return refuse(r, 404, "unknown route", "not_found");
    if (!g_open) return refuse(r, 503, "the server is starting", "starting");
    if (p.size() == 1) {
        if (c.method == "POST") return agent_create(c, r);
        if (!is_get(c)) return wrong_method(r, "GET, POST");
        std::vector<std::shared_ptr<Job>> v;
        { std::lock_guard<std::mutex> g(g_mu); load_held(); for (auto& [id, j] : g_jobs) if (j->work) v.push_back(j); }
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a->created > b->created; });
        std::string o;
        for (auto& j : v) o += (o.empty() ? "" : ",") + agent_view(*j, false).dump();
        reply(r, 200, "{\"data\":[" + o + "]}");
        return true;
    }
    std::shared_ptr<Job> j;
    { std::lock_guard<std::mutex> g(g_mu); if (auto it = g_jobs.find(p[1]); it != g_jobs.end() && it->second->work) j = it->second; }
    if (!j) return refuse(r, 404, "no such task", "not_found");
    if (p.size() == 2) {
        if (is_get(c)) { reply(r, 200, agent_view(*j, true).dump()); return true; }
        if (c.method != "DELETE") return wrong_method(r, "GET, DELETE");
        std::lock_guard<std::mutex> g(g_mu);
        if (j->busy) { ask_for(*j, "cancel"); return refuse(r, 409, "the task is working: it is being stopped, remove it in a moment", "busy"); }
        if (!remove_job(*j)) return refuse(r, 409, "the file of the task is in use, remove it in a moment", "busy");
        agent_log(p[1], "agent_delete", "user_allow_once", "{}");
        reply(r, 200, "{\"deleted\":true}");
        return true;
    }
    if (p[2] == "changes") {
        if (!is_get(c)) return wrong_method(r, "GET");
        Value o = Value::object();
        { std::lock_guard<std::mutex> g(g_mu); o.set("stage", str(agent_stage(*j))); }
        o.set("folder", str(j->work->folder()));
        o.set("changes", j->work->changes_value());
        reply(r, 200, o.dump());
        return true;
    }
    if (c.method != "POST") return wrong_method(r, "POST");
    Value b;
    if (!read_body(c, r, b)) return true;
    if (!agent_action(j, p[2], b, r)) reply(r, 200, agent_view(*j, false).dump());
    return true;
}
std::string agent_health() {
    if (!g_open) return "";
    int n = 0, w = 0, q = 0, d = 0;
    std::lock_guard<std::mutex> g(g_mu);
    for (auto& [id, j] : g_jobs) if (j->work && agent_phase(*j) != "closed") { n++; w += j->state == "queued" || j->state == "running"; q += j->state == "waiting"; d += j->state == "done"; }
    return strf("\"agent\":{\"tasks\":%d,\"working\":%d,\"waiting\":%d,\"review\":%d}", n, w, q, d);
}

[[maybe_unused]] const bool agent_registered = hooks::add_route("/api/agent", agent_route) && hooks::add_health(agent_health) &&
                                               hooks::add_feature("agent", [] { return g_open.load() && ag::unavailable().empty(); });

} // namespace
void sweep_now_for_tests() { g_next_sweep = 0; }
} // namespace nc::runs
