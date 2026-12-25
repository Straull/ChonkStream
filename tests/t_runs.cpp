// t_runs.cpp - recorded runs and jobs (src/runs) without the model: the way the state was fed, the work windows, the
// recorder (which run a request belongs to, reading a run back, a line cut by a crash), and jobs with a scripted model:
// what was allowed in advance, questions that wait and survive a restart, a call interrupted by a crash, private text and
// the network, limits, forks with recorded results, replay with a divergence. No GPU, no network.
//
//   t_runs [SCRATCH_DIR]      prints "ALL: PASS" and returns 0 on success
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <functional>
#include <string>
#include <thread>

#include "load/json.h"
#include "runs/jobs.h"
#include "runs/recorder.h"
#include "server/hooks.h"
#include "server/sessions.h"
#include "tools/settings.h"
#include "tools/taint.h"
#include "tools/tjson.h"

using namespace nc;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                              \
    do {                                                                           \
        g_checks++;                                                                \
        if (!(c)) {                                                                \
            g_fail++;                                                              \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);                 \
            printf(__VA_ARGS__);                                                   \
            printf("\n");                                                          \
        }                                                                          \
    } while (0)

static tj::Value J(const std::string& s) {
    tj::Value v;
    std::string e;
    if (!tj::parse(s, v, e)) printf("  (unparsable JSON: %s: %.200s)\n", e.c_str(), s.c_str());
    return v;
}
static tj::Value route(const std::string& method, const std::string& path, const std::string& body = "{}", int* status = nullptr) {
    hooks::HttpCall c;
    c.method = method;
    c.path = path;
    c.body = body;
    hooks::HttpReply r;
    r.status = 404;
    r.body = "{}";
    for (auto& rt : hooks::routes())
        if (path == rt.prefix || path.rfind(rt.prefix + "/", 0) == 0) { rt.fn(c, r); break; }
    if (status) *status = r.status;
    return J(r.body);
}
static void put(const std::string& p, const std::string& s) { write_file_atomic(p, s); }
static std::string get(const std::string& p) { std::vector<char> b; return file_exists(p) && read_file(p, b) ? std::string(b.data(), b.size()) : ""; }

// ---- a scripted model: answers[k] is given to the k-th request (the last one again and again)
struct Script { std::string content, tool, args, how = ""; };       // how: "vram" | "context" (cut), "503" (refused)
static std::vector<Script> g_script;
static std::vector<tj::Value> g_asked;
static int g_ids = 0;
static LocalAnswer fake_chat(const LocalChat& q) {
    LocalAnswer a;
    tj::Value b = J(q.body);
    if (q.forced) {                                 // replay: the recorded tokens, the last one changed when asked to
        a.outcome = "completed";
        auto t = std::make_shared<RunTrace>(*q.forced);
        if (b.get("messages")->a[0].str_or("content", "").find("DIVERGE") != std::string::npos && !t->output.empty()) t->output.back() = 9;
        a.usage.trace = t;
        return a;
    }
    const Script s = g_script[std::min(g_asked.size(), g_script.size() - 1)];
    g_asked.push_back(b);
    a.outcome = "completed";
    a.id = "chatcmpl-" + std::to_string(++g_ids);
    a.content = s.content;
    a.finish = s.tool.empty() ? "stop" : "tool_calls";
    if (s.how == "503") { a.outcome = "error"; a.status = 503; a.code = "context_vram_unavailable"; a.message = "Other programs use the VRAM"; return a; }
    if (!s.how.empty()) { a.finish = "length"; a.usage.stopped_by = s.how; return a; }
    if (!s.tool.empty()) a.calls.push_back({"call_" + std::to_string(g_ids), s.tool, s.args});
    auto t = std::make_shared<RunTrace>();
    for (size_t i = 0; i < 4 + 3 * b.get("messages")->a.size(); i++) t->prompt.push_back((int)i + 100);
    t->output = {7, 8, 2};
    feed_add(t->feed, 's', (int)t->prompt.size());
    a.usage.trace = t;
    ChatRequest r;
    for (auto& m : b.get("messages")->a) {
        ChatMessage x{m.str_or("role", ""), m.str_or("content", ""), "", {}, {}};
        if (const tj::Value* cs = m.get("tool_calls")) for (auto& c : cs->a) x.tool_calls.push_back({c.get("function")->str_or("name", ""), c.get("function")->str_or("arguments", "")});
        r.messages.push_back(x);
    }
    if (const tj::Value* tl = b.get("tools")) r.tools_json = tl->dump();
    StepRecord rec{r, &a.usage, a.id, q.run, "job", "completed", a.content, "", a.finish, "", a.calls, "{\"seed\":" + std::to_string(b.int_or("seed", 0)) + ",\"max_tokens\":64}", "{}"};
    if (q.record) runs::recorder().step(rec);
    return a;
}
static runs::Now g_now;
static void start() { runs::start({fake_chat, [] { return std::string("{}"); }, {}, [] { return g_now; }}); }
static std::string new_job(const std::string& body) {
    int st = 0;
    tj::Value v = route("POST", "/api/jobs", body, &st);
    CHECK(st == 201, "create: %d %s", st, v.dump().c_str());
    return st == 201 ? v.get("data")->a[0].str_or("id", "") : "";
}
static tj::Value wait_state(const std::string& id, const std::string& want) {
    tj::Value v;
    for (int k = 0; k < 200; k++) {
        v = route("GET", "/api/jobs/" + id);
        if (v.str_or("state", "") == want) return v;
        Sleep(50);
    }
    CHECK(false, "job is %s (%s), expected %s", v.str_or("state", "?").c_str(), v.str_or("reason", "").c_str(), want.c_str());
    return v;
}
static tj::Value decide(const std::string& id, const tj::Value& job, const char* d) {
    const tj::Value* q = job.get("question");
    return route("POST", "/api/jobs/" + id + "/decide", "{\"call_id\":" + tj::quoted(q ? q->str_or("call_id", "") : "") + ",\"card\":" + tj::quoted(q ? q->str_or("card", "") : "") +
                                                             ",\"decision\":\"" + d + "\"}");
}
static std::string last(const tj::Value& job, size_t back = 0) { const auto& m = job.get("messages")->a; return m[m.size() - 1 - back].str_or("content", ""); }

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    const std::string S = argc > 1 ? argv[1] : "runs_test_tmp", D = S + "\\data" + std::to_string(GetTickCount64());
    make_dirs(D + "\\tools");
    make_dirs(S + "\\notes\\out");
    char full[MAX_PATH];
    GetFullPathNameA((S + "\\notes").c_str(), MAX_PATH, full, nullptr);
    std::string notes = full;
    for (char& c : notes) if (c == '\\') c = '/';
    put(S + "\\notes\\a.md", "The code word is AMBERFINCH.\n");
    DeleteFileA((S + "\\notes\\out\\r.txt").c_str());
    put(D + "\\tools.json", "{\"version\":1,\"enabled\":true,\"folders\":[{\"name\":\"notes\",\"path\":\"" + notes + "\",\"write\":true}],\"web\":{\"fetch\":true,"
        "\"allowed_hosts\":[\"example.org\"]},\"exec\":{\"powershell\":true}}");
    tools::set_data_dir(D);

    printf("[1] feed, windows\n");
    std::vector<FeedSeg> f, g;
    feed_add(f, 'p', 100); feed_add(f, 's', 1); feed_add(f, 's', 4);
    CHECK(feed_text(f) == "p100s5" && feed_parse("p100s9p3", g) && feed_is_prefix(f, g) && !feed_is_prefix(g, f), "%s", feed_text(f).c_str());
    CHECK(feed_parse("p99s9", g) && !feed_is_prefix(f, g) && !feed_parse("x3", g) && !feed_parse("s", g), "feed");
    runs::Window w;
    CHECK(runs::parse_hours("22:00-07:00", w) && runs::hours_text(w) == "22:00-07:00" && !runs::parse_hours("7-8", w) && !runs::parse_hours("25:00-07:00", w), "hours");
    runs::parse_hours("22:00-07:00", w);
    CHECK(runs::window_closed(w, {23 * 60, 0, false}).empty() && runs::window_closed(w, {60, 0, false}).empty() && !runs::window_closed(w, {12 * 60, 0, false}).empty(), "night");
    w.idle_minutes = 5;
    CHECK(!runs::window_closed(w, {60, 1000, false}).empty() && runs::window_closed(w, {60, 300000, false}).empty() && !runs::window_closed(w, {60, 300000, true}).empty(), "idle, game");

    printf("[2] recorder\n");
    runs::open(D, true, 1);
    auto ask = [&](std::vector<ChatMessage> m, const char* answer, const char* tool) {
        ChatRequest r;
        r.messages = std::move(m);
        r.tools_json = "[]";
        Usage u;
        auto t = std::make_shared<RunTrace>();
        t->prompt = {1, 2, 3};
        t->output = {4};
        t->feed = {{'s', 3}};
        t->rng[3] = 0xFEDCBA9876543210ull;
        u.trace = t;
        std::vector<StepCall> c;
        if (*tool) c.push_back({std::string("call_") + answer, tool, "{}"});
        runs::recorder().step({r, &u, "x", "", "chat", "completed", answer, "", *tool ? "tool_calls" : "stop", "", c, "{\"seed\":5}", "{}"});
    };
    const ChatMessage u1{"user", "hello", "", {}, {}}, a1{"assistant", " A ", "thinking", {{"t", "{}"}}, {}}, t1{"tool", "r1", "", {}, {}}, a2{"assistant", "B", "", {}, {}}, u2{"user", "more", "", {}, {}};
    ask({u1}, "A", "t");
    ask({u1, a1, t1}, "B", "");
    ask({u1, a1, t1, a2, u2}, "C", "");
    ask({u1, a1, {"tool", "other", "", {}, {}}}, "D", "");       // goes back to step 1: a run of its own
    tj::Value L = route("GET", "/api/runs");
    CHECK(L.get("data")->a.size() == 2, "%s", L.dump().c_str());
    const tj::Value &r1 = L.get("data")->a[1].int_or("steps", 0) == 3 ? L.get("data")->a[1] : L.get("data")->a[0], &r2 = &r1 == &L.get("data")->a[1] ? L.get("data")->a[0] : L.get("data")->a[1];
    CHECK(r1.int_or("steps", 0) == 3 && r2.int_or("steps", 0) == 1 && r2.str_or("parent", "") == r1.str_or("id", "-") && r2.int_or("parent_step", 0) == 1, "%s", L.dump().c_str());
    runs::Run run;
    CHECK(runs::recorder().load(r1.str_or("id", ""), run, true) && run.steps.size() == 3 && run.steps[2].trace && run.steps[2].trace->prompt == std::vector<int>({1, 2, 3}) &&
          run.steps[2].trace->rng[3] == 0xFEDCBA9876543210ull && run.steps[1].messages[2].str_or("name", "") == "t", "load");
    {   // a crash in the middle of a line
        const std::string p = D + "\\runs\\" + r1.str_or("id", "") + ".jsonl";
        put(p, get(p) + "{\"t\":\"step\",\"n\":4,\"mess");
        CHECK(runs::recorder().load(r1.str_or("id", ""), run, true) && run.steps.size() == 3, "cut line");
    }

    {   // whole numbers of 64 bits stay exact: a client may send any seed
        tj::Value v;
        std::string e;
        for (const char* n : {"1234567890123456789", "9223372036854775807", "-9223372036854775808", "0", "-1"})
            CHECK(tj::parse(n, v, e) && v.is_int && v.dump() == n && std::to_string(v.i) == n, "%s became %s", n, v.dump().c_str());
        CHECK(tj::parse("9223372036854775808", v, e) && !v.is_int && tj::parse("[1.0,1e3]", v, e) && !v.a[0].is_int, "numbers that do not fit");
    }
    {   // a step can be recorded while somebody reads the run, and a run can be read while it is written
        const std::string p = D + "\\runs\\" + r2.str_or("id", "") + ".jsonl";
        HANDLE h = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);       // as a scan does, for a moment
        std::thread t([&] { Sleep(60); CloseHandle(h); });
        ask({u1, a1, {"tool", "other", "", {}, {}}, {"assistant", "D", "", {}, {}}, u2}, "E", "");
        t.join();
        CHECK(runs::recorder().load(r2.str_or("id", ""), run, false) && run.steps.size() == 2, "the step is there: %zu", run.steps.size());
        h = CreateFileA(p.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        CHECK(h != INVALID_HANDLE_VALUE && runs::recorder().load(r2.str_or("id", ""), run, false) && run.steps.size() == 2, "read while it is written");
        CloseHandle(h);
    }

    {   // a step that could not be written: the later ones are whole all the same
        const std::string p = D + "\\runs\\" + r2.str_or("id", "") + ".jsonl";
        const ChatMessage e1{"assistant", "E", "", {}, {}}, u3{"user", "the question that is lost", "", {}, {}}, f1{"assistant", "F", "", {}, {}}, u4{"user", "last", "", {}, {}};
        const std::vector<ChatMessage> before{u1, a1, {"tool", "other", "", {}, {}}, {"assistant", "D", "", {}, {}}, u2, e1, u3};
        const HANDLE h = CreateFileA(p.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        ask(before, "F", "");
        CloseHandle(h);
        std::vector<ChatMessage> after = before;
        after.push_back(f1);
        after.push_back(u4);
        ask(after, "G", "");
        CHECK(h != INVALID_HANDLE_VALUE && runs::recorder().load(r2.str_or("id", ""), run, true) && run.steps.size() == 3, "%zu steps", run.steps.size());
        const runs::Step& s = run.steps.back();
        CHECK(s.messages.size() == after.size() && !s.holes && s.trace && s.exact && s.messages[6].str_or("content", "") == u3.content, "after a lost step: %zu messages, %s", s.messages.size(), s.why.c_str());
        // a file of 1.5.0 with such a hole: no job is made from half a conversation
        put(D + "\\runs\\run_hole.jsonl", "{\"t\":\"run\",\"id\":\"run_hole\"}\n{\"t\":\"step\",\"n\":1,\"messages\":[\"0011\"],\"outcome\":\"completed\"}\n");
        int code = 0;
        route("POST", "/api/runs/run_hole/fork", "{\"step\":1}", &code);
        CHECK(code == 409, "fork of a step with a hole: %d", code);
        DeleteFileA((D + "\\runs\\run_hole.jsonl").c_str());
    }

    printf("[3] a job reads what was allowed, asks for the rest, survives a restart\n");
    start();
    g_script = {{"", "calculator", "{\"expression\":\"2+2\"}"}, {"", "fs_read", "{\"path\":\"notes/a.md\"}"}, {"", "fs_write", "{\"path\":\"notes/out/r.txt\",\"content\":\"X\"}"}, {"finished", "", ""}};
    std::string id = new_job("{\"title\":\"t\",\"prompt\":\"go\",\"tools\":[\"calculator\",\"fs_write\"],\"allow\":[{\"tool\":\"fs_read\"}],\"seed\":40}");
    tj::Value j = wait_state(id, "waiting");
    CHECK(j.get("question") && j.get("question")->str_or("tool", "") == "fs_write" && j.get("question")->str_or("tier", "") == "strict" && last(j, 1).find("AMBERFINCH") != std::string::npos,
          "%s", j.dump().c_str());
    CHECK(g_asked.size() == 3 && g_asked[2].int_or("seed", 0) == 42, "seeds");
    runs::stop();
    runs::open(D, true, 1);                       // a restart
    start();
    j = route("GET", "/api/jobs/" + id);
    CHECK(j.str_or("state", "") == "waiting" && get(S + "\\notes\\out\\r.txt").empty(), "after the restart");
    int st = 0;
    route("POST", "/api/jobs/" + id + "/decide", "{\"call_id\":\"" + j.get("question")->str_or("call_id", "") + "\",\"card\":\"0\",\"decision\":\"allow_once\"}", &st);
    CHECK(st == 409, "another card: %d", st);
    decide(id, j, "allow_once");
    j = wait_state(id, "done");
    CHECK(last(j) == "finished" && get(S + "\\notes\\out\\r.txt") == "X", "%s", j.dump().c_str());

    printf("[4] what cannot be allowed in advance, writes outside the allowed folder, the network after private text\n");
    route("POST", "/api/jobs", "{\"prompt\":\"x\",\"allow\":[{\"tool\":\"run_powershell\"}]}", &st);
    CHECK(st == 400, "exec: %d", st);
    route("POST", "/api/jobs", "{\"prompt\":\"x\",\"allow\":[{\"tool\":\"web_fetch\"}]}", &st);
    CHECK(st == 400, "web without a site: %d", st);
    g_asked.clear();
    g_script = {{"", "fs_write", "{\"path\":\"notes/outside.txt\",\"content\":\"X\"}"}, {"ok", "", ""}};
    id = new_job("{\"prompt\":\"go\",\"allow\":[{\"tool\":\"fs_write\",\"path\":\"notes/out\"}]}");
    j = wait_state(id, "waiting");
    decide(id, j, "deny");
    j = wait_state(id, "done");
    CHECK(last(j, 1).find("denied") != std::string::npos && !file_exists(S + "\\notes\\outside.txt"), "deny");
    g_asked.clear();
    g_script = {{"", "web_fetch", "{\"url\":\"https://example.org/\"}"}, {"no", "", ""}};           // allowed in the settings, not for the job
    id = new_job("{\"prompt\":\"go\",\"tools\":[\"web_fetch\"]}");
    wait_state(id, "waiting");
    route("POST", "/api/jobs/" + id + "/cancel");
    g_asked.clear();
    g_script = {{"", "fs_read", "{\"path\":\"notes/a.md\"}"}, {"", "web_fetch", "{\"url\":\"https://example.org/\"}"}, {"no", "", ""}};
    id = new_job("{\"prompt\":\"go\",\"allow\":[{\"tool\":\"fs_read\"},{\"tool\":\"web_fetch\",\"host\":\"example.org\"}]}");
    j = wait_state(id, "waiting");
    CHECK(j.get("question")->str_or("tool", "") == "web_fetch", "allowed site after a file");
    route("POST", "/api/jobs/" + id + "/cancel");
    wait_state(id, "cancelled");

    printf("[5] a call interrupted by a crash, limits, windows\n");
    runs::stop();
    {   // the job file as a crash during fs_write leaves it
        const std::string cid = "job_0123456789abcdef01234567";
        put(D + "\\runs\\jobs\\" + cid + ".json", "{\"id\":\"" + cid + "\",\"title\":\"c\",\"created\":1,\"state\":\"running\",\"steps\":1,\"params\":{},\"seed\":1,"
            "\"allow\":[{\"tool\":\"fs_write\",\"path\":\"notes/out\"}],\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools_json\":\"\","
            "\"calls\":[{\"id\":\"call_c\",\"name\":\"fs_write\",\"arguments\":\"{\\\"path\\\":\\\"notes/out/new.txt\\\",\\\"content\\\":\\\"Y\\\"}\",\"started\":true}]}");
        runs::open(D, true, 1);
        g_asked.clear();
        g_script = {{"end", "", ""}};
        start();
        j = wait_state(cid, "waiting");
        CHECK(j.get("question")->get("warnings")->a.size() >= 1 && !file_exists(S + "\\notes\\out\\new.txt"), "%s", j.dump().c_str());
        decide(cid, j, "allow_once");
        wait_state(cid, "done");
        CHECK(file_exists(S + "\\notes\\out\\new.txt"), "done after the yes");
        DeleteFileA((S + "\\notes\\out\\new.txt").c_str());
    }
    runs::stop();
    {   // cancelled while a call ran, and the server ended first: it stays cancelled
        const std::string cid = "job_0123456789abcdef0123456a", p = D + "\\runs\\jobs\\" + cid + ".json";
        const std::string head = "{\"id\":\"" + cid + "\",\"title\":\"c\",\"created\":1,\"state\":\"running\",\"steps\":1,\"params\":{},\"seed\":1,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools_json\":\"\"";
        put(p, head + ",\"want\":\"cancel\"}");
        runs::open(D, true, 1);
        CHECK(route("GET", "/api/jobs/" + cid).str_or("state", "") == "cancelled", "a cancel outlives the server");
        // another program holds the file at the start: the job is there as soon as it can be read
        const HANDLE h = CreateFileA(p.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        runs::open(D, true, 1);
        const bool hidden = route("GET", "/api/jobs").dump().find(cid) == std::string::npos;
        CloseHandle(h);
        bool back = false;
        for (int k = 0; k < 100 && !back; k++) { back = route("GET", "/api/jobs").dump().find(cid) != std::string::npos; if (!back) Sleep(50); }
        CHECK(h != INVALID_HANDLE_VALUE && hidden && back, "a held job file: %d %d", hidden, back);
    }
    start();
    {   // a character that the calculator does not know: a tool error that the model can read, not the end of the job
        g_asked.clear();
        g_script = {{"", "calculator", "{\"expression\":\"2 * \xCF\x80 * 5\"}"}, {"31.4", "", ""}};
        j = wait_state(new_job("{\"prompt\":\"area\",\"tools\":[\"calculator\"]}"), "done");
        const std::string all = j.dump();
        CHECK(tj::utf8_sanitize(all) == all && last(j, 1).find("\xCF\x80") != std::string::npos, "%s", last(j, 1).c_str());
    }
    g_asked.clear();
    g_script = {{"", "calculator", "{\"expression\":\"1\"}"}};
    id = new_job("{\"prompt\":\"loop\",\"tools\":[\"calculator\"],\"limits\":{\"steps\":3}}");
    j = wait_state(id, "stopped");
    CHECK(j.int_or("steps", 0) == 3, "steps");
    g_now.idle_ms = 1000;
    id = new_job("{\"prompt\":\"idle\",\"window\":{\"idle_minutes\":5}}");
    Sleep(1500);
    j = route("GET", "/api/jobs/" + id);
    CHECK(j.str_or("state", "") == "queued" && !j.str_or("blocked", "").empty(), "%s", j.dump().c_str());
    g_script = {{"done", "", ""}};
    g_now.idle_ms = 1000000;
    wait_state(id, "done");

    // other programs hold the VRAM: half an answer is not the result, and the job goes on by itself when there is room again
    g_asked.clear();
    g_script = {{"The first half", "", "", "vram"}, {"", "", "", "503"}, {"The whole report", "", ""}};
    id = new_job("{\"prompt\":\"report\"}");
    j = wait_state(id, "done");
    CHECK(last(j) == "The whole report" && j.int_or("steps", 0) == 1 && g_asked.size() == 3 && j.str_or("reason", "x").empty(), "%s", j.dump().c_str());
    g_asked.clear();
    g_script = {{"cut", "", "", "context"}};
    j = wait_state(new_job("{\"prompt\":\"long\"}"), "done");
    CHECK(j.str_or("reason", "") == "the conversation fills the context", "%s", j.str_or("reason", "").c_str());

    printf("[6] fork with recorded results, replay\n");
    g_asked.clear();
    g_script = {{"", "fs_read", "{\"path\":\"notes/a.md\"}"}, {"the word is AMBERFINCH", "", ""}};
    id = new_job("{\"prompt\":\"read\",\"allow\":[{\"tool\":\"fs_read\"}],\"seed\":70}");
    const std::string rid = wait_state(id, "done").str_or("run", "");
    j = route("GET", "/api/runs/" + rid);
    CHECK(j.get("steps") && j.get("steps")->a.size() == 2 && j.get("steps")->a[0].get("tools")->a[0].str_or("by", "") == "job_grant", "%s", j.dump().c_str());
    DeleteFileA((S + "\\notes\\a.md").c_str());                                  // the tool cannot be what answers
    g_asked.clear();
    j = route("POST", "/api/runs/" + rid + "/fork", "{\"step\":1}", &st);
    j = wait_state(j.str_or("id", ""), "done");
    CHECK(st == 201 && last(j, 1).find("AMBERFINCH") != std::string::npos && g_asked[0].int_or("seed", 0) == 70 && g_asked[1].int_or("seed", 0) == 71, "served: %s", j.dump().c_str());
    CHECK(taint::tainted(j.str_or("id", "")), "recorded results are outside text");
    g_asked.clear();
    g_script = {{"edited", "", ""}};
    j = route("POST", "/api/runs/" + rid + "/fork", "{\"step\":2,\"edits\":[{\"index\":2,\"content\":\"The code word is RED.\"}]}", &st);
    j = wait_state(j.str_or("id", ""), "done");
    CHECK(g_asked[0].get("messages")->a[2].str_or("content", "") == "The code word is RED." && j.str_or("parent", "") == rid, "edit");
    auto replay = [&](const std::string& r) {
        route("POST", "/api/replay", "{\"run\":\"" + r + "\"}", &st);
        CHECK(st == 202, "replay: %d", st);
        for (int k = 0; k < 100; k++) { tj::Value v = route("GET", "/api/replay"); if (v.str_or("state", "") != "running") return v; Sleep(50); }
        return tj::Value();
    };
    j = replay(rid);
    CHECK(j.str_or("state", "") == "done" && j.get("steps")->a.size() == 2 && j.get("steps")->a[1].str_or("result", "") == "identical" && j.get("first_divergence")->is_null(), "%s", j.dump().c_str());
    g_asked.clear();
    id = new_job("{\"prompt\":\"DIVERGE\"}");
    j = replay(wait_state(id, "done").str_or("run", ""));
    CHECK(j.get("first_divergence")->is_obj() && j.get("first_divergence")->int_or("token", 0) == 3 && j.get("first_divergence")->get("now")->int_or("id", 0) == 9, "%s", j.dump().c_str());
    route("DELETE", "/api/runs", "{}", &st);
    CHECK(st == 200 && route("GET", "/api/runs").get("data")->a.empty(), "wipe");
    runs::stop();
    printf("%d checks, %d failed\n%s\n", g_checks, g_fail, g_fail ? "FAILED" : "ALL: PASS");
    return g_fail != 0;
}
